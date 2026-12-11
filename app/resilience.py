"""Resilience, error classification, token instrumentation, and fallback plugin."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

import aiohttp
import httpx
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger(__name__)

RETRYABLE_HTTP_STATUS_CODES: tuple[int, ...] = (408, 429, 500, 502, 503, 504)

DEFAULT_RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=4,
    initial_delay=1.0,
    max_delay=30.0,
    exp_base=2.0,
    jitter=1.0,
    http_status_codes=list(RETRYABLE_HTTP_STATUS_CODES),
)


def build_model(
    model_name: str,
    *,
    retry_options: types.HttpRetryOptions = DEFAULT_RETRY_OPTIONS,
) -> Gemini:
    """Create a Gemini LLM wrapper with the shared exponential backoff + jitter policy."""
    return Gemini(model=model_name, retry_options=retry_options)


@dataclass(frozen=True)
class ErrorClassification:
    """Classification of a model call error into retryable vs. non-retryable."""

    retryable: bool
    category: str
    status_code: int | None
    user_message: str


def classify_model_error(error: Exception) -> ErrorClassification:
    """Classify an exception as retryable (transient) or non-retryable."""
    if isinstance(error, genai_errors.APIError):
        code = getattr(error, "code", None)
        if code in RETRYABLE_HTTP_STATUS_CODES:
            return ErrorClassification(
                retryable=True,
                category="transient_api_error",
                status_code=code,
                user_message=(
                    f"[FAILURE: transient_api_error (HTTP {code})] "
                    "The language model service is temporarily unavailable after retries. "
                    "Please retry your request shortly."
                ),
            )
        return ErrorClassification(
            retryable=False,
            category="non_retryable_api_error",
            status_code=code,
            user_message=(
                f"[FAILURE: non_retryable_api_error (HTTP {code})] "
                "The request could not be completed due to a non-retryable model API error "
                "(e.g., invalid request, authentication, or model configuration)."
            ),
        )

    if isinstance(
        error,
        (httpx.TransportError, aiohttp.ClientError, TimeoutError, ConnectionError),
    ):
        return ErrorClassification(
            retryable=True,
            category="transient_transport_error",
            status_code=None,
            user_message=(
                "[FAILURE: transient_transport_error] "
                "A network or transport error persisted after retries. "
                "Please retry your request shortly."
            ),
        )

    return ErrorClassification(
        retryable=False,
        category="non_retryable_error",
        status_code=None,
        user_message=(
            f"[FAILURE: non_retryable_error ({type(error).__name__})] "
            "The model call failed with a non-retryable error and was not retried."
        ),
    )


class ResilienceAndTelemetryPlugin(BasePlugin):
    """App-level plugin for token instrumentation and graceful failure degradation.

    - `after_model_callback`: records per-turn and cumulative token counts in session state.
    - `on_model_error_callback`: classifies retryable-exhausted vs. non-retryable errors
      and degrades gracefully to an explicit, structured failure signal (`LlmResponse`).
    """

    def __init__(self, name: str = "resilience_and_telemetry_plugin") -> None:
        super().__init__(name=name)

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        usage = llm_response.usage_metadata
        if usage is None:
            return None

        prompt_tokens = usage.prompt_token_count or 0
        output_tokens = usage.candidates_token_count or 0
        total_tokens = usage.total_token_count or (prompt_tokens + output_tokens)

        existing: dict[str, Any] = dict(callback_context.state.get("token_usage") or {})
        turns: list[dict[str, int]] = list(existing.get("turns") or [])
        turns.append(
            {
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            }
        )
        callback_context.state["token_usage"] = {
            "turns": turns,
            "last_prompt_tokens": prompt_tokens,
            "cumulative_prompt_tokens": int(existing.get("cumulative_prompt_tokens", 0))
            + prompt_tokens,
            "cumulative_output_tokens": int(existing.get("cumulative_output_tokens", 0))
            + output_tokens,
            "cumulative_total_tokens": int(existing.get("cumulative_total_tokens", 0))
            + total_tokens,
        }
        logger.info(
            "Model turn token usage: prompt=%d output=%d total=%d (turns=%d)",
            prompt_tokens,
            output_tokens,
            total_tokens,
            len(turns),
        )
        return None

    async def on_model_error_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
        error: Exception,
    ) -> LlmResponse | None:
        if isinstance(error, asyncio.CancelledError):
            return None

        classification = classify_model_error(error)
        logger.error(
            "Model error intercepted (category=%s retryable=%s status_code=%s): %s",
            classification.category,
            classification.retryable,
            classification.status_code,
            error,
        )

        callback_context.state["last_model_error"] = {
            "category": classification.category,
            "retryable": classification.retryable,
            "status_code": classification.status_code,
            "error_type": type(error).__name__,
            "message": str(error),
        }

        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=classification.user_message)],
            ),
            error_code=classification.category,
            error_message=str(error),
        )
