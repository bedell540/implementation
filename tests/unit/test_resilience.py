"""Unit tests for retry policy, error classification, token tracking, and fallback plugin."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import errors as genai_errors
from google.genai import types

from app.agent import app, root_agent
from app.resilience import (
    DEFAULT_RETRY_OPTIONS,
    RETRYABLE_HTTP_STATUS_CODES,
    ResilienceAndTelemetryPlugin,
    classify_model_error,
)


def _make_api_error(code: int, message: str = "api error") -> genai_errors.APIError:
    return genai_errors.APIError(
        code,
        {"error": {"code": code, "message": message, "status": "ERROR"}},
        None,
    )


def test_retry_options_shared_across_root_agent_and_summarizer() -> None:
    assert root_agent.model.retry_options == DEFAULT_RETRY_OPTIONS
    assert app.events_compaction_config is not None
    assert app.events_compaction_config.token_threshold is not None
    assert app.events_compaction_config.event_retention_size is not None
    assert app.events_compaction_config.summarizer._llm.retry_options == DEFAULT_RETRY_OPTIONS


@pytest.mark.parametrize("code", RETRYABLE_HTTP_STATUS_CODES)
def test_classify_retryable_api_errors(code: int) -> None:
    cls = classify_model_error(_make_api_error(code))
    assert cls.retryable is True
    assert cls.category == "transient_api_error"
    assert cls.status_code == code


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_classify_non_retryable_api_errors(code: int) -> None:
    cls = classify_model_error(_make_api_error(code))
    assert cls.retryable is False
    assert cls.category == "non_retryable_api_error"
    assert cls.status_code == code


def test_classify_transport_and_generic_errors() -> None:
    transport_cls = classify_model_error(httpx.ConnectError("connection reset"))
    assert transport_cls.retryable is True
    assert transport_cls.category == "transient_transport_error"

    generic_cls = classify_model_error(ValueError("bad config"))
    assert generic_cls.retryable is False
    assert generic_cls.category == "non_retryable_error"


@pytest.mark.asyncio
async def test_plugin_records_cumulative_token_usage() -> None:
    plugin = ResilienceAndTelemetryPlugin()
    ctx = SimpleNamespace(state={})

    resp1 = LlmResponse(
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120,
            candidates_token_count=30,
            total_token_count=150,
        )
    )
    resp2 = LlmResponse(
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=200,
            candidates_token_count=50,
            total_token_count=250,
        )
    )

    assert await plugin.after_model_callback(callback_context=ctx, llm_response=resp1) is None
    assert await plugin.after_model_callback(callback_context=ctx, llm_response=resp2) is None

    usage = ctx.state["token_usage"]
    assert len(usage["turns"]) == 2
    assert usage["last_prompt_tokens"] == 200
    assert usage["cumulative_prompt_tokens"] == 320
    assert usage["cumulative_output_tokens"] == 80
    assert usage["cumulative_total_tokens"] == 400


@pytest.mark.asyncio
async def test_plugin_degrades_gracefully_on_retryable_and_non_retryable_errors() -> None:
    plugin = ResilienceAndTelemetryPlugin()
    req = LlmRequest(contents=[])

    # Retryable exhausted (503)
    ctx_retry = SimpleNamespace(state={})
    resp_retry = await plugin.on_model_error_callback(
        callback_context=ctx_retry,
        llm_request=req,
        error=_make_api_error(503, "Service Unavailable"),
    )
    assert resp_retry is not None
    assert resp_retry.error_code == "transient_api_error"
    assert "FAILURE: transient_api_error" in resp_retry.content.parts[0].text
    assert ctx_retry.state["last_model_error"]["retryable"] is True

    # Non-retryable (400)
    ctx_bad = SimpleNamespace(state={})
    resp_bad = await plugin.on_model_error_callback(
        callback_context=ctx_bad,
        llm_request=req,
        error=_make_api_error(400, "Invalid argument"),
    )
    assert resp_bad is not None
    assert resp_bad.error_code == "non_retryable_api_error"
    assert "FAILURE: non_retryable_api_error" in resp_bad.content.parts[0].text
    assert ctx_bad.state["last_model_error"]["retryable"] is False

    # CancelledError must pass through (return None)
    ctx_cancel = SimpleNamespace(state={})
    assert (
        await plugin.on_model_error_callback(
            callback_context=ctx_cancel,
            llm_request=req,
            error=asyncio.CancelledError(),
        )
        is None
    )
