"""Batched embedding generation via Ollama (or hard error)."""

from __future__ import annotations

import logging
import os
import random
import time
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx
from pydantic import ValidationError

from app.rag.models import OllamaEmbedRequest, OllamaEmbedResponse

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_EMBED_MODEL = "nomic-embed-text"
RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails (Ollama unavailable or API error)."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


@runtime_checkable
class Embedder(Protocol):
    """Composable interface for batched text embedding providers."""

    provider: str
    model: str

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class OllamaEmbedder:
    """Batched embedder backed by Ollama's POST /api/embed endpoint.

    Raises EmbeddingError on failure — never silently falls back to stub vectors.
    """

    provider: str = "ollama"

    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        batch_size: int = 64,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        initial_delay: float = 0.5,
        max_delay: float = 10.0,
        exp_base: float = 2.0,
        jitter: float = 0.5,
        client: httpx.Client | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if max_attempts <= 0:
            raise ValueError("max_attempts must be > 0")

        self.model = model or os.getenv("OLLAMA_EMBED_MODEL", DEFAULT_OLLAMA_EMBED_MODEL)
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        ).rstrip("/")
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self.exp_base = exp_base
        self.jitter = jitter
        self._external_client = client

    def _compute_backoff(self, attempt: int) -> float:
        base = min(self.max_delay, self.initial_delay * (self.exp_base ** (attempt - 1)))
        return base + random.uniform(0.0, self.jitter)

    def _embed_batch(
        self, client: httpx.Client, batch: list[str]
    ) -> list[list[float]]:
        payload = OllamaEmbedRequest(model=self.model, input=batch).model_dump()
        url = f"{self.base_url}/api/embed"

        last_error: EmbeddingError | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = client.post(url, json=payload, timeout=self.timeout_seconds)
            except httpx.TransportError as exc:
                last_error = EmbeddingError(
                    f"Ollama connection failed at {url}: {exc}",
                    retryable=True,
                )
            else:
                if response.status_code == 200:
                    try:
                        parsed = OllamaEmbedResponse.model_validate(response.json())
                    except (ValueError, ValidationError) as exc:
                        raise EmbeddingError(
                            f"Invalid Ollama /api/embed response payload: {exc}",
                            retryable=False,
                            status_code=200,
                        ) from exc
                    if len(parsed.embeddings) != len(batch):
                        raise EmbeddingError(
                            f"Ollama returned {len(parsed.embeddings)} embeddings "
                            f"for batch of size {len(batch)}",
                            retryable=False,
                            status_code=200,
                        )
                    return parsed.embeddings

                retryable = response.status_code in RETRYABLE_HTTP_STATUS_CODES
                error_detail = response.text[:300]
                last_error = EmbeddingError(
                    f"Ollama /api/embed failed with HTTP {response.status_code}: {error_detail}",
                    retryable=retryable,
                    status_code=response.status_code,
                )
                if not retryable:
                    raise last_error

            if attempt < self.max_attempts:
                delay = self._compute_backoff(attempt)
                logger.warning(
                    "Retryable Ollama embedding error (attempt %d/%d); retrying in %.2fs: %s",
                    attempt,
                    self.max_attempts,
                    delay,
                    last_error,
                )
                time.sleep(delay)

        assert last_error is not None
        raise last_error

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts in batches of self.batch_size."""
        items = list(texts)
        if not items:
            return []

        all_embeddings: list[list[float]] = []
        if self._external_client is not None:
            for start in range(0, len(items), self.batch_size):
                batch = items[start : start + self.batch_size]
                all_embeddings.extend(self._embed_batch(self._external_client, batch))
            return all_embeddings

        with httpx.Client() as client:
            for start in range(0, len(items), self.batch_size):
                batch = items[start : start + self.batch_size]
                all_embeddings.extend(self._embed_batch(client, batch))
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        if not text.strip():
            raise ValueError("Query text must be non-empty")
        return self.embed_texts([text])[0]
