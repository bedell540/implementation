"""Contract tests for Ollama's external POST /api/embed HTTP API shape."""

from __future__ import annotations

import json

import httpx
import pytest

from app.rag.embed import EmbeddingError, OllamaEmbedder
from app.rag.models import OllamaEmbedRequest, OllamaEmbedResponse

# Realistic golden payload matching Ollama's POST /api/embed response schema.
GOLDEN_OLLAMA_EMBED_RESPONSE = {
    "model": "nomic-embed-text",
    "embeddings": [
        [0.0123, -0.0456, 0.0789, 0.0011],
        [-0.0234, 0.0567, -0.0891, 0.0022],
    ],
    "total_duration": 14143917,
    "load_duration": 1019500,
    "prompt_eval_count": 8,
}

GOLDEN_OLLAMA_ERROR_RESPONSE = {
    "error": 'model "nonexistent-embed-model" not found, try pulling it first'
}


def test_ollama_embed_request_contract_shape() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["content_type"] = request.headers.get("content-type")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=GOLDEN_OLLAMA_EMBED_RESPONSE)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(
        model="nomic-embed-text",
        base_url="http://localhost:11434",
        client=client,
    )

    vectors = embedder.embed_texts(["PSC 1005 guns", "PSC DK10 cloud storage"])
    assert len(vectors) == 2
    assert captured["method"] == "POST"
    assert captured["path"] == "/api/embed"
    assert str(captured["content_type"]).startswith("application/json")

    parsed_req = OllamaEmbedRequest.model_validate(captured["body"])
    assert parsed_req.model == "nomic-embed-text"
    assert parsed_req.input == ["PSC 1005 guns", "PSC DK10 cloud storage"]


def test_ollama_embed_response_contract_tolerates_extra_metadata_fields() -> None:
    parsed = OllamaEmbedResponse.model_validate(GOLDEN_OLLAMA_EMBED_RESPONSE)
    assert parsed.model == "nomic-embed-text"
    assert len(parsed.embeddings) == 2
    assert all(len(v) == 4 for v in parsed.embeddings)


def test_ollama_embed_404_error_contract_fails_fast() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json=GOLDEN_OLLAMA_ERROR_RESPONSE)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(
        model="nonexistent-embed-model",
        base_url="http://localhost:11434",
        client=client,
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_query("cloud storage")

    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 404
    assert "not found" in str(exc_info.value)


def test_ollama_embed_drifted_schema_raises_non_retryable_error() -> None:
    # Simulate a breaking API drift where 'embeddings' is renamed to 'embedding'
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "nomic-embed-text", "embedding": [0.1, 0.2]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(
        model="nomic-embed-text",
        base_url="http://localhost:11434",
        client=client,
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_query("cloud storage")

    assert exc_info.value.retryable is False
    assert "Invalid Ollama /api/embed response payload" in str(exc_info.value)
