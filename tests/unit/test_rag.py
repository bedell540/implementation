"""Unit tests for the composable PSC RAG pipeline (ingest, embed, store, retrieve)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from app.rag.embed import EmbeddingError, OllamaEmbedder
from app.rag.ingest import (
    build_chunks,
    format_psc_text,
    ingest_psc_file,
    load_psc_records,
)
from app.rag.models import PscRecord
from app.rag.retrieve import PscRetriever
from app.rag.store import build_index, load_index, save_index

SAMPLE_RECORDS = [
    {
        "PSC": "1005",
        "shortName": "GUNS, THROUGH 30MM",
        "startDate": "10/1/11",
        "longName": "Guns, through 30 mm",
        "includes": "Machine guns; Brushes, Machine Gun and Pistol.",
        "excludes": "Turrets, Aircraft.",
        "spendCategoryParent": "12",
        "spendCategoryParentTitle": "Weapons & Ammunition",
        "spendCategory": "12.4",
        "spendCategoryTitle": "Guns",
        "NAICS": ["332994"],
        "OCC": "31.0",
        "OCCDesc": "Equipment",
    },
    {
        "PSC": "DK10",
        "shortName": "IT AND TELECOM - STORAGE AS A SERVICE",
        "startDate": "10/1/20",
        "spendCategoryParent": "1",
        "spendCategoryParentTitle": "Information Technology",
        "spendCategory": "1.2",
        "spendCategoryTitle": "Cloud",
        "NAICS": ["518210"],
        "OCC": "25.7",
        "OCCDesc": "Operation and Maintenance of Equipment",
    },
    {
        "PSC": "DJ10",
        "shortName": "IT AND TELECOM - SECURITY AND COMPLIANCE AS A SERVICE",
        "startDate": "10/1/20",
        "spendCategoryParent": "1",
        "spendCategoryParentTitle": "Information Technology",
        "spendCategory": "1.3",
        "spendCategoryTitle": "Cybersecurity",
        "NAICS": ["541512"],
        "OCC": "25.7",
        "OCCDesc": "Operation and Maintenance of Equipment",
    },
]


class FakeEmbedder:
    """Deterministic in-memory embedder for unit tests."""

    provider = "ollama"
    model = "nomic-embed-text"

    def __init__(self, *, dims: int = 3) -> None:
        self.dims = dims
        self.calls: list[list[str]] = []

    def _vec(self, text: str) -> list[float]:
        lower = text.lower()
        if "gun" in lower or "weapon" in lower or "1005" in lower:
            base = [1.0, 0.0, 0.0]
        elif "storage" in lower or "cloud" in lower or "dk10" in lower:
            base = [0.0, 1.0, 0.0]
        else:
            base = [0.0, 0.0, 1.0]
        return (base + [0.0] * self.dims)[: self.dims]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        return [self._vec(t) for t in batch]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def test_ingest_loads_formats_and_chunks(tmp_path: Path) -> None:
    src = tmp_path / "pscs.json"
    src.write_text(json.dumps(SAMPLE_RECORDS), encoding="utf-8")

    records = load_psc_records(src)
    assert len(records) == 3
    assert records[0].PSC == "1005"
    assert records[1].longName is None

    text = format_psc_text(records[0])
    assert "PSC 1005: GUNS, THROUGH 30MM" in text
    assert "Excludes: Turrets, Aircraft." in text
    assert "NAICS: 332994" in text

    chunks = ingest_psc_file(src)
    assert [c.chunk_id for c in chunks] == ["1005", "DK10", "DJ10"]
    assert build_chunks(records) == chunks


def test_ingest_rejects_non_list_json(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON array"):
        load_psc_records(bad)


def test_ollama_embedder_batches_requests() -> None:
    received_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        received_batches.append(body["input"])
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "embeddings": [[float(i), 1.0] for i in range(len(body["input"]))],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(
        model="nomic-embed-text",
        base_url="http://ollama.test",
        batch_size=2,
        client=client,
    )

    vectors = embedder.embed_texts(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5
    assert received_batches == [["a", "b"], ["c", "d"], ["e"]]


def test_ollama_embedder_retries_transient_503_then_succeeds() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="temporarily busy")
        return httpx.Response(
            200,
            json={"model": "nomic-embed-text", "embeddings": [[0.1, 0.2]]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(
        base_url="http://ollama.test",
        max_attempts=3,
        initial_delay=0.0,
        jitter=0.0,
        client=client,
    )

    result = embedder.embed_query("cloud storage")
    assert result == [0.1, 0.2]
    assert attempts == 3


def test_ollama_embedder_fails_fast_on_non_retryable_404() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, json={"error": "model not found"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(
        base_url="http://ollama.test",
        max_attempts=4,
        initial_delay=0.0,
        jitter=0.0,
        client=client,
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_query("cloud storage")

    assert attempts == 1
    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 404


def test_ollama_embedder_hard_errors_when_transport_exhausted() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(
        base_url="http://ollama.test",
        max_attempts=2,
        initial_delay=0.0,
        jitter=0.0,
        client=client,
    )

    with pytest.raises(EmbeddingError) as exc_info:
        embedder.embed_query("guns")

    assert attempts == 2
    assert exc_info.value.retryable is True


def test_store_build_save_load_and_retrieve(tmp_path: Path) -> None:
    src = tmp_path / "pscs.json"
    src.write_text(json.dumps(SAMPLE_RECORDS), encoding="utf-8")
    idx_dir = tmp_path / "index"

    embedder = FakeEmbedder(dims=3)
    built = build_index(source_path=src, embedder=embedder, output_dir=idx_dir)
    loaded = load_index(idx_dir)

    assert loaded.metadata == built.metadata
    assert loaded.metadata.num_chunks == 3
    assert loaded.metadata.dimensions == 3

    retriever = PscRetriever(index=loaded, embedder=embedder)

    # Exact lookup (case-insensitive)
    rec = retriever.lookup_psc("dk10")
    assert isinstance(rec, PscRecord)
    assert rec.PSC == "DK10"
    assert retriever.lookup_psc("DOES_NOT_EXIST") is None

    # Metadata filtering
    it_records = retriever.filter_pscs(spend_category_parent="Information Technology")
    assert {r.PSC for r in it_records} == {"DK10", "DJ10"}
    assert [r.PSC for r in retriever.filter_pscs(naics="332994")] == ["1005"]

    # Semantic search ranking
    hits = retriever.semantic_search("cloud storage service", top_k=2)
    assert hits[0].chunk_id == "DK10"
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)

    # Re-saving round-trip works
    save_index(loaded, tmp_path / "index_copy")
    assert load_index(tmp_path / "index_copy").metadata.num_chunks == 3


def test_retriever_rejects_mismatched_embedder(tmp_path: Path) -> None:
    src = tmp_path / "pscs.json"
    src.write_text(json.dumps(SAMPLE_RECORDS), encoding="utf-8")
    index = build_index(source_path=src, embedder=FakeEmbedder(dims=3), output_dir=None)

    wrong_embedder = FakeEmbedder(dims=3)
    wrong_embedder.model = "different-model"
    retriever = PscRetriever(index=index, embedder=wrong_embedder)

    with pytest.raises(ValueError, match="does not match index embedding space"):
        retriever.semantic_search("guns")
