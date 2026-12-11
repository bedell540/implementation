"""Unit tests for ADK tool wrappers in app/tools.py."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from app.rag.embed import EmbeddingError
from app.rag.retrieve import PscRetriever
from app.rag.store import build_index
from app.tools import (
    configure_retriever,
    filter_pscs_by_metadata,
    lookup_psc_code,
    search_pscs,
)

SAMPLE_RECORDS = [
    {
        "PSC": "1005",
        "shortName": "GUNS, THROUGH 30MM",
        "startDate": "10/1/11",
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
        "NAICS": ["518210"],
        "OCC": "25.7",
        "OCCDesc": "Operation and Maintenance of Equipment",
    },
]


class _StubEmbedder:
    provider = "ollama"
    model = "nomic-embed-text"

    def __init__(self, *, fail_on_query: bool = False) -> None:
        self.fail_on_query = fail_on_query

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            [1.0, 0.0] if "gun" in t.lower() else [0.0, 1.0]
            for t in texts
        ]

    def embed_query(self, text: str) -> list[float]:
        if self.fail_on_query:
            raise EmbeddingError("Ollama unreachable", retryable=True)
        return self.embed_texts([text])[0]


@pytest.fixture
def configured_retriever(tmp_path: Path):
    src = tmp_path / "pscs.json"
    src.write_text(json.dumps(SAMPLE_RECORDS), encoding="utf-8")
    embedder = _StubEmbedder()
    index = build_index(source_path=src, embedder=embedder, output_dir=None)
    retriever = PscRetriever(index=index, embedder=embedder)
    configure_retriever(retriever)
    yield retriever
    configure_retriever(None)


def test_lookup_psc_code_happy_and_error_paths(configured_retriever: PscRetriever) -> None:
    ok = lookup_psc_code("1005")
    assert ok["status"] == "ok"
    assert ok["record"]["PSC"] == "1005"

    missing = lookup_psc_code("ZZZZ")
    assert missing["status"] == "not_found"

    bad = lookup_psc_code("   ")
    assert bad["status"] == "invalid_input"


def test_search_pscs_happy_and_validation(configured_retriever: PscRetriever) -> None:
    ok = search_pscs("machine guns", top_k=2)
    assert ok["status"] == "ok"
    assert ok["results"][0]["psc"] == "1005"

    empty = search_pscs("   ")
    assert empty["status"] == "invalid_input"

    bad_k = search_pscs("guns", top_k=99)
    assert bad_k["status"] == "invalid_input"

    no_match = search_pscs("guns", naics="000000")
    assert no_match["status"] == "no_match"


def test_search_pscs_returns_explicit_error_when_ollama_fails(tmp_path: Path) -> None:
    src = tmp_path / "pscs.json"
    src.write_text(json.dumps(SAMPLE_RECORDS), encoding="utf-8")
    index = build_index(source_path=src, embedder=_StubEmbedder(), output_dir=None)
    configure_retriever(PscRetriever(index=index, embedder=_StubEmbedder(fail_on_query=True)))
    try:
        res = search_pscs("cloud storage")
        assert res["status"] == "error"
        assert res["error_type"] == "embedding_unavailable"
        assert res["retryable"] is True
    finally:
        configure_retriever(None)


def test_filter_pscs_by_metadata(configured_retriever: PscRetriever) -> None:
    ok = filter_pscs_by_metadata(naics="518210")
    assert ok["status"] == "ok"
    assert ok["records"][0]["psc"] == "DK10"

    assert filter_pscs_by_metadata()["status"] == "invalid_input"
    assert filter_pscs_by_metadata(naics="518210", limit=0)["status"] == "invalid_input"
    assert filter_pscs_by_metadata(naics="999999")["status"] == "no_match"
