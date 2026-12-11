"""ADK tool functions wrapping the composable PSC RAG pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from app.rag.embed import Embedder, EmbeddingError, OllamaEmbedder
from app.rag.retrieve import PscRetriever
from app.rag.store import DEFAULT_INDEX_DIR, VectorIndex, load_index

_RETRIEVER: PscRetriever | None = None


def configure_retriever(retriever: PscRetriever | None) -> None:
    """Override or reset the module-level PscRetriever (useful for tests)."""
    global _RETRIEVER
    _RETRIEVER = retriever


def get_retriever(
    *,
    index_dir: Path | str | None = None,
    embedder: Embedder | None = None,
) -> PscRetriever:
    """Return the active PscRetriever, lazily loading the persisted index."""
    global _RETRIEVER
    if _RETRIEVER is not None and index_dir is None and embedder is None:
        return _RETRIEVER

    resolved_dir = Path(index_dir or os.getenv("PSC_INDEX_DIR", str(DEFAULT_INDEX_DIR)))
    index: VectorIndex = load_index(resolved_dir)
    active_embedder = embedder or OllamaEmbedder()
    retriever = PscRetriever(index=index, embedder=active_embedder)
    if index_dir is None and embedder is None:
        _RETRIEVER = retriever
    return retriever


def search_pscs(
    query: str,
    top_k: int = 5,
    naics: str | None = None,
    spend_category_parent: str | None = None,
) -> dict[str, Any]:
    """Semantically search the Federal Product & Service Codes (PSC) catalog.

    Use this tool for natural-language questions about products, services,
    capabilities, inclusions/exclusions, or when you don't know the exact PSC code.

    Args:
        query: Natural-language search query describing the product or service.
        top_k: Number of top matching PSC records to return (1 to 20, default 5).
        naics: Optional NAICS code filter (e.g., '332994').
        spend_category_parent: Optional spend category parent ID or title substring
            (e.g., '12' or 'IT' or 'Weapons').

    Returns:
        A dict with status ('ok', 'no_match', 'invalid_input', or 'error') and results.
    """
    if not query or not query.strip():
        return {
            "status": "invalid_input",
            "message": "Search query must be a non-empty string.",
        }
    if top_k < 1 or top_k > 20:
        return {
            "status": "invalid_input",
            "message": "top_k must be between 1 and 20.",
        }

    try:
        retriever = get_retriever()
        results = retriever.semantic_search(
            query.strip(),
            top_k=top_k,
            naics=naics,
            spend_category_parent=spend_category_parent,
        )
    except FileNotFoundError:
        return {
            "status": "error",
            "error_type": "index_missing",
            "retryable": False,
            "message": (
                "PSC vector index is not built yet. "
                "Run `uv run python -m app.rag.store` with Ollama running."
            ),
        }
    except EmbeddingError as exc:
        return {
            "status": "error",
            "error_type": "embedding_unavailable",
            "retryable": exc.retryable,
            "status_code": exc.status_code,
            "message": str(exc),
        }
    except ValueError as exc:
        return {
            "status": "error",
            "error_type": "index_mismatch",
            "retryable": False,
            "message": str(exc),
        }

    if not results:
        return {
            "status": "no_match",
            "query": query.strip(),
            "message": "No PSC records matched your query and filters.",
            "results": [],
        }

    return {
        "status": "ok",
        "query": query.strip(),
        "count": len(results),
        "results": [
            {
                "psc": item.record.PSC,
                "score": item.score,
                "short_name": item.record.shortName,
                "long_name": item.record.longName,
                "spend_category_parent": item.record.spendCategoryParentTitle,
                "spend_category": item.record.spendCategoryTitle,
                "includes": item.record.includes,
                "excludes": item.record.excludes,
                "notes": item.record.notes,
                "naics": item.record.NAICS,
                "occ": f"{item.record.OCC} - {item.record.OCCDesc}",
                "start_date": item.record.startDate,
            }
            for item in results
        ],
    }


def lookup_psc_code(psc_code: str) -> dict[str, Any]:
    """Look up an exact Federal Product & Service Code (PSC) by code.

    Use this tool when the user provides a specific PSC code (e.g., '1005', 'D302').

    Args:
        psc_code: Exact PSC code string.

    Returns:
        A dict with status ('ok', 'not_found', 'invalid_input', or 'error') and record details.
    """
    if not psc_code or not psc_code.strip():
        return {
            "status": "invalid_input",
            "message": "psc_code must be a non-empty string.",
        }

    try:
        retriever = get_retriever()
        record = retriever.lookup_psc(psc_code)
    except FileNotFoundError:
        return {
            "status": "error",
            "error_type": "index_missing",
            "retryable": False,
            "message": (
                "PSC vector index is not built yet. "
                "Run `uv run python -m app.rag.store` with Ollama running."
            ),
        }

    if record is None:
        return {
            "status": "not_found",
            "psc_code": psc_code.strip().upper(),
            "message": f"No PSC record found for code '{psc_code.strip().upper()}'.",
        }

    return {
        "status": "ok",
        "record": record.model_dump(),
    }


def filter_pscs_by_metadata(
    naics: str | None = None,
    spend_category_parent: str | None = None,
    spend_category: str | None = None,
    occ: str | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    """Filter PSC records by structured metadata (NAICS, spend category, or OCC).

    Use this tool when the user asks to list PSCs belonging to a specific NAICS code,
    spend category, or Object Class Code (OCC).

    Args:
        naics: Exact NAICS code (e.g., '332994').
        spend_category_parent: Parent spend category ID or title substring.
        spend_category: Sub-category ID or title substring.
        occ: Exact Object Class Code (e.g., '31.0').
        limit: Maximum number of records to return (1 to 50, default 15).

    Returns:
        A dict with status ('ok', 'no_match', 'invalid_input', or 'error') and matching records.
    """
    if not any([naics, spend_category_parent, spend_category, occ]):
        return {
            "status": "invalid_input",
            "message": (
                "Provide at least one filter: naics, spend_category_parent, "
                "spend_category, or occ."
            ),
        }
    if limit < 1 or limit > 50:
        return {
            "status": "invalid_input",
            "message": "limit must be between 1 and 50.",
        }

    try:
        retriever = get_retriever()
        records = retriever.filter_pscs(
            naics=naics,
            spend_category_parent=spend_category_parent,
            spend_category=spend_category,
            occ=occ,
            limit=limit,
        )
    except FileNotFoundError:
        return {
            "status": "error",
            "error_type": "index_missing",
            "retryable": False,
            "message": (
                "PSC vector index is not built yet. "
                "Run `uv run python -m app.rag.store` with Ollama running."
            ),
        }

    if not records:
        return {
            "status": "no_match",
            "message": "No PSC records matched the provided metadata filters.",
            "records": [],
        }

    return {
        "status": "ok",
        "count": len(records),
        "records": [
            {
                "psc": r.PSC,
                "short_name": r.shortName,
                "long_name": r.longName,
                "spend_category_parent": r.spendCategoryParentTitle,
                "spend_category": r.spendCategoryTitle,
                "naics": r.NAICS,
                "occ": f"{r.OCC} - {r.OCCDesc}",
            }
            for r in records
        ],
    }
