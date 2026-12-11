"""Composable RAG pipeline for the Federal PSC catalog."""

from app.rag.embed import Embedder, EmbeddingError, OllamaEmbedder
from app.rag.ingest import (
    build_chunks,
    format_psc_text,
    ingest_psc_file,
    load_psc_records,
)
from app.rag.models import (
    DocumentChunk,
    IndexMetadata,
    OllamaEmbedRequest,
    OllamaEmbedResponse,
    PscRecord,
    SearchResult,
)
from app.rag.retrieve import PscRetriever
from app.rag.store import VectorIndex, build_index, load_index, save_index

__all__ = [
    "DocumentChunk",
    "Embedder",
    "EmbeddingError",
    "IndexMetadata",
    "OllamaEmbedRequest",
    "OllamaEmbedResponse",
    "OllamaEmbedder",
    "PscRecord",
    "PscRetriever",
    "SearchResult",
    "VectorIndex",
    "build_chunks",
    "build_index",
    "format_psc_text",
    "ingest_psc_file",
    "load_index",
    "load_psc_records",
    "save_index",
]
