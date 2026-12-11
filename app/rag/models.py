"""Data models for the PSC RAG pipeline and Ollama embedding contract."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PscRecord(BaseModel):
    """A single Product and Service Code (PSC) entry from data/pscs.json."""

    model_config = ConfigDict(extra="ignore")

    PSC: str
    shortName: str
    startDate: str
    OCC: str
    OCCDesc: str
    longName: str | None = None
    includes: str | None = None
    excludes: str | None = None
    notes: str | None = None
    spendCategoryParent: str | None = None
    spendCategoryParentTitle: str | None = None
    spendCategory: str | None = None
    spendCategoryTitle: str | None = None
    NAICS: list[str] = Field(default_factory=list)
    replaces: list[str] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """A normalized, embeddable text chunk paired with its source PSC record."""

    chunk_id: str
    text: str
    record: PscRecord


class IndexMetadata(BaseModel):
    """Metadata describing the persisted vector index and its embedding space."""

    provider: str
    model: str
    dimensions: int = Field(gt=0)
    num_chunks: int = Field(ge=0)
    source_path: str


class SearchResult(BaseModel):
    """A ranked retrieval match returned by semantic search."""

    chunk_id: str
    score: float
    record: PscRecord
    text: str


class OllamaEmbedRequest(BaseModel):
    """Request payload for Ollama's POST /api/embed endpoint."""

    model: str
    input: list[str]


class OllamaEmbedResponse(BaseModel):
    """Response payload for Ollama's POST /api/embed endpoint."""

    model_config = ConfigDict(extra="ignore")

    model: str
    embeddings: list[list[float]]
