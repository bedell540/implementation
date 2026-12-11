"""Vector index persistence and construction for the PSC RAG pipeline."""

from __future__ import annotations

import json
import math
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from app.rag.embed import Embedder, OllamaEmbedder
from app.rag.ingest import ingest_psc_file
from app.rag.models import DocumentChunk, IndexMetadata

DEFAULT_SOURCE_PATH = Path("data/pscs.json")
DEFAULT_INDEX_DIR = Path("data/psc_index")


def normalize_vector(values: Sequence[float]) -> array:
    """Return an L2-normalized float32 array for fast dot-product cosine similarity."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return array("f", [0.0] * len(values))
    inv_norm = 1.0 / norm
    return array("f", (v * inv_norm for v in values))


@dataclass
class VectorIndex:
    """In-memory vector index storing chunks, L2-normalized float32 vectors, and metadata."""

    metadata: IndexMetadata
    chunks: list[DocumentChunk]
    vectors: list[array]

    def __post_init__(self) -> None:
        if len(self.chunks) != len(self.vectors):
            raise ValueError(
                f"Chunk count ({len(self.chunks)}) does not match vector count ({len(self.vectors)})"
            )
        if len(self.chunks) != self.metadata.num_chunks:
            raise ValueError(
                f"Metadata num_chunks ({self.metadata.num_chunks}) does not match "
                f"actual chunks ({len(self.chunks)})"
            )
        for idx, vec in enumerate(self.vectors):
            if len(vec) != self.metadata.dimensions:
                raise ValueError(
                    f"Vector {idx} has dimension {len(vec)}, expected {self.metadata.dimensions}"
                )


def save_index(index: VectorIndex, directory: Path | str) -> Path:
    """Persist metadata, chunks, and binary float32 vectors to a directory."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "metadata.json").write_text(
        index.metadata.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (out_dir / "chunks.json").write_text(
        json.dumps([c.model_dump() for c in index.chunks], separators=(",", ":")),
        encoding="utf-8",
    )

    flat = array("f")
    for vec in index.vectors:
        flat.extend(vec)
    (out_dir / "vectors.f32").write_bytes(flat.tobytes())
    return out_dir


def load_index(directory: Path | str) -> VectorIndex:
    """Load a persisted VectorIndex from disk."""
    in_dir = Path(directory)
    metadata = IndexMetadata.model_validate_json(
        (in_dir / "metadata.json").read_text(encoding="utf-8")
    )
    raw_chunks = json.loads((in_dir / "chunks.json").read_text(encoding="utf-8"))
    chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]

    raw_bytes = (in_dir / "vectors.f32").read_bytes()
    flat = array("f")
    flat.frombytes(raw_bytes)
    expected_floats = metadata.num_chunks * metadata.dimensions
    if len(flat) != expected_floats:
        raise ValueError(
            f"vectors.f32 contains {len(flat)} floats, expected {expected_floats}"
        )

    dim = metadata.dimensions
    vectors = [
        flat[i * dim : (i + 1) * dim] for i in range(metadata.num_chunks)
    ]
    return VectorIndex(metadata=metadata, chunks=chunks, vectors=vectors)


def build_index(
    *,
    source_path: Path | str = DEFAULT_SOURCE_PATH,
    embedder: Embedder | None = None,
    output_dir: Path | str | None = DEFAULT_INDEX_DIR,
) -> VectorIndex:
    """Compose ingestion + batched embedding + optional persistence into a VectorIndex."""
    active_embedder = embedder or OllamaEmbedder()
    chunks = ingest_psc_file(source_path)
    if not chunks:
        raise ValueError(f"No PSC chunks produced from {source_path}")

    raw_vectors = active_embedder.embed_texts([chunk.text for chunk in chunks])
    dimensions = len(raw_vectors[0])
    normalized = [normalize_vector(vec) for vec in raw_vectors]

    metadata = IndexMetadata(
        provider=active_embedder.provider,
        model=active_embedder.model,
        dimensions=dimensions,
        num_chunks=len(chunks),
        source_path=str(source_path),
    )
    index = VectorIndex(metadata=metadata, chunks=chunks, vectors=normalized)
    if output_dir is not None:
        save_index(index, output_dir)
    return index


if __name__ == "__main__":
    built = build_index()
    print(
        f"Built PSC index: {built.metadata.num_chunks} chunks, "
        f"{built.metadata.dimensions} dims ({built.metadata.provider}/{built.metadata.model}) "
        f"-> {DEFAULT_INDEX_DIR}"
    )
