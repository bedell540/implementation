"""Composable retrieval operations over the PSC VectorIndex."""

from __future__ import annotations

from app.rag.embed import Embedder
from app.rag.models import PscRecord, SearchResult
from app.rag.store import VectorIndex, normalize_vector


def _dot(a, b) -> float:
    return float(sum(x * y for x, y in zip(a, b, strict=True)))


class PscRetriever:
    """Provides semantic search, exact PSC lookup, and structured filtering."""

    def __init__(self, index: VectorIndex, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder
        self._by_psc: dict[str, PscRecord] = {
            chunk.record.PSC.upper(): chunk.record for chunk in index.chunks
        }

    def _validate_embedder_compatibility(self, query_dim: int) -> None:
        meta = self.index.metadata
        if (
            self.embedder.provider != meta.provider
            or self.embedder.model != meta.model
        ):
            raise ValueError(
                f"Embedder ({self.embedder.provider}/{self.embedder.model}) does not match "
                f"index embedding space ({meta.provider}/{meta.model})"
            )
        if query_dim != meta.dimensions:
            raise ValueError(
                f"Query embedding dimension ({query_dim}) does not match "
                f"index dimension ({meta.dimensions})"
            )

    def lookup_psc(self, code: str) -> PscRecord | None:
        """Exact case-insensitive lookup by PSC code (e.g., '1005', 'D302')."""
        cleaned = code.strip().upper()
        if not cleaned:
            return None
        return self._by_psc.get(cleaned)

    def filter_pscs(
        self,
        *,
        naics: str | None = None,
        spend_category_parent: str | None = None,
        spend_category: str | None = None,
        occ: str | None = None,
        limit: int = 20,
    ) -> list[PscRecord]:
        """Filter PSC records by structured metadata fields."""
        if limit <= 0:
            return []

        naics_norm = naics.strip() if naics else None
        parent_norm = spend_category_parent.strip().lower() if spend_category_parent else None
        cat_norm = spend_category.strip().lower() if spend_category else None
        occ_norm = occ.strip() if occ else None

        matches: list[PscRecord] = []
        for chunk in self.index.chunks:
            rec = chunk.record
            if naics_norm and naics_norm not in rec.NAICS:
                continue
            if parent_norm:
                parent_id = (rec.spendCategoryParent or "").lower()
                parent_title = (rec.spendCategoryParentTitle or "").lower()
                if parent_norm != parent_id and parent_norm not in parent_title:
                    continue
            if cat_norm:
                cat_id = (rec.spendCategory or "").lower()
                cat_title = (rec.spendCategoryTitle or "").lower()
                if cat_norm != cat_id and cat_norm not in cat_title:
                    continue
            if occ_norm and rec.OCC != occ_norm:
                continue
            matches.append(rec)
            if len(matches) >= limit:
                break
        return matches

    def semantic_search(
        self,
        query: str,
        *,
        top_k: int = 5,
        naics: str | None = None,
        spend_category_parent: str | None = None,
    ) -> list[SearchResult]:
        """Embed the query via Ollama and return top-k PSC records by cosine similarity."""
        if top_k <= 0:
            raise ValueError("top_k must be > 0")

        raw_query_vec = self.embedder.embed_query(query)
        self._validate_embedder_compatibility(len(raw_query_vec))
        query_vec = normalize_vector(raw_query_vec)

        naics_norm = naics.strip() if naics else None
        parent_norm = spend_category_parent.strip().lower() if spend_category_parent else None

        scored: list[tuple[float, int]] = []
        for idx, (chunk, doc_vec) in enumerate(
            zip(self.index.chunks, self.index.vectors, strict=True)
        ):
            rec = chunk.record
            if naics_norm and naics_norm not in rec.NAICS:
                continue
            if parent_norm:
                parent_id = (rec.spendCategoryParent or "").lower()
                parent_title = (rec.spendCategoryParentTitle or "").lower()
                if parent_norm != parent_id and parent_norm not in parent_title:
                    continue
            scored.append((_dot(query_vec, doc_vec), idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            SearchResult(
                chunk_id=self.index.chunks[idx].chunk_id,
                score=round(score, 4),
                record=self.index.chunks[idx].record,
                text=self.index.chunks[idx].text,
            )
            for score, idx in scored[:top_k]
        ]
