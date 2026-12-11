"""Ingestion and chunking for data/pscs.json."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from app.rag.models import DocumentChunk, PscRecord


def load_psc_records(path: Path | str) -> list[PscRecord]:
    """Load and validate PSC records from a JSON file."""
    file_path = Path(path)
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array of PSC records in {file_path}")
    return [PscRecord.model_validate(item) for item in raw]


def format_psc_text(record: PscRecord) -> str:
    """Format a PSC record into a dense, searchable text representation."""
    lines = [
        f"PSC {record.PSC}: {record.shortName}",
    ]
    if record.longName and record.longName.strip().lower() != record.shortName.strip().lower():
        lines.append(f"Full Name: {record.longName}")
    if record.spendCategoryParentTitle or record.spendCategoryTitle:
        parent = (
            f"{record.spendCategoryParent} {record.spendCategoryParentTitle}".strip()
            if record.spendCategoryParentTitle
            else ""
        )
        child = (
            f"{record.spendCategory} {record.spendCategoryTitle}".strip()
            if record.spendCategoryTitle
            else ""
        )
        category = " > ".join(part for part in (parent, child) if part)
        lines.append(f"Spend Category: {category}")
    lines.append(f"Object Class (OCC): {record.OCC} - {record.OCCDesc}")
    if record.includes:
        lines.append(f"Includes: {record.includes}")
    if record.excludes:
        lines.append(f"Excludes: {record.excludes}")
    if record.notes:
        lines.append(f"Notes: {record.notes}")
    if record.NAICS:
        lines.append(f"NAICS: {', '.join(record.NAICS)}")
    if record.replaces:
        lines.append(f"Replaces PSC: {', '.join(record.replaces)}")
    return "\n".join(lines)


def build_chunks(records: Sequence[PscRecord]) -> list[DocumentChunk]:
    """Convert validated PSC records into DocumentChunks (one chunk per PSC)."""
    return [
        DocumentChunk(
            chunk_id=record.PSC,
            text=format_psc_text(record),
            record=record,
        )
        for record in records
    ]


def ingest_psc_file(path: Path | str) -> list[DocumentChunk]:
    """Load a PSC JSON file and build normalized document chunks."""
    return build_chunks(load_psc_records(path))
