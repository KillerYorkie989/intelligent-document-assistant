"""Single entry point that turns an uploaded file into a record and chunks."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from intelligent_document_assistant.config import Settings
from intelligent_document_assistant.errors import IngestionError
from intelligent_document_assistant.ingestion.chunking import chunk_segments
from intelligent_document_assistant.ingestion.loaders import load_segments
from intelligent_document_assistant.ingestion.validation import sanitize_name, validate_upload
from intelligent_document_assistant.models import Chunk, DocumentRecord


@dataclass(frozen=True)
class IngestedDocument:
    record: DocumentRecord
    chunks: list[Chunk]


def ingest_document(
    name: str, data: bytes, settings: Settings, *, synthetic: bool = False
) -> IngestedDocument:
    limits = settings.limits
    fmt = validate_upload(name, data, limits)
    source_name = sanitize_name(name)
    segments, warnings = load_segments(fmt, data, limits)

    char_count = sum(len(segment.text) for segment in segments)
    if char_count == 0:
        raise IngestionError(f"{source_name} contains no extractable text.")
    if char_count > limits.max_extracted_chars:
        raise IngestionError(
            f"{source_name} exceeds the {limits.max_extracted_chars:,} extracted character limit."
        )

    digest = hashlib.sha256(source_name.encode("utf-8") + b"\0")
    for segment in segments:
        digest.update(segment.text.encode("utf-8") + b"\n")
    doc_id = digest.hexdigest()[:16]

    chunks = chunk_segments(
        segments, doc_id=doc_id, source_name=source_name, config=settings.chunking
    )
    record = DocumentRecord(
        doc_id=doc_id,
        source_name=source_name,
        format=fmt,
        size_bytes=len(data),
        unit_count=len(segments),
        chunk_count=len(chunks),
        char_count=char_count,
        synthetic=synthetic,
        warnings=warnings,
    )
    return IngestedDocument(record=record, chunks=chunks)
