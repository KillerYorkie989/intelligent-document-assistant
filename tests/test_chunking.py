from __future__ import annotations

from dataclasses import replace

import pytest

from intelligent_document_assistant.config import ChunkingConfig, Settings
from intelligent_document_assistant.errors import ConfigurationError
from intelligent_document_assistant.ingestion.ingest import ingest_document


def _settings_with(settings: Settings, size: int, overlap: int) -> Settings:
    return replace(settings, chunking=ChunkingConfig(chunk_size=size, chunk_overlap=overlap))


def test_chunk_ids_are_stable_across_runs(settings: Settings) -> None:
    text = "\n\n".join(f"Paragraph {i} about policy number {i}." for i in range(40)).encode()
    first = ingest_document("policy.txt", text, settings)
    second = ingest_document("policy.txt", text, settings)
    assert [c.chunk_id for c in first.chunks] == [c.chunk_id for c in second.chunks]
    assert first.chunks[0].chunk_id == f"{first.record.doc_id}-0000"


def test_chunks_respect_configured_size(settings: Settings) -> None:
    config = _settings_with(settings, size=300, overlap=60)
    text = "\n\n".join("word " * 40 for _ in range(12)).encode()
    result = ingest_document("long.txt", text, config)
    assert len(result.chunks) > 1
    assert all(len(chunk.text) <= 300 for chunk in result.chunks)


def test_adjacent_chunks_overlap(settings: Settings) -> None:
    config = _settings_with(settings, size=300, overlap=120)
    paragraphs = [f"Clause {i:02d} states requirement number {i:02d} in full." for i in range(30)]
    result = ingest_document("clauses.txt", "\n\n".join(paragraphs).encode(), config)
    assert len(result.chunks) > 1
    first_tail = result.chunks[0].text.split("\n\n")[-1]
    assert first_tail in result.chunks[1].text


def test_oversized_paragraph_is_split_with_same_locator(settings: Settings) -> None:
    config = _settings_with(settings, size=200, overlap=20)
    result = ingest_document("wide.txt", ("token " * 200).encode(), config)
    assert len(result.chunks) > 1
    assert {chunk.locator for chunk in result.chunks} == {"paragraph 1"}


def test_locators_track_paragraph_numbers(settings: Settings) -> None:
    config = _settings_with(settings, size=200, overlap=0)
    paragraphs = [f"Paragraph {i} " + "filler " * 20 for i in range(1, 6)]
    result = ingest_document("numbered.txt", "\n\n".join(paragraphs).encode(), config)
    assert result.chunks[0].locator.startswith("paragraph")
    assert result.chunks[-1].locator.startswith("paragraph")


def test_invalid_chunking_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        ChunkingConfig(chunk_size=100, chunk_overlap=10)
    with pytest.raises(ConfigurationError):
        ChunkingConfig(chunk_size=500, chunk_overlap=300)
