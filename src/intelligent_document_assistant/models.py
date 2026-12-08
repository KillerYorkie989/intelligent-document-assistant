"""Typed data structures shared by ingestion, retrieval, generation and the UI."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentFormat(StrEnum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"


class Segment(BaseModel):
    """A extracted unit of text: a PDF page, or a DOCX/TXT paragraph."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["page", "paragraph"]
    number: int = Field(ge=1)
    text: str


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    source_name: str
    locator: str
    ordinal: int = Field(ge=0)
    text: str


class ScoredPassage(BaseModel):
    """A retrieved chunk. ``score`` is a cosine similarity, not a calibrated confidence."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float
    flags: tuple[str, ...] = ()

    @property
    def passage_id(self) -> str:
        return self.chunk.chunk_id


class DocumentRecord(BaseModel):
    doc_id: str
    source_name: str
    format: DocumentFormat
    size_bytes: int
    unit_count: int
    chunk_count: int
    char_count: int
    synthetic: bool = False
    warnings: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    passage_id: str
    source_name: str
    locator: str


class TokenUsage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class Answer(BaseModel):
    status: Literal["answered", "insufficient_evidence"]
    text: str
    citations: list[Citation] = Field(default_factory=list)
    passages: list[ScoredPassage] = Field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    embedding_provider: str
    answer_provider: str
    usage: TokenUsage | None = None
    notes: list[str] = Field(default_factory=list)
