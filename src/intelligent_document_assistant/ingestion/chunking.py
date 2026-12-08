"""Deterministic chunking with located, stable chunk IDs.

Chunk IDs are ``<doc_id>-<ordinal>``. The ``doc_id`` is a hash of the file name and
extracted text, so re-ingesting the same content yields the same IDs.
"""

from __future__ import annotations

from collections.abc import Sequence

from intelligent_document_assistant.config import ChunkingConfig
from intelligent_document_assistant.models import Chunk, Segment

_SEPARATOR_LEN = 2  # chunk text joins segments with a blank line


def chunk_segments(
    segments: Sequence[Segment],
    *,
    doc_id: str,
    source_name: str,
    config: ChunkingConfig,
) -> list[Chunk]:
    pieces = [
        piece
        for segment in segments
        for piece in _split_oversized(segment, config.chunk_size, config.chunk_overlap)
    ]
    groups = _pack(pieces, config.chunk_size, config.chunk_overlap)
    return [
        Chunk(
            chunk_id=f"{doc_id}-{ordinal:04d}",
            doc_id=doc_id,
            source_name=source_name,
            locator=_locator(group),
            ordinal=ordinal,
            text="\n\n".join(piece.text for piece in group),
        )
        for ordinal, group in enumerate(groups)
    ]


def _split_oversized(segment: Segment, size: int, overlap: int) -> list[Segment]:
    text = segment.text
    if len(text) <= size:
        return [segment]

    pieces: list[Segment] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary != -1:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            pieces.append(segment.model_copy(update={"text": piece}))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def _pack(pieces: Sequence[Segment], size: int, overlap: int) -> list[list[Segment]]:
    groups: list[list[Segment]] = []
    current: list[Segment] = []
    length = 0
    for piece in pieces:
        added = len(piece.text) + (_SEPARATOR_LEN if current else 0)
        if current and length + added > size:
            groups.append(current)
            current = _overlap_tail(current, overlap, size, len(piece.text))
            length = _joined_length(current)
            added = len(piece.text) + (_SEPARATOR_LEN if current else 0)
        current.append(piece)
        length += added
    if current:
        groups.append(current)
    return groups


def _overlap_tail(
    group: list[Segment], overlap: int, size: int, incoming_length: int
) -> list[Segment]:
    tail: list[Segment] = []
    total = 0
    for piece in reversed(group):
        cost = len(piece.text) + (_SEPARATOR_LEN if tail else 0)
        if total + cost > overlap:
            break
        tail.insert(0, piece)
        total += cost
    if tail and _joined_length(tail) + _SEPARATOR_LEN + incoming_length > size:
        return []
    return tail


def _joined_length(group: Sequence[Segment]) -> int:
    if not group:
        return 0
    return sum(len(piece.text) for piece in group) + _SEPARATOR_LEN * (len(group) - 1)


def _locator(group: Sequence[Segment]) -> str:
    first, last = group[0], group[-1]
    kind = first.kind
    if first.number == last.number:
        return f"{kind} {first.number}"
    return f"{kind}s {first.number}-{last.number}"
