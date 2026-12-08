"""Bounded context assembly. Passages are rendered as escaped, tagged, untrusted blocks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from intelligent_document_assistant.config import ContextConfig
from intelligent_document_assistant.models import ScoredPassage
from intelligent_document_assistant.rag.security import escape_untrusted


@dataclass(frozen=True)
class ContextWindow:
    passages: tuple[ScoredPassage, ...]
    text: str
    truncated: bool


def build_context(passages: Sequence[ScoredPassage], config: ContextConfig) -> ContextWindow:
    included: list[ScoredPassage] = []
    blocks: list[str] = []
    used = 0
    truncated = False
    for passage in passages:
        block = render_passage(
            passage.passage_id, passage.chunk.source_name, passage.chunk.locator, passage.chunk.text
        )
        if used + len(block) + 1 > config.max_chars:
            truncated = True
            if not included:
                # Keep at least the best passage, shortened so it fits the budget.
                shortened = _fit(passage, config.max_chars)
                if shortened:
                    included.append(passage)
                    blocks.append(shortened)
            break
        included.append(passage)
        blocks.append(block)
        used += len(block) + 1
    return ContextWindow(tuple(included), "\n".join(blocks), truncated)


def render_passage(passage_id: str, source: str, locator: str, text: str) -> str:
    return (
        f'<passage id="{escape_untrusted(passage_id)}" '
        f'source="{escape_untrusted(source)}" locator="{escape_untrusted(locator)}">\n'
        f"{escape_untrusted(text)}\n"
        "</passage>"
    )


def _fit(passage: ScoredPassage, max_chars: int) -> str:
    chunk = passage.chunk
    text = chunk.text
    block = render_passage(passage.passage_id, chunk.source_name, chunk.locator, text)
    while len(block) > max_chars and text:
        overflow = len(block) - max_chars
        text = text[: max(0, len(text) - overflow)]
        block = render_passage(passage.passage_id, chunk.source_name, chunk.locator, text)
    return block if len(block) <= max_chars else ""
