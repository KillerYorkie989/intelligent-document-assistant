"""Question-answering pipeline: retrieve, gate on evidence, generate, validate citations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Any

from intelligent_document_assistant.config import AnswerProvider, Settings
from intelligent_document_assistant.errors import QuestionError
from intelligent_document_assistant.models import Answer, Citation, ScoredPassage
from intelligent_document_assistant.rag.context import build_context
from intelligent_document_assistant.rag.evidence import check_evidence
from intelligent_document_assistant.rag.generators import (
    AnswerGenerator,
    ExtractiveGenerator,
    GeneratedAnswer,
    OpenAIGenerator,
)
from intelligent_document_assistant.rag.security import scan_untrusted_text
from intelligent_document_assistant.retrieval.workspace import DocumentWorkspace

INSUFFICIENT_MESSAGE = (
    "The indexed documents do not contain enough evidence to answer this question."
)
MIN_QUESTION_CHARS = 3
MAX_QUESTION_CHARS = 500


def validate_question(raw: str) -> str:
    question = raw.strip()
    if not MIN_QUESTION_CHARS <= len(question) <= MAX_QUESTION_CHARS:
        raise QuestionError(
            f"Enter a question between {MIN_QUESTION_CHARS} and {MAX_QUESTION_CHARS} characters."
        )
    return question


def validate_citations(
    cited_ids: Sequence[str], passages: Sequence[ScoredPassage]
) -> tuple[list[Citation], list[str]]:
    """Keep only citations that resolve to retrieved passages. Returns (valid, rejected)."""
    by_id = {passage.passage_id: passage for passage in passages}
    valid: list[Citation] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for passage_id in cited_ids:
        passage = by_id.get(passage_id)
        if passage is None:
            rejected.append(passage_id)
            continue
        if passage_id in seen:
            continue
        seen.add(passage_id)
        valid.append(
            Citation(
                passage_id=passage_id,
                source_name=passage.chunk.source_name,
                locator=passage.chunk.locator,
            )
        )
    return valid, rejected


class RagPipeline:
    def __init__(
        self,
        workspace: DocumentWorkspace,
        generator: AnswerGenerator,
        settings: Settings,
    ) -> None:
        self._workspace = workspace
        self._generator = generator
        self._settings = settings

    def ask(self, raw_question: str) -> Answer:
        question = validate_question(raw_question)
        embedding_provider = self._workspace.embedder_name
        answer_provider = self._generator.provider_name

        started = perf_counter()
        retrieved = [
            passage.model_copy(update={"flags": scan_untrusted_text(passage.chunk.text)})
            for passage in self._workspace.search(question)
        ]
        retrieval_ms = (perf_counter() - started) * 1000
        notes = _flag_notes(retrieved)

        def insufficient(reason: str | None) -> Answer:
            if reason:
                notes.append(reason)
            return Answer(
                status="insufficient_evidence",
                text=INSUFFICIENT_MESSAGE,
                passages=retrieved,
                retrieval_ms=retrieval_ms,
                embedding_provider=embedding_provider,
                answer_provider=answer_provider,
                notes=notes,
            )

        if not self._workspace.records:
            return insufficient("No documents are indexed in this session.")

        gate_reason = check_evidence(question, retrieved, self._settings.retrieval)
        if gate_reason is not None:
            # No generation call is made, so no provider request is sent.
            return insufficient(gate_reason)

        window = build_context(retrieved, self._settings.context)
        if window.truncated:
            notes.append("Context limit reached; lower-ranked passages were not sent.")

        started = perf_counter()
        generated = self._generator.generate(question, window.passages)
        generation_ms = (perf_counter() - started) * 1000

        citations, rejected = validate_citations(generated.cited_ids, retrieved)
        if rejected:
            notes.append(
                f"{len(rejected)} citation(s) did not match a retrieved passage and were dropped."
            )
        if generated.notes:
            notes.extend(generated.notes)

        if generated.status != "answered" or not generated.text or not citations:
            if generated.status == "answered":
                notes.append("No valid citations remained, so the answer was withheld.")
            return _with_generation(insufficient(None), generation_ms, generated.usage, notes)

        return Answer(
            status="answered",
            text=generated.text,
            citations=citations,
            passages=retrieved,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            embedding_provider=embedding_provider,
            answer_provider=answer_provider,
            usage=generated.usage,
            notes=notes,
        )


def _with_generation(answer: Answer, generation_ms: float, usage: Any, notes: list[str]) -> Answer:
    return answer.model_copy(
        update={
            "generation_ms": generation_ms,
            "usage": usage,
            "notes": notes,
        }
    )


def _flag_notes(passages: Sequence[ScoredPassage]) -> list[str]:
    flagged = [p for p in passages if p.flags]
    if not flagged:
        return []
    return [
        f"{len(flagged)} retrieved passage(s) contain instruction-like text. "
        "It was treated as document content and not followed."
    ]


def build_generator(
    settings: Settings,
    client_factory: Callable[[], Any] | None = None,
) -> AnswerGenerator:
    if settings.answer_provider is AnswerProvider.OPENAI:
        return OpenAIGenerator(settings.openai, client_factory=client_factory)
    return ExtractiveGenerator()


__all__ = [
    "INSUFFICIENT_MESSAGE",
    "GeneratedAnswer",
    "RagPipeline",
    "build_generator",
    "validate_citations",
    "validate_question",
]
