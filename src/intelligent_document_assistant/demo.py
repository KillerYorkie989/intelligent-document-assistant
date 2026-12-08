"""Runs the five offline demonstration questions and verifies every citation.

Demonstrations always use mock providers, so they need no credentials or network access.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from intelligent_document_assistant.config import AnswerProvider, EmbeddingProvider, Settings
from intelligent_document_assistant.embeddings.mock import HashingLexicalEmbedder
from intelligent_document_assistant.models import Answer
from intelligent_document_assistant.rag.pipeline import RagPipeline, build_generator
from intelligent_document_assistant.retrieval.workspace import DocumentWorkspace
from intelligent_document_assistant.samples import DEMO_CASES, SAMPLE_DOCUMENTS, sample_bytes


@dataclass(frozen=True)
class DemoResult:
    question: str
    purpose: str
    answer: Answer
    problems: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.problems


def offline_settings(settings: Settings | None = None) -> Settings:
    base = settings or Settings()
    return replace(
        base,
        embedding_provider=EmbeddingProvider.MOCK,
        answer_provider=AnswerProvider.MOCK,
    )


def build_demo_workspace(settings: Settings) -> DocumentWorkspace:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    for document in SAMPLE_DOCUMENTS:
        workspace.add_document(document.filename, sample_bytes(document.filename), synthetic=True)
    return workspace


def run_demo(settings: Settings | None = None) -> list[DemoResult]:
    effective = offline_settings(settings)
    workspace = build_demo_workspace(effective)
    pipeline = RagPipeline(workspace, build_generator(effective), effective)
    results: list[DemoResult] = []
    for case in DEMO_CASES:
        answer = pipeline.ask(case.question)
        problems = _check(case.expected_status, case.expected_sources, answer, workspace)
        results.append(DemoResult(case.question, case.purpose, answer, tuple(problems)))
    return results


def _check(
    expected_status: str,
    expected_sources: frozenset[str],
    answer: Answer,
    workspace: DocumentWorkspace,
) -> list[str]:
    problems: list[str] = []
    if answer.status != expected_status:
        problems.append(f"expected status {expected_status}, got {answer.status}")
    retrieved_ids = {passage.passage_id for passage in answer.passages}
    for citation in answer.citations:
        if citation.passage_id not in retrieved_ids:
            problems.append(f"citation {citation.passage_id} is not a retrieved passage")
        if workspace.get_chunk(citation.passage_id) is None:
            problems.append(f"citation {citation.passage_id} does not resolve in the index")
    sources = {citation.source_name for citation in answer.citations}
    if expected_status == "answered":
        if not sources:
            problems.append("answered without citations")
        elif not sources <= expected_sources:
            problems.append(f"unexpected sources: {sorted(sources - expected_sources)}")
    elif answer.citations:
        problems.append("insufficient evidence must not carry citations")
    return problems
