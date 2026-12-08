from __future__ import annotations

import pytest

from intelligent_document_assistant.config import ContextConfig, Settings
from intelligent_document_assistant.demo import run_demo
from intelligent_document_assistant.embeddings.mock import HashingLexicalEmbedder
from intelligent_document_assistant.errors import QuestionError
from intelligent_document_assistant.models import ScoredPassage
from intelligent_document_assistant.rag.context import build_context
from intelligent_document_assistant.rag.generators import GeneratedAnswer
from intelligent_document_assistant.rag.pipeline import (
    INSUFFICIENT_MESSAGE,
    RagPipeline,
    validate_citations,
    validate_question,
)
from intelligent_document_assistant.retrieval.workspace import DocumentWorkspace

LEAVE = b"Primary caregivers receive 16 weeks of fully paid parental leave each year."
LAPTOP = b"Laptops must be encrypted with full disk encryption before issue."


class SpyGenerator:
    provider_name = "spy"
    model_name = None

    def __init__(self, result: GeneratedAnswer | None = None) -> None:
        self.calls = 0
        self.result = result

    def generate(self, question: str, passages: object) -> GeneratedAnswer:
        self.calls += 1
        if self.result is not None:
            return self.result
        first = passages[0]  # type: ignore[index]
        return GeneratedAnswer(status="answered", text="A.", cited_ids=[first.passage_id])


def test_all_five_demonstrations_pass_offline() -> None:
    results = run_demo()
    assert len(results) == 5
    failures = [(r.question, r.problems) for r in results if not r.passed]
    assert failures == []


def test_insufficient_evidence_makes_no_generation_call(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    spy = SpyGenerator()
    answer = RagPipeline(workspace, spy, settings).ask("What is the boiling point of tungsten?")

    assert answer.status == "insufficient_evidence"
    assert answer.text == INSUFFICIENT_MESSAGE
    assert answer.citations == []
    assert spy.calls == 0


def test_empty_workspace_returns_insufficient_without_generation(settings: Settings) -> None:
    spy = SpyGenerator()
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    answer = RagPipeline(workspace, spy, settings).ask("How many weeks of leave?")
    assert answer.status == "insufficient_evidence"
    assert spy.calls == 0
    assert "No documents" in answer.notes[0]


def test_answer_cites_only_retrieved_passages(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    workspace.add_document("laptop.txt", LAPTOP)
    answer = RagPipeline(workspace, SpyGenerator(), settings).ask(
        "How many weeks of parental leave?"
    )

    retrieved = {p.passage_id for p in answer.passages}
    assert answer.status == "answered"
    assert answer.citations and all(c.passage_id in retrieved for c in answer.citations)
    assert answer.citations[0].source_name == "leave.txt"


def test_invalid_citations_are_dropped_and_unsupported_answers_withheld(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    fabricated = GeneratedAnswer(status="answered", text="Made up.", cited_ids=["ghost-0000"])
    answer = RagPipeline(workspace, SpyGenerator(fabricated), settings).ask("parental leave weeks")

    assert answer.status == "insufficient_evidence"
    assert answer.citations == []
    assert any("did not match" in note for note in answer.notes)


def test_validate_citations_keeps_order_and_removes_duplicates(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    passages = workspace.search("parental leave")
    pid = passages[0].passage_id
    valid, rejected = validate_citations([pid, "nope", pid], passages)
    assert [c.passage_id for c in valid] == [pid]
    assert rejected == ["nope"]


def test_context_is_bounded_and_marks_truncation(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    long_text = b"Parental leave policy detail for primary caregivers. " * 30  # about 1,500 chars
    workspace.add_document("leave.txt", long_text)
    workspace.add_document("laptop.txt", LAPTOP)
    passages = workspace.search("parental leave encryption laptops")
    window = build_context(passages, ContextConfig(max_chars=500))
    assert len(window.text) <= 500
    assert window.truncated is True
    assert len(window.passages) == 1  # the best passage is shortened to fit, the rest dropped
    assert window.passages[0].chunk.source_name == "leave.txt"


def test_context_keeps_passages_whole_when_budget_allows(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    passages = workspace.search("parental leave")
    window = build_context(passages, ContextConfig(max_chars=6000))
    assert window.truncated is False
    assert window.passages == tuple(passages)


@pytest.mark.parametrize("raw", ["", "  a ", "x" * 501])
def test_question_validation(raw: str) -> None:
    with pytest.raises(QuestionError):
        validate_question(raw)


def test_question_is_trimmed() -> None:
    assert validate_question("  parental leave?  ") == "parental leave?"


def test_scored_passage_identity_matches_chunk(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    passage = workspace.search("parental leave")[0]
    assert isinstance(passage, ScoredPassage)
    assert passage.passage_id == passage.chunk.chunk_id
