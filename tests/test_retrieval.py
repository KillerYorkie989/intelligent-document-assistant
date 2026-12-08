from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from intelligent_document_assistant.config import IngestionLimits, Settings
from intelligent_document_assistant.embeddings.mock import HashingLexicalEmbedder
from intelligent_document_assistant.errors import IngestionError
from intelligent_document_assistant.retrieval.workspace import DocumentWorkspace

LEAVE = b"Primary caregivers receive 16 weeks of paid parental leave each year."
LAPTOP = b"Laptops must be encrypted with full disk encryption before issue."
TRAVEL = b"Travel bookings require manager approval for flights over 800 USD."


def test_mock_embeddings_are_deterministic_and_normalized() -> None:
    first = HashingLexicalEmbedder().embed_documents(["parental leave policy"])
    second = HashingLexicalEmbedder().embed_documents(["parental leave policy"])
    assert np.array_equal(first, second)
    assert np.isclose(np.linalg.norm(first[0]), 1.0)
    assert HashingLexicalEmbedder().name == "mock-lexical-hash-512"
    assert HashingLexicalEmbedder().is_semantic is False


def test_search_orders_by_similarity_and_respects_top_k(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    workspace.add_document("laptop.txt", LAPTOP)
    workspace.add_document("travel.txt", TRAVEL)

    results = workspace.search("How many weeks of parental leave?")
    assert len(results) == 3  # three indexed chunks, all returned because top_k is 4
    assert results[0].chunk.source_name == "leave.txt"
    scores = [passage.score for passage in results]
    assert scores == sorted(scores, reverse=True)


def test_top_k_limits_results(settings: Settings) -> None:
    from intelligent_document_assistant.config import RetrievalConfig

    small = replace(settings, retrieval=RetrievalConfig(top_k=1))
    workspace = DocumentWorkspace(small, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    workspace.add_document("laptop.txt", LAPTOP)
    assert len(workspace.search("laptop encryption")) == 1


def test_sessions_are_isolated(settings: Settings) -> None:
    alice = DocumentWorkspace(settings, HashingLexicalEmbedder())
    bob = DocumentWorkspace(settings, HashingLexicalEmbedder())
    alice.add_document("leave.txt", LEAVE)

    assert bob.records == []
    assert bob.search("parental leave") == []
    assert alice.search("parental leave")[0].chunk.source_name == "leave.txt"


def test_document_removal_drops_its_chunks(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    record = workspace.add_document("laptop.txt", LAPTOP)
    workspace.add_document("leave.txt", LEAVE)
    chunk_id = workspace.search("laptop encryption")[0].passage_id

    assert workspace.remove_document(record.doc_id) is True
    assert workspace.remove_document(record.doc_id) is False
    assert workspace.get_chunk(chunk_id) is None
    assert all(p.chunk.source_name != "laptop.txt" for p in workspace.search("laptop encryption"))
    assert workspace.chunk_count > 0


def test_duplicate_content_is_not_indexed_twice(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    first = workspace.add_document("leave.txt", LEAVE)
    second = workspace.add_document("leave.txt", LEAVE)
    assert first.doc_id == second.doc_id
    assert len(workspace.records) == 1


def test_document_count_limit_is_enforced(settings: Settings) -> None:
    capped = replace(settings, limits=IngestionLimits(max_documents=1))
    workspace = DocumentWorkspace(capped, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    with pytest.raises(IngestionError, match="at most 1 documents"):
        workspace.add_document("laptop.txt", LAPTOP)


def test_empty_index_and_blank_query_return_nothing(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    assert workspace.search("anything") == []
    workspace.add_document("leave.txt", LEAVE)
    assert workspace.search("   ") == []
