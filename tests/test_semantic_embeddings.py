"""Semantic embeddings must be lazy, opt-in and never silently replaced by mock vectors."""

from __future__ import annotations

import sys
import types
from dataclasses import replace

import numpy as np
import pytest

from intelligent_document_assistant.config import EmbeddingProvider, Settings
from intelligent_document_assistant.embeddings.factory import build_embedder
from intelligent_document_assistant.embeddings.sentence_transformer import (
    SentenceTransformerEmbedder,
)
from intelligent_document_assistant.errors import ConfigurationError


def test_factory_selects_semantic_embedder_without_loading_model(settings: Settings) -> None:
    selected = replace(settings, embedding_provider=EmbeddingProvider.SENTENCE_TRANSFORMERS)
    embedder = build_embedder(selected)
    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.loaded is False
    assert embedder.is_semantic is True
    assert embedder.name == "sentence-transformers/all-MiniLM-L6-v2"


def test_missing_optional_package_raises_instead_of_falling_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    embedder = SentenceTransformerEmbedder()
    with pytest.raises(ConfigurationError, match="uv sync --extra semantic"):
        embedder.embed_documents(["policy text"])
    assert embedder.loaded is False


def test_model_load_failure_raises_without_mock_substitution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenModel:
        def __init__(self, name: str) -> None:
            raise OSError(f"no local copy of {name}")

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = BrokenModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    with pytest.raises(ConfigurationError, match="could not be loaded"):
        SentenceTransformerEmbedder().embed_query("policy")


def test_fake_model_vectors_are_normalized(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModel:
        def __init__(self, name: str) -> None:
            self.name = name

        def encode(self, texts, **kwargs):  # noqa: ANN001, ANN003
            return np.array([[3.0, 4.0, 0.0] for _ in texts], dtype=np.float32)

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    embedder = SentenceTransformerEmbedder()
    vectors = embedder.embed_documents(["a", "b"])
    assert embedder.loaded is True
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
