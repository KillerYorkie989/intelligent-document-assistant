"""Builds the embedder selected in configuration. No silent fallback between providers."""

from __future__ import annotations

from intelligent_document_assistant.config import EmbeddingProvider, Settings
from intelligent_document_assistant.embeddings.base import Embedder
from intelligent_document_assistant.embeddings.mock import HashingLexicalEmbedder
from intelligent_document_assistant.embeddings.sentence_transformer import (
    SentenceTransformerEmbedder,
)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider is EmbeddingProvider.SENTENCE_TRANSFORMERS:
        # Construction is cheap; the model loads on first embedding call.
        return SentenceTransformerEmbedder()
    return HashingLexicalEmbedder()
