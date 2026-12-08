"""Embedder interface. Implementations return L2-normalized float32 vectors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Turns text into normalized vectors so cosine similarity is a dot product."""

    @property
    def name(self) -> str:
        """Human-readable identifier shown in the UI, e.g. 'mock-lexical-hash-512'."""
        ...

    @property
    def is_semantic(self) -> bool:
        """True only for learned semantic models; mock embedders always return False."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dimension)."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return a vector of shape (dimension,)."""
        ...


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length. Zero rows stay zero."""
    matrix = matrix.astype(np.float32, copy=False)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    safe = np.where(norms == 0, 1.0, norms)
    return (matrix / safe).astype(np.float32, copy=False)
