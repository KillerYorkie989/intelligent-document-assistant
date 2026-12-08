"""Deterministic offline lexical embedder.

Terms are hashed with BLAKE2b (not Python's randomized ``hash``) into a fixed number
of buckets, so vectors are identical across processes and machines. This is lexical
matching, not semantic understanding.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from intelligent_document_assistant.embeddings.base import normalize_rows
from intelligent_document_assistant.text_utils import terms


class HashingLexicalEmbedder:
    def __init__(self, dimension: int = 512) -> None:
        if dimension < 64:
            raise ValueError("dimension must be at least 64")
        self._dimension = dimension

    @property
    def name(self) -> str:
        return f"mock-lexical-hash-{self._dimension}"

    @property
    def is_semantic(self) -> bool:
        return False

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            matrix[row] = self._vector(text)
        return normalize_rows(matrix)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self._dimension, dtype=np.float32)
        for term, count in Counter(terms(text)).items():
            bucket = _bucket(term, self._dimension)
            vector[bucket] += 1.0 + math.log(count)
        return normalize_rows(vector.reshape(1, -1)).reshape(-1)


def _bucket(term: str, dimension: int) -> int:
    digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dimension
