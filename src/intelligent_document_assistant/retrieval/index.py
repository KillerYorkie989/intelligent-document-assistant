"""In-memory NumPy cosine index. Scores are similarities, not calibrated confidence."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from intelligent_document_assistant.embeddings.base import Embedder
from intelligent_document_assistant.models import Chunk, ScoredPassage


class VectorIndex:
    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._chunks: list[Chunk] = []
        self._by_id: dict[str, Chunk] = {}
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._chunks)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def add(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        vectors = self._embedder.embed_documents([chunk.text for chunk in chunks])
        if vectors.shape[0] != len(chunks):
            raise RuntimeError("Embedder returned an unexpected number of vectors.")
        self._chunks.extend(chunks)
        self._by_id.update({chunk.chunk_id: chunk for chunk in chunks})
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])

    def remove_document(self, doc_id: str) -> int:
        keep = [i for i, chunk in enumerate(self._chunks) if chunk.doc_id != doc_id]
        removed = len(self._chunks) - len(keep)
        if removed == 0:
            return 0
        removed_chunks = [chunk for chunk in self._chunks if chunk.doc_id == doc_id]
        for chunk in removed_chunks:
            self._by_id.pop(chunk.chunk_id, None)
        self._chunks = [self._chunks[i] for i in keep]
        if keep and self._matrix is not None:
            self._matrix = self._matrix[keep]
        else:
            self._matrix = None
        return removed

    def search(self, query: str, top_k: int) -> list[ScoredPassage]:
        if not self._chunks or self._matrix is None or not query.strip():
            return []
        query_vector = self._embedder.embed_query(query)
        scores = self._matrix @ query_vector
        order = sorted(
            range(len(self._chunks)),
            key=lambda i: (-float(scores[i]), self._chunks[i].chunk_id),
        )
        return [
            ScoredPassage(chunk=self._chunks[i], score=round(float(scores[i]), 6))
            for i in order[:top_k]
        ]
