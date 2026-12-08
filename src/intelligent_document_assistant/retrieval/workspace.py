"""Session-scoped document workspace.

Each Streamlit session owns one workspace, so indexes never leak across users.
Uploaded bytes are parsed in memory and discarded; only extracted chunks are kept.
"""

from __future__ import annotations

from intelligent_document_assistant.config import Settings
from intelligent_document_assistant.embeddings.base import Embedder
from intelligent_document_assistant.errors import IngestionError
from intelligent_document_assistant.ingestion.ingest import ingest_document
from intelligent_document_assistant.models import Chunk, DocumentRecord, ScoredPassage
from intelligent_document_assistant.retrieval.index import VectorIndex


class DocumentWorkspace:
    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self._settings = settings
        self._embedder = embedder
        self._index = VectorIndex(embedder)
        self._records: dict[str, DocumentRecord] = {}

    @property
    def records(self) -> list[DocumentRecord]:
        return list(self._records.values())

    @property
    def chunk_count(self) -> int:
        return len(self._index)

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    def add_document(self, name: str, data: bytes, *, synthetic: bool = False) -> DocumentRecord:
        """Index one document. Re-adding identical content returns the existing record."""
        if len(self._records) >= self._settings.limits.max_documents:
            raise IngestionError(
                f"The workspace holds at most {self._settings.limits.max_documents} documents. "
                "Remove one before adding another."
            )
        ingested = ingest_document(name, data, self._settings, synthetic=synthetic)
        existing = self._records.get(ingested.record.doc_id)
        if existing is not None:
            return existing
        self._index.add(ingested.chunks)
        self._records[ingested.record.doc_id] = ingested.record
        return ingested.record

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self._records:
            return False
        self._index.remove_document(doc_id)
        del self._records[doc_id]
        return True

    def clear(self) -> None:
        for doc_id in list(self._records):
            self.remove_document(doc_id)

    def search(self, question: str) -> list[ScoredPassage]:
        return self._index.search(question, self._settings.retrieval.top_k)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._index.get_chunk(chunk_id)
