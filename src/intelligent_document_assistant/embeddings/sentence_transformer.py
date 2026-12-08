"""Optional local semantic embedder backed by sentence-transformers.

The package and model are loaded lazily on first use. Nothing is downloaded at import
time. If the package or model is unavailable this raises ConfigurationError; it never
falls back to mock embeddings.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from intelligent_document_assistant.embeddings.base import normalize_rows
from intelligent_document_assistant.errors import ConfigurationError

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name
        self._model: Any | None = None

    @property
    def name(self) -> str:
        return f"sentence-transformers/{self._model_name}"

    @property
    def is_semantic(self) -> bool:
        return True

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_loaded()
        vectors = model.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return normalize_rows(np.asarray(vectors))

    def embed_query(self, text: str) -> np.ndarray:
        model = self._ensure_loaded()
        vector = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return normalize_rows(np.asarray(vector)).reshape(-1)

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ConfigurationError(
                "Semantic embeddings need the optional dependency. "
                "Install it with: uv sync --extra semantic"
            ) from None
        try:
            self._model = SentenceTransformer(self._model_name)
        except Exception:
            raise ConfigurationError(
                f"The semantic model '{self._model_name}' could not be loaded. "
                "Check that it is available locally, or select mock embeddings."
            ) from None
        return self._model
