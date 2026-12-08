"""Runtime configuration read from explicit environment variables.

This module never reads ``.env`` files. Configure values through the process
environment (shell, Docker ``-e``, or Streamlit Cloud secrets).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from intelligent_document_assistant.errors import ConfigurationError


class EmbeddingProvider(StrEnum):
    MOCK = "mock"
    SENTENCE_TRANSFORMERS = "sentence-transformers"


class AnswerProvider(StrEnum):
    MOCK = "mock"
    OPENAI = "openai"


@dataclass(frozen=True)
class IngestionLimits:
    max_file_bytes: int = 5 * 1024 * 1024
    max_documents: int = 10
    max_pages: int = 60
    max_extracted_chars: int = 200_000
    max_zip_entries: int = 500
    max_zip_uncompressed_bytes: int = 50 * 1024 * 1024


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 700
    chunk_overlap: int = 120

    def __post_init__(self) -> None:
        if not 200 <= self.chunk_size <= 4000:
            raise ConfigurationError("Chunk size must be between 200 and 4000 characters.")
        if not 0 <= self.chunk_overlap < self.chunk_size // 2:
            raise ConfigurationError(
                "Chunk overlap must be non-negative and below half the chunk size."
            )


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 4
    # Similarity floor for the best passage. Scores are not calibrated confidence values.
    min_score: float = 0.10
    # Share of distinct question terms that must appear in the retrieved passages.
    min_term_coverage: float = 0.5

    def __post_init__(self) -> None:
        if not 1 <= self.top_k <= 10:
            raise ConfigurationError("Top-k must be between 1 and 10.")
        if not 0.0 <= self.min_term_coverage <= 1.0:
            raise ConfigurationError("Minimum term coverage must be between 0 and 1.")


@dataclass(frozen=True)
class ContextConfig:
    max_chars: int = 6000

    def __post_init__(self) -> None:
        if not 500 <= self.max_chars <= 20_000:
            raise ConfigurationError("Context limit must be between 500 and 20000 characters.")


@dataclass(frozen=True)
class OpenAISettings:
    api_key: str | None = field(default=None, repr=False)
    model: str | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 2


@dataclass(frozen=True)
class Settings:
    embedding_provider: EmbeddingProvider = EmbeddingProvider.MOCK
    answer_provider: AnswerProvider = AnswerProvider.MOCK
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    limits: IngestionLimits = field(default_factory=IngestionLimits)
    openai: OpenAISettings = field(default_factory=OpenAISettings)

    @property
    def openai_missing(self) -> tuple[str, ...]:
        """Names of OpenAI settings that are required but not configured."""
        missing: list[str] = []
        if not self.openai.api_key:
            missing.append("OPENAI_API_KEY")
        if not self.openai.model:
            missing.append("IDA_OPENAI_MODEL")
        return tuple(missing)

    def validate_for_providers(self) -> None:
        if self.answer_provider is AnswerProvider.OPENAI and self.openai_missing:
            names = ", ".join(self.openai_missing)
            raise ConfigurationError(f"OpenAI answers need these settings: {names}.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        source: Mapping[str, str] = os.environ if env is None else env
        model = source.get("IDA_OPENAI_MODEL", "").strip() or None
        api_key = source.get("OPENAI_API_KEY", "").strip() or None
        return cls(
            embedding_provider=_enum(
                EmbeddingProvider, source, "IDA_EMBEDDING_PROVIDER", EmbeddingProvider.MOCK
            ),
            answer_provider=_enum(
                AnswerProvider, source, "IDA_ANSWER_PROVIDER", AnswerProvider.MOCK
            ),
            chunking=ChunkingConfig(
                chunk_size=_int(source, "IDA_CHUNK_SIZE", 700),
                chunk_overlap=_int(source, "IDA_CHUNK_OVERLAP", 120),
            ),
            retrieval=RetrievalConfig(
                top_k=_int(source, "IDA_TOP_K", 4),
                min_score=_float(source, "IDA_MIN_SCORE", 0.10),
                min_term_coverage=_float(source, "IDA_MIN_TERM_COVERAGE", 0.5),
            ),
            context=ContextConfig(max_chars=_int(source, "IDA_MAX_CONTEXT_CHARS", 6000)),
            openai=OpenAISettings(
                api_key=api_key,
                model=model,
                timeout_seconds=_bounded_float(source, "IDA_OPENAI_TIMEOUT_SECONDS", 30.0, 1, 120),
                max_retries=_bounded_int(source, "IDA_OPENAI_MAX_RETRIES", 2, 0, 5),
            ),
        )


def _enum[E: StrEnum](enum_type: type[E], source: Mapping[str, str], key: str, default: E) -> E:
    raw = source.get(key, "").strip().lower()
    if not raw:
        return default
    try:
        return enum_type(raw)
    except ValueError:
        allowed = ", ".join(member.value for member in enum_type)
        raise ConfigurationError(f"{key} must be one of: {allowed}.") from None


def _int(source: Mapping[str, str], key: str, default: int) -> int:
    raw = source.get(key, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigurationError(f"{key} must be an integer.") from None


def _bounded_int(source: Mapping[str, str], key: str, default: int, low: int, high: int) -> int:
    value = _int(source, key, default)
    if not low <= value <= high:
        raise ConfigurationError(f"{key} must be between {low} and {high}.")
    return value


def _float(source: Mapping[str, str], key: str, default: float) -> float:
    raw = source.get(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigurationError(f"{key} must be a number.") from None


def _bounded_float(
    source: Mapping[str, str], key: str, default: float, low: float, high: float
) -> float:
    value = _float(source, key, default)
    if not low <= value <= high:
        raise ConfigurationError(f"{key} must be between {low} and {high}.")
    return value
