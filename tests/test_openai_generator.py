"""OpenAI path with a fake client. No live requests are made."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from intelligent_document_assistant.config import AnswerProvider, OpenAISettings, Settings
from intelligent_document_assistant.embeddings.mock import HashingLexicalEmbedder
from intelligent_document_assistant.errors import ConfigurationError, GenerationError
from intelligent_document_assistant.rag import generators as generators_module
from intelligent_document_assistant.rag.generators import OpenAIGenerator, StructuredAnswer
from intelligent_document_assistant.rag.pipeline import RagPipeline, build_generator
from intelligent_document_assistant.retrieval.workspace import DocumentWorkspace

SECRET = "sk-test-do-not-leak-1234"  # noqa: S105 - fake value for leak checks
LEAVE = b"Primary caregivers receive 16 weeks of fully paid parental leave each year."


@dataclass
class FakeResponses:
    parsed: StructuredAnswer | None = None
    error: Exception | None = None
    calls: list[dict[str, Any]] | None = None

    def parse(self, **kwargs: Any) -> Any:
        self.calls = [*(self.calls or []), kwargs]
        if self.error is not None:
            raise self.error
        usage = SimpleNamespace(input_tokens=120, output_tokens=30, total_tokens=150)
        return SimpleNamespace(output_parsed=self.parsed, usage=usage)


class FakeClient:
    def __init__(self, responses: FakeResponses) -> None:
        self.responses = responses


def _settings(settings: Settings) -> Settings:
    return replace(
        settings,
        answer_provider=AnswerProvider.OPENAI,
        openai=OpenAISettings(api_key=SECRET, model="test-model", timeout_seconds=7, max_retries=1),
    )


def _workspace(settings: Settings) -> DocumentWorkspace:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    workspace.add_document("leave.txt", LEAVE)
    return workspace


def test_structured_answer_with_valid_citation_and_usage(settings: Settings) -> None:
    config = _settings(settings)
    workspace = _workspace(config)
    passage_id = workspace.search("parental leave")[0].passage_id
    responses = FakeResponses(
        parsed=StructuredAnswer(
            status="answered",
            answer="Primary caregivers get 16 weeks.",
            cited_passage_ids=[passage_id],
        )
    )
    pipeline = RagPipeline(
        workspace,
        build_generator(config, client_factory=lambda: FakeClient(responses)),
        config,
    )
    answer = pipeline.ask("How many weeks of parental leave?")

    assert answer.status == "answered"
    assert answer.citations[0].passage_id == passage_id
    assert answer.usage is not None and answer.usage.total_tokens == 150
    assert answer.answer_provider == "openai"


def test_request_uses_store_false_model_and_safe_instructions(settings: Settings) -> None:
    config = _settings(settings)
    workspace = _workspace(config)
    passage_id = workspace.search("parental leave")[0].passage_id
    responses = FakeResponses(
        parsed=StructuredAnswer(
            status="answered", answer="16 weeks.", cited_passage_ids=[passage_id]
        )
    )
    generator = OpenAIGenerator(config.openai, client_factory=lambda: FakeClient(responses))
    generator.generate("parental leave?", workspace.search("parental leave"))

    assert responses.calls is not None and len(responses.calls) == 1
    call = responses.calls[0]
    assert call["store"] is False
    assert call["model"] == "test-model"
    assert call["text_format"] is StructuredAnswer
    assert "untrusted" in call["instructions"]
    assert SECRET not in call["input"]


def test_client_receives_timeout_and_retry_settings(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class RecordingClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.responses = FakeResponses(parsed=None)

    monkeypatch.setattr(generators_module.openai, "OpenAI", RecordingClient)
    config = _settings(settings)
    generator = OpenAIGenerator(config.openai)
    # The fake returns no parsed output, which must surface as a safe GenerationError.
    with pytest.raises(GenerationError, match="no structured answer"):
        generator.generate("q", _workspace(config).search("parental leave"))

    assert captured == {"api_key": SECRET, "timeout": 7, "max_retries": 1}


def test_model_citations_outside_retrieved_set_are_rejected(settings: Settings) -> None:
    config = _settings(settings)
    workspace = _workspace(config)
    responses = FakeResponses(
        parsed=StructuredAnswer(
            status="answered", answer="Invented.", cited_passage_ids=["fake-0001"]
        )
    )
    pipeline = RagPipeline(
        workspace, build_generator(config, client_factory=lambda: FakeClient(responses)), config
    )
    answer = pipeline.ask("parental leave weeks")
    assert answer.status == "insufficient_evidence"
    assert answer.citations == []


def test_model_reported_insufficient_evidence_is_respected(settings: Settings) -> None:
    config = _settings(settings)
    workspace = _workspace(config)
    responses = FakeResponses(
        parsed=StructuredAnswer(status="insufficient_evidence", answer="", cited_passage_ids=[])
    )
    pipeline = RagPipeline(
        workspace, build_generator(config, client_factory=lambda: FakeClient(responses)), config
    )
    assert pipeline.ask("parental leave weeks").status == "insufficient_evidence"


def test_timeout_maps_to_safe_message(settings: Settings) -> None:
    config = _settings(settings)
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    responses = FakeResponses(error=openai.APITimeoutError(request=request))
    generator = OpenAIGenerator(config.openai, client_factory=lambda: FakeClient(responses))
    with pytest.raises(GenerationError, match="timed out") as info:
        generator.generate("q", _workspace(config).search("parental leave"))
    assert SECRET not in info.value.user_message


def test_unexpected_provider_error_never_leaks_secret(settings: Settings) -> None:
    config = _settings(settings)
    responses = FakeResponses(error=RuntimeError(f"bad request echoing {SECRET}"))
    generator = OpenAIGenerator(config.openai, client_factory=lambda: FakeClient(responses))
    with pytest.raises(GenerationError) as info:
        generator.generate("q", _workspace(config).search("parental leave"))
    assert info.value.user_message == "The model request failed."
    assert SECRET not in info.value.user_message


def test_missing_model_or_key_is_a_configuration_error(settings: Settings) -> None:
    with pytest.raises(ConfigurationError, match="IDA_OPENAI_MODEL"):
        OpenAIGenerator(OpenAISettings(api_key=SECRET, model=None))
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        OpenAIGenerator(OpenAISettings(api_key=None, model="m"))


def test_openai_selection_without_credentials_is_reported(settings: Settings) -> None:
    selected = replace(settings, answer_provider=AnswerProvider.OPENAI)
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY, IDA_OPENAI_MODEL"):
        selected.validate_for_providers()


def test_from_env_parses_openai_settings_and_hides_key(settings: Settings) -> None:
    env = {
        "IDA_ANSWER_PROVIDER": "openai",
        "OPENAI_API_KEY": SECRET,
        "IDA_OPENAI_MODEL": "test-model",
        "IDA_OPENAI_TIMEOUT_SECONDS": "12",
        "IDA_OPENAI_MAX_RETRIES": "0",
    }
    parsed = Settings.from_env(env)
    assert parsed.answer_provider is AnswerProvider.OPENAI
    assert parsed.openai.timeout_seconds == 12
    assert parsed.openai.max_retries == 0
    assert SECRET not in repr(parsed)


def test_from_env_rejects_out_of_range_values() -> None:
    with pytest.raises(ConfigurationError):
        Settings.from_env({"IDA_OPENAI_MAX_RETRIES": "99"})
    with pytest.raises(ConfigurationError):
        Settings.from_env({"IDA_ANSWER_PROVIDER": "magic"})
    with pytest.raises(ConfigurationError):
        Settings.from_env({"IDA_TOP_K": "many"})
