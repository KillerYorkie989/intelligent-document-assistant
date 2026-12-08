"""Streamlit workspace. Model calls happen only when the question form is submitted."""

from __future__ import annotations

import re
from typing import Any

import streamlit as st

from intelligent_document_assistant.config import AnswerProvider, Settings
from intelligent_document_assistant.embeddings.factory import build_embedder
from intelligent_document_assistant.errors import ConfigurationError, IDAError
from intelligent_document_assistant.models import Answer
from intelligent_document_assistant.rag.pipeline import RagPipeline, build_generator
from intelligent_document_assistant.retrieval.workspace import DocumentWorkspace
from intelligent_document_assistant.samples import DEMO_CASES, SAMPLE_DOCUMENTS, sample_bytes

WORKSPACE_KEY = "ida_workspace"
ANSWER_KEY = "ida_last_answer"
ERROR_KEY = "ida_last_error"
MESSAGES_KEY = "ida_messages"
QUESTION_KEY = "question_input"
CONSENT_KEY = "openai_consent"
ACCEPTED_TYPES = ["pdf", "docx", "txt"]
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~])")


@st.cache_resource
def _settings_or_error() -> Settings | IDAError:
    try:
        settings = Settings.from_env()
        settings.validate_for_providers()
    except IDAError as exc:
        return exc
    return settings


@st.cache_resource
def _shared_embedder(_settings: Settings) -> Any:
    return build_embedder(_settings)


@st.cache_resource
def _shared_generator(_settings: Settings) -> Any:
    return build_generator(_settings)


def _workspace(settings: Settings) -> DocumentWorkspace:
    if WORKSPACE_KEY not in st.session_state:
        st.session_state[WORKSPACE_KEY] = DocumentWorkspace(settings, _shared_embedder(settings))
    return st.session_state[WORKSPACE_KEY]


def _add_messages(messages: list[tuple[str, str]]) -> None:
    st.session_state[MESSAGES_KEY] = messages


def _index_uploads(workspace: DocumentWorkspace, files: list[Any]) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []
    for uploaded in files:
        try:
            before = len(workspace.records)
            record = workspace.add_document(uploaded.name, uploaded.getvalue())
            if len(workspace.records) == before:
                messages.append(("info", f"{record.source_name} is already indexed."))
            else:
                messages.append(
                    ("success", f"Indexed {record.source_name} ({record.chunk_count} chunks).")
                )
        except IDAError as exc:
            messages.append(("error", exc.user_message))
    return messages


def _load_samples(workspace: DocumentWorkspace) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []
    for document in SAMPLE_DOCUMENTS:
        try:
            workspace.add_document(
                document.filename, sample_bytes(document.filename), synthetic=True
            )
        except IDAError as exc:
            messages.append(("error", f"{document.title}: {exc.user_message}"))
    if not messages:
        messages.append(("success", "Synthetic sample library indexed."))
    return messages


def _remove(workspace: DocumentWorkspace, doc_id: str) -> None:
    workspace.remove_document(doc_id)
    st.session_state.pop(ANSWER_KEY, None)


def _use_question(question: str) -> None:
    st.session_state[QUESTION_KEY] = question


def _md(text: str) -> str:
    """Escape Markdown so document text cannot create links, images or emphasis."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def _render_header(settings: Settings, workspace: DocumentWorkspace) -> None:
    st.title("Intelligent Document Assistant")
    st.caption(
        "Grounded answers over PDF, DOCX and TXT documents. Every answer cites the passages "
        "it was drawn from. All sample documents are synthetic."
    )
    cols = st.columns(4)
    cols[0].metric("Embeddings", workspace.embedder_name)
    cols[1].metric(
        "Answers",
        "OpenAI" if settings.answer_provider is AnswerProvider.OPENAI else "Mock (extractive)",
    )
    cols[2].metric("Documents", len(workspace.records))
    cols[3].metric("Chunks", workspace.chunk_count)
    if settings.answer_provider is AnswerProvider.OPENAI:
        st.warning(
            "OpenAI answers are on. Your question and the retrieved passages are sent to "
            "OpenAI for each answer you request. Requests use store=False."
        )
    else:
        st.info(
            "Mock mode is active. Answers are quoted from your documents, and nothing leaves "
            "this machine."
        )
    if settings.embedding_provider.value == "sentence-transformers":
        st.caption("Semantic embeddings are selected. The local model loads on first use.")


def _render_sidebar(settings: Settings, workspace: DocumentWorkspace) -> None:
    with st.sidebar:
        st.header("Documents")
        for kind, text in st.session_state.pop(MESSAGES_KEY, []):
            getattr(st, kind)(text)

        uploads = st.file_uploader(
            "Upload PDF, DOCX or TXT",
            type=ACCEPTED_TYPES,
            accept_multiple_files=True,
            key="uploader",
            help="Files are parsed in memory. Nothing is written to disk.",
        )
        limits = settings.limits
        st.caption(
            f"Up to {limits.max_documents} documents, {limits.max_file_bytes // (1024 * 1024)} MB "
            f"each, {limits.max_pages} PDF pages."
        )
        col_a, col_b = st.columns(2)
        if col_a.button("Index uploads", disabled=not uploads, use_container_width=True):
            _add_messages(_index_uploads(workspace, uploads or []))
            st.rerun()
        if col_b.button("Load samples", use_container_width=True):
            _add_messages(_load_samples(workspace))
            st.rerun()

        st.subheader("Indexed")
        if not workspace.records:
            st.caption("No documents indexed in this session.")
        for record in workspace.records:
            with st.container(border=True):
                st.markdown(f"**{_md(record.source_name)}**")
                tag = " · synthetic" if record.synthetic else ""
                st.caption(
                    f"{record.format.value.upper()} · {record.unit_count} units · "
                    f"{record.chunk_count} chunks{tag}"
                )
                for warning in record.warnings:
                    st.caption(f"Note: {warning}")
                st.button(
                    "Remove",
                    key=f"remove-{record.doc_id}",
                    on_click=_remove,
                    args=(workspace, record.doc_id),
                )
        if workspace.records and st.button("Clear all documents", use_container_width=True):
            workspace.clear()
            st.session_state.pop(ANSWER_KEY, None)
            st.rerun()


def _render_question_area(settings: Settings, workspace: DocumentWorkspace) -> None:
    st.subheader("Ask")
    st.caption("Suggested questions")
    suggestion_cols = st.columns(len(DEMO_CASES))
    for column, case in zip(suggestion_cols, DEMO_CASES, strict=True):
        column.button(
            case.purpose,
            key=f"suggest-{case.purpose}",
            help=case.question,
            on_click=_use_question,
            args=(case.question,),
            use_container_width=True,
        )

    openai_active = settings.answer_provider is AnswerProvider.OPENAI
    with st.form("ask_form", border=True):
        question = st.text_area(
            "Question",
            key=QUESTION_KEY,
            max_chars=500,
            placeholder="Ask about the indexed documents",
        )
        consent = True
        if openai_active:
            consent = st.checkbox(
                "I understand this question and the retrieved passages will be sent to OpenAI.",
                key=CONSENT_KEY,
            )
        submitted = st.form_submit_button(
            "Get answer",
            type="primary",
            disabled=not workspace.records,
        )

    if submitted:
        st.session_state.pop(ANSWER_KEY, None)
        st.session_state.pop(ERROR_KEY, None)
        if openai_active and not consent:
            st.session_state[ERROR_KEY] = (
                "Confirm the OpenAI data-sharing notice before requesting an answer."
            )
        else:
            _generate(settings, workspace, question)


def _generate(settings: Settings, workspace: DocumentWorkspace, question: str) -> None:
    try:
        pipeline = RagPipeline(workspace, _shared_generator(settings), settings)
        st.session_state[ANSWER_KEY] = pipeline.ask(question)
    except ConfigurationError as exc:
        st.session_state[ERROR_KEY] = exc.user_message
    except IDAError as exc:
        st.session_state[ERROR_KEY] = exc.user_message
    except Exception:
        st.session_state[ERROR_KEY] = "Something went wrong while answering. Try again."


def _render_answer(answer: Answer) -> None:
    if answer.status == "answered":
        st.success("Answered from the indexed documents")
        st.markdown(_md(answer.text))
    else:
        st.warning("Insufficient evidence")
        st.write(answer.text)

    metrics = st.columns(4)
    metrics[0].metric("Retrieval", f"{answer.retrieval_ms:,.1f} ms")
    metrics[1].metric(
        "Generation",
        f"{answer.generation_ms:,.1f} ms" if answer.generation_ms else "Not called",
    )
    usage = answer.usage
    if usage and usage.total_tokens is not None:
        metrics[2].metric("Tokens", f"{usage.total_tokens:,}")
    else:
        metrics[2].metric("Tokens", "Not reported")
    metrics[3].metric("Answer provider", answer.answer_provider)

    for note in answer.notes:
        st.caption(f"Note: {note}")

    if answer.citations:
        with st.expander(f"Sources ({len(answer.citations)})", expanded=True):
            for citation in answer.citations:
                st.markdown(
                    f"- **{_md(citation.source_name)}**, {_md(citation.locator)} "
                    f"(`{_md(citation.passage_id)}`)"
                )

    if answer.passages:
        with st.expander("Retrieved passages and similarity scores"):
            st.caption(
                "Similarity scores rank passages for this question. They are not calibrated "
                "confidence values."
            )
            rows = [
                {
                    "rank": rank,
                    "source": passage.chunk.source_name,
                    "locator": passage.chunk.locator,
                    "similarity": round(passage.score, 3),
                    "cited": passage.passage_id in {c.passage_id for c in answer.citations},
                    "flags": ", ".join(passage.flags) or "-",
                }
                for rank, passage in enumerate(answer.passages, start=1)
            ]
            st.dataframe(rows, hide_index=True)
            for rank, passage in enumerate(answer.passages, start=1):
                st.markdown(f"**#{rank} {passage.chunk.source_name}, {passage.chunk.locator}**")
                st.text(passage.chunk.text)


def render_app() -> None:
    st.set_page_config(
        page_title="Intelligent Document Assistant",
        page_icon="📄",
        layout="wide",
    )
    loaded = _settings_or_error()
    if isinstance(loaded, IDAError):
        st.title("Intelligent Document Assistant")
        st.error(f"Configuration problem: {loaded.user_message}")
        st.stop()

    workspace = _workspace(loaded)
    _render_header(loaded, workspace)
    _render_sidebar(loaded, workspace)
    _render_question_area(loaded, workspace)

    if message := st.session_state.get(ERROR_KEY):
        st.error(message)
    if answer := st.session_state.get(ANSWER_KEY):
        _render_answer(answer)
