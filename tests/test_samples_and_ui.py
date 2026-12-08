"""Synthetic sample library checks and a headless Streamlit smoke test (no network)."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from intelligent_document_assistant.config import Settings
from intelligent_document_assistant.embeddings.mock import HashingLexicalEmbedder
from intelligent_document_assistant.models import DocumentFormat
from intelligent_document_assistant.retrieval.workspace import DocumentWorkspace
from intelligent_document_assistant.samples import SAMPLE_DIR, SAMPLE_DOCUMENTS, sample_bytes

ROOT = Path(__file__).resolve().parents[1]


def _sample_text(filename: str) -> str:
    data = sample_bytes(filename)
    if filename.endswith(".pdf"):
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return "\n".join(page.get_text() for page in document)
    if filename.endswith(".docx"):
        return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8")


def test_all_formats_are_represented() -> None:
    suffixes = {Path(doc.filename).suffix for doc in SAMPLE_DOCUMENTS}
    assert suffixes == {f".{fmt.value}" for fmt in DocumentFormat}


@pytest.mark.parametrize("document", SAMPLE_DOCUMENTS, ids=lambda d: d.filename)
def test_every_sample_is_labeled_synthetic(document) -> None:  # noqa: ANN001
    assert (SAMPLE_DIR / document.filename).exists()
    assert "SYNTHETIC" in _sample_text(document.filename)


def test_samples_index_cleanly(settings: Settings) -> None:
    workspace = DocumentWorkspace(settings, HashingLexicalEmbedder())
    for document in SAMPLE_DOCUMENTS:
        record = workspace.add_document(
            document.filename, sample_bytes(document.filename), synthetic=True
        )
        assert record.synthetic is True
        assert record.chunk_count >= 1
    assert len(workspace.records) == len(SAMPLE_DOCUMENTS)


def test_streamlit_app_renders_and_answers_on_submit_only() -> None:
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert any(metric.label == "Documents" and metric.value == "0" for metric in at.metric)

    load = next(b for b in at.sidebar.button if b.label == "Load samples")
    load.click().run()
    assert not at.exception
    assert any(metric.label == "Documents" and metric.value == "4" for metric in at.metric)

    # A plain rerun must not produce an answer, so no provider call happens on reruns.
    at.run()
    assert not at.exception
    assert not at.success

    at.text_area[0].input("How many weeks of paid parental leave does a primary caregiver receive?")
    submit = next(b for b in at.button if b.label == "Get answer")
    submit.click().run()
    assert not at.exception
    assert at.success  # "Answered from the indexed documents"
    assert any("Primary caregivers" in box.value for box in at.markdown)
