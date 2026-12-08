"""Shared fixtures. Tests build documents in memory and never touch the network."""

from __future__ import annotations

import io
from collections.abc import Callable

import docx
import pymupdf
import pytest

from intelligent_document_assistant.config import Settings


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def make_pdf() -> Callable[[list[str]], bytes]:
    def build(pages: list[str]) -> bytes:
        document = pymupdf.open()
        for text in pages:
            page = document.new_page()
            page.insert_textbox(pymupdf.Rect(40, 40, 570, 760), text, fontsize=11, fontname="helv")
        data = document.tobytes()
        document.close()
        return data

    return build


@pytest.fixture
def make_docx() -> Callable[[list[str]], bytes]:
    def build(paragraphs: list[str]) -> bytes:
        document = docx.Document()
        for text in paragraphs:
            document.add_paragraph(text)
        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue()

    return build
