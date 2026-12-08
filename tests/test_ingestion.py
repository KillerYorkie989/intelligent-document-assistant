from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from dataclasses import replace

import pymupdf
import pytest

from intelligent_document_assistant.config import IngestionLimits, Settings
from intelligent_document_assistant.errors import IngestionError
from intelligent_document_assistant.ingestion.ingest import ingest_document
from intelligent_document_assistant.models import DocumentFormat


def test_txt_is_chunked_with_paragraph_locators(settings: Settings) -> None:
    text = "Alpha policy requires badges.\n\nBeta policy requires escorts.\n\nGamma is optional."
    result = ingest_document("policy.txt", text.encode(), settings)

    assert result.record.format is DocumentFormat.TXT
    assert result.record.source_name == "policy.txt"
    assert result.record.chunk_count == len(result.chunks) == 1
    assert result.chunks[0].locator == "paragraphs 1-3"
    assert result.chunks[0].source_name == "policy.txt"
    assert "Beta policy" in result.chunks[0].text


def test_pdf_pages_keep_page_locators(
    settings: Settings, make_pdf: Callable[[list[str]], bytes]
) -> None:
    data = make_pdf(["First page covers leave.", "Second page covers expenses."])
    result = ingest_document("handbook.pdf", data, settings)

    assert result.record.format is DocumentFormat.PDF
    assert result.chunks[0].locator == "pages 1-2"
    assert "expenses" in result.chunks[0].text
    assert result.record.unit_count == 2


def test_docx_paragraph_locators(
    settings: Settings, make_docx: Callable[[list[str]], bytes]
) -> None:
    data = make_docx(["Passwords need 14 characters.", "", "MFA is required for remote access."])
    result = ingest_document("security.docx", data, settings)

    assert result.record.format is DocumentFormat.DOCX
    assert "MFA is required" in result.chunks[0].text
    assert result.chunks[0].locator == "paragraphs 1-3"


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("notes.exe", b"MZ....", "Unsupported file type"),
        ("empty.txt", b"", "is empty"),
        ("fake.pdf", b"plain text, not a PDF", "does not match"),
        ("binary.txt", b"\x00\x01\x02binary", "does not match"),
        ("bad.txt", "café".encode("latin-1"), "UTF-8"),
        ("blank.txt", b"   \n\n  \n", "no extractable text"),
    ],
)
def test_rejects_invalid_uploads(settings: Settings, name: str, data: bytes, message: str) -> None:
    with pytest.raises(IngestionError, match=message):
        ingest_document(name, data, settings)


def test_rejects_oversized_upload(settings: Settings) -> None:
    small = replace(settings, limits=IngestionLimits(max_file_bytes=64))
    with pytest.raises(IngestionError, match="file size limit"):
        ingest_document("big.txt", b"a" * 65, small)


def test_rejects_extracted_text_over_limit(settings: Settings) -> None:
    tight = replace(settings, limits=IngestionLimits(max_extracted_chars=50))
    with pytest.raises(IngestionError, match="extracted character limit"):
        ingest_document("long.txt", ("word " * 40).encode(), tight)


def test_malformed_pdf_fails_safely(settings: Settings) -> None:
    data = b"%PDF-1.4\n not really a pdf \xff\xfe"
    with pytest.raises(IngestionError, match="could not be parsed"):
        ingest_document("broken.pdf", data, settings)


def test_scanned_pdf_is_refused_with_clear_message(settings: Settings) -> None:
    document = pymupdf.open()
    page = document.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 40, 40), False)
    page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pixmap)
    data = document.tobytes()
    document.close()

    with pytest.raises(IngestionError, match="scanned or image-only"):
        ingest_document("scan.pdf", data, settings)


def test_malformed_docx_fails_safely(settings: Settings) -> None:
    data = b"PK\x03\x04 truncated archive"
    with pytest.raises(IngestionError, match="malformed"):
        ingest_document("broken.docx", data, settings)


def test_docx_archive_bomb_limit_is_enforced(settings: Settings) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "0" * 200_000)
    tight = replace(settings, limits=IngestionLimits(max_zip_uncompressed_bytes=10_000))
    with pytest.raises(IngestionError, match="safe size limit"):
        ingest_document("bomb.docx", buffer.getvalue(), tight)


def test_file_names_are_reduced_to_base_name(settings: Settings) -> None:
    result = ingest_document("../../secrets/notes.txt", b"Some usable text.", settings)
    assert result.record.source_name == "notes.txt"


def test_same_content_gives_same_doc_id(settings: Settings) -> None:
    first = ingest_document("a.txt", b"Same words.", settings)
    second = ingest_document("a.txt", b"Same words.", settings)
    other = ingest_document("b.txt", b"Same words.", settings)
    assert first.record.doc_id == second.record.doc_id
    assert first.record.doc_id != other.record.doc_id


def test_synthetic_flag_is_recorded(settings: Settings) -> None:
    result = ingest_document("sample.txt", b"Fictional text.", settings, synthetic=True)
    assert result.record.synthetic is True
