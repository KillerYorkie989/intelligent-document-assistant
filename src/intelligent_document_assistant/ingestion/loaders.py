"""Format-specific text extraction. Each loader returns located segments only."""

from __future__ import annotations

import io

import docx
import pymupdf

from intelligent_document_assistant.config import IngestionLimits
from intelligent_document_assistant.errors import IngestionError
from intelligent_document_assistant.models import DocumentFormat, Segment
from intelligent_document_assistant.text_utils import normalize_text

SCANNED_PDF_MESSAGE = (
    "No extractable text was found. This looks like a scanned or image-only PDF, "
    "and OCR is not supported."
)


def load_segments(
    fmt: DocumentFormat, data: bytes, limits: IngestionLimits
) -> tuple[list[Segment], list[str]]:
    """Return (segments, warnings). Segments carry page or paragraph numbers."""
    if fmt is DocumentFormat.PDF:
        return _load_pdf(data, limits)
    if fmt is DocumentFormat.DOCX:
        return _load_docx(data), []
    return _load_txt(data), []


def _load_pdf(data: bytes, limits: IngestionLimits) -> tuple[list[Segment], list[str]]:
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise IngestionError("The PDF could not be parsed. The file may be malformed.") from None

    with document:
        if document.needs_pass:
            raise IngestionError("Password-protected PDFs are not supported.")
        if document.page_count == 0:
            raise IngestionError("The PDF contains no pages.")
        if document.page_count > limits.max_pages:
            raise IngestionError(f"The PDF exceeds the {limits.max_pages} page limit.")

        segments: list[Segment] = []
        skipped = 0
        try:
            for index in range(document.page_count):
                text = normalize_text(document[index].get_text("text"))
                if text:
                    segments.append(Segment(kind="page", number=index + 1, text=text))
                else:
                    skipped += 1
        except Exception:
            raise IngestionError("The PDF could not be read. The file may be malformed.") from None

    if not segments:
        raise IngestionError(SCANNED_PDF_MESSAGE)
    warnings = []
    if skipped:
        warnings.append(f"{skipped} page(s) without extractable text were skipped.")
    return segments, warnings


def _load_docx(data: bytes) -> list[Segment]:
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception:
        raise IngestionError(
            "The DOCX file could not be parsed. The file may be malformed."
        ) from None

    segments: list[Segment] = []
    for index, paragraph in enumerate(document.paragraphs, start=1):
        text = normalize_text(paragraph.text)
        if text:
            segments.append(Segment(kind="paragraph", number=index, text=text))
    return segments


def _load_txt(data: bytes) -> list[Segment]:
    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise IngestionError("The TXT file must be UTF-8 encoded text.") from None

    segments: list[Segment] = []
    paragraphs = normalize_text(decoded).split("\n\n")
    for index, paragraph in enumerate(paragraphs, start=1):
        text = paragraph.strip()
        if text:
            segments.append(Segment(kind="paragraph", number=index, text=text))
    return segments
