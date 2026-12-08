"""Upload validation: file name, extension, size, magic bytes and archive safety."""

from __future__ import annotations

import io
import zipfile
from pathlib import PurePosixPath

from intelligent_document_assistant.config import IngestionLimits
from intelligent_document_assistant.errors import IngestionError
from intelligent_document_assistant.models import DocumentFormat

MAX_NAME_LENGTH = 120
_EXTENSIONS = {
    ".pdf": DocumentFormat.PDF,
    ".docx": DocumentFormat.DOCX,
    ".txt": DocumentFormat.TXT,
}


def sanitize_name(name: str) -> str:
    """Keep only the base name so paths and control characters never reach the index."""
    base = PurePosixPath(name.replace("\\", "/")).name
    cleaned = "".join(ch for ch in base if ch.isprintable()).strip()
    if not cleaned:
        raise IngestionError("The file name is missing or invalid.")
    return cleaned[:MAX_NAME_LENGTH]


def validate_upload(name: str, data: bytes, limits: IngestionLimits) -> DocumentFormat:
    """Return the detected format or raise IngestionError with a user-safe message."""
    safe_name = sanitize_name(name)
    suffix = PurePosixPath(safe_name).suffix.lower()
    fmt = _EXTENSIONS.get(suffix)
    if fmt is None:
        raise IngestionError("Unsupported file type. Upload a PDF, DOCX or TXT file.")
    if not data:
        raise IngestionError(f"{safe_name} is empty.")
    if len(data) > limits.max_file_bytes:
        mb = limits.max_file_bytes // (1024 * 1024)
        raise IngestionError(f"{safe_name} exceeds the {mb} MB file size limit.")
    if not _magic_matches(fmt, data):
        raise IngestionError(f"{safe_name} does not match its file extension.")
    if fmt is DocumentFormat.DOCX:
        _check_archive(data, limits)
    return fmt


def _magic_matches(fmt: DocumentFormat, data: bytes) -> bool:
    if fmt is DocumentFormat.PDF:
        return data.startswith(b"%PDF-")
    if fmt is DocumentFormat.DOCX:
        return data.startswith(b"PK\x03\x04")
    # Plain text must not contain NUL bytes in its leading region.
    return b"\x00" not in data[:4096]


def _check_archive(data: bytes, limits: IngestionLimits) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > limits.max_zip_entries:
                raise IngestionError("The DOCX archive contains too many entries.")
            total = sum(info.file_size for info in infos)
            if total > limits.max_zip_uncompressed_bytes:
                raise IngestionError("The DOCX archive expands beyond the safe size limit.")
    except zipfile.BadZipFile:
        raise IngestionError("The DOCX file is malformed.") from None
