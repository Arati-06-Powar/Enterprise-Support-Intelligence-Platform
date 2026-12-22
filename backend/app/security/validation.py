"""Upload filename sanitization and content-based file type verification."""

import re
import zipfile
from io import BytesIO
from pathlib import PurePosixPath, PureWindowsPath

ALLOWED_UPLOAD_EXTENSIONS = frozenset({"pdf", "docx", "txt"})


class UploadValidationError(ValueError):
    """Raised when filename, file size, or content magic bytes fail validation."""


class UploadTooLargeError(UploadValidationError):
    """Raised when uploaded payload exceeds MAX_UPLOAD_SIZE_MB."""


def sanitize_filename(raw_filename: str) -> str:
    """Strip path traversal components and sanitize unsafe characters in filenames."""
    if not raw_filename or "\x00" in raw_filename:
        raise UploadValidationError("Invalid filename.")

    if ".." in raw_filename or raw_filename.startswith(("/", "\\")):
        raise UploadValidationError("Path traversal characters are not allowed in filename.")

    # Strip any Windows or POSIX directory segments cleanly.
    name = PureWindowsPath(raw_filename).name
    name = PurePosixPath(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]", "_", name).strip()
    if not cleaned or cleaned in {".", ".."}:
        raise UploadValidationError("Filename is empty after sanitization.")
    return cleaned[:200]


def validate_upload_content(
    filename: str,
    content: bytes,
    *,
    max_bytes: int,
) -> tuple[str, str]:
    """Validate filename, byte limit, and magic bytes matching declared extension."""
    safe_name = sanitize_filename(filename)
    if not content:
        raise UploadValidationError("Uploaded file is empty.")
    if len(content) > max_bytes:
        raise UploadTooLargeError(
            f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )

    ext = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise UploadValidationError(
            f"Unsupported file type '.{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}"
        )

    if ext == "pdf":
        if not content.lstrip()[:8].startswith(b"%PDF-"):
            raise UploadValidationError("File content does not match declared PDF format.")
    elif ext == "docx":
        if not content.startswith(b"PK\x03\x04"):
            raise UploadValidationError("File content does not match declared DOCX format.")
        try:
            with zipfile.ZipFile(BytesIO(content)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise UploadValidationError(
                        "ZIP archive does not contain a valid DOCX word/document.xml entry."
                    )
        except zipfile.BadZipFile as exc:
            raise UploadValidationError("Corrupted or invalid DOCX archive.") from exc
    elif ext == "txt":
        if b"\x00" in content:
            raise UploadValidationError("Binary NUL bytes are not allowed in TXT files.")
        try:
            content.decode("utf-8")
        except UnicodeDecodeError:
            try:
                content.decode("latin-1")
            except UnicodeDecodeError as exc:
                raise UploadValidationError("TXT content is not valid text encoding.") from exc

    return safe_name, ext
