"""PDF, DOCX, and TXT parsers emitting structured blocks with heading and page metadata."""

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.ingestion.cleaner import clean_text

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({"pdf", "docx", "txt"})


@dataclass(frozen=True)
class ParsedBlock:
    """Normalized paragraph or section unit extracted from a source document."""

    text: str
    heading: str | None = None
    page_number: int | None = None


def detect_file_type(filename: str) -> str:
    """Extract and validate supported file extension from filename."""
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '.{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return suffix


def parse_heading_line(line: str) -> tuple[bool, str]:
    """Detect whether a single line looks like a Markdown, numbered, or uppercase heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False, stripped

    md_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
    if md_match:
        return True, md_match.group(1).strip()

    numbered_match = re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z0-9\s,&/()-]{2,80}$", stripped)
    if numbered_match and not stripped.endswith("."):
        return True, stripped

    if (
        len(stripped.split()) <= 10
        and stripped.isupper()
        and any(ch.isalpha() for ch in stripped)
        and not stripped.endswith(".")
    ):
        return True, stripped.title()

    return False, stripped


def _blocks_from_text(
    raw_text: str,
    page_number: int,
    initial_heading: str | None,
) -> tuple[list[ParsedBlock], str | None]:
    """Clean raw text for a single page and split into heading-tagged paragraph blocks."""
    cleaned = clean_text(raw_text)
    if not cleaned:
        return [], initial_heading

    blocks: list[ParsedBlock] = []
    current_heading = initial_heading
    paragraph_lines: list[str] = []

    def _flush_paragraph() -> None:
        if paragraph_lines:
            joined = " ".join(paragraph_lines).strip()
            if joined:
                blocks.append(
                    ParsedBlock(
                        text=joined,
                        heading=current_heading,
                        page_number=page_number,
                    )
                )
            paragraph_lines.clear()

    for line in cleaned.split("\n"):
        if not line:
            _flush_paragraph()
            continue
        is_heading, heading_text = parse_heading_line(line)
        if is_heading:
            _flush_paragraph()
            current_heading = heading_text
        else:
            paragraph_lines.append(line)

    _flush_paragraph()
    return blocks, current_heading


def parse_txt(content: bytes) -> list[ParsedBlock]:
    """Parse UTF-8/Latin-1 TXT bytes into heading- and page-aware blocks."""
    try:
        decoded = content.decode("utf-8")
    except UnicodeDecodeError:
        decoded = content.decode("latin-1")

    pages = decoded.split("\f")
    all_blocks: list[ParsedBlock] = []
    current_heading: str | None = None

    for page_idx, page_text in enumerate(pages, start=1):
        page_blocks, current_heading = _blocks_from_text(
            page_text, page_number=page_idx, initial_heading=current_heading
        )
        all_blocks.extend(page_blocks)

    return all_blocks


def parse_pdf(content: bytes) -> list[ParsedBlock]:
    """Parse PDF bytes page-by-page using pypdf, preserving page numbers and headings."""
    reader = PdfReader(BytesIO(content))
    all_blocks: list[ParsedBlock] = []
    current_heading: str | None = None

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_page_text = page.extract_text() or ""
        page_blocks, current_heading = _blocks_from_text(
            raw_page_text, page_number=page_idx, initial_heading=current_heading
        )
        all_blocks.extend(page_blocks)

    return all_blocks


def _paragraph_contains_page_break(paragraph) -> bool:
    """Inspect underlying Word XML runs for explicit or rendered page breaks."""
    xml = paragraph._element.xml
    return 'w:type="page"' in xml or "lastRenderedPageBreak" in xml


def parse_docx(content: bytes) -> list[ParsedBlock]:
    """Parse DOCX paragraphs and tables, tracking Word heading styles and page breaks."""
    doc = DocxDocument(BytesIO(content))
    blocks: list[ParsedBlock] = []
    current_heading: str | None = None
    current_page = 1

    for paragraph in doc.paragraphs:
        if _paragraph_contains_page_break(paragraph):
            current_page += 1

        text = clean_text(paragraph.text)
        if not text:
            continue

        style_name = (paragraph.style.name if paragraph.style else "") or ""
        if style_name.startswith("Heading") or style_name == "Title":
            current_heading = text
            continue

        is_heading, heading_text = parse_heading_line(text)
        if is_heading:
            current_heading = heading_text
            continue

        blocks.append(
            ParsedBlock(
                text=text,
                heading=current_heading,
                page_number=current_page,
            )
        )

    for table in doc.tables:
        for row in table.rows:
            row_cells = [clean_text(cell.text) for cell in row.cells]
            row_text = " | ".join(cell for cell in row_cells if cell)
            if row_text:
                blocks.append(
                    ParsedBlock(
                        text=row_text,
                        heading=current_heading,
                        page_number=current_page,
                    )
                )

    return blocks


def parse_document(filename: str, content: bytes) -> tuple[str, list[ParsedBlock]]:
    """Detect file type from filename and parse raw bytes into structured blocks."""
    file_type = detect_file_type(filename)
    if file_type == "pdf":
        return file_type, parse_pdf(content)
    if file_type == "docx":
        return file_type, parse_docx(content)
    return file_type, parse_txt(content)
