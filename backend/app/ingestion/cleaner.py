"""Text normalization and cleaning helpers for extracted document content."""

import re
import unicodedata


def clean_text(raw_text: str) -> str:
    """Normalize Unicode, line endings, hyphenated wraps, and redundant whitespace."""
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\t", " ")

    # Join words broken across lines with a trailing hyphen (common in PDF extraction).
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    cleaned_lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines into a standard paragraph separator.
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()
