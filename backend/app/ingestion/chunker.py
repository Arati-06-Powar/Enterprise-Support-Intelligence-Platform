"""Heading- and paragraph-aware chunker with configurable token window and overlap."""

import re
from dataclasses import dataclass

from app.ingestion.parsers import ParsedBlock

_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChunkData:
    """Chunk ready for persistence with heading, page, and token count metadata."""

    chunk_index: int
    heading: str | None
    page_number: int | None
    page_numbers: list[int]
    token_count: int
    content: str


def tokenize(text: str) -> list[str]:
    """Split text into deterministic word/punctuation tokens without network dependencies."""
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text)


def count_tokens(text: str) -> int:
    """Return token count using the deterministic word/punctuation tokenizer."""
    return len(tokenize(text))


def _split_oversized_block(block: ParsedBlock, max_tokens: int) -> list[ParsedBlock]:
    """Split a single paragraph exceeding max_tokens along sentence or word boundaries."""
    if count_tokens(block.text) <= max_tokens:
        return [block]

    sentences = _SENTENCE_SPLIT_PATTERN.split(block.text)
    pieces: list[ParsedBlock] = []
    current_parts: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = count_tokens(sentence)
        if sent_tokens > max_tokens:
            if current_parts:
                pieces.append(
                    ParsedBlock(
                        text=" ".join(current_parts),
                        heading=block.heading,
                        page_number=block.page_number,
                    )
                )
                current_parts.clear()
                current_tokens = 0

            words = sentence.split()
            word_buf: list[str] = []
            for word in words:
                candidate = " ".join([*word_buf, word])
                if count_tokens(candidate) > max_tokens and word_buf:
                    pieces.append(
                        ParsedBlock(
                            text=" ".join(word_buf),
                            heading=block.heading,
                            page_number=block.page_number,
                        )
                    )
                    word_buf = [word]
                else:
                    word_buf.append(word)
            if word_buf:
                pieces.append(
                    ParsedBlock(
                        text=" ".join(word_buf),
                        heading=block.heading,
                        page_number=block.page_number,
                    )
                )
            continue

        if current_parts and current_tokens + sent_tokens > max_tokens:
            pieces.append(
                ParsedBlock(
                    text=" ".join(current_parts),
                    heading=block.heading,
                    page_number=block.page_number,
                )
            )
            current_parts = [sentence]
            current_tokens = sent_tokens
        else:
            current_parts.append(sentence)
            current_tokens += sent_tokens

    if current_parts:
        pieces.append(
            ParsedBlock(
                text=" ".join(current_parts),
                heading=block.heading,
                page_number=block.page_number,
            )
        )
    return pieces


def _trailing_overlap_text(text: str, overlap_tokens: int) -> str:
    """Extract approximately overlap_tokens from the tail of text on word boundaries."""
    if overlap_tokens <= 0 or not text:
        return ""

    words = text.split()
    selected: list[str] = []
    running_tokens = 0
    for word in reversed(words):
        word_tokens = count_tokens(word)
        if selected and running_tokens + word_tokens > overlap_tokens:
            break
        selected.append(word)
        running_tokens += word_tokens
        if running_tokens >= overlap_tokens:
            break
    return " ".join(reversed(selected))


def chunk_blocks(
    blocks: list[ParsedBlock],
    min_tokens: int = 500,
    max_tokens: int = 700,
    overlap_tokens: int = 75,
) -> list[ChunkData]:
    """Group parsed blocks into heading/paragraph-aware chunks with token overlap.

    Targets chunks between min_tokens and max_tokens (default 500-700) with
    overlap_tokens (default 75, within 50-100) carried between consecutive chunks.
    """
    if not (0 <= overlap_tokens < min_tokens <= max_tokens):
        raise ValueError(
            "Chunking parameters must satisfy 0 <= overlap_tokens < min_tokens <= max_tokens"
        )

    normalized_blocks: list[ParsedBlock] = []
    for block in blocks:
        if block.text.strip():
            normalized_blocks.extend(_split_oversized_block(block, max_tokens=max_tokens))

    if not normalized_blocks:
        return []

    chunks: list[ChunkData] = []
    buffer_texts: list[str] = []
    buffer_pages: list[int] = []
    active_heading: str | None = normalized_blocks[0].heading
    buffer_tokens = 0

    def _emit_chunk() -> str:
        nonlocal buffer_texts, buffer_pages, buffer_tokens
        content = "\n\n".join(buffer_texts).strip()
        unique_pages = sorted(set(buffer_pages))
        primary_page = buffer_pages[0] if buffer_pages else None
        chunks.append(
            ChunkData(
                chunk_index=len(chunks),
                heading=active_heading,
                page_number=primary_page,
                page_numbers=unique_pages,
                token_count=count_tokens(content),
                content=content,
            )
        )
        overlap = _trailing_overlap_text(content, overlap_tokens)
        buffer_texts = []
        buffer_pages = []
        buffer_tokens = 0
        return overlap

    for block in normalized_blocks:
        block_tokens = count_tokens(block.text)
        heading_changed = block.heading is not None and block.heading != active_heading

        # Flush on major heading change once the current chunk has reached min_tokens,
        # or when appending the next paragraph would exceed max_tokens.
        should_flush_for_heading = (
            heading_changed and bool(buffer_texts) and buffer_tokens >= min_tokens
        )
        should_flush_for_size = bool(buffer_texts) and (buffer_tokens + block_tokens > max_tokens)

        if should_flush_for_heading or should_flush_for_size:
            overlap = _emit_chunk()
            active_heading = block.heading or active_heading
            if overlap and count_tokens(overlap) + block_tokens <= max_tokens:
                buffer_texts.append(overlap)
                buffer_tokens += count_tokens(overlap)

        if active_heading is None and block.heading is not None:
            active_heading = block.heading
        elif heading_changed and not buffer_texts:
            active_heading = block.heading

        buffer_texts.append(block.text)
        if block.page_number is not None:
            buffer_pages.append(block.page_number)
        buffer_tokens = count_tokens("\n\n".join(buffer_texts))

    if buffer_texts:
        _emit_chunk()

    return chunks
