"""Document ingestion service: parsing, chunking, SHA-256 dedup, and version re-indexing."""

import hashlib
import uuid
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.database.models import Document, DocumentChunk
from app.ingestion.chunker import chunk_blocks
from app.ingestion.parsers import parse_document
from app.retrieval.indexer import index_document_chunks

ALLOWED_ACCESS_LEVELS: frozenset[str] = frozenset({"public", "internal", "hr-restricted"})


class IngestionError(ValueError):
    """Base error raised for invalid document ingestion input."""


class VersionConflictError(IngestionError):
    """Raised when an explicit version number is not newer than the latest version."""


@dataclass(frozen=True)
class IngestResult:
    """Outcome of ingesting a document into PostgreSQL."""

    status: Literal["created", "reindexed", "duplicate_skipped"]
    document: Document
    chunks_created: int


def compute_sha256(content: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for raw document bytes."""
    return hashlib.sha256(content).hexdigest()


def ingest_document(
    db: Session,
    *,
    filename: str,
    content: bytes,
    department: str,
    access_level: str = "internal",
    title: str | None = None,
    version: int | None = None,
    uploaded_by: uuid.UUID | None = None,
    min_tokens: int = 500,
    max_tokens: int = 700,
    overlap_tokens: int = 75,
    auto_index: bool = True,
) -> IngestResult:
    """Parse, chunk, deduplicate, and store a document with versioned re-indexing."""
    if not content:
        raise IngestionError("Uploaded file is empty.")

    normalized_dept = department.strip().lower()
    if not normalized_dept:
        raise IngestionError("Department must not be empty.")

    normalized_access = access_level.strip().lower()
    if normalized_access not in ALLOWED_ACCESS_LEVELS:
        raise IngestionError(
            f"Invalid access_level '{access_level}'. Allowed: {sorted(ALLOWED_ACCESS_LEVELS)}"
        )

    if version is not None and version < 1:
        raise IngestionError("Version must be >= 1.")

    checksum = compute_sha256(content)

    # Deduplicate if an active document with identical SHA-256 already exists
    # and the caller did not request a higher explicit version.
    active_same_checksum = db.scalar(
        select(Document).where(
            Document.checksum == checksum,
            Document.is_active.is_(True),
        )
    )
    if active_same_checksum is not None and (
        version is None or version == active_same_checksum.version
    ):
        return IngestResult(
            status="duplicate_skipped",
            document=active_same_checksum,
            chunks_created=0,
        )

    # Check existing versions for this logical document (filename + department).
    latest_version = db.scalar(
        select(Document.version)
        .where(
            Document.filename == filename,
            Document.department == normalized_dept,
        )
        .order_by(Document.version.desc())
        .limit(1)
    )

    if latest_version is not None:
        if version is not None and version <= latest_version:
            raise VersionConflictError(
                f"Version {version} must be greater than existing version {latest_version} "
                f"for '{filename}' in department '{normalized_dept}'."
            )
        target_version = version if version is not None else latest_version + 1
        ingest_status: Literal["created", "reindexed"] = "reindexed"

        # Deactivate prior active versions so retrieval only sees the latest version.
        db.execute(
            update(Document)
            .where(
                Document.filename == filename,
                Document.department == normalized_dept,
                Document.is_active.is_(True),
            )
            .values(is_active=False)
        )
    else:
        target_version = version if version is not None else 1
        ingest_status = "created"

    try:
        file_type, blocks = parse_document(filename, content)
    except ValueError as exc:
        raise IngestionError(str(exc)) from exc

    chunks = chunk_blocks(
        blocks,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
    if not chunks:
        raise IngestionError("No extractable text content found in document.")

    document = Document(
        filename=filename,
        title=(title.strip() if title and title.strip() else filename),
        file_type=file_type,
        checksum=checksum,
        version=target_version,
        department=normalized_dept,
        access_level=normalized_access,
        uploaded_by=uploaded_by,
        is_active=True,
        metadata_={
            "byte_size": len(content),
            "chunk_count": len(chunks),
            "min_tokens_target": min_tokens,
            "max_tokens_target": max_tokens,
            "overlap_tokens": overlap_tokens,
        },
    )
    db.add(document)
    db.flush()

    for chunk in chunks:
        db.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=chunk.chunk_index,
                heading=chunk.heading,
                page_number=chunk.page_number,
                token_count=chunk.token_count,
                content=chunk.content,
                embedding=None,
                content_tsv=None,
                metadata_={"page_numbers": chunk.page_numbers},
            )
        )

    db.commit()
    if auto_index:
        index_document_chunks(db, document_id=document.id)
    db.refresh(document)
    return IngestResult(
        status=ingest_status,
        document=document,
        chunks_created=len(chunks),
    )
