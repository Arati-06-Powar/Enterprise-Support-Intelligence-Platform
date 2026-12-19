"""Embedding and PostgreSQL tsvector indexing pipeline for document_chunks."""

import uuid
from dataclasses import dataclass

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import DocumentChunk
from app.retrieval.embeddings import compute_content_hash, encode_texts


@dataclass(frozen=True)
class IndexStats:
    """Summary of chunks embedded, tsvector-updated, and skipped."""

    embedded_count: int
    tsv_updated_count: int
    skipped_unchanged_count: int


def index_document_chunks(
    db: Session,
    *,
    document_id: uuid.UUID | None = None,
    batch_size: int | None = None,
    force: bool = False,
) -> IndexStats:
    """Populate missing or changed embeddings and tsvector columns on document_chunks.

    Skips re-embedding chunks whose stored content_hash already matches content.
    """
    settings = get_settings()
    stmt = select(DocumentChunk).order_by(
        DocumentChunk.created_at.asc(), DocumentChunk.chunk_index.asc()
    )
    if document_id is not None:
        stmt = stmt.where(DocumentChunk.document_id == document_id)

    chunks = db.scalars(stmt).all()
    if not chunks:
        return IndexStats(embedded_count=0, tsv_updated_count=0, skipped_unchanged_count=0)

    chunks_to_embed: list[DocumentChunk] = []
    chunk_hashes: dict[uuid.UUID, str] = {}
    tsv_ids: list[uuid.UUID] = []
    skipped_count = 0

    for chunk in chunks:
        content_hash = compute_content_hash(chunk.content)
        chunk_hashes[chunk.id] = content_hash
        meta = dict(chunk.metadata_ or {})
        hash_matches = meta.get("content_hash") == content_hash

        needs_embed = force or (chunk.embedding is None) or (not hash_matches)
        needs_tsv = force or (chunk.content_tsv is None) or (not hash_matches)

        if needs_embed:
            chunks_to_embed.append(chunk)
        else:
            skipped_count += 1

        if needs_tsv:
            tsv_ids.append(chunk.id)

    if chunks_to_embed:
        vectors = encode_texts(
            [chunk.content for chunk in chunks_to_embed],
            batch_size=batch_size or settings.embedding_batch_size,
            model_name=settings.embedding_model,
            expected_dim=settings.embedding_dimension,
        )
        for chunk, vec in zip(chunks_to_embed, vectors, strict=True):
            chunk.embedding = vec
            updated_meta = dict(chunk.metadata_ or {})
            updated_meta["content_hash"] = chunk_hashes[chunk.id]
            updated_meta["embedding_model"] = settings.embedding_model
            chunk.metadata_ = updated_meta

    if tsv_ids:
        db.execute(
            update(DocumentChunk)
            .where(DocumentChunk.id.in_(tsv_ids))
            .values(content_tsv=func.to_tsvector("english", DocumentChunk.content))
        )

    db.commit()
    return IndexStats(
        embedded_count=len(chunks_to_embed),
        tsv_updated_count=len(tsv_ids),
        skipped_unchanged_count=skipped_count,
    )
