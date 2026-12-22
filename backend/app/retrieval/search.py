"""ACL-filtered vector (pgvector) and keyword (PostgreSQL FTS) search functions."""

import re
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import Document, DocumentChunk, RetrievalLog
from app.retrieval.embeddings import encode_query
from app.security.dependencies import UserRole
from app.security.pii import redact_pii

RetrievalMode = Literal["vector", "keyword", "hybrid", "hybrid_rerank"]
FtsQueryMode = Literal["plain", "websearch", "or"]

_FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do",
        "does", "for", "from", "how", "i", "if", "in", "is", "it", "my", "of",
        "on", "or", "our", "should", "that", "the", "this", "to", "what",
        "when", "where", "which", "who", "why", "will", "with", "you", "your",
    }
)


def build_tsquery(query: str, *, fts_mode: FtsQueryMode = "plain"):
    """Build PostgreSQL tsquery expression ('plain' AND, 'websearch', or 'or' relaxed matching)."""
    cleaned = query.strip()
    if fts_mode == "websearch":
        return func.websearch_to_tsquery("english", cleaned)
    if fts_mode == "or":
        tokens = [
            tok
            for tok in re.findall(r"[A-Za-z0-9]+", cleaned.lower())
            if len(tok) >= 2 and tok not in _FTS_STOPWORDS
        ]
        if tokens:
            deduped = list(dict.fromkeys(tokens))[:16]
            return func.websearch_to_tsquery("english", " OR ".join(deduped))
    return func.plainto_tsquery("english", cleaned)


class SearchResult(BaseModel):
    """Shared retrieval result returned across vector, keyword, hybrid, and reranked search."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    filename: str | None = None
    page_no: int | None
    score: float
    rank: int
    source: RetrievalMode
    heading: str | None = None
    department: str
    access_level: str
    content: str
    vector_rank: int | None = None
    vector_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


def allowed_access_levels_for_role(role: str) -> tuple[str, ...]:
    """Map an authenticated user role to permitted document access levels."""
    normalized = role.strip().lower()
    if normalized in {str(UserRole.ADMIN), str(UserRole.HR)}:
        return ("public", "internal", "hr-restricted")
    if normalized in {str(UserRole.SUPPORT_AGENT), str(UserRole.EMPLOYEE)}:
        return ("public", "internal")
    # Fail closed to public-only if an unexpected role string is encountered.
    return ("public",)


def build_retrieval_metadata(results: list[SearchResult]) -> dict[str, Any]:
    """Extract per-source ranks and scores for JSONB retrieval_logs telemetry."""
    per_source: dict[str, dict[str, Any]] = {}
    for item in results:
        per_source[str(item.chunk_id)] = {
            "rank": item.rank,
            "score": item.score,
            "vector_rank": item.vector_rank,
            "vector_score": item.vector_score,
            "keyword_rank": item.keyword_rank,
            "keyword_score": item.keyword_score,
            "rrf_score": item.rrf_score,
            "rerank_score": item.rerank_score,
        }
    return {"result_count": len(results), "per_source": per_source}


def _log_retrieval(
    db: Session,
    *,
    user_id: uuid.UUID | None,
    query: str,
    mode: RetrievalMode,
    results: list[SearchResult],
    latency_ms: float,
) -> None:
    """Persist search telemetry in retrieval_logs."""
    db.add(
        RetrievalLog(
            user_id=user_id,
            query=redact_pii(query),
            retrieval_mode=mode,
            retrieved_chunk_ids=[str(item.chunk_id) for item in results],
            scores={str(item.chunk_id): item.score for item in results},
            latency_ms=round(latency_ms, 2),
            unauthorized_attempts=0,
            metadata_=build_retrieval_metadata(results),
        )
    )
    db.commit()


def vector_search(
    db: Session,
    *,
    query: str,
    user_role: str,
    user_id: uuid.UUID | None = None,
    top_k: int = 5,
    department: str | None = None,
    log_to_db: bool = True,
) -> list[SearchResult]:
    """Run ACL-pre-filtered semantic cosine-distance search via pgvector HNSW."""
    start = time.perf_counter()
    query_vector = encode_query(query)
    allowed_levels = allowed_access_levels_for_role(user_role)

    distance_expr = DocumentChunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(DocumentChunk, Document, distance_expr.label("distance"))
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(
            Document.is_active.is_(True),
            Document.access_level.in_(allowed_levels),
            DocumentChunk.embedding.is_not(None),
        )
    )
    if department:
        stmt = stmt.where(Document.department == department.strip().lower())

    rows = db.execute(stmt.order_by(distance_expr.asc()).limit(top_k)).all()
    results = []
    for idx, (chunk, doc, distance) in enumerate(rows, start=1):
        cos_score = round(max(0.0, 1.0 - float(distance)), 6)
        results.append(
            SearchResult(
                chunk_id=chunk.id,
                document_id=doc.id,
                title=doc.title or doc.filename,
                filename=doc.filename,
                page_no=chunk.page_number,
                score=cos_score,
                rank=idx,
                source="vector",
                heading=chunk.heading,
                department=doc.department,
                access_level=doc.access_level,
                content=chunk.content,
                vector_rank=idx,
                vector_score=cos_score,
            )
        )

    if log_to_db:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _log_retrieval(
            db,
            user_id=user_id,
            query=query,
            mode="vector",
            results=results,
            latency_ms=elapsed_ms,
        )
    return results


def keyword_search(
    db: Session,
    *,
    query: str,
    user_role: str,
    user_id: uuid.UUID | None = None,
    top_k: int = 5,
    department: str | None = None,
    fts_mode: FtsQueryMode | None = None,
    log_to_db: bool = True,
) -> list[SearchResult]:
    """Run ACL-pre-filtered PostgreSQL full-text search using ts_rank and GIN index."""
    stripped = query.strip()
    if not stripped:
        raise ValueError("Query must not be empty.")

    resolved_fts_mode: FtsQueryMode = fts_mode or get_settings().fts_query_mode
    start = time.perf_counter()
    allowed_levels = allowed_access_levels_for_role(user_role)
    ts_query = build_tsquery(stripped, fts_mode=resolved_fts_mode)
    rank_expr = func.ts_rank(DocumentChunk.content_tsv, ts_query)

    stmt = (
        select(DocumentChunk, Document, rank_expr.label("fts_score"))
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(
            Document.is_active.is_(True),
            Document.access_level.in_(allowed_levels),
            DocumentChunk.content_tsv.is_not(None),
            DocumentChunk.content_tsv.op("@@")(ts_query),
        )
    )
    if department:
        stmt = stmt.where(Document.department == department.strip().lower())

    rows = db.execute(stmt.order_by(rank_expr.desc()).limit(top_k)).all()
    results = []
    for idx, (chunk, doc, fts_score) in enumerate(rows, start=1):
        kw_score = round(float(fts_score), 6)
        results.append(
            SearchResult(
                chunk_id=chunk.id,
                document_id=doc.id,
                title=doc.title or doc.filename,
                filename=doc.filename,
                page_no=chunk.page_number,
                score=kw_score,
                rank=idx,
                source="keyword",
                heading=chunk.heading,
                department=doc.department,
                access_level=doc.access_level,
                content=chunk.content,
                keyword_rank=idx,
                keyword_score=kw_score,
            )
        )

    if log_to_db:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _log_retrieval(
            db,
            user_id=user_id,
            query=query,
            mode="keyword",
            results=results,
            latency_ms=elapsed_ms,
        )
    return results
