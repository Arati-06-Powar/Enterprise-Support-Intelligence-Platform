"""Hybrid search combining vector + keyword via RRF and optional cross-encoder rerank."""

import time
import uuid

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.retrieval.reranker import rerank_results
from app.retrieval.search import (
    FtsQueryMode,
    RetrievalMode,
    SearchResult,
    _log_retrieval,
    keyword_search,
    vector_search,
)


def reciprocal_rank_fusion(
    vector_results: list[SearchResult],
    keyword_results: list[SearchResult],
    *,
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[SearchResult]:
    """Merge vector and keyword rankings using Reciprocal Rank Fusion (1 / (k + rank)).

    Deduplicates by chunk_id and retains per-source ranks and scores for debugging.
    """
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")

    merged: dict[uuid.UUID, dict[str, object]] = {}

    for item in vector_results:
        entry = merged.setdefault(
            item.chunk_id,
            {
                "base": item,
                "rrf": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "keyword_rank": None,
                "keyword_score": None,
            },
        )
        entry["rrf"] = float(entry["rrf"]) + (1.0 / (rrf_k + item.rank))
        entry["vector_rank"] = item.rank
        entry["vector_score"] = item.vector_score if item.vector_score is not None else item.score

    for item in keyword_results:
        entry = merged.setdefault(
            item.chunk_id,
            {
                "base": item,
                "rrf": 0.0,
                "vector_rank": None,
                "vector_score": None,
                "keyword_rank": None,
                "keyword_score": None,
            },
        )
        entry["rrf"] = float(entry["rrf"]) + (1.0 / (rrf_k + item.rank))
        entry["keyword_rank"] = item.rank
        entry["keyword_score"] = (
            item.keyword_score if item.keyword_score is not None else item.score
        )

    fused: list[SearchResult] = []
    for entry in merged.values():
        base: SearchResult = entry["base"]  # type: ignore[assignment]
        rrf_val = round(float(entry["rrf"]), 6)
        fused.append(
            base.model_copy(
                update={
                    "score": rrf_val,
                    "rrf_score": rrf_val,
                    "source": "hybrid",
                    "vector_rank": entry["vector_rank"],
                    "vector_score": entry["vector_score"],
                    "keyword_rank": entry["keyword_rank"],
                    "keyword_score": entry["keyword_score"],
                    "rerank_score": None,
                }
            )
        )

    def _sort_key(item: SearchResult) -> tuple[float, int, float, str]:
        best_rank = min(
            item.vector_rank if item.vector_rank is not None else 10**9,
            item.keyword_rank if item.keyword_rank is not None else 10**9,
        )
        tie_sim = item.vector_score if item.vector_score is not None else (item.keyword_score or 0.0)
        return (-item.score, best_rank, -tie_sim, str(item.chunk_id))

    fused.sort(key=_sort_key)
    if top_k is not None:
        fused = fused[:top_k]

    return [item.model_copy(update={"rank": idx}) for idx, item in enumerate(fused, start=1)]


def hybrid_search(
    db: Session,
    *,
    query: str,
    user_role: str,
    user_id: uuid.UUID | None = None,
    top_k: int = 5,
    candidate_k: int | None = None,
    rrf_k: int | None = None,
    department: str | None = None,
    fts_mode: FtsQueryMode | None = None,
    log_to_db: bool = True,
) -> list[SearchResult]:
    """Run ACL-filtered vector + keyword search and fuse rankings with RRF."""
    settings = get_settings()
    resolved_candidate_k = max(top_k, candidate_k or settings.hybrid_candidate_k)
    resolved_rrf_k = settings.rrf_k if rrf_k is None else rrf_k

    start = time.perf_counter()
    vec_hits = vector_search(
        db,
        query=query,
        user_role=user_role,
        user_id=user_id,
        top_k=resolved_candidate_k,
        department=department,
        log_to_db=False,
    )
    kw_hits = keyword_search(
        db,
        query=query,
        user_role=user_role,
        user_id=user_id,
        top_k=resolved_candidate_k,
        department=department,
        fts_mode=fts_mode,
        log_to_db=False,
    )
    fused = reciprocal_rank_fusion(
        vec_hits,
        kw_hits,
        rrf_k=resolved_rrf_k,
        top_k=top_k,
    )

    if log_to_db:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _log_retrieval(
            db,
            user_id=user_id,
            query=query,
            mode="hybrid",
            results=fused,
            latency_ms=elapsed_ms,
        )
    return fused


def hybrid_rerank_search(
    db: Session,
    *,
    query: str,
    user_role: str,
    user_id: uuid.UUID | None = None,
    top_k: int = 5,
    candidate_k: int | None = None,
    rerank_top_n: int | None = None,
    rrf_k: int | None = None,
    reranker_model: str | None = None,
    department: str | None = None,
    fts_mode: FtsQueryMode | None = None,
    log_to_db: bool = True,
) -> list[SearchResult]:
    """Fuse ACL-filtered vector + keyword candidates via RRF, then cross-encoder rerank."""
    settings = get_settings()
    resolved_rerank_n = max(top_k, rerank_top_n or settings.rerank_top_n)
    resolved_candidate_k = max(
        resolved_rerank_n, candidate_k or settings.hybrid_candidate_k
    )

    start = time.perf_counter()
    fused_candidates = hybrid_search(
        db,
        query=query,
        user_role=user_role,
        user_id=user_id,
        top_k=resolved_rerank_n,
        candidate_k=resolved_candidate_k,
        rrf_k=rrf_k,
        department=department,
        fts_mode=fts_mode,
        log_to_db=False,
    )
    reranked = rerank_results(
        query,
        fused_candidates,
        top_k=top_k,
        rerank_top_n=resolved_rerank_n,
        model_name=reranker_model or settings.reranker_model,
    )

    if log_to_db:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _log_retrieval(
            db,
            user_id=user_id,
            query=query,
            mode="hybrid_rerank",
            results=reranked,
            latency_ms=elapsed_ms,
        )
    return reranked


def retrieve(
    db: Session,
    *,
    query: str,
    user_role: str,
    mode: RetrievalMode | None = None,
    user_id: uuid.UUID | None = None,
    top_k: int | None = None,
    department: str | None = None,
    fts_mode: FtsQueryMode | None = None,
    settings: Settings | None = None,
    log_to_db: bool = True,
) -> list[SearchResult]:
    """Unified retrieval entrypoint supporting vector, keyword, hybrid, and hybrid_rerank."""
    cfg = settings or get_settings()
    resolved_mode: RetrievalMode = mode or cfg.retrieval_mode
    resolved_top_k = top_k or cfg.rag_top_k
    resolved_fts = fts_mode or cfg.fts_query_mode

    if resolved_mode == "vector":
        return vector_search(
            db,
            query=query,
            user_role=user_role,
            user_id=user_id,
            top_k=resolved_top_k,
            department=department,
            log_to_db=log_to_db,
        )
    if resolved_mode == "keyword":
        return keyword_search(
            db,
            query=query,
            user_role=user_role,
            user_id=user_id,
            top_k=resolved_top_k,
            department=department,
            fts_mode=resolved_fts,
            log_to_db=log_to_db,
        )
    if resolved_mode == "hybrid":
        return hybrid_search(
            db,
            query=query,
            user_role=user_role,
            user_id=user_id,
            top_k=resolved_top_k,
            candidate_k=cfg.hybrid_candidate_k,
            rrf_k=cfg.rrf_k,
            department=department,
            fts_mode=resolved_fts,
            log_to_db=log_to_db,
        )
    if resolved_mode == "hybrid_rerank":
        return hybrid_rerank_search(
            db,
            query=query,
            user_role=user_role,
            user_id=user_id,
            top_k=resolved_top_k,
            candidate_k=cfg.hybrid_candidate_k,
            rerank_top_n=cfg.rerank_top_n,
            rrf_k=cfg.rrf_k,
            reranker_model=cfg.reranker_model,
            department=department,
            fts_mode=resolved_fts,
            log_to_db=log_to_db,
        )
    raise ValueError(f"Unsupported retrieval mode '{resolved_mode}'")
