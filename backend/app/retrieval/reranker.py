"""Lazy singleton cross-encoder reranker for second-stage retrieval refinement."""

import threading
from typing import TYPE_CHECKING

from app.config import get_settings
from app.retrieval.search import SearchResult

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

_RERANKER_LOCK = threading.Lock()
_RERANKER_CACHE: dict[str, "CrossEncoder"] = {}


def get_reranker_model(model_name: str | None = None) -> "CrossEncoder":
    """Lazily load and cache the CrossEncoder model as a thread-safe singleton."""
    resolved_name = model_name or get_settings().reranker_model
    with _RERANKER_LOCK:
        if resolved_name not in _RERANKER_CACHE:
            from sentence_transformers import CrossEncoder

            _RERANKER_CACHE[resolved_name] = CrossEncoder(resolved_name)
        return _RERANKER_CACHE[resolved_name]


def rerank_results(
    query: str,
    candidates: list[SearchResult],
    *,
    top_k: int = 5,
    rerank_top_n: int = 20,
    model_name: str | None = None,
) -> list[SearchResult]:
    """Score (query, chunk) pairs with a cross-encoder over top-N candidates and return top-K."""
    if not candidates or top_k <= 0:
        return []

    pool = candidates[:rerank_top_n]
    model = get_reranker_model(model_name)
    pairs = [(query, item.content) for item in pool]
    raw_scores = model.predict(pairs)

    reranked: list[SearchResult] = []
    for item, raw_score in zip(pool, raw_scores, strict=True):
        logit = round(float(raw_score), 6)
        reranked.append(
            item.model_copy(
                update={
                    "score": logit,
                    "rerank_score": logit,
                    "source": "hybrid_rerank",
                }
            )
        )

    reranked.sort(key=lambda item: (-item.score, str(item.chunk_id)))
    final = reranked[:top_k]
    return [item.model_copy(update={"rank": idx}) for idx, item in enumerate(final, start=1)]
