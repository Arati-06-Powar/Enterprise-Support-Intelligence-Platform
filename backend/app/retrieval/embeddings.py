"""Singleton sentence-transformers embedding service with normalization and content hashing."""

import hashlib
import math
import threading
from typing import TYPE_CHECKING

from app.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, "SentenceTransformer"] = {}


def compute_content_hash(content: str) -> str:
    """Return SHA-256 hex digest of chunk text to skip unchanged re-embeddings."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def normalize_vector(vector: list[float]) -> list[float]:
    """L2-normalize a vector so cosine similarity equals dot product."""
    norm = math.sqrt(sum(val * val for val in vector))
    if norm <= 0.0:
        return [0.0 for _ in vector]
    return [float(val / norm) for val in vector]


def get_embedding_model(model_name: str | None = None) -> "SentenceTransformer":
    """Lazily load and cache the SentenceTransformer model as a thread-safe singleton."""
    resolved_name = model_name or get_settings().embedding_model
    with _MODEL_LOCK:
        if resolved_name not in _MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            _MODEL_CACHE[resolved_name] = SentenceTransformer(resolved_name)
        return _MODEL_CACHE[resolved_name]


def encode_texts(
    texts: list[str],
    *,
    batch_size: int | None = None,
    model_name: str | None = None,
    expected_dim: int | None = None,
) -> list[list[float]]:
    """Batch-encode texts into L2-normalized vectors matching configured dimension."""
    if not texts:
        return []

    settings = get_settings()
    resolved_batch_size = batch_size or settings.embedding_batch_size
    resolved_dim = expected_dim or settings.embedding_dimension
    model = get_embedding_model(model_name or settings.embedding_model)

    raw_embeddings = model.encode(
        texts,
        batch_size=resolved_batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    vectors: list[list[float]] = []
    for row in raw_embeddings:
        vec = normalize_vector([float(x) for x in row.tolist()])
        if len(vec) != resolved_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {resolved_dim}, got {len(vec)}"
            )
        vectors.append(vec)
    return vectors


def encode_query(
    query: str,
    *,
    model_name: str | None = None,
    expected_dim: int | None = None,
) -> list[float]:
    """Encode a single search query into a normalized embedding vector."""
    stripped = query.strip()
    if not stripped:
        raise ValueError("Query must not be empty.")
    return encode_texts([stripped], model_name=model_name, expected_dim=expected_dim)[0]
