"""Tests for Phase 4: embeddings, backfill idempotency, vector/FTS search, ACL, and debug API."""

import math
from pathlib import Path

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import get_settings
from app.database.models import Document, DocumentChunk, RetrievalLog
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents
from app.ingestion.service import ingest_document
from app.main import app
from app.retrieval import embeddings as embeddings_module
from app.retrieval import indexer as indexer_module
from app.retrieval.embeddings import encode_texts, get_embedding_model, normalize_vector
from app.retrieval.indexer import index_document_chunks
from app.retrieval.search import keyword_search, vector_search


def _alembic_config() -> Config:
    backend_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


def _fake_hash_encode(texts: list[str], **_kwargs) -> list[list[float]]:
    """Fast deterministic unit vectors using simple keyword buckets for offline tests."""
    dim = get_settings().embedding_dimension
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        lowered = text.lower()
        for idx, token in enumerate(lowered.split()):
            bucket = sum(ord(ch) for ch in token) % dim
            vec[bucket] += 1.0 + (idx % 3) * 0.05
        if sum(vec) == 0.0:
            vec[0] = 1.0
        vectors.append(normalize_vector(vec))
    return vectors


def _login_token(client: TestClient, email: str) -> str:
    spec = next(u for u in SYNTHETIC_TEST_USERS if u.email == email)
    resp = client.post(
        "/api/auth/login",
        json={"email": spec.email, "password": spec.password},
    )
    assert resp.status_code == 200
    return resp.json()["access_token"]


def _ingest_all_samples(db, sample_dir: Path) -> None:
    paths = generate_sample_documents(output_dir=sample_dir)
    spec_by_name = {spec.filename: spec for spec in SYNTHETIC_SAMPLE_DOCS}
    for path in paths:
        spec = spec_by_name[path.name]
        ingest_document(
            db,
            filename=path.name,
            content=path.read_bytes(),
            department=spec.department,
            access_level=spec.access_level,
            title=spec.title,
        )


@pytest.fixture()
def db_session_mocked(monkeypatch):
    """Migrated + seeded Postgres session with fast mocked embedder."""
    monkeypatch.setattr(indexer_module, "encode_texts", _fake_hash_encode)
    monkeypatch.setattr(
        "app.retrieval.search.encode_query",
        lambda query: _fake_hash_encode([query])[0],
    )
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db
        for log in db.scalars(select(RetrievalLog)).all():
            db.delete(log)
        for doc in db.scalars(select(Document)).all():
            db.delete(doc)
        db.commit()


@pytest.fixture()
def db_session_real():
    """Migrated + seeded Postgres session using the real embedding model."""
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db
        for log in db.scalars(select(RetrievalLog)).all():
            db.delete(log)
        for doc in db.scalars(select(Document)).all():
            db.delete(doc)
        db.commit()


def test_embedding_singleton_normalization_and_dim_check(monkeypatch) -> None:
    """Embedding service caches singleton model, L2-normalizes vectors, and checks dimension."""
    load_count = 0

    class FakeModel:
        def __init__(self, name: str) -> None:
            nonlocal load_count
            load_count += 1
            self.name = name

        def encode(self, texts, **_kwargs):
            # Intentionally return unnormalized vectors to verify normalize_vector() enforcement.
            return np.array([[3.0, 4.0] + [0.0] * 382 for _ in texts], dtype=np.float32)

    embeddings_module._MODEL_CACHE.clear()
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", FakeModel)

    m1 = get_embedding_model("fake/model")
    m2 = get_embedding_model("fake/model")
    assert m1 is m2
    assert load_count == 1

    vectors = encode_texts(["hello", "world"], model_name="fake/model", expected_dim=384)
    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    norm = math.sqrt(sum(v * v for v in vectors[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-5)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-5)

    with pytest.raises(ValueError, match="dimension mismatch"):
        encode_texts(["hello"], model_name="fake/model", expected_dim=768)

    embeddings_module._MODEL_CACHE.clear()


def test_backfill_is_idempotent_and_populates_tsvector(db_session_mocked) -> None:
    """Backfill embeds chunks with NULL embedding, sets content_tsv, and skips unchanged chunks."""
    ingest_result = ingest_document(
        db_session_mocked,
        filename="backfill_test.txt",
        content=b"# VPN Setup\n\nConnect using CorpVPN and FIDO2 hardware key.",
        department="it",
        access_level="public",
        auto_index=False,
    )

    chunk_before = db_session_mocked.scalar(
        select(DocumentChunk).where(DocumentChunk.document_id == ingest_result.document.id)
    )
    assert chunk_before is not None
    assert chunk_before.embedding is None
    assert chunk_before.content_tsv is None

    first_run = index_document_chunks(db_session_mocked)
    assert first_run.embedded_count >= 1
    assert first_run.tsv_updated_count >= 1
    assert first_run.skipped_unchanged_count == 0

    second_run = index_document_chunks(db_session_mocked)
    assert second_run.embedded_count == 0
    assert second_run.tsv_updated_count == 0
    assert second_run.skipped_unchanged_count >= 1


def test_keyword_search_finds_exact_terms_and_logs(tmp_path: Path, db_session_mocked) -> None:
    """PostgreSQL FTS keyword_search finds exact technical terms/codes and logs telemetry."""
    _ingest_all_samples(db_session_mocked, tmp_path)

    results = keyword_search(
        db_session_mocked,
        query="802.1X EAP-TLS CorpNet-Secure",
        user_role="employee",
        top_k=5,
    )
    assert len(results) >= 1
    top = results[0]
    assert top.source == "keyword"
    assert top.rank == 1
    assert top.score > 0.0
    assert top.page_no is not None
    assert "Wi-Fi" in top.title
    assert "802.1X" in top.content

    logs = db_session_mocked.scalars(select(RetrievalLog)).all()
    assert len(logs) >= 1
    assert logs[-1].retrieval_mode == "keyword"


def test_acl_blocks_hr_restricted_before_ranking_in_vector_and_keyword(
    tmp_path: Path, db_session_mocked
) -> None:
    """Employee never receives hr-restricted chunks in vector/keyword/debug; HR & admin do."""
    _ingest_all_samples(db_session_mocked, tmp_path)
    restricted_query = "Performance Improvement Plan April review cycle salary bands"

    for role in ("employee", "support_agent"):
        vec_hits = vector_search(
            db_session_mocked,
            query=restricted_query,
            user_role=role,
            top_k=10,
        )
        kw_hits = keyword_search(
            db_session_mocked,
            query="Performance Improvement Plan",
            user_role=role,
            top_k=10,
        )
        assert all(hit.access_level != "hr-restricted" for hit in vec_hits)
        assert all(hit.access_level != "hr-restricted" for hit in kw_hits)

    for privileged_role in ("hr", "admin"):
        kw_hits = keyword_search(
            db_session_mocked,
            query="Performance Improvement Plan",
            user_role=privileged_role,
            top_k=5,
        )
        assert any(hit.access_level == "hr-restricted" for hit in kw_hits)

    # Verify HTTP debug endpoint behavior: 401 unauth, 403 non-admin, 200 admin
    client = TestClient(app)
    assert (
        client.post("/api/search/debug", json={"query": "Wi-Fi", "mode": "keyword"}).status_code
        == 401
    )

    emp_token = _login_token(client, "employee@example.com")
    emp_resp = client.post(
        "/api/search/debug",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"query": "Performance Improvement Plan", "mode": "keyword", "top_k": 10},
    )
    assert emp_resp.status_code == 403

    hr_token = _login_token(client, "hr@example.com")
    hr_resp = client.post(
        "/api/search/debug",
        headers={"Authorization": f"Bearer {hr_token}"},
        json={"query": "Performance Improvement Plan", "mode": "keyword", "top_k": 5},
    )
    assert hr_resp.status_code == 403

    admin_token = _login_token(client, "admin@example.com")
    admin_resp = client.post(
        "/api/search/debug",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"query": "Performance Improvement Plan", "mode": "keyword", "top_k": 5},
    )
    assert admin_resp.status_code == 200
    assert any(
        item["access_level"] == "hr-restricted" for item in admin_resp.json()["results"]
    )


def test_real_model_vector_search_integration(tmp_path: Path, db_session_real) -> None:
    """Slow integration test: loads real all-MiniLM-L6-v2 and runs semantic vector search."""
    _ingest_all_samples(db_session_real, tmp_path)

    # Confirm real embeddings have configured dimension and unit L2 norm
    sample_chunk = db_session_real.scalar(select(DocumentChunk).limit(1))
    assert sample_chunk is not None and sample_chunk.embedding is not None
    assert len(sample_chunk.embedding) == get_settings().embedding_dimension
    norm = math.sqrt(sum(float(x) ** 2 for x in sample_chunk.embedding))
    assert math.isclose(norm, 1.0, rel_tol=1e-4)

    queries_and_expected_titles = [
        ("forgot my login password and hardware key recovery", "Password"),
        ("working remotely from home ergonomic chair allowance", "Remote Work"),
        ("laptop wireless network certificate error", "Wi-Fi"),
    ]

    for query, expected_title_substr in queries_and_expected_titles:
        hits = vector_search(
            db_session_real,
            query=query,
            user_role="employee",
            top_k=3,
        )
        assert len(hits) >= 1
        assert hits[0].source == "vector"
        assert hits[0].rank == 1
        assert expected_title_substr in hits[0].title
        assert all(hit.access_level != "hr-restricted" for hit in hits)
