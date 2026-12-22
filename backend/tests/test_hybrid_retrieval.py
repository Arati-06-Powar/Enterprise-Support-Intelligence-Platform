"""Tests for Phase 6: RRF math, dedup, hybrid, cross-encoder reranking, ACL, and abstention."""

import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import Settings, get_settings
from app.database.models import Document, RetrievalLog
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents
from app.ingestion.service import ingest_document
from app.main import app
from app.rag.service import should_abstain
from app.retrieval import indexer as indexer_module
from app.retrieval import reranker as reranker_module
from app.retrieval.embeddings import normalize_vector
from app.retrieval.hybrid import hybrid_rerank_search, hybrid_search, reciprocal_rank_fusion, retrieve
from app.retrieval.reranker import rerank_results
from app.retrieval.search import SearchResult


def _alembic_config() -> Config:
    backend_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


def _make_result(
    chunk_id: uuid.UUID,
    *,
    rank: int,
    score: float,
    source: str,
    content: str = "sample content",
    access_level: str = "public",
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        document_id=uuid.uuid4(),
        title="Sample Doc",
        filename="sample.txt",
        page_no=1,
        score=score,
        rank=rank,
        source=source,  # type: ignore[arg-type]
        department="it",
        access_level=access_level,
        content=content,
        vector_rank=rank if source == "vector" else None,
        vector_score=score if source == "vector" else None,
        keyword_rank=rank if source == "keyword" else None,
        keyword_score=score if source == "keyword" else None,
    )


def _fake_hash_encode(texts: list[str], **_kwargs) -> list[list[float]]:
    dim = get_settings().embedding_dimension
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        for raw_token in text.lower().split():
            token = raw_token.strip(".,!?;:()[]\"'")
            if not token:
                continue
            bucket = sum((i + 1) * ord(ch) for i, ch in enumerate(token)) % dim
            vec[bucket] += 1.0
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
def hybrid_db(monkeypatch):
    """Migrated + seeded Postgres session with mocked embedder for fast hybrid tests."""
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


def test_rrf_math_and_dedup_on_handmade_example() -> None:
    """Verify exact RRF formula 1/(k+rank), deduplication by chunk_id, and per-source ranks."""
    c1 = uuid.uuid4()  # vector rank 2, keyword rank 1 -> 1/62 + 1/61
    c2 = uuid.uuid4()  # vector rank 1 only -> 1/61
    c3 = uuid.uuid4()  # keyword rank 2 only -> 1/62

    vec_hits = [
        _make_result(c2, rank=1, score=0.91, source="vector"),
        _make_result(c1, rank=2, score=0.84, source="vector"),
    ]
    kw_hits = [
        _make_result(c1, rank=1, score=0.45, source="keyword"),
        _make_result(c3, rank=2, score=0.30, source="keyword"),
    ]

    fused = reciprocal_rank_fusion(vec_hits, kw_hits, rrf_k=60)
    assert len(fused) == 3  # Deduplicated: c1 appears once
    assert fused[0].chunk_id == c1
    assert fused[0].source == "hybrid"
    assert fused[0].vector_rank == 2
    assert fused[0].keyword_rank == 1
    assert fused[0].rrf_score == round((1 / 62) + (1 / 61), 6)
    assert fused[1].chunk_id == c2
    assert fused[1].rrf_score == round(1 / 61, 6)
    assert fused[2].chunk_id == c3
    assert fused[2].rrf_score == round(1 / 62, 6)


def test_reranker_reorders_and_caps_at_top_n(monkeypatch) -> None:
    """CrossEncoder reranker scores at most top-N candidates and reorders descending."""
    seen_pairs: list[tuple[str, str]] = []

    class FakeCrossEncoder:
        def predict(self, pairs):
            seen_pairs.extend(pairs)
            # Assign highest logit to the chunk mentioning "FIDO2 hardware key"
            return [5.5 if "FIDO2 hardware key" in doc else -1.2 for _, doc in pairs]

    monkeypatch.setattr(reranker_module, "get_reranker_model", lambda _m=None: FakeCrossEncoder())

    c_low_rrf = _make_result(
        uuid.uuid4(), rank=1, score=0.032, source="hybrid", content="General overview text."
    )
    c_target = _make_result(
        uuid.uuid4(),
        rank=2,
        score=0.025,
        source="hybrid",
        content="Reset password using your FIDO2 hardware key at identity.example.com.",
    )
    c_ignored = _make_result(
        uuid.uuid4(), rank=3, score=0.010, source="hybrid", content="Third candidate."
    )

    reranked = rerank_results(
        "FIDO2 reset",
        [c_low_rrf, c_target, c_ignored],
        top_k=2,
        rerank_top_n=2,
    )
    assert len(seen_pairs) == 2  # Strictly capped at rerank_top_n=2
    assert len(reranked) == 2
    assert reranked[0].chunk_id == c_target.chunk_id
    assert reranked[0].rank == 1
    assert reranked[0].source == "hybrid_rerank"
    assert reranked[0].rerank_score == 5.5
    assert reranked[1].chunk_id == c_low_rrf.chunk_id


def test_mode_aware_abstention_handles_rrf_and_rerank_scores() -> None:
    """RRF scores (~0.03) must NOT be compared against rag_min_score=0.25."""
    settings = Settings(rag_min_score=0.25, rerank_min_score=-4.0, keyword_min_score=0.001)

    good_hybrid = [
        SearchResult(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            title="Policy",
            filename="policy.pdf",
            page_no=1,
            score=0.0325,  # Typical RRF score (< 0.25!)
            rrf_score=0.0325,
            vector_score=0.72,
            keyword_score=0.18,
            rank=1,
            source="hybrid",
            department="it",
            access_level="public",
            content="Reset password at identity.example.com",
        )
    ]
    abstain_hybrid, conf_hybrid = should_abstain(good_hybrid, mode="hybrid", settings=settings)
    assert abstain_hybrid is False
    assert conf_hybrid == 0.72

    weak_hybrid = [
        good_hybrid[0].model_copy(update={"vector_score": 0.10, "keyword_score": None})
    ]
    abstain_weak, _ = should_abstain(weak_hybrid, mode="hybrid", settings=settings)
    assert abstain_weak is True

    bad_rerank = [
        good_hybrid[0].model_copy(update={"source": "hybrid_rerank", "rerank_score": -9.5, "score": -9.5})
    ]
    abstain_rerank, _ = should_abstain(bad_rerank, mode="hybrid_rerank", settings=settings)
    assert abstain_rerank is True


def test_hybrid_finds_exact_and_paraphrased_and_enforces_acl_in_all_modes(
    tmp_path: Path, hybrid_db, monkeypatch
) -> None:
    """All 4 modes enforce ACL before ranking; reranker never sees hr-restricted chunks for employees."""
    _ingest_all_samples(hybrid_db, tmp_path)

    reranker_seen_access_levels: list[str] = []

    class InspectingCrossEncoder:
        def predict(self, pairs):
            return [2.0 - (idx * 0.1) for idx, _ in enumerate(pairs)]

    original_rerank = reranker_module.rerank_results

    def _spy_rerank(query, candidates, **kwargs):
        reranker_seen_access_levels.extend(c.access_level for c in candidates)
        return original_rerank(query, candidates, **kwargs)

    monkeypatch.setattr(reranker_module, "get_reranker_model", lambda _m=None: InspectingCrossEncoder())
    monkeypatch.setattr("app.retrieval.hybrid.rerank_results", _spy_rerank)

    # 1. Exact code query
    exact_hits = hybrid_search(
        hybrid_db,
        query="802.1X EAP-TLS CorpNet-Secure",
        user_role="employee",
        top_k=3,
    )
    assert len(exact_hits) >= 1
    assert any("wifi_and_vpn_troubleshooting" in (h.filename or "") for h in exact_hits)

    # 2. Paraphrased / natural query
    para_hits = hybrid_rerank_search(
        hybrid_db,
        query="home office ergonomic chair stipend allowance",
        user_role="employee",
        top_k=3,
    )
    assert len(para_hits) >= 1
    assert any("remote_work_and_wfh_policy" in (h.filename or "") for h in para_hits)

    # 3. ACL isolation across ALL 4 modes for employee, plus verifying reranker never sees restricted chunks
    reranker_seen_access_levels.clear()
    for mode in ("vector", "keyword", "hybrid", "hybrid_rerank"):
        emp_hits = retrieve(
            hybrid_db,
            query="45-day Performance Improvement Plan April review cycle",
            user_role="employee",
            mode=mode,
            top_k=10,
        )
        assert all(hit.access_level != "hr-restricted" for hit in emp_hits)

    # Prove reranker never even received an hr-restricted candidate for employee
    assert "hr-restricted" not in reranker_seen_access_levels

    # HR user CAN retrieve hr-restricted via hybrid_rerank
    hr_hits = retrieve(
        hybrid_db,
        query="45-day Performance Improvement Plan",
        user_role="hr",
        mode="hybrid_rerank",
        top_k=5,
    )
    assert any(hit.access_level == "hr-restricted" for hit in hr_hits)

    # /api/search/debug is restricted to admin only (403 for employee/hr, 200 for admin)
    client = TestClient(app)
    emp_token = _login_token(client, "employee@example.com")
    hr_token = _login_token(client, "hr@example.com")
    admin_token = _login_token(client, "admin@example.com")

    assert (
        client.post(
            "/api/search/debug",
            headers={"Authorization": f"Bearer {emp_token}"},
            json={"query": "45-day Performance Improvement Plan", "mode": "hybrid_rerank", "top_k": 5},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/search/debug",
            headers={"Authorization": f"Bearer {hr_token}"},
            json={"query": "45-day Performance Improvement Plan", "mode": "hybrid_rerank", "top_k": 5},
        ).status_code
        == 403
    )
    admin_resp = client.post(
        "/api/search/debug",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"query": "45-day Performance Improvement Plan", "mode": "hybrid_rerank", "top_k": 5},
    )
    assert admin_resp.status_code == 200
    assert admin_resp.json()["mode"] == "hybrid_rerank"
    assert any(item["access_level"] == "hr-restricted" for item in admin_resp.json()["results"])


def test_real_cross_encoder_hybrid_rerank_integration(tmp_path: Path) -> None:
    """Slow integration test using real all-MiniLM-L6-v2 + real ms-marco-MiniLM-L-6-v2."""
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)

    with session_local() as db:
        try:
            seed_users(db)
            _ingest_all_samples(db, tmp_path)

            hits = retrieve(
                db,
                query="What happens if I enter the wrong password 5 times?",
                user_role="employee",
                mode="hybrid_rerank",
                top_k=3,
            )
            assert len(hits) >= 1
            assert hits[0].source == "hybrid_rerank"
            assert hits[0].rerank_score is not None
            assert "15 minutes" in hits[0].content or "Password" in hits[0].title
            assert all(h.access_level != "hr-restricted" for h in hits)
        finally:
            for log in db.scalars(select(RetrievalLog)).all():
                db.delete(log)
            for doc in db.scalars(select(Document)).all():
                db.delete(doc)
            db.commit()
