"""Tests for Phase 11 backend UI additions: /api/feedback, /api/conversations, /api/admin/metrics & /experiments."""

import json
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import get_settings
from app.database.models import Conversation, Document, Feedback, RetrievalLog
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents
from app.ingestion.service import ingest_document
from app.llm.base import ChatMessage
from app.llm.factory import get_llm_client
from app.llm.fake import FakeLLM
from app.main import app
from app.retrieval import indexer as indexer_module
from app.retrieval import reranker as reranker_module
from app.retrieval.embeddings import normalize_vector
from app.security.rate_limit import rate_limiter

REPO_ROOT = Path(__file__).resolve().parents[2]


def _alembic_config() -> Config:
    backend_root = REPO_ROOT / "backend"
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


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


class _FakeCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, doc in pairs:
            q_words = {w.strip(".,!?;:") for w in query.lower().split() if len(w) > 2}
            d_words = {w.strip(".,!?;:") for w in doc.lower().split() if len(w) > 2}
            scores.append(float(len(q_words & d_words)))
        return scores


def _login_token(client: TestClient, email: str) -> str:
    spec = next(u for u in SYNTHETIC_TEST_USERS if u.email == email)
    resp = client.post(
        "/api/auth/login",
        json={"email": spec.email, "password": spec.password},
    )
    assert resp.status_code == 200
    return resp.json()["access_token"]


@pytest.fixture()
def ui_api_db(monkeypatch):
    """Migrated + seeded Postgres DB with fast mocked embeddings and FakeLLM."""
    monkeypatch.setattr(indexer_module, "encode_texts", _fake_hash_encode)
    monkeypatch.setattr(
        "app.retrieval.search.encode_query",
        lambda query, **_kw: _fake_hash_encode([query])[0],
    )
    monkeypatch.setattr(
        reranker_module,
        "get_reranker_model",
        lambda _model_name=None: _FakeCrossEncoder(),
    )
    rate_limiter.clear_all()

    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db
        for fb in db.scalars(select(Feedback)).all():
            db.delete(fb)
        for rl in db.scalars(select(RetrievalLog)).all():
            db.delete(rl)
        for conv in db.scalars(select(Conversation)).all():
            db.delete(conv)
        for doc in db.scalars(select(Document)).all():
            db.delete(doc)
        db.commit()
    rate_limiter.clear_all()
    app.dependency_overrides.clear()


def test_conversations_list_and_feedback_endpoints(ui_api_db, tmp_path: Path) -> None:
    """Verify owner-scoped GET /api/conversations and POST /api/feedback."""
    paths = generate_sample_documents(output_dir=tmp_path)
    spec_by_name = {spec.filename: spec for spec in SYNTHETIC_SAMPLE_DOCS}
    for p in paths:
        spec = spec_by_name[p.name]
        ingest_document(
            ui_api_db,
            filename=p.name,
            content=p.read_bytes(),
            department=spec.department,
            access_level=spec.access_level,
            title=spec.title,
        )

    def _responder(msgs: list[ChatMessage]) -> str:
        if "support request router" in msgs[0].content.lower():
            return json.dumps({"intent": "knowledge_question", "reason": "policy"})
        return "Corporate SSO passwords require 14 characters [1]."

    app.dependency_overrides[get_llm_client] = lambda: FakeLLM(responder=_responder)
    client = TestClient(app)
    emp_token = _login_token(client, "employee@example.com")
    hr_token = _login_token(client, "hr@example.com")
    admin_token = _login_token(client, "admin@example.com")

    assert client.get("/api/conversations").status_code == 401
    assert client.post("/api/feedback", json={"rating": 1}).status_code == 401

    chat_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message": "What is the minimum corporate password length?"},
    )
    assert chat_resp.status_code == 200
    msg_id = chat_resp.json()["message_id"]
    conv_id = chat_resp.json()["conversation_id"]

    # Owner sees their conversation in list; HR user sees empty list
    emp_convs = client.get(
        "/api/conversations",
        headers={"Authorization": f"Bearer {emp_token}"},
    )
    assert emp_convs.status_code == 200
    assert any(c["id"] == conv_id and c["message_count"] >= 2 for c in emp_convs.json())

    hr_convs = client.get(
        "/api/conversations",
        headers={"Authorization": f"Bearer {hr_token}"},
    )
    assert hr_convs.status_code == 200
    assert all(c["id"] != conv_id for c in hr_convs.json())

    # Feedback validation: requires target, blocks rating another user's message
    bad_fb = client.post(
        "/api/feedback",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"rating": 1},
    )
    assert bad_fb.status_code == 422

    forbidden_fb = client.post(
        "/api/feedback",
        headers={"Authorization": f"Bearer {hr_token}"},
        json={"message_id": msg_id, "rating": -1},
    )
    assert forbidden_fb.status_code == 403

    ok_fb = client.post(
        "/api/feedback",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message_id": msg_id, "rating": 1, "comment": "Helpful"},
    )
    assert ok_fb.status_code == 201
    assert ok_fb.json()["rating"] == 1

    # Admin metrics & saved experiments endpoints
    metrics_resp = client.get(
        "/api/admin/metrics",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert metrics_resp.status_code == 200
    sc = metrics_resp.json()["system_counts"]
    assert sc["total_chats"] >= 1
    assert sc["feedback_positive"] >= 1
    assert sc["feedback_positive_ratio"] == 1.0

    assert client.get("/api/admin/experiments").status_code == 401
    assert (
        client.get("/api/admin/experiments", headers={"Authorization": f"Bearer {emp_token}"}).status_code
        == 403
    )
    exp_resp = client.get(
        "/api/admin/experiments",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert exp_resp.status_code == 200
    exp_body = exp_resp.json()
    assert len(exp_body["retrieval_modes"]) >= 1
    assert exp_body["selected_config"] is not None
