"""Tests for Phase 8: synthetic ticket dataset, splits, ML classifier, fallback, and API."""

import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy import select

from app.agents.checkpointer import reset_checkpointer_cache
from app.config import Settings, get_settings
from app.database.models import Conversation, RetrievalLog, SupportTicket
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.llm.base import ChatMessage
from app.llm.factory import get_llm_client
from app.llm.fake import FakeLLM
from app.main import app
from app.ml.estimators import build_tfidf_union
from app.ml.generate_dataset import generate_ticket_dataset
from app.ml.interface import TicketClassifierInterface
from app.ml.ml_classifier import MLTicketClassifier, clear_ml_artifact_cache
from app.ml.preprocessing import CATEGORIES, CATEGORY_TO_TEAM, PRIORITIES, clean_ticket_text
from app.ml.stub_classifier import StubTicketClassifier, get_ticket_classifier


def _alembic_config() -> Config:
    backend_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


def _login_token(client: TestClient, email: str) -> str:
    spec = next(u for u in SYNTHETIC_TEST_USERS if u.email == email)
    resp = client.post(
        "/api/auth/login",
        json={"email": spec.email, "password": spec.password},
    )
    assert resp.status_code == 200
    return resp.json()["access_token"]


@pytest.fixture()
def ml_db():
    """Migrated + seeded Postgres DB with clean ticket teardown."""
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db
        for row in db.scalars(select(SupportTicket)).all():
            db.delete(row)
        for row in db.scalars(select(RetrievalLog)).all():
            db.delete(row)
        for row in db.scalars(select(Conversation)).all():
            db.delete(row)
        db.commit()
    app.dependency_overrides.clear()
    clear_ml_artifact_cache()
    reset_checkpointer_cache()


def test_dataset_schema_size_and_no_split_leakage(tmp_path: Path) -> None:
    """Dataset generator outputs 1,400 rows with expected columns and zero leakage across splits."""
    import sys

    exp_dir = Path(__file__).resolve().parents[2] / "experiments" / "classification"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))
    from train_ticket_models import load_and_split_dataset

    csv_path = generate_ticket_dataset(output_path=tmp_path / "tickets.csv", num_rows=1400, seed=42)
    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        assert reader.fieldnames == ["text", "category", "priority", "team"]
        rows = list(reader)

    assert len(rows) == 1400
    assert {r["category"] for r in rows} == set(CATEGORIES)
    assert {r["priority"] for r in rows} == set(PRIORITIES)

    train_d, val_d, test_d = load_and_split_dataset(csv_path, seed=42)
    assert len(train_d["text"]) == 980
    assert len(val_d["text"]) == 210
    assert len(test_d["text"]) == 210

    train_set = {clean_ticket_text(t) for t in train_d["text"]}
    val_set = {clean_ticket_text(t) for t in val_d["text"]}
    test_set = {clean_ticket_text(t) for t in test_d["text"]}
    assert len(train_set & val_set) == 0
    assert len(train_set & test_set) == 0
    assert len(val_set & test_set) == 0


def test_preprocessing_and_tfidf_shapes() -> None:
    """Text preprocessing and word+char TF-IDF produce expected feature matrix shapes."""
    assert clean_ticket_text("  VPN   Error 802.1X\nURGENT!! ") == "vpn error 802.1x urgent!!"

    texts = [
        "vpn disconnecting on windows",
        "forgot sso password reset",
        "laptop battery overheating",
        "outlook email not syncing",
    ] * 2
    labels = ["network_vpn", "password_access", "hardware", "email"] * 2
    pipe = Pipeline(
        [
            ("features", build_tfidf_union()),
            ("clf", LogisticRegression(max_iter=200)),
        ]
    )
    pipe.fit(texts, labels)
    probs = pipe.predict_proba(["vpn certificate error", "need password reset"])
    assert probs.shape == (2, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_ml_classifier_interface_and_confidence_fallback() -> None:
    """MLTicketClassifier implements interface and routes low-confidence to human review."""

    class DummyProbModel:
        def __init__(self, classes: list[str], probs: list[float]) -> None:
            self.classes_ = np.array(classes)
            self._probs = np.array([probs])

        def predict_proba(self, _texts):
            return self._probs

    settings = Settings(
        classifier_confidence_threshold=0.60,
        classifier_triage_team="service_desk_triage",
    )

    high_conf_clf = MLTicketClassifier(
        settings=settings,
        category_model=DummyProbModel(["network_vpn", "email"], [0.85, 0.15]),
        priority_model=DummyProbModel(["low", "high"], [0.20, 0.80]),
        metadata={"model_version": "v1", "category_model": {"algorithm": "logistic_regression"}},
    )
    assert isinstance(high_conf_clf, TicketClassifierInterface)
    pred_hi = high_conf_clf.predict("VPN down")
    assert pred_hi.category == "network_vpn"
    assert pred_hi.priority == "high"
    assert pred_hi.assigned_team == CATEGORY_TO_TEAM["network_vpn"]
    assert pred_hi.confidence == 0.8
    assert pred_hi.needs_human_review is False
    assert pred_hi.model_version == "v1"

    low_conf_clf = MLTicketClassifier(
        settings=settings,
        category_model=DummyProbModel(["network_vpn", "email"], [0.51, 0.49]),
        priority_model=DummyProbModel(["low", "high"], [0.25, 0.75]),
        metadata={"model_version": "v1", "category_model": {"algorithm": "logistic_regression"}},
    )
    pred_lo = low_conf_clf.predict("something broken")
    assert pred_lo.confidence == 0.51
    assert pred_lo.needs_human_review is True
    assert pred_lo.assigned_team == "service_desk_triage"

    stub = get_ticket_classifier(Settings(classifier_backend="stub"))
    assert isinstance(stub, StubTicketClassifier)


def test_fast_smoke_train_tiny_sample_roundtrip(tmp_path: Path) -> None:
    """Smoke-train tiny pipelines, save joblib artifacts, and load via MLTicketClassifier."""
    texts = [
        "vpn disconnecting every 5 minutes",
        "corpnet wifi certificate error",
        "forgot sso password locked out",
        "need mfa token reset urgently",
        "laptop battery overheating",
        "external monitor flickering on dock",
        "outlook not syncing emails",
        "calendar invite bouncing 550 error",
    ] * 3
    cats = [
        "network_vpn",
        "network_vpn",
        "password_access",
        "password_access",
        "hardware",
        "hardware",
        "email",
        "email",
    ] * 3
    pris = ["high", "medium", "high", "critical", "medium", "low", "medium", "low"] * 3

    cat_pipe = Pipeline([("features", build_tfidf_union()), ("clf", LogisticRegression(max_iter=300))])
    pri_pipe = Pipeline([("features", build_tfidf_union()), ("clf", LogisticRegression(max_iter=300))])
    cat_pipe.fit(texts, cats)
    pri_pipe.fit(texts, pris)

    art_dir = tmp_path / "v_smoke"
    art_dir.mkdir(parents=True)
    joblib.dump(cat_pipe, art_dir / "category_model.joblib")
    joblib.dump(pri_pipe, art_dir / "priority_model.joblib")
    (art_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": "v_smoke",
                "category_to_team": CATEGORY_TO_TEAM,
                "category_model": {"algorithm": "logistic_regression"},
            }
        ),
        encoding="utf-8",
    )

    clf = MLTicketClassifier(
        settings=Settings(
            classifier_backend="ml",
            classifier_artifacts_dir=str(art_dir),
            classifier_confidence_threshold=0.20,
        )
    )
    pred = clf.predict("vpn disconnecting on corpnet wifi")
    assert pred.category == "network_vpn"
    assert pred.model_version == "v_smoke"
    assert pred.classifier_source == "ml_logistic_regression"


def test_classify_endpoint_auth_and_graph_ml_vs_stub(ml_db) -> None:
    """Verify /api/tickets/classify auth (401/200) and LangGraph using ML vs stub backends."""
    client = TestClient(app)

    # 401 without token
    assert client.post("/api/tickets/classify", json={"text": "VPN is down"}).status_code == 401

    emp_token = _login_token(client, "employee@example.com")
    headers = {"Authorization": f"Bearer {emp_token}"}

    # Real trained v1 ML artifacts (produced by train_ticket_models.py)
    resp = client.post(
        "/api/tickets/classify",
        headers=headers,
        json={"text": "CorpVPN keeps disconnecting every 10 minutes urgent blocked"},
    )
    assert resp.status_code == 200
    cls_body = resp.json()
    assert cls_body["category"] == "network_vpn"
    assert cls_body["team"] in {"network_ops", "service_desk_triage"}
    assert 0.0 <= cls_body["confidence"] <= 1.0
    assert cls_body["model_version"] == "v1"
    assert cls_body["classifier_source"].startswith("ml_")

    # Verify LangGraph creates ticket with ML metadata by default, and still works with stub
    def _router_new_ticket(messages: list[ChatMessage]) -> str:
        if "support request router" in messages[0].content.lower():
            return json.dumps({"intent": "new_ticket", "reason": "test"})
        return "Ticket created."

    app.dependency_overrides[get_llm_client] = lambda: FakeLLM(responder=_router_new_ticket)

    # ML backend via graph
    app.dependency_overrides[get_settings] = lambda: Settings(classifier_backend="ml")
    r_ml = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "Please open a ticket: forgot SSO password and locked out"},
    )
    assert r_ml.status_code == 200
    ml_ticket_id = r_ml.json()["ticket_info"]["id"]
    ml_ticket = ml_db.get(SupportTicket, ml_ticket_id)
    assert ml_ticket is not None
    assert ml_ticket.metadata_.get("model_version") == "v1"
    assert str(ml_ticket.metadata_.get("classifier_source", "")).startswith("ml_")

    # Stub backend via graph
    app.dependency_overrides[get_settings] = lambda: Settings(classifier_backend="stub")
    r_stub = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "Please open a ticket: laptop battery overheating"},
    )
    assert r_stub.status_code == 200
    stub_ticket_id = r_stub.json()["ticket_info"]["id"]
    stub_ticket = ml_db.get(SupportTicket, stub_ticket_id)
    assert stub_ticket is not None
    assert stub_ticket.metadata_.get("classifier_source") == "stub_keyword_v1"
