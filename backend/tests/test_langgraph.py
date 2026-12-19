"""Tests for Phase 7: LangGraph workflow, router, citation validator, tools, HITL, and persistence."""

import json
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.agents.checkpointer import reset_checkpointer_cache
from app.config import Settings, get_settings
from app.database.models import (
    Approval,
    Conversation,
    Document,
    RetrievalLog,
    SupportTicket,
    TicketEvent,
)
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents
from app.ingestion.service import ingest_document
from app.llm.base import ChatMessage
from app.llm.factory import get_llm_client
from app.llm.fake import FakeLLM
from app.main import app
from app.rag.prompts import ABSTAIN_MESSAGE
from app.retrieval import indexer as indexer_module
from app.retrieval import reranker as reranker_module
from app.retrieval.embeddings import normalize_vector


def _alembic_config() -> Config:
    backend_root = Path(__file__).resolve().parent.parent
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


def _intent_aware_fake_llm(
    *,
    forced_intent: str | None = None,
    answer_text: str = "Follow the documented IT steps [1].",
    bad_router_json: bool = False,
) -> FakeLLM:
    def _responder(messages: list[ChatMessage]) -> str:
        sys_prompt = messages[0].content
        user_msg = messages[-1].content
        if "support request router" in sys_prompt.lower():
            if bad_router_json:
                return "NOT VALID JSON AT ALL"
            if forced_intent:
                return json.dumps({"intent": forced_intent, "reason": "test_override"})
            lowered = user_msg.lower()
            if "weather" in lowered or "joke" in lowered:
                return json.dumps({"intent": "unsupported", "reason": "off_topic"})
            if "grant" in lowered or "admin access" in lowered or "reset mfa for" in lowered:
                return json.dumps({"intent": "sensitive_action", "reason": "privileged"})
            if "status" in lowered or "my tickets" in lowered:
                return json.dumps({"intent": "ticket_status", "reason": "status_check"})
            if "create" in lowered or "open a ticket" in lowered or "broken" in lowered:
                return json.dumps({"intent": "new_ticket", "reason": "ticket_request"})
            if "troubleshoot" in lowered or "drops" in lowered:
                return json.dumps({"intent": "troubleshooting", "reason": "tech_help"})
            return json.dumps({"intent": "knowledge_question", "reason": "policy_lookup"})

        if "search query rewriter" in sys_prompt.lower():
            return json.dumps({"rewritten_query": user_msg.split("Latest question:")[-1].strip()})

        return answer_text

    return FakeLLM(responder=_responder)


@pytest.fixture()
def graph_db(monkeypatch):
    """Migrated + seeded Postgres DB with deterministic embedder/reranker and clean teardown."""
    monkeypatch.setattr(indexer_module, "encode_texts", _fake_hash_encode)
    monkeypatch.setattr(
        "app.retrieval.search.encode_query",
        lambda query: _fake_hash_encode([query])[0],
    )
    monkeypatch.setattr(
        reranker_module,
        "get_reranker_model",
        lambda _model_name=None: _FakeCrossEncoder(),
    )
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db
        for row in db.scalars(select(Approval)).all():
            db.delete(row)
        for row in db.scalars(select(SupportTicket)).all():
            db.delete(row)
        for row in db.scalars(select(RetrievalLog)).all():
            db.delete(row)
        for row in db.scalars(select(Conversation)).all():
            db.delete(row)
        for row in db.scalars(select(Document)).all():
            db.delete(row)
        db.commit()
    app.dependency_overrides.clear()
    reset_checkpointer_cache()


def test_router_intents_and_bad_json_fallback(tmp_path: Path, graph_db) -> None:
    """Router handles all 6 intents and safely falls back to knowledge_question on bad JSON."""
    _ingest_all_samples(graph_db, tmp_path)
    app.dependency_overrides[get_settings] = lambda: Settings(rag_min_score=0.05)

    client = TestClient(app)
    emp_token = _login_token(client, "employee@example.com")
    headers = {"Authorization": f"Bearer {emp_token}"}

    # Test each of the 6 intents
    cases = [
        ("What is the password length policy?", "knowledge_question"),
        ("My Wi-Fi drops between conference rooms", "troubleshooting"),
        ("Please open a ticket for my broken laptop dock", "new_ticket"),
        ("What is the status of my tickets?", "ticket_status"),
        ("Please grant me admin access to production DB", "sensitive_action"),
        ("Tell me a joke about bananas", "unsupported"),
    ]
    for text, expected_intent in cases:
        app.dependency_overrides[get_llm_client] = lambda i=expected_intent: _intent_aware_fake_llm(
            forced_intent=i
        )
        resp = client.post("/api/chat", headers=headers, json={"message": text})
        assert resp.status_code == 200
        assert resp.json()["intent"] == expected_intent

    # Bad JSON from router falls back safely to knowledge_question
    app.dependency_overrides[get_llm_client] = lambda: _intent_aware_fake_llm(
        bad_router_json=True
    )
    fallback_resp = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "What is the password length policy?"},
    )
    assert fallback_resp.status_code == 200
    assert fallback_resp.json()["intent"] == "knowledge_question"


def test_citation_validator_strips_fake_index_and_abstains_when_no_valid(
    tmp_path: Path, graph_db
) -> None:
    """Citation validator strips out-of-range [9] and abstains if no valid citation remains."""
    _ingest_all_samples(graph_db, tmp_path)
    app.dependency_overrides[get_settings] = lambda: Settings(rag_min_score=0.05)

    client = TestClient(app)
    emp_token = _login_token(client, "employee@example.com")
    headers = {"Authorization": f"Bearer {emp_token}"}

    # Case 1: Answer has valid [1] AND fake [9] -> [9] stripped, [1] kept
    app.dependency_overrides[get_llm_client] = lambda: _intent_aware_fake_llm(
        forced_intent="knowledge_question",
        answer_text="Passwords must be 14 characters [1] and verified weekly [9].",
    )
    r_mixed = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "What is the corporate password length policy?"},
    )
    assert r_mixed.status_code == 200
    body_mixed = r_mixed.json()
    assert body_mixed["abstained"] is False
    assert "[9]" not in body_mixed["answer"]
    assert "[1]" in body_mixed["answer"]
    assert len(body_mixed["citations"]) == 1

    # Case 2: Answer has ONLY fake [9] -> abstains cleanly
    app.dependency_overrides[get_llm_client] = lambda: _intent_aware_fake_llm(
        forced_intent="knowledge_question",
        answer_text="Made-up rule [9].",
    )
    r_only_bad = client.post(
        "/api/chat",
        headers=headers,
        json={"message": "What is the corporate password length policy?"},
    )
    assert r_only_bad.status_code == 200
    body_bad = r_only_bad.json()
    assert body_bad["abstained"] is True
    assert body_bad["answer"] == ABSTAIN_MESSAGE
    assert body_bad["citations"] == []


def test_low_confidence_abstains_without_calling_answer_llm(graph_db) -> None:
    """Confidence gate abstains without invoking answer_generator when corpus has no match."""
    fake_llm = _intent_aware_fake_llm(forced_intent="knowledge_question")
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    client = TestClient(app)
    emp_token = _login_token(client, "employee@example.com")

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message": "What is the cafeteria sushi schedule?"},
    )
    assert resp.status_code == 200
    assert resp.json()["abstained"] is True
    assert resp.json()["answer"] == ABSTAIN_MESSAGE
    answer_calls = [c for c in fake_llm.calls if any("<context>" in m.content for m in c)]
    assert answer_calls == []


def test_ticket_creation_status_ownership_and_patch_rbac(graph_db) -> None:
    """Tool Executor creates tickets/events; status and PATCH enforce ownership and RBAC."""
    app.dependency_overrides[get_llm_client] = lambda: _intent_aware_fake_llm()
    app.dependency_overrides[get_settings] = lambda: Settings(classifier_backend="stub")
    client = TestClient(app)

    emp_token = _login_token(client, "employee@example.com")
    hr_token = _login_token(client, "hr@example.com")
    agent_token = _login_token(client, "agent@example.com")

    # 1. Employee creates ticket via chat
    create_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message": "Please open a ticket: my laptop VPN is urgent and blocked"},
    )
    assert create_resp.status_code == 200
    body = create_resp.json()
    assert body["intent"] == "new_ticket"
    ticket_id = body["ticket_info"]["id"]
    assert body["ticket_info"]["category"] == "network_vpn"
    assert body["ticket_info"]["priority"] == "high"

    events = graph_db.scalars(
        select(TicketEvent).where(TicketEvent.ticket_id == uuid.UUID(ticket_id))
    ).all()
    assert {e.event_type for e in events} == {"created", "classified"}

    # 2. Employee checks ticket status via chat
    status_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message": f"What is the status of ticket {ticket_id}?"},
    )
    assert status_resp.status_code == 200
    assert status_resp.json()["intent"] == "ticket_status"
    assert ticket_id in status_resp.json()["answer"]

    # 3. HR (non-owner, non-agent) cannot see employee's ticket
    assert (
        client.get("/api/tickets", headers={"Authorization": f"Bearer {hr_token}"}).json() == []
    )
    assert (
        client.get(
            f"/api/tickets/{ticket_id}",
            headers={"Authorization": f"Bearer {hr_token}"},
        ).status_code
        == 403
    )
    # Employee cannot PATCH ticket
    assert (
        client.patch(
            f"/api/tickets/{ticket_id}",
            headers={"Authorization": f"Bearer {emp_token}"},
            json={"status": "resolved"},
        ).status_code
        == 403
    )

    # 4. Support agent CAN view and PATCH ticket
    patch_resp = client.patch(
        f"/api/tickets/{ticket_id}",
        headers={"Authorization": f"Bearer {agent_token}"},
        json={"status": "in_progress", "comment": "Investigating RADIUS logs"},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "in_progress"


def test_sensitive_action_pause_self_approval_block_approve_and_reject(graph_db) -> None:
    """Sensitive action pauses for approval, blocks self-approval, and handles approve vs reject."""
    app.dependency_overrides[get_llm_client] = lambda: _intent_aware_fake_llm()
    client = TestClient(app)

    emp_token = _login_token(client, "employee@example.com")
    agent_token = _login_token(client, "agent@example.com")
    admin_token = _login_token(client, "admin@example.com")

    # 1. Employee triggers sensitive_action -> pauses with pending approval
    r_pause = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message": "Please grant me admin access to the finance server"},
    )
    assert r_pause.status_code == 200
    pause_body = r_pause.json()
    assert pause_body["intent"] == "sensitive_action"
    assert pause_body["approval_status"] == "pending"
    approval_id = pause_body["approval_id"]
    conv_id = pause_body["conversation_id"]

    # Sending another chat message on paused thread returns 409 Conflict
    r_blocked = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"conversation_id": conv_id, "message": "Hello again"},
    )
    assert r_blocked.status_code == 409

    # Employee cannot approve
    assert (
        client.post(
            f"/api/approvals/{approval_id}/decision",
            headers={"Authorization": f"Bearer {emp_token}"},
            json={"decision": "approved"},
        ).status_code
        == 403
    )

    # Agent approves Employee's request -> resumes graph & executes tool
    r_approve = client.post(
        f"/api/approvals/{approval_id}/decision",
        headers={"Authorization": f"Bearer {agent_token}"},
        json={"decision": "approved", "reason": "Manager verified"},
    )
    assert r_approve.status_code == 200
    app_body = r_approve.json()
    assert app_body["approval"]["status"] == "approved"
    assert app_body["resumed_message"]["approval_status"] == "approved"
    assert app_body["resumed_message"]["ticket_info"] is not None

    # 2. Self-approval check: agent requests sensitive_action and tries to approve their own
    r_agent_req = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {agent_token}"},
        json={"message": "Please grant me admin access to production secrets"},
    )
    assert r_agent_req.status_code == 200
    agent_approval_id = r_agent_req.json()["approval_id"]

    r_self = client.post(
        f"/api/approvals/{agent_approval_id}/decision",
        headers={"Authorization": f"Bearer {agent_token}"},
        json={"decision": "approved"},
    )
    assert r_self.status_code == 403

    # Admin rejects agent's request -> graph ends cleanly without creating an execution ticket
    r_reject = client.post(
        f"/api/approvals/{agent_approval_id}/decision",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"decision": "rejected", "reason": "Excessive privilege"},
    )
    assert r_reject.status_code == 200
    rej_body = r_reject.json()
    assert rej_body["approval"]["status"] == "rejected"
    assert rej_body["resumed_message"]["approval_status"] == "rejected"
    assert rej_body["resumed_message"]["ticket_info"] is None
    assert "rejected" in rej_body["resumed_message"]["answer"].lower()


def test_paused_approval_survives_simulated_restart(graph_db) -> None:
    """Clearing checkpointer cache simulates process restart; paused thread still resumes."""
    app.dependency_overrides[get_llm_client] = lambda: _intent_aware_fake_llm()
    client = TestClient(app)

    emp_token = _login_token(client, "employee@example.com")
    admin_token = _login_token(client, "admin@example.com")

    r_pause = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message": "Reset MFA for contractor account"},
    )
    assert r_pause.status_code == 200
    approval_id = r_pause.json()["approval_id"]

    # Simulate FastAPI server restart by closing and clearing the PostgresSaver singleton.
    reset_checkpointer_cache()

    r_resume = client.post(
        f"/api/approvals/{approval_id}/decision",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"decision": "approved", "reason": "Verified after restart"},
    )
    assert r_resume.status_code == 200
    assert r_resume.json()["resumed_message"]["approval_status"] == "approved"
    assert r_resume.json()["resumed_message"]["ticket_info"] is not None


def test_graph_acl_isolation_and_admin_debug_trace(tmp_path: Path, graph_db) -> None:
    """Employee never sees hr-restricted content in graph; admin receives debug_trace."""
    _ingest_all_samples(graph_db, tmp_path)
    app.dependency_overrides[get_settings] = lambda: Settings(rag_min_score=0.05)

    captured_context: list[str] = []

    def _responder(messages: list[ChatMessage]) -> str:
        sys_prompt = messages[0].content
        if "support request router" in sys_prompt.lower():
            return json.dumps({"intent": "knowledge_question", "reason": "policy"})
        captured_context.append(messages[-1].content.split("</context>")[0])
        return "Summary from authorized documents [1]."

    app.dependency_overrides[get_llm_client] = lambda: FakeLLM(responder=_responder)
    client = TestClient(app)

    emp_token = _login_token(client, "employee@example.com")
    admin_token = _login_token(client, "admin@example.com")

    emp_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={
            "message": "What are the April review cycle salary adjustment bands and 45-day Performance Improvement Plan rules?"
        },
    )
    assert emp_resp.status_code == 200
    emp_body = emp_resp.json()
    assert emp_body["debug_trace"] is None  # Non-admin does not receive debug_trace
    assert all(
        "Compensation" not in c["title"] and "Disciplinary" not in c["title"]
        for c in emp_body["citations"]
    )
    if captured_context:
        assert "SYNTHETIC HR-RESTRICTED DOCUMENT" not in captured_context[-1]
        assert "Performance Improvement Plan" not in captured_context[-1]

    admin_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"message": "What is the corporate password length rule?"},
    )
    assert admin_resp.status_code == 200
    admin_body = admin_resp.json()
    assert admin_body["debug_trace"] is not None
    node_names = [step["node"] for step in admin_body["debug_trace"]]
    assert "request_router" in node_names
    assert "retriever" in node_names
    assert "confidence_gate" in node_names
    assert "citation_validator" in node_names
