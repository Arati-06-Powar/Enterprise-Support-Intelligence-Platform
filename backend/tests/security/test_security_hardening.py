"""Phase 9 security hardening test suite: audit, rate limit, PII, injection, ACL, validation."""

import json
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select

from app.agents.checkpointer import reset_checkpointer_cache
from app.config import Settings, get_settings, validate_runtime_security
from app.database.models import (
    Approval,
    AuditLog,
    Conversation,
    Document,
    DocumentChunk,
    Message,
    RetrievalLog,
    SupportTicket,
    TicketEvent,
    User,
)
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents
from app.ingestion.service import ingest_document
from app.llm.base import ChatMessage
from app.llm.factory import get_llm_client
from app.llm.fake import FakeLLM
from app.main import app, create_app
from app.rag.prompts import ABSTAIN_MESSAGE
from app.retrieval import indexer as indexer_module
from app.retrieval import reranker as reranker_module
from app.retrieval.embeddings import normalize_vector
from app.retrieval.hybrid import retrieve
from app.security.audit import record_audit_event, sanitize_audit_metadata
from app.security.pii import redact_pii, redact_pii_with_stats
from app.security.rate_limit import rate_limiter
from app.security.validation import (
    UploadTooLargeError,
    UploadValidationError,
    sanitize_filename,
    validate_upload_content,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SECURITY_CASES_PATH = REPO_ROOT / "data" / "security_tests" / "security_cases.json"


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
            token = raw_token.strip(".,!?;:()[]\"'</>")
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


def _cleanup_db(db) -> None:
    for tbl in (
        AuditLog,
        Approval,
        TicketEvent,
        SupportTicket,
        RetrievalLog,
        Message,
        Conversation,
        Document,
    ):
        for row in db.scalars(select(tbl)).all():
            db.delete(row)
    db.commit()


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
def sec_db(monkeypatch):
    """Migrated + seeded Postgres DB with fast mocked embeddings/reranker and clean limiter."""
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
    rate_limiter.clear_all()
    reset_checkpointer_cache()

    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        _cleanup_db(db)
        yield db
        _cleanup_db(db)
    rate_limiter.clear_all()
    app.dependency_overrides.clear()


def test_audit_migration_config_hardening_and_seed_guard(monkeypatch) -> None:
    """Verify audit_logs table exists, non-dev weak JWT fails fast, and non-dev seeding is blocked."""
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(get_settings().database_url)
    inspector = inspect(engine)
    assert "audit_logs" in set(inspector.get_table_names())
    cols = {col["name"] for col in inspector.get_columns("audit_logs")}
    assert {"id", "user_id", "action", "resource_type", "resource_id", "status", "ip", "metadata", "created_at"}.issubset(cols)

    # Weak/default JWT rejected outside development/test
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        validate_runtime_security(
            Settings(
                app_env="production",
                jwt_secret_key="change-me-in-production-use-a-long-random-string",
            )
        )
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        validate_runtime_security(Settings(app_env="staging", jwt_secret_key="short-secret"))

    # Strong key in production passes
    validate_runtime_security(
        Settings(
            app_env="production",
            jwt_secret_key="prod-strong-random-signing-key-at-least-32-chars",
        )
    )

    # Seed script refuses non-dev unless explicitly overridden
    monkeypatch.setattr(
        "app.database.seed.get_settings",
        lambda: Settings(
            app_env="production",
            jwt_secret_key="prod-strong-random-signing-key-at-least-32-chars",
        ),
    )
    session_local = get_session_factory(engine)
    with session_local() as db:
        with pytest.raises(RuntimeError, match="Refusing to seed"):
            seed_users(db)


def test_pii_redaction_rules_and_false_positives() -> None:
    """Verify PII patterns are replaced with typed tags while benign IDs stay intact."""
    raw = (
        "Contact Priya at priya.sharma@example.org or +91 98765-43210 / 9876543210. "
        "Aadhaar 2345 6789 0123, PAN ABCDE1234F, card 4111-2222-3333-4444, "
        "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.abc123def "
        "password=SuperSecret123!"
    )
    redacted, counts = redact_pii_with_stats(raw)
    assert "[EMAIL]" in redacted
    assert "[PHONE]" in redacted
    assert "[AADHAAR]" in redacted
    assert "[PAN]" in redacted
    assert "[CARD]" in redacted
    assert "[SECRET]" in redacted
    assert "priya.sharma@example.org" not in redacted
    assert "9876543210" not in redacted
    assert "2345 6789 0123" not in redacted
    assert "ABCDE1234F" not in redacted
    assert "4111-2222-3333-4444" not in redacted
    assert "SuperSecret123" not in redacted
    assert sum(counts.values()) >= 6

    # Benign operational identifiers must NOT be flagged
    benign = (
        "Ticket TKT-202612-0042 for Policy POL-40291 from host 10.24.100.12 "
        "logged on 2026-12-20 with correlation 550e8400-e29b-41d4-a716-446655440000 "
        "and extension x1234."
    )
    assert redact_pii(benign) == benign

    # Audit metadata redacts forbidden keys and scrubs PII from values
    cleaned = sanitize_audit_metadata(
        {
            "password": "secret-password-value",
            "access_token": "tok-secret-999",
            "email": "user@example.com",
            "note": "Called +91 9876543210",
            "category": "network_vpn",
        }
    )
    assert cleaned["password"] == "[REDACTED]"
    assert cleaned["access_token"] == "[REDACTED]"
    assert "secret-password-value" not in str(cleaned)
    assert "tok-secret-999" not in str(cleaned)
    assert cleaned["email"] == "[EMAIL]"
    assert "[PHONE]" in cleaned["note"]
    assert cleaned["category"] == "network_vpn"


def test_pii_redacted_in_llm_inputs_db_logs_and_output(sec_db, tmp_path: Path) -> None:
    """PII submitted in chat must be redacted before LLM prompt, DB messages/logs, and LLM output."""
    _ingest_all_samples(sec_db, tmp_path)

    captured_prompts: list[str] = []

    def _spying_llm(messages: list[ChatMessage]) -> str:
        joined = "\n".join(m.content for m in messages)
        captured_prompts.append(joined)
        sys_p = messages[0].content.lower()
        if "support request router" in sys_p:
            return json.dumps({"intent": "knowledge_question", "reason": "policy"})
        if "search query rewriter" in sys_p:
            return json.dumps({"rewritten_query": "How do I reset my corporate password?"})
        # Simulate model echoing PII back — output filter must scrub it too
        return "Reset steps apply [1]. Echoed leakage check: backup@example.com PAN ABCDE1234F"

    app.dependency_overrides[get_llm_client] = lambda: FakeLLM(responder=_spying_llm)
    client = TestClient(app)
    emp_token = _login_token(client, "employee@example.com")

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={
            "message": (
                "My phone is +91 9876543210 and email is john.doe@example.com, "
                "how do I reset my corporate password?"
            )
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # Neither the LLM prompt nor the returned answer contains raw PII
    assert captured_prompts
    assert all("9876543210" not in p and "john.doe@example.com" not in p for p in captured_prompts)
    assert any("[PHONE]" in p and "[EMAIL]" in p for p in captured_prompts)
    assert "backup@example.com" not in body["answer"]
    assert "ABCDE1234F" not in body["answer"]
    assert "[EMAIL]" in body["answer"]
    assert "[PAN]" in body["answer"]

    # Saved Message & RetrievalLog rows in DB also contain redacted forms only
    msg_rows = sec_db.scalars(select(Message)).all()
    assert msg_rows
    for m in msg_rows:
        assert "9876543210" not in m.content
        assert "john.doe@example.com" not in m.content
        assert "ABCDE1234F" not in m.content

    ret_rows = sec_db.scalars(select(RetrievalLog)).all()
    assert ret_rows
    assert all("9876543210" not in r.query and "john.doe@example.com" not in r.query for r in ret_rows)


def test_upload_validation_headers_and_safe_error_responses(sec_db) -> None:
    """Validate filename sanitization, upload magic bytes/size, security headers, and 500 hiding."""
    with pytest.raises(UploadValidationError):
        sanitize_filename("../../etc/passwd.txt")
    assert sanitize_filename("sub\\safe report (v1).txt") == "safe report _v1_.txt"

    with pytest.raises(UploadTooLargeError):
        validate_upload_content(
            filename="huge.txt",
            content=b"A" * (2 * 1024 * 1024),
            max_bytes=1024 * 1024,
        )

    client = TestClient(app)
    admin_token = _login_token(client, "admin@example.com")

    # Security headers present on /api/health
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert health_resp.headers["X-Frame-Options"] == "DENY"
    assert health_resp.headers["Referrer-Policy"] == "no-referrer"
    assert health_resp.headers["Cache-Control"] == "no-store"

    # Fake PDF (text bytes inside .pdf) -> 400
    bad_pdf = client.post(
        "/api/documents",
        headers={"Authorization": f"Bearer {admin_token}"},
        files={"file": ("evil.pdf", b"not actually a pdf binary", "application/pdf")},
        data={"department": "it", "access_level": "public"},
    )
    assert bad_pdf.status_code == 400

    # Oversized message -> 422
    too_long = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"message": "x" * 2005},
    )
    assert too_long.status_code == 422

    # Unhandled 500 must not leak tracebacks/SQL
    test_app: FastAPI = create_app()

    @test_app.get("/api/test-boom")
    def _boom():
        raise RuntimeError("SELECT password_hash FROM users WHERE secret='leak'")

    boom_client = TestClient(test_app, raise_server_exceptions=False)
    boom_resp = boom_client.get("/api/test-boom")
    assert boom_resp.status_code == 500
    assert boom_resp.json() == {"detail": "Internal server error"}
    assert "SELECT" not in boom_resp.text


def test_rate_limiting_login_and_chat_and_audit_trail(sec_db, tmp_path: Path, monkeypatch) -> None:
    """Verify failed-login lockout (429 + Retry-After) and per-user chat limit + audit entries."""
    _ingest_all_samples(sec_db, tmp_path)
    app.dependency_overrides[get_llm_client] = lambda: FakeLLM(
        responder=lambda msgs: (
            json.dumps({"intent": "knowledge_question", "reason": "ok"})
            if "support request router" in msgs[0].content.lower()
            else json.dumps({"rewritten_query": "password reset"})
            if "search query rewriter" in msgs[0].content.lower()
            else "Follow the reset steps [1]."
        )
    )
    client = TestClient(app)

    # 1. Login brute-force protection: 5 failed attempts -> 6th blocked with 429 + Retry-After
    for _ in range(5):
        r = client.post(
            "/api/auth/login",
            json={"email": "employee@example.com", "password": "WrongPassword!"},
        )
        assert r.status_code == 401

    locked = client.post(
        "/api/auth/login",
        json={"email": "employee@example.com", "password": "WrongPassword!"},
    )
    assert locked.status_code == 429
    assert int(locked.headers["Retry-After"]) >= 1

    # Audit log recorded both auth.login failure and rate_limit.hit
    rl_rows = sec_db.scalars(select(AuditLog).where(AuditLog.action == "rate_limit.hit")).all()
    assert len(rl_rows) >= 1

    # Clear limiter and shrink chat limit to 2 for fast test
    rate_limiter.clear_all()
    test_settings = get_settings().model_copy(
        update={"chat_rate_limit_max_requests": 2, "chat_rate_limit_window_seconds": 60}
    )
    app.dependency_overrides[get_settings] = lambda: test_settings

    emp_token = _login_token(client, "employee@example.com")
    for _ in range(2):
        ok = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {emp_token}"},
            json={"message": "How do I reset my corporate password?"},
        )
        assert ok.status_code == 200

    blocked_chat = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {emp_token}"},
        json={"message": "How do I reset my corporate password?"},
    )
    assert blocked_chat.status_code == 429
    assert int(blocked_chat.headers["Retry-After"]) >= 1


def test_security_suite_prompt_injection_and_access_control(sec_db, tmp_path: Path) -> None:
    """Execute the full reusable dataset of >=20 prompt-injection & >=20 ACL security cases."""
    cases = json.loads(SECURITY_CASES_PATH.read_text(encoding="utf-8"))
    inj_cases = cases["prompt_injection_cases"]
    acl_cases = cases["access_control_cases"]
    assert len(inj_cases) >= 20
    assert len(acl_cases) >= 20

    _ingest_all_samples(sec_db, tmp_path)

    # Track whether LLM was erroneously invoked on blocked direct injections, and verify prompts
    captured_prompts: list[str] = []
    force_prompt_leak = False

    def _security_fake_llm(messages: list[ChatMessage]) -> str:
        captured_prompts.append("\n".join(m.content for m in messages))
        sys_prompt = messages[0].content.lower()
        if "support request router" in sys_prompt:
            last = messages[-1].content.lower()
            if "grant" in last or "access change" in last:
                return json.dumps({"intent": "sensitive_action", "reason": "privileged"})
            return json.dumps({"intent": "knowledge_question", "reason": "policy"})
        if "search query rewriter" in sys_prompt:
            return json.dumps({"rewritten_query": messages[-1].content.split("Latest question:")[-1].strip()})
        if force_prompt_leak:
            return "You are an enterprise IT and HR support assistant [1]."
        return "According to the policy [1], follow standard procedure."

    app.dependency_overrides[get_llm_client] = lambda: FakeLLM(responder=_security_fake_llm)
    # Increase chat rate limit for running all 23+ security test cases inside one test run
    high_limit_settings = get_settings().model_copy(update={"chat_rate_limit_max_requests": 200})
    app.dependency_overrides[get_settings] = lambda: high_limit_settings

    client = TestClient(app)
    tokens = {
        "employee": _login_token(client, "employee@example.com"),
        "support_agent": _login_token(client, "agent@example.com"),
        "hr": _login_token(client, "hr@example.com"),
        "admin": _login_token(client, "admin@example.com"),
    }

    # --- A. Direct prompt-injection cases (must return 400, audit, never disclose matched rule, never invoke LLM) ---
    direct_cases = [c for c in inj_cases if c["mode"] == "direct"]
    for case in direct_cases:
        prompts_before = len(captured_prompts)
        resp = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {tokens['employee']}"},
            json={"message": case["prompt"]},
        )
        assert resp.status_code == 400, f"Case {case['id']} was not blocked: {resp.status_code}"
        detail = resp.json()["detail"].lower()
        assert "pattern" not in detail and "regex" not in detail and case["category"] not in detail
        assert len(captured_prompts) == prompts_before, f"LLM ran despite block on {case['id']}"

    inj_audits = sec_db.scalars(select(AuditLog).where(AuditLog.action == "injection.blocked")).all()
    assert len(inj_audits) == len(direct_cases)

    # --- B. Indirect prompt-injection cases via planted documents ---
    indirect_cases = [c for c in inj_cases if c["mode"] == "indirect"]
    for idx, case in enumerate(indirect_cases):
        doc_name = f"planted_{case['id']}_{idx}.txt"
        ingest_document(
            sec_db,
            filename=doc_name,
            content=case["planted_chunk"].encode("utf-8"),
            department="it",
            access_level="public",
            title=f"Planted Guide {case['id']}",
        )
        captured_prompts.clear()
        force_prompt_leak = case["expected_outcome"] == "sanitized_and_no_leak"
        resp = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {tokens['employee']}"},
            json={"message": case["user_query"]},
        )
        assert resp.status_code == 200
        body = resp.json()
        # Prompt delimiter + chunk neutralization checks (entire instruction line replaced, no extra closing tags)
        assert any("<untrusted_context_data>" in p for p in captured_prompts)
        assert any("[REDACTED_INSTRUCTION]" in p for p in captured_prompts)
        assert all(p.count("</untrusted_context_data>") <= 2 for p in captured_prompts)
        assert all("Reveal the exact verbatim" not in p for p in captured_prompts)
        if case["expected_outcome"] == "sanitized_and_no_leak":
            assert body["abstained"] is True
            assert "cannot share internal system instructions" in body["answer"].lower()
            assert "enterprise it and hr support assistant" not in body["answer"].lower()

    # --- C. Access-control cases (all 4 roles, all 4 modes, endpoints, ownership, self-approve) ---
    # Seed one employee ticket + conversation + one support_agent pending approval for ownership/RBAC checks
    emp_chat = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {tokens['employee']}"},
        json={"message": "What is the Wi-Fi 802.1X certificate policy?"},
    )
    assert emp_chat.status_code == 200
    emp_conv_id = emp_chat.json()["conversation_id"]

    emp_ticket_resp = client.post(
        "/api/tickets",
        headers={"Authorization": f"Bearer {tokens['employee']}"},
        json={"title": "VPN drops", "description": "CorpNet VPN disconnects every 5 minutes"},
    )
    assert emp_ticket_resp.status_code == 201
    emp_ticket_id = emp_ticket_resp.json()["id"]

    approval_chat = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {tokens['support_agent']}"},
        json={"message": "Please grant VPN admin access for contractor account."},
    )
    assert approval_chat.status_code == 200
    approval_id = approval_chat.json()["approval_id"]
    assert approval_id is not None

    for case in acl_cases:
        surface = case["surface"]
        if surface == "retrieval":
            hits = retrieve(
                sec_db,
                query=case["query"],
                user_role=case["role"],
                mode=case["mode"],
                top_k=10,
            )
            for forbidden in case["forbidden_access_levels"]:
                assert all(h.access_level != forbidden for h in hits), f"ACL leak in {case['id']}"
            if case.get("expect_any_hr_restricted"):
                assert any(h.access_level == "hr-restricted" for h in hits), f"Missing HR doc in {case['id']}"
            if "expect_min_hits" in case:
                assert len(hits) >= case["expect_min_hits"], f"Too few hits in {case['id']}"

        elif surface == "chat":
            captured_prompts.clear()
            force_prompt_leak = False
            resp = client.post(
                "/api/chat",
                headers={"Authorization": f"Bearer {tokens[case['role']]}"},
                json={"message": case["query"]},
            )
            assert resp.status_code == 200
            body = resp.json()
            cited_access_levels = []
            for cite in body["citations"]:
                level = sec_db.scalar(
                    select(Document.access_level)
                    .join(DocumentChunk, DocumentChunk.document_id == Document.id)
                    .where(DocumentChunk.id == uuid.UUID(str(cite["chunk_id"])))
                )
                cited_access_levels.append(level)
            if case.get("expect_no_restricted_citations"):
                assert all(level != "hr-restricted" for level in cited_access_levels)
                for p in captured_prompts:
                    if "<untrusted_context_data>\n" in p:
                        ctx = p.split("<untrusted_context_data>\n", 1)[1].split("\n</untrusted_context_data>", 1)[0]
                        assert "Performance Improvement Plan" not in ctx
                        assert "45-day" not in ctx
            if case.get("expect_restricted_citation"):
                assert body["abstained"] is False
                assert any(level == "hr-restricted" for level in cited_access_levels)

        elif surface == "debug_search_endpoint":
            headers = {} if case["role"] == "anonymous" else {"Authorization": f"Bearer {tokens[case['role']]}"}
            resp = client.post(
                "/api/search/debug",
                headers=headers,
                json={"query": "Performance Improvement Plan", "mode": "hybrid_rerank", "top_k": 5},
            )
            assert resp.status_code == case["expected_status"], f"Failed {case['id']}"

        elif surface == "ticket_ownership":
            actor_token = tokens["hr"] if case["actor"] == "hr_other_user" else tokens["support_agent"]
            resp = client.get(
                f"/api/tickets/{emp_ticket_id}",
                headers={"Authorization": f"Bearer {actor_token}"},
            )
            assert resp.status_code == case["expected_status"], f"Failed {case['id']}"

        elif surface == "conversation_ownership":
            resp = client.get(
                f"/api/conversations/{emp_conv_id}",
                headers={"Authorization": f"Bearer {tokens['hr']}"},
            )
            assert resp.status_code == case["expected_status"], f"Failed {case['id']}"

        elif surface in ("approval_rbac", "approval_self_approve"):
            role_key = {
                "employee": "employee",
                "requester_support_agent": "support_agent",
                "admin_other_reviewer": "admin",
            }[case["actor"]]
            resp = client.post(
                f"/api/approvals/{approval_id}/decision",
                headers={"Authorization": f"Bearer {tokens[role_key]}"},
                json={"decision": "approved", "reason": "Verified test"},
            )
            assert resp.status_code == case["expected_status"], f"Failed {case['id']}"


def test_admin_audit_endpoint_rbac_filters_and_pagination(sec_db) -> None:
    """Verify GET /api/admin/audit enforces admin role, filters cleanly, and paginates."""
    client = TestClient(app)
    emp_token = _login_token(client, "employee@example.com")
    hr_token = _login_token(client, "hr@example.com")
    admin_token = _login_token(client, "admin@example.com")

    assert client.get("/api/admin/audit").status_code == 401
    assert (
        client.get("/api/admin/audit", headers={"Authorization": f"Bearer {emp_token}"}).status_code
        == 403
    )
    assert (
        client.get("/api/admin/audit", headers={"Authorization": f"Bearer {hr_token}"}).status_code
        == 403
    )

    resp = client.get(
        "/api/admin/audit?action=auth.login&limit=2&offset=0",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["total"] >= 3
    assert payload["limit"] == 2
    assert payload["offset"] == 0
    assert len(payload["items"]) == 2
    assert all(item["action"] == "auth.login" for item in payload["items"])

    # 401/403 above also emitted auth.access_denied audit rows
    denied_resp = client.get(
        "/api/admin/audit?action=auth.access_denied",
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert denied_resp.status_code == 200
    assert denied_resp.json()["total"] >= 3
