"""Tests for Phase 2: Alembic migrations, 11-table schema, seeding, JWT login, and RBAC."""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, select, text

from app.config import get_settings
from app.database.models import User
from app.database.seed import SYNTHETIC_TEST_USERS, seed_users
from app.database.session import get_engine, get_session_factory
from app.main import app
from app.security.dependencies import UserRole
from app.security.jwt import create_access_token, decode_access_token
from app.security.passwords import hash_password, verify_password

EXPECTED_TABLES = {
    "users",
    "documents",
    "document_chunks",
    "conversations",
    "messages",
    "retrieval_logs",
    "support_tickets",
    "ticket_events",
    "approvals",
    "feedback",
    "evaluation_runs",
}


def _alembic_config() -> Config:
    backend_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


@pytest.fixture()
def seeded_db():
    """Ensure migrations are at head and synthetic test users exist."""
    cfg = _alembic_config()
    command.upgrade(cfg, "head")

    engine = get_engine(get_settings().database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        seed_users(db)
        yield db


def test_password_hashing_and_jwt_roundtrip() -> None:
    """Verify Argon2 password hashing and JWT encode/decode validation."""
    hashed = hash_password("SamplePass999!")
    assert hashed.startswith("$argon2")
    assert verify_password("SamplePass999!", hashed) is True
    assert verify_password("WrongPass!", hashed) is False

    settings = get_settings()
    token = create_access_token(subject="user-123", role="employee", settings=settings)
    payload = decode_access_token(token, settings)
    assert payload["sub"] == "user-123"
    assert payload["role"] == "employee"

    with pytest.raises(ValueError):
        decode_access_token(token + "tampered", settings)


def test_alembic_migration_applies_cleanly() -> None:
    """Verify downgrade base + upgrade head creates all 11 tables, vector, tsvector, and ACL columns."""
    cfg = _alembic_config()
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")

    settings = get_settings()
    engine = get_engine(settings.database_url)
    inspector = inspect(engine)

    tables = set(inspector.get_table_names())
    assert EXPECTED_TABLES.issubset(tables)

    document_cols = {col["name"] for col in inspector.get_columns("documents")}
    assert {"department", "access_level", "checksum", "version"}.issubset(document_cols)

    chunk_cols = {col["name"]: col for col in inspector.get_columns("document_chunks")}
    assert "embedding" in chunk_cols
    assert "content_tsv" in chunk_cols

    chunk_indexes = {idx["name"] for idx in inspector.get_indexes("document_chunks")}
    assert "ix_document_chunks_embedding_hnsw" in chunk_indexes
    assert "ix_document_chunks_content_tsv_gin" in chunk_indexes

    with engine.connect() as conn:
        dim_type = conn.execute(
            text(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON a.attrelid = c.oid "
                "WHERE c.relname = 'document_chunks' AND a.attname = 'embedding'"
            )
        ).scalar()
    assert dim_type == f"vector({settings.embedding_dimension})"


def test_seed_users_idempotent(seeded_db) -> None:
    """Calling seed_users twice keeps one row per synthetic test email across all 4 roles."""
    seed_users(seeded_db)
    emails = [spec.email for spec in SYNTHETIC_TEST_USERS]
    rows = seeded_db.scalars(select(User).where(User.email.in_(emails))).all()
    assert len(rows) == 4
    assert {row.role for row in rows} == {
        UserRole.EMPLOYEE,
        UserRole.SUPPORT_AGENT,
        UserRole.HR,
        UserRole.ADMIN,
    }


def test_login_success_and_me(seeded_db) -> None:
    """Valid login returns JWT token and allows access to GET /api/auth/me."""
    client = TestClient(app)
    spec = SYNTHETIC_TEST_USERS[0]

    login_resp = client.post(
        "/api/auth/login",
        json={"email": spec.email, "password": spec.password},
    )
    assert login_resp.status_code == 200
    body = login_resp.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == spec.email
    assert body["user"]["role"] == str(spec.role)
    assert "hashed_password" not in body["user"]

    me_resp = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert me_resp.status_code == 200
    assert me_resp.json()["email"] == spec.email


def test_login_failure_invalid_credentials(seeded_db) -> None:
    """Wrong password or unknown email returns 401 Unauthorized."""
    client = TestClient(app)
    spec = SYNTHETIC_TEST_USERS[0]

    bad_pw = client.post(
        "/api/auth/login",
        json={"email": spec.email, "password": "WrongPassword123!"},
    )
    assert bad_pw.status_code == 401

    unknown_user = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "AnyPassword123!"},
    )
    assert unknown_user.status_code == 401


def test_protected_routes_return_401_without_valid_token(seeded_db) -> None:
    """Protected routes reject missing or malformed Bearer tokens with 401."""
    client = TestClient(app)

    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/auth/admin-only").status_code == 401
    assert (
        client.get(
            "/api/auth/me",
            headers={"Authorization": "Bearer invalid.jwt.token"},
        ).status_code
        == 401
    )


def test_admin_route_returns_403_for_wrong_role_and_200_for_admin(seeded_db) -> None:
    """Non-admin roles receive 403 Forbidden on admin route; admin receives 200 OK."""
    client = TestClient(app)

    for spec in SYNTHETIC_TEST_USERS:
        login_resp = client.post(
            "/api/auth/login",
            json={"email": spec.email, "password": spec.password},
        )
        assert login_resp.status_code == 200
        token = login_resp.json()["access_token"]

        admin_resp = client.get(
            "/api/auth/admin-only",
            headers={"Authorization": f"Bearer {token}"},
        )
        if spec.role == UserRole.ADMIN:
            assert admin_resp.status_code == 200
            assert admin_resp.json()["role"] == "admin"
        else:
            assert admin_resp.status_code == 403
