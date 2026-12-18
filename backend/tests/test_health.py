"""Tests for /api/health, configuration parsing, and PostgreSQL + pgvector connectivity."""

from fastapi.testclient import TestClient
from sqlalchemy import text

from app.api import health as health_module
from app.config import Settings, get_settings
from app.database.session import DatabaseHealth, check_database_connection, get_engine
from app.main import app


def test_settings_cors_origins_parsing() -> None:
    """Comma-separated CORS origins should parse into stripped URLs."""
    settings = Settings(cors_origins="http://localhost:5173, http://localhost:3000 ")
    assert settings.cors_origins_list == [
        "http://localhost:5173",
        "http://localhost:3000",
    ]


def test_health_endpoint_ok(monkeypatch) -> None:
    """GET /api/health returns 200 when database and pgvector are healthy."""
    monkeypatch.setattr(
        health_module,
        "check_database_connection",
        lambda _engine: DatabaseHealth(
            connected=True,
            pgvector_enabled=True,
            detail="PostgreSQL reachable with pgvector enabled",
        ),
    )

    client = TestClient(app)
    response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["pgvector_enabled"] is True


def test_health_endpoint_degraded_when_db_down(monkeypatch) -> None:
    """GET /api/health returns 503 degraded status when database is unreachable."""
    monkeypatch.setattr(
        health_module,
        "check_database_connection",
        lambda _engine: DatabaseHealth(
            connected=False,
            pgvector_enabled=False,
            detail="Database unreachable (OperationalError)",
        ),
    )

    client = TestClient(app)
    response = client.get("/api/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"] == "disconnected"
    assert body["pgvector_enabled"] is False


def test_postgres_pgvector_connection_live() -> None:
    """Verify real PostgreSQL connectivity and pgvector extension via DATABASE_URL."""
    settings = get_settings()
    engine = get_engine(settings.database_url)
    db_health = check_database_connection(engine)

    assert db_health.connected is True, f"Expected live PostgreSQL DB: {db_health.detail}"
    assert db_health.pgvector_enabled is True, "Expected pgvector extension to be enabled"

    with engine.connect() as conn:
        vector_echo = conn.execute(text("SELECT '[1,2,3]'::vector::text")).scalar()
    assert vector_echo == "[1,2,3]"
