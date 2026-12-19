"""Database engine helpers, FastAPI session dependency, and health checks."""

import logging
from collections.abc import Generator
from dataclasses import dataclass
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatabaseHealth:
    """Structured result of a database health probe."""

    connected: bool
    pgvector_enabled: bool
    detail: str


@lru_cache
def get_engine(database_url: str) -> Engine:
    """Create and cache a SQLAlchemy engine for the given database URL."""
    return create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 3},
    )


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Build a SQLAlchemy sessionmaker bound to the provided engine."""
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session for FastAPI request handlers."""
    settings = get_settings()
    engine = get_engine(settings.database_url)
    session_local = get_session_factory(engine)
    db = session_local()
    try:
        yield db
    finally:
        db.close()


def check_database_connection(engine: Engine) -> DatabaseHealth:
    """Verify PostgreSQL connectivity and whether the pgvector extension is active."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            has_vector = bool(
                conn.execute(
                    text("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector')")
                ).scalar()
            )
        detail = "PostgreSQL reachable" + (
            " with pgvector enabled" if has_vector else " (pgvector extension not installed)"
        )
        return DatabaseHealth(connected=True, pgvector_enabled=has_vector, detail=detail)
    except SQLAlchemyError as exc:
        # Log full error server-side; avoid exposing connection strings in API responses.
        logger.warning("Database health check failed: %s", type(exc).__name__)
        return DatabaseHealth(
            connected=False,
            pgvector_enabled=False,
            detail=f"Database unreachable ({type(exc).__name__})",
        )
