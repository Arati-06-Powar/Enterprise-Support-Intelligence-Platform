"""Database engine helpers and connectivity verification."""

import logging
from dataclasses import dataclass
from functools import lru_cache

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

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
