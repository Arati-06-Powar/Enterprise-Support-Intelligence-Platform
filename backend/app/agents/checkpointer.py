"""PostgreSQL-backed LangGraph checkpointer for persistent human-in-the-loop state."""

import threading

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from app.config import get_settings

_POOL_LOCK = threading.Lock()
_POOL: ConnectionPool | None = None
_SAVER: PostgresSaver | None = None


def to_psycopg_conninfo(sqlalchemy_url: str) -> str:
    """Convert SQLAlchemy 'postgresql+psycopg://' URL to plain 'postgresql://' conninfo."""
    return sqlalchemy_url.replace("postgresql+psycopg://", "postgresql://", 1)


def get_postgres_checkpointer(database_url: str | None = None) -> PostgresSaver:
    """Lazily initialize and cache a PostgresSaver backed by psycopg_pool."""
    global _POOL, _SAVER
    with _POOL_LOCK:
        if _SAVER is None:
            conninfo = to_psycopg_conninfo(database_url or get_settings().database_url)
            _POOL = ConnectionPool(
                conninfo=conninfo,
                min_size=1,
                max_size=5,
                kwargs={"autocommit": True, "prepare_threshold": 0, "connect_timeout": 5},
                open=True,
            )
            saver = PostgresSaver(_POOL)
            saver.setup()
            _SAVER = saver
        return _SAVER


def reset_checkpointer_cache() -> None:
    """Close and clear cached pool/checkpointer (used in restart-simulation tests)."""
    global _POOL, _SAVER
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.close()
        _POOL = None
        _SAVER = None
