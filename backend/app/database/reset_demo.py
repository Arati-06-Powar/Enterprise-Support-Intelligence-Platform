"""Reset and reseed synthetic demo users and policy documents (development only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from sqlalchemy import delete, select

from app.config import get_settings
from app.database.models import (
    Approval,
    AuditLog,
    Conversation,
    Document,
    DocumentChunk,
    Feedback,
    Message,
    RetrievalLog,
    SupportTicket,
    TicketEvent,
    User,
)
from app.database.seed import seed_users
from app.database.session import get_engine, get_session_factory
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS
from app.ingestion.service import ingest_document


def _resolve_sample_docs_dir() -> Path:
    """Resolve `data/sample_documents` whether run from local repo or Docker `/app`."""
    current = Path(__file__).resolve()
    candidates = [
        current.parents[2] / "data" / "sample_documents",  # Docker (/app/data/...)
        current.parents[3] / "data" / "sample_documents",  # Local (<root>/data/...)
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not locate data/sample_documents. Run from the project root or ensure ./data is mounted."
    )


def reset_and_reseed_demo(*, auto_index: bool = True) -> dict[str, int]:
    """Wipe transactional demo tables, reseed dev users, and ingest synthetic sample docs."""
    settings = get_settings()
    if settings.app_env.strip().lower() not in {"development", "dev", "test"}:
        raise RuntimeError(
            f"Refusing to reset demo data in '{settings.app_env}' environment."
        )

    sample_dir = _resolve_sample_docs_dir()
    engine = get_engine(settings.database_url)
    session_local = get_session_factory(engine)

    with session_local() as db:
        # Clear transactional/content tables in foreign-key-safe order.
        for model in (
            AuditLog,
            Feedback,
            Approval,
            TicketEvent,
            SupportTicket,
            RetrievalLog,
            Message,
            Conversation,
            DocumentChunk,
            Document,
        ):
            db.execute(delete(model))
        db.commit()

        users = seed_users(db)
        admin = db.scalar(select(User).where(User.email == "admin@example.com"))
        uploaded_by = admin.id if admin is not None else None

        docs_ingested = 0
        chunks_created = 0
        for spec in SYNTHETIC_SAMPLE_DOCS:
            file_path = sample_dir / spec.filename
            if not file_path.exists():
                raise FileNotFoundError(f"Missing sample document: {file_path}")
            result = ingest_document(
                db,
                filename=spec.filename,
                content=file_path.read_bytes(),
                department=spec.department,
                access_level=spec.access_level,
                title=spec.title,
                version=1,
                uploaded_by=uploaded_by,
                auto_index=auto_index,
            )
            docs_ingested += 1
            chunks_created += result.chunks_created

    return {
        "users_ensured": len(users),
        "documents_ingested": docs_ingested,
        "chunks_created": chunks_created,
    }


def main() -> None:
    """CLI entrypoint: python -m app.database.reset_demo."""
    parser = argparse.ArgumentParser(
        description="Reset transactional demo tables and re-ingest synthetic sample documents."
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip computing SentenceTransformer embeddings during re-ingestion.",
    )
    args = parser.parse_args()
    summary = reset_and_reseed_demo(auto_index=not args.skip_embeddings)
    print(
        f"Demo reset complete: {summary['users_ensured']} users ensured, "
        f"{summary['documents_ingested']} documents ingested, "
        f"{summary['chunks_created']} chunks created."
    )


if __name__ == "__main__":
    main()
