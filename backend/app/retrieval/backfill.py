"""CLI script to backfill embeddings and tsvector values for existing chunks."""

from app.config import get_settings
from app.database.session import get_engine, get_session_factory
from app.retrieval.indexer import index_document_chunks


def main() -> None:
    """Backfill embeddings and tsvector columns for all pending/changed chunks."""
    settings = get_settings()
    engine = get_engine(settings.database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        stats = index_document_chunks(db)
        print(
            "Backfill complete: "
            f"embedded={stats.embedded_count}, "
            f"tsv_updated={stats.tsv_updated_count}, "
            f"skipped_unchanged={stats.skipped_unchanged_count}"
        )


if __name__ == "__main__":
    main()
