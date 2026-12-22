"""Isolated PostgreSQL schema for chunk-size and embedding-model evaluation sweeps.

Never touches production `public.documents` or `public.document_chunks`.
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.ingestion.chunker import chunk_blocks
from app.ingestion.cleaner import clean_text
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents
from app.ingestion.parsers import ParsedBlock, parse_document
from app.retrieval.embeddings import encode_query, encode_texts
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.reranker import rerank_results
from app.retrieval.search import (
    FtsQueryMode,
    RetrievalMode,
    SearchResult,
    allowed_access_levels_for_role,
)

EVAL_SCHEMA = "eval_exp"


class IsolatedEvalCorpus:
    """Ephemeral Postgres index supporting arbitrary chunk size, overlap, and vector dimensions."""

    def __init__(
        self,
        db: Session,
        *,
        dimension: int = 384,
        embedding_model: str | None = None,
        schema: str = EVAL_SCHEMA,
    ) -> None:
        self.db = db
        self.dimension = int(dimension)
        self.embedding_model = embedding_model
        self.schema = schema

    def reset_schema(self) -> None:
        """Drop and recreate the isolated evaluation schema with HNSW + GIN indexes."""
        self.db.execute(text(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE"))
        self.db.execute(text(f"CREATE SCHEMA {self.schema}"))
        self.db.execute(
            text(
                f"""
                CREATE TABLE {self.schema}.documents (
                    id UUID PRIMARY KEY,
                    filename VARCHAR(255) NOT NULL,
                    title VARCHAR(255) NOT NULL,
                    department VARCHAR(100) NOT NULL,
                    access_level VARCHAR(50) NOT NULL
                )
                """
            )
        )
        self.db.execute(
            text(
                f"""
                CREATE TABLE {self.schema}.document_chunks (
                    id UUID PRIMARY KEY,
                    document_id UUID NOT NULL REFERENCES {self.schema}.documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    heading VARCHAR(255),
                    token_count INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({self.dimension}),
                    content_tsv tsvector
                )
                """
            )
        )
        self.db.execute(
            text(
                f"""
                CREATE INDEX ix_eval_chunks_embedding_hnsw
                ON {self.schema}.document_chunks
                USING hnsw (embedding vector_cosine_ops)
                """
            )
        )
        self.db.execute(
            text(
                f"""
                CREATE INDEX ix_eval_chunks_tsv_gin
                ON {self.schema}.document_chunks
                USING gin (content_tsv)
                """
            )
        )
        self.db.commit()

    def drop_schema(self) -> None:
        """Remove all temporary evaluation tables after a sweep completes."""
        self.db.execute(text(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE"))
        self.db.commit()

    def ingest_sample_corpus(
        self,
        *,
        target_tokens: int = 600,
        overlap_tokens: int = 75,
        sample_dir: Path | None = None,
    ) -> int:
        """Parse, chunk, embed, and insert the 4 synthetic docs into the isolated schema."""
        paths = generate_sample_documents(output_dir=sample_dir)
        spec_by_name = {spec.filename: spec for spec in SYNTHETIC_SAMPLE_DOCS}
        total_chunks = 0

        for path in paths:
            spec = spec_by_name[path.name]
            doc_id = uuid.uuid4()
            self.db.execute(
                text(
                    f"""
                    INSERT INTO {self.schema}.documents (id, filename, title, department, access_level)
                    VALUES (:id, :filename, :title, :department, :access_level)
                    """
                ),
                {
                    "id": str(doc_id),
                    "filename": spec.filename,
                    "title": spec.title,
                    "department": spec.department,
                    "access_level": spec.access_level,
                },
            )

            _, raw_blocks = parse_document(path.name, path.read_bytes())
            cleaned_blocks = [
                ParsedBlock(
                    text=clean_text(b.text),
                    heading=b.heading,
                    page_number=b.page_number,
                )
                for b in raw_blocks
                if clean_text(b.text)
            ]
            min_tok = max(80, int(target_tokens * 0.7))
            max_tok = max(target_tokens, min_tok + 50, overlap_tokens + 100)
            chunks = chunk_blocks(
                cleaned_blocks,
                min_tokens=min_tok,
                max_tokens=max_tok,
                overlap_tokens=overlap_tokens,
            )
            vectors = encode_texts(
                [c.content for c in chunks],
                model_name=self.embedding_model,
                expected_dim=self.dimension,
            )
            for chunk, vec in zip(chunks, vectors, strict=True):
                vec_str = "[" + ",".join(f"{x:.8f}" for x in vec) + "]"
                self.db.execute(
                    text(
                        f"""
                        INSERT INTO {self.schema}.document_chunks
                        (id, document_id, chunk_index, page_number, heading, token_count, content, embedding, content_tsv)
                        VALUES (
                            :id, :document_id, :chunk_index, :page_number, :heading,
                            :token_count, :content, CAST(:embedding AS vector),
                            to_tsvector('english', :content)
                        )
                        """
                    ),
                    {
                        "id": str(uuid.uuid4()),
                        "document_id": str(doc_id),
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "heading": chunk.heading,
                        "token_count": chunk.token_count,
                        "content": chunk.content,
                        "embedding": vec_str,
                    },
                )
                total_chunks += 1

        self.db.commit()
        return total_chunks

    def vector_search(self, *, query: str, user_role: str, top_k: int = 5) -> list[SearchResult]:
        q_vec = encode_query(
            query,
            model_name=self.embedding_model,
            expected_dim=self.dimension,
        )
        vec_str = "[" + ",".join(f"{x:.8f}" for x in q_vec) + "]"
        allowed = list(allowed_access_levels_for_role(user_role))
        rows = self.db.execute(
            text(
                f"""
                SELECT c.id, c.document_id, d.title, d.filename, c.page_number, c.heading,
                       d.department, d.access_level, c.content,
                       (c.embedding <=> CAST(:qvec AS vector)) AS distance
                FROM {self.schema}.document_chunks c
                JOIN {self.schema}.documents d ON c.document_id = d.id
                WHERE d.access_level = ANY(:allowed)
                ORDER BY c.embedding <=> CAST(:qvec AS vector) ASC
                LIMIT :limit
                """
            ),
            {"qvec": vec_str, "allowed": allowed, "limit": top_k},
        ).all()

        results: list[SearchResult] = []
        for idx, row in enumerate(rows, start=1):
            cos_score = round(max(0.0, 1.0 - float(row.distance)), 6)
            results.append(
                SearchResult(
                    chunk_id=uuid.UUID(str(row.id)),
                    document_id=uuid.UUID(str(row.document_id)),
                    title=row.title,
                    filename=row.filename,
                    page_no=row.page_number,
                    score=cos_score,
                    rank=idx,
                    source="vector",
                    heading=row.heading,
                    department=row.department,
                    access_level=row.access_level,
                    content=row.content,
                    vector_rank=idx,
                    vector_score=cos_score,
                )
            )
        return results

    def keyword_search(
        self,
        *,
        query: str,
        user_role: str,
        top_k: int = 5,
        fts_mode: FtsQueryMode = "plain",
    ) -> list[SearchResult]:
        import re

        from app.retrieval.search import _FTS_STOPWORDS

        cleaned = query.strip()
        if fts_mode == "websearch":
            ts_func = "websearch_to_tsquery('english', :q)"
            q_param = cleaned
        elif fts_mode == "or":
            tokens = [
                tok
                for tok in re.findall(r"[A-Za-z0-9]+", cleaned.lower())
                if len(tok) >= 2 and tok not in _FTS_STOPWORDS
            ]
            if tokens:
                ts_func = "websearch_to_tsquery('english', :q)"
                q_param = " OR ".join(list(dict.fromkeys(tokens))[:16])
            else:
                ts_func = "plainto_tsquery('english', :q)"
                q_param = cleaned
        else:
            ts_func = "plainto_tsquery('english', :q)"
            q_param = cleaned

        allowed = list(allowed_access_levels_for_role(user_role))
        rows = self.db.execute(
            text(
                f"""
                SELECT c.id, c.document_id, d.title, d.filename, c.page_number, c.heading,
                       d.department, d.access_level, c.content,
                       ts_rank(c.content_tsv, {ts_func}) AS fts_score
                FROM {self.schema}.document_chunks c
                JOIN {self.schema}.documents d ON c.document_id = d.id
                WHERE d.access_level = ANY(:allowed)
                  AND c.content_tsv @@ {ts_func}
                ORDER BY fts_score DESC
                LIMIT :limit
                """
            ),
            {"q": q_param, "allowed": allowed, "limit": top_k},
        ).all()

        results: list[SearchResult] = []
        for idx, row in enumerate(rows, start=1):
            kw_score = round(float(row.fts_score), 6)
            results.append(
                SearchResult(
                    chunk_id=uuid.UUID(str(row.id)),
                    document_id=uuid.UUID(str(row.document_id)),
                    title=row.title,
                    filename=row.filename,
                    page_no=row.page_number,
                    score=kw_score,
                    rank=idx,
                    source="keyword",
                    heading=row.heading,
                    department=row.department,
                    access_level=row.access_level,
                    content=row.content,
                    keyword_rank=idx,
                    keyword_score=kw_score,
                )
            )
        return results

    def retrieve(
        self,
        *,
        query: str,
        user_role: str,
        mode: RetrievalMode = "hybrid_rerank",
        fts_mode: FtsQueryMode = "plain",
        top_k: int = 5,
        candidate_k: int = 20,
        rerank_top_n: int = 20,
        rrf_k: int = 60,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> list[SearchResult]:
        if mode == "vector":
            return self.vector_search(query=query, user_role=user_role, top_k=top_k)
        if mode == "keyword":
            return self.keyword_search(
                query=query, user_role=user_role, top_k=top_k, fts_mode=fts_mode
            )
        vec = self.vector_search(query=query, user_role=user_role, top_k=candidate_k)
        kw = self.keyword_search(
            query=query, user_role=user_role, top_k=candidate_k, fts_mode=fts_mode
        )
        if mode == "hybrid":
            return reciprocal_rank_fusion(vec, kw, rrf_k=rrf_k, top_k=top_k)
        fused = reciprocal_rank_fusion(vec, kw, rrf_k=rrf_k, top_k=rerank_top_n)
        return rerank_results(
            query,
            fused,
            top_k=top_k,
            rerank_top_n=rerank_top_n,
            model_name=reranker_model,
        )


@contextmanager
def isolated_eval_corpus(
    db: Session,
    *,
    dimension: int = 384,
    embedding_model: str | None = None,
) -> Iterator[IsolatedEvalCorpus]:
    """Context manager creating and cleaning up the temporary eval_exp schema."""
    corpus = IsolatedEvalCorpus(db, dimension=dimension, embedding_model=embedding_model)
    corpus.reset_schema()
    try:
        yield corpus
    finally:
        corpus.drop_schema()
