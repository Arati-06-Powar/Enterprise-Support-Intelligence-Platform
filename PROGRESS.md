# Enterprise Support Intelligence Platform — Progress Tracker

## Project Decisions & Environment Notes
- **Project Root:** `C:\Mega project 2`
- **Backend:** FastAPI (Python 3.12.10 locally and `python:3.12-slim` in Docker)
- **Frontend:** React + Vite (`node:22-alpine` in Docker; local `npm.cmd` due to Windows PowerShell execution policy)
- **Orchestration:** LangGraph (single graph with specialised nodes)
- **LLM (Phase 5):** Provider-agnostic `BaseLLM` wrapper (`GroqLLM` default via `httpx` with timeout/retry/token usage + `FakeLLM` for tests); model & provider loaded from `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `GROQ_API_KEY`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (configurable via `EMBEDDING_MODEL` & `EMBEDDING_DIMENSION=384`, lazy thread-safe singleton, L2-normalized)
- **Hybrid Retrieval & Reranking (Phase 6):**
  - Default `RETRIEVAL_MODE=hybrid_rerank` (supports `vector`, `keyword`, `hybrid`, `hybrid_rerank`).
  - RRF (`RRF_K=60`) merges ACL-pre-filtered `vector_search` + `keyword_search` candidates (`HYBRID_CANDIDATE_K=20`) with chunk deduplication and per-source rank/score preservation.
  - Cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`, lazy singleton, `RERANK_TOP_N=20`) runs only on already-ACL-permitted candidates.
  - Mode-aware abstention (`should_abstain`): avoids comparing RRF scores (`~0.01-0.03`) to `RAG_MIN_SCORE` (`0.25`); uses underlying vector/keyword signals plus `RERANK_MIN_SCORE` (`-4.0`) for `hybrid_rerank`.
- **Database:** PostgreSQL 16 + pgvector (`pgvector/pgvector:pg16` in Docker) + Postgres Full-Text Search
- **Auth & Passwords:** Argon2id (`pwdlib[argon2]`) + HS256 JWT (`PyJWT`), 4 RBAC roles (`employee`, `support_agent`, `hr`, `admin`)
- **Ingestion:** `pypdf`, `python-docx`, `fpdf2` (synthetic PDFs), offline deterministic word/punctuation tokenizer (`chunker.py`, 500–700 tokens, 75-token overlap), SHA-256 dedup & version re-indexing
- **ML:** scikit-learn (TF-IDF + Logistic Regression baseline; compare LinearSVC, RandomForest, XGBoost)
- **Evaluation & Tracking:** Ragas + MLflow
- **Metrics Policy:** No invented metrics; all numbers must come from actual runs.

---

## 12-Phase Roadmap

| Phase | Name | Status | Scope |
|---|---|---|---|
| 1 | Foundation | Done | Repo structure, git, FastAPI + React skeleton, Postgres + pgvector in Docker, DB connection test |
| 2 | Database + Auth | Done | Schema (11 tables), Alembic migrations, JWT login, RBAC roles, synthetic seed script |
| 3 | Document Ingestion | Done | PDF/DOCX/TXT parsing, heading/paragraph chunking, metadata, checksum dedup, synthetic docs |
| 4 | Embeddings + Search | Done | Singleton embeddings (`all-MiniLM-L6-v2`), `tsvector` + backfill, ACL-filtered vector & FTS search |
| 5 | Basic RAG | Done | Provider-agnostic LLM wrapper, grounded citations, abstention, conversation memory, `/api/chat` |
| 6 | Hybrid Retrieval | Done | Reciprocal Rank Fusion (RRF), cross-encoder reranking, dev benchmark (32 questions) |
| 7 | LangGraph Workflow | Pending | Single stateful graph with specialised nodes |
| 8 | Ticket ML | Pending | Synthetic ticket dataset, category & priority models, MLflow tracking, fallback |
| 9 | Security + Approvals | Pending | Document-level ACL, prompt-injection tests, PII redaction, rate limiting, human approval |
| 10 | Evaluation + MLflow | Pending | ~200-example eval set, Ragas metrics, P95 latency, experiment comparisons |
| 11 | Frontend + Deploy | Pending | Employee Assistant, Admin Panel, AI Evaluation Dashboard, Docker Compose & CI |
| 12 | Docs + Demo | Pending | Architecture docs, README, interview walkthrough & demo prep |

---

## Completed Phases
- **Phase 1 — Foundation:** Repo layout, git, `.gitignore`, `.env.example`, `docker-compose.yml`, FastAPI `/api/health`, React + Vite skeleton, Postgres + pgvector container check.
- **Phase 2 — Database + Auth:** 11 SQLAlchemy models, Alembic migrations, Argon2id + PyJWT login, RBAC roles, and synthetic user seeding.
- **Phase 3 — Document Ingestion:** PDF/DOCX/TXT parsers, cleaner, heading/paragraph chunker (`500–700` tokens, `75` overlap), SHA-256 dedup, versioned re-indexing, `POST/GET /api/documents`, and 4 synthetic sample docs.
- **Phase 4 — Embeddings + Search:** Lazy singleton `sentence-transformers` embeddings, automatic + backfill `embedding`/`tsvector` indexing, ACL-pre-filtered `vector_search` + `keyword_search`, and `POST /api/search/debug`.
- **Phase 5 — Basic RAG:** Provider-agnostic `GroqLLM` / `FakeLLM`, grounded `[n]` citation prompt with untrusted-data boundary, abstention, conversation memory, `POST /api/chat`, and owner-only `GET /api/conversations/{id}`.
- **Phase 6 — Hybrid Retrieval:**
  - Implemented `reciprocal_rank_fusion` (`rrf_k=60`) and `hybrid_search` / `hybrid_rerank_search` / `retrieve` in `backend/app/retrieval/hybrid.py` and lazy singleton `CrossEncoder` reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) in `backend/app/retrieval/reranker.py`.
  - Updated `should_abstain` in `rag/service.py`, `POST /api/chat` (default `hybrid_rerank`), `POST /api/search/debug` (all 4 modes), and `retrieval_logs` JSONB per-source ranks/scores.
  - Ran 32-question synthetic dev benchmark (`experiments/retrieval/run_retrieval_experiment.py`), saving `results.csv` and `results_chart.png`:
    - `vector`: R@1 `0.9062`, R@3 `1.0000`, R@5 `1.0000`, MRR `0.9531`, Mean Latency `27.78 ms`
    - `keyword`: R@1 `0.5312`, R@3 `0.5312`, R@5 `0.5312`, MRR `0.5312`, Mean Latency `2.46 ms`
    - `hybrid`: R@1 `0.9062`, R@3 `1.0000`, R@5 `1.0000`, MRR `0.9531`, Mean Latency `22.19 ms`
    - `hybrid_rerank`: R@1 `1.0000`, R@3 `1.0000`, R@5 `1.0000`, MRR `1.0000`, Mean Latency `420.29 ms`
  - Verified 34 passed + 1 skipped optional manual Groq test in `pytest -v`.

## Next Step
- **Phase 7 — LangGraph Workflow:** Build the single stateful LangGraph orchestrating Request Router, Query Rewriter, Retriever, Reranker, Answer Generator, Citation Validator, Confidence Gate, Ticket Classifier/Tool Executor/Approval Handler stubs as appropriate.
