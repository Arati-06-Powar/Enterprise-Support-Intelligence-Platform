# Enterprise Support Intelligence Platform — Progress Tracker

## Project Decisions & Environment Notes
- **Project Root:** `C:\Mega project 2`
- **Backend:** FastAPI (Python 3.12.10 locally and `python:3.12-slim` in Docker)
- **Frontend:** React + Vite (`node:22-alpine` in Docker; local `npm.cmd` due to Windows PowerShell execution policy)
- **Orchestration:** LangGraph (single graph with specialised nodes)
- **LLM (Phase 5):** Provider-agnostic `BaseLLM` wrapper (`GroqLLM` default via `httpx` with timeout/retry/token usage + `FakeLLM` for tests); model & provider loaded from `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `GROQ_API_KEY`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (configurable via `EMBEDDING_MODEL` & `EMBEDDING_DIMENSION=384`, lazy thread-safe singleton, L2-normalized)
- **Database:** PostgreSQL 16 + pgvector (`pgvector/pgvector:pg16` in Docker) + Postgres Full-Text Search
- **Auth & Passwords:** Argon2id (`pwdlib[argon2]`) + HS256 JWT (`PyJWT`), 4 RBAC roles (`employee`, `support_agent`, `hr`, `admin`)
- **Ingestion:** `pypdf`, `python-docx`, `fpdf2` (synthetic PDFs), offline deterministic word/punctuation tokenizer (`chunker.py`, 500–700 tokens, 75-token overlap), SHA-256 dedup & version re-indexing
- **Retrieval (Phase 4):** `vector_search` (pgvector cosine distance `<=>` / HNSW) + `keyword_search` (`plainto_tsquery` + `ts_rank` / GIN), SQL `WHERE` ACL pre-filtering before ranking, `retrieval_logs` telemetry, and `python -m app.retrieval.backfill`
- **Basic RAG (Phase 5):** Vector-only ACL-filtered retrieval (`RAG_TOP_K`), grounded prompt with `[n]` citations & prompt-injection data isolation, score-based abstention gate (`RAG_MIN_SCORE`), conversation memory (`conversations`/`messages`), follow-up query rewriting, `POST /api/chat`, `GET /api/conversations/{id}` (owner-only), and `retrieval_logs` linked to assistant `message_id`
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
| 6 | Hybrid Retrieval | Pending | Reciprocal Rank Fusion (RRF), reranking, retrieval experiments |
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
- **Phase 5 — Basic RAG:**
  - Implemented `backend/app/llm/` (`BaseLLM`, `GroqLLM` with timeout/retry/usage, `FakeLLM`, `get_llm_client` factory).
  - Implemented `backend/app/rag/` (`GROUNDED_SYSTEM_PROMPT` with `[n]` citation enforcement and untrusted-data boundary, `format_context_block`, heuristic follow-up query rewriter, `RAG_MIN_SCORE` abstention without LLM call, and `run_basic_rag_chat`).
  - Added `POST /api/chat` and owner-only `GET /api/conversations/{id}` (`404`/`403`/`401`), storing `conversations`, `messages`, and `retrieval_logs` linked to assistant `message_id`.
  - Verified 29 passed + 1 skipped optional manual Groq test in `pytest -v`.

## Next Step
- **Phase 6 — Hybrid Retrieval:** Implement Reciprocal Rank Fusion (RRF) combining `vector_search` + `keyword_search`, add cross-encoder/score reranking, and build retrieval comparison experiments in `experiments/retrieval/`.
