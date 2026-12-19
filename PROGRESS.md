# Enterprise Support Intelligence Platform — Progress Tracker

## Project Decisions & Environment Notes
- **Project Root:** `C:\Mega project 2`
- **Backend:** FastAPI (Python 3.12.10 locally and `python:3.12-slim` in Docker)
- **Frontend:** React + Vite (`node:22-alpine` in Docker; local `npm.cmd` due to Windows PowerShell execution policy)
- **Orchestration:** LangGraph (single graph with specialised nodes)
- **LLM:** Provider-agnostic wrapper (Groq default via `.env`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (configurable dimension, default `384`)
- **Database:** PostgreSQL 16 + pgvector (`pgvector/pgvector:pg16` in Docker) + Postgres Full-Text Search
- **Auth & Passwords:** Argon2id (`pwdlib[argon2]`) + HS256 JWT (`PyJWT`), 4 RBAC roles (`employee`, `support_agent`, `hr`, `admin`)
- **ML:** scikit-learn (TF-IDF + Logistic Regression baseline; compare LinearSVC, RandomForest, XGBoost)
- **Evaluation & Tracking:** Ragas + MLflow
- **Metrics Policy:** No invented metrics; all numbers must come from actual runs.

---

## 12-Phase Roadmap

| Phase | Name | Status | Scope |
|---|---|---|---|
| 1 | Foundation | Done | Repo structure, git, FastAPI + React skeleton, Postgres + pgvector in Docker, DB connection test |
| 2 | Database + Auth | Done | Schema (11 tables), Alembic migrations, JWT login, RBAC roles, synthetic seed script |
| 3 | Document Ingestion | Pending | PDF/DOCX/TXT parsing, heading/paragraph chunking, metadata, checksum dedup, synthetic docs |
| 4 | Embeddings + Search | Pending | pgvector HNSW embeddings + Postgres FTS search |
| 5 | Basic RAG | Pending | Prompting, grounded answers, citations, conversation memory |
| 6 | Hybrid Retrieval | Pending | Reciprocal Rank Fusion (RRF), reranking, retrieval experiments |
| 7 | LangGraph Workflow | Pending | Single stateful graph with specialised nodes |
| 8 | Ticket ML | Pending | Synthetic ticket dataset, category & priority models, MLflow tracking, fallback |
| 9 | Security + Approvals | Pending | Document-level ACL, prompt-injection tests, PII redaction, rate limiting, human approval |
| 10 | Evaluation + MLflow | Pending | ~200-example eval set, Ragas metrics, P95 latency, experiment comparisons |
| 11 | Frontend + Deploy | Pending | Employee Assistant, Admin Panel, AI Evaluation Dashboard, Docker Compose & CI |
| 12 | Docs + Demo | Pending | Architecture docs, README, interview walkthrough & demo prep |

---

## Completed Phases
- **Phase 1 — Foundation:**
  - Initialized Git (`main` branch), `.gitignore`, folder layout, `.env.example`, `docker-compose.yml`, `db/init.sql`, FastAPI `GET /api/health`, React + Vite status UI, and live Postgres + pgvector check.
- **Phase 2 — Database + Auth:**
  - Implemented all 11 SQLAlchemy 2.0 ORM models (`users`, `documents`, `document_chunks`, `conversations`, `messages`, `retrieval_logs`, `support_tickets`, `ticket_events`, `approvals`, `feedback`, `evaluation_runs`) with foreign keys, JSONB metadata, `documents.department` + `documents.access_level` for ACLs, and `document_chunks.embedding` (`Vector(384)` + HNSW index) + `document_chunks.content_tsv` (`TSVECTOR` + GIN index).
  - Configured Alembic (`alembic.ini`, `alembic/env.py`, `0001_initial_schema.py`) reading DB URL and embedding dimension from config.
  - Implemented Argon2id password hashing (`pwdlib`), JWT creation/verification (`PyJWT`), `get_current_user` & `require_roles(...)` dependencies, `POST /api/auth/login`, `GET /api/auth/me`, and `GET /api/auth/admin-only`.
  - Added idempotent synthetic seed script (`python -m app.database.seed`) creating `employee`, `support_agent`, `hr`, and `admin` test accounts (`@example.com`).
  - Verified Alembic `downgrade base` + `upgrade head` and all 11 `pytest` tests passing (401 without/invalid token, 403 for non-admin roles, 200 for admin).

## Next Step
- **Phase 3 — Document Ingestion:** Build PDF/DOCX/TXT parsers, heading/paragraph chunker (~500–700 tokens, overlap), metadata + checksum dedup/version re-indexing, synthetic company policy documents, and ingestion tests.
