# Enterprise Support Intelligence Platform — Progress Tracker

## Project Decisions & Environment Notes
- **Project Root:** `C:\Mega project 2`
- **Backend:** FastAPI (Python 3.12.10 locally and `python:3.12-slim` in Docker)
- **Frontend:** React + Vite (`node:22-alpine` in Docker; local `npm.cmd` due to Windows PowerShell execution policy)
- **Orchestration:** LangGraph (single graph with specialised nodes)
- **LLM:** Provider-agnostic wrapper (Groq default via `.env`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (configurable dimension)
- **Database:** PostgreSQL 16 + pgvector (`pgvector/pgvector:pg16` in Docker) + Postgres Full-Text Search
- **ML:** scikit-learn (TF-IDF + Logistic Regression baseline; compare LinearSVC, RandomForest, XGBoost)
- **Evaluation & Tracking:** Ragas + MLflow
- **Metrics Policy:** No invented metrics; all numbers must come from actual runs.

---

## 12-Phase Roadmap

| Phase | Name | Status | Scope |
|---|---|---|---|
| 1 | Foundation | Done | Repo structure, git, FastAPI + React skeleton, Postgres + pgvector in Docker, DB connection test |
| 2 | Database + Auth | Pending | Schema (11 tables), migrations, JWT login, roles |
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
  - Initialized Git (`main` branch) and `.gitignore` (excluding `backend/.venv`, `node_modules`, `.env`, `__pycache__`, `mlruns`, large model artifacts).
  - Created full project folder layout (`backend/`, `frontend/`, `data/`, `experiments/`, `mlflow/`, `docs/`, `.github/workflows/`, `db/`).
  - Implemented FastAPI skeleton (`config.py`, `database/session.py`, `api/health.py`, `main.py`) with `GET /api/health` returning 200 when Postgres + pgvector are connected and 503 when disconnected.
  - Implemented React + Vite skeleton calling `/api/health` and displaying API + DB + pgvector status.
  - Configured `docker-compose.yml` (`pgvector/pgvector:pg16`, `backend`, `frontend`) + `db/init.sql`.
  - Verified live `postgres` container health, `vite build`, and all 4 `pytest` tests passing (including live PostgreSQL + pgvector query).

## Next Step
- **Phase 2 — Database + Auth:** Design and migrate the 11 PostgreSQL tables, implement password hashing + JWT login (`POST /api/auth/login`), RBAC roles, and auth tests.
