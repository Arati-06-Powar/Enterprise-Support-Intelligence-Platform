# Enterprise Support Intelligence Platform — Progress Tracker

## Project Decisions & Environment Notes
- **Project Root:** `C:\Mega project 2`
- **Backend:** FastAPI (Python 3.12.10 locally and `python:3.12-slim` in Docker)
- **Frontend:** React + Vite (`node:22-alpine` in Docker; local `npm.cmd` due to Windows PowerShell execution policy)
- **Orchestration (Phase 7):** Single LangGraph `StateGraph` (`langgraph==0.2.62`) backed by PostgreSQL `PostgresSaver` (`langgraph-checkpoint-postgres==2.0.10`, `thread_id = conversation_id`) with human-in-the-loop `interrupt` / `Command(resume=...)`
- **LLM (Phase 5):** Provider-agnostic `BaseLLM` wrapper (`GroqLLM` default via `httpx` with timeout/retry/token usage + `FakeLLM` for tests); model & provider loaded from `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `GROQ_API_KEY`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (configurable via `EMBEDDING_MODEL` & `EMBEDDING_DIMENSION=384`, lazy thread-safe singleton, L2-normalized)
- **Hybrid Retrieval & Reranking (Phase 6):** `RETRIEVAL_MODE=hybrid_rerank`, RRF (`RRF_K=60`), `CrossEncoder` (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `RERANK_TOP_N=20`), SQL ACL pre-filtering before ranking, mode-aware abstention (`RERANK_MIN_SCORE=-4.0`)
- **Database:** PostgreSQL 16 + pgvector (`pgvector/pgvector:pg16` in Docker) + Postgres Full-Text Search
- **Auth & Passwords:** Argon2id (`pwdlib[argon2]`) + HS256 JWT (`PyJWT`), 4 RBAC roles (`employee`, `support_agent`, `hr`, `admin`)
- **Ingestion:** `pypdf`, `python-docx`, `fpdf2` (synthetic PDFs), offline deterministic word/punctuation tokenizer (`chunker.py`, 500–700 tokens, 75-token overlap), SHA-256 dedup & version re-indexing
- **Ticket ML (Phase 8):**
  - 1,400-row realistic synthetic dataset (`data/ticket_dataset/tickets.csv`, 8 categories, 4 priorities, typos, Hinglish, cross-domain ambiguity, ~4% label noise, stratified 70/15/15 split with zero text leakage).
  - TF-IDF (`word 1-2` + `char_wb 3-5`) with 4 model families compared and tracked in local MLflow (`mlflow/mlruns`).
  - Category winner: `logistic_regression` (Test Macro F1 `0.9715`, Test Acc `0.9714`). Priority winner: `linear_svc_calibrated` (Test Macro F1 `0.8129`, Test Acc `0.8143`).
  - `CLASSIFIER_BACKEND=ml` (default; `stub` preserved for tests), confidence fallback (`CLASSIFIER_CONFIDENCE_THRESHOLD=0.55` -> `needs_human_review=True`, `service_desk_triage`), `POST /api/tickets/classify`, and `POST /api/tickets`.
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
| 7 | LangGraph Workflow | Done | Single stateful `StateGraph` with 9 specialised nodes, HITL `PostgresSaver`, `/api/tickets` & `/api/approvals` |
| 8 | Ticket ML | Done | 1,400-row synthetic ticket dataset, 4-model comparison + MLflow, `MLTicketClassifier` + `/classify` |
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
- **Phase 6 — Hybrid Retrieval:** RRF fusion (`rrf_k=60`), cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`), mode-aware abstention, 32-question dev benchmark (`hybrid_rerank` R@1 `1.0000`, MRR `1.0000`, `420.29 ms` vs `hybrid` `22.19 ms`).
- **Phase 7 — LangGraph Workflow:** Single stateful `StateGraph` with 9 specialised nodes, `PostgresSaver` checkpoints, `/api/tickets`, and `/api/approvals/{id}/decision`.
- **Phase 8 — Ticket ML:**
  - Generated 1,400 synthetic tickets (`data/ticket_dataset/tickets.csv` + `README.md`).
  - Trained & compared Logistic Regression, Calibrated LinearSVC, Random Forest, and XGBoost (`experiments/classification/train_ticket_models.py`) with 3-fold CV, validation tuning, MLflow logging (`mlflow/mlruns`), confusion matrix PNGs, and comparison charts.
  - Exported versioned `v1` artifacts (`category_model.joblib`, `priority_model.joblib`, `metadata.json`, `model_card.md`) and implemented `MLTicketClassifier` behind `TicketClassifierInterface` (`CLASSIFIER_BACKEND=ml|stub`), `POST /api/tickets/classify`, and `POST /api/tickets`.
  - Verified 46 passed + 1 skipped optional manual Groq test in `pytest -v`.

## Next Step
- **Phase 9 — Security + Approvals:** Harden document-level ACLs, build PII redaction, rate limiting, structured security audit logging, and run a prompt-injection & authorization attack test suite.
