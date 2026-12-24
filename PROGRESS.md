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
- **Security Hardening (Phase 9):**
  - `audit_logs` table (`0002_audit_logs` migration) + metadata scrubber + `GET /api/admin/audit` (admin only, filters + pagination).
  - In-process sliding-window rate limiter (`rate_limiter`): per-`(ip, email)` failed-login lockout (`5 / 300s -> 429 + Retry-After`) and per-user `/api/chat` quota (`30 / 60s`), with Redis documented for multi-worker production.
  - PII redaction (`pii.py`: email, phone incl. `+91`, Aadhaar, PAN, card, bearer/JWT/password) applied to persisted `messages`, `retrieval_logs`, LLM prompts, audit metadata, and LLM outputs.
  - Direct & indirect prompt-injection guards (`injection.py`, `<untrusted_context_data>` boundary, chunk instruction stripping, system-prompt leak check), upload magic-byte/size validation (`MAX_UPLOAD_SIZE_MB=10`), security headers middleware, generic `500` handler, strict non-dev `JWT_SECRET_KEY` check, admin-only `/api/search/debug`, and dev-only seed guard.
  - Security report in `docs/security_report.md` backed by `data/security_tests/security_cases.json` (23 injection cases + 27 ACL cases).
- **Evaluation & Tracking (Phase 10):**
  - 200-case versioned evaluation dataset (`data/evaluation_dataset/dataset.json` + `dataset.csv`: 60 DEV / 140 frozen TEST across 6 categories) + 20 hand-crafted user DEV cases (`custom_cases.json`, 0 dev/test leakage).
  - Ragas `0.2.15` custom adapters (`EnterpriseRagasLLM` + `EnterpriseRagasEmbeddings`, no OpenAI key), persistent `DiskLLMCache`, `RateLimitPacer`, isolated `eval_exp` schema sweeps (`a–e`), MLflow tracking (`mlflow/mlruns`), `evaluation_runs` persistence, and admin-only `GET /api/admin/metrics`.
  - DEV-selected config: `hybrid_rerank`, `plain` FTS (while showing `keyword_or` jumped keyword R@5 from `0.0682` to `1.0000`), `300`-token / `50`-overlap chunks in isolated sweep, `all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`, `v3_structured_citations` prompt, `rerank_min_score=-8.0`.
  - Frozen TEST (`140` cases, `openai/gpt-oss-20b` answers + `openai/gpt-oss-120b` judge on `12` stratified Ragas samples): `Recall@5=0.9806`, `MRR=0.9693`, `Citation Precision=1.0000`, `Unauthorized Retrieval=0`, `Injection Block Rate=1.0000`, `Ticket Macro F1=0.9715`, `P95 Latency=797.59 ms`, `Ragas Context Precision/Recall=1.0000`, `Ragas Faithfulness=0.3958` (due to `41.75%` conservative false abstentions scored `0` by Ragas). See `docs/evaluation_report.md`.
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
| 9 | Security + Approvals | Done | Audit logs, rate limiting, PII redaction, injection guards, upload/header/config hardening, security report |
| 10 | Evaluation + MLflow | Done | 200-case eval set (+20 custom DEV), Ragas + MLflow, 5 DEV sweeps, frozen TEST report, `/api/admin/metrics` |
| 11 | Frontend + Deploy | Done | Employee Assistant, Admin Panel, AI Evaluation Dashboard, Docker Compose & CI |
| 12 | Docs + Demo | Done | Architecture/DB/API docs, 10-chapter report, README, demo script, resume bullets, LICENSE, reset utility |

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

- **Phase 9 — Security + Approvals:**
  - Added `audit_logs` table (`0002_audit_logs` migration), sanitized audit writer (`audit.py`), and `GET /api/admin/audit` with filtering and pagination.
  - Added in-process sliding-window rate limiting (`rate_limit.py`) on `/api/auth/login` failed attempts and `/api/chat`, plus PII redaction (`pii.py`) across chat inputs/persisted messages, retrieval logs, LLM prompts/outputs, and audit metadata.
  - Added direct/indirect prompt-injection defence (`injection.py`), magic-byte/size upload & filename traversal validation (`validation.py`), security headers + safe 500 handler + tightened CORS in `main.py`, non-dev `JWT_SECRET_KEY` + seed guards, and admin restriction on `POST /api/search/debug`.
  - Created `data/security_tests/security_cases.json` (23 prompt-injection + 27 access-control cases), `backend/tests/security/test_security_hardening.py`, and `docs/security_report.md`; verified 53 passed + 1 skipped optional manual Groq test in `pytest -v`.

- **Phase 10 — Evaluation + MLflow:**
  - Installed `ragas==0.2.15` + `datasets==3.2.0` (`requirements.txt`), built the 200-case versioned dataset (`60` DEV / `140` frozen TEST) plus `20` hand-written custom DEV cases in `data/evaluation_dataset/custom_cases.json` with zero duplicates or dev/test leakage.
  - Built `backend/app/evaluation/` (`schemas.py`, `dataset.py`, `metrics.py`, `cache.py`, `ragas_eval.py`, `isolated_index.py`, `runner.py`) with `EnterpriseRagasLLM` + `EnterpriseRagasEmbeddings`, disk caching/resume, exponential backoff, isolated `eval_exp` Postgres schema, MLflow logging, `evaluation_runs` persistence, and `GET /api/admin/metrics`.
  - Ran DEV experiments (`a–e`) producing CSVs, charts, MLflow runs, and `experiments/evaluation/selected_config.json`; then ran `experiments/evaluation/run_final_test_eval.py` once on all `140` frozen TEST cases and wrote `docs/evaluation_report.md` from actual observed results (`5/6` SLO targets passed; honest root-cause analysis on `0.3958` Ragas faithfulness due to `41.75%` false abstentions).
  - Verified `59 passed, 1 skipped` (optional live Groq manual test) in `pytest -v`, including all 6 tests in `backend/tests/test_evaluation.py`.

- **Phase 11 — Frontend + Deploy:**
  - Added backend UI support endpoints (`POST /api/feedback` with PII redaction and audit log, `GET /api/conversations` owner-scoped list, `GET /api/admin/experiments` serving saved Phase 6/8/10 experiment artifacts without recomputing) and live counters on `GET /api/admin/metrics`, preserving all server-side RBAC checks (`tests/test_phase11_api.py`).
  - Built the React + Vite frontend (`frontend/src/`) using `react-router-dom`, JWT storage (`memory` + `sessionStorage`) with auto-logout on `401`, and 5 role-aware views: Login (dev-only demo hints), Employee Assistant (chat, history, expandable citations, abstention state, thumbs feedback, ticket creation/status cards, pending-approval banner), Tickets (list/detail + agent/admin status updates), Admin Panel (document upload/list, tickets overview, approvals approve/reject, paginated/filterable audit viewer), and AI Evaluation Dashboard (`admin` only, target pass/fail, category bars, saved experiment tables, live counters, and honest synthetic/12-sample/cache-replayed labels).
  - Added Vitest + React Testing Library tests (`frontend/src/__tests__/app.test.jsx`: 4 passing tests) and verified `vite build`.
  - Updated `backend/Dockerfile` (CPU `torch` layer + `entrypoint.sh` applying `alembic upgrade head` and dev-only seeding), `frontend/Dockerfile` + `frontend/nginx.conf` (multi-stage Nginx SPA + `/api/` reverse proxy), `docker-compose.yml` (healthchecks, named `postgres_data` & `hf_cache` volumes, relative paths, optional `mlflow` profile), `.github/workflows/ci.yml` (`backend`, `frontend`, `docker` jobs + CI badge in `README.md`), and `docs/deployment.md`.
  - Verified `docker compose up -d --build --wait` healthy and smoke-tested SPA + `/api/health`, `/api/auth/login`, `/api/auth/me`, `/api/admin/metrics`, and `/api/admin/experiments` through Nginx (`http://localhost:5173`), plus full backend `pytest -v` (`60 passed, 1 skipped`).

- **Phase 12 — Docs + Demo:**
  - Updated `README.md` (CI badge for `Arati-06-Powar/Enterprise-Support-Intelligence-Platform`, Mermaid architecture, honest frozen TEST results + synthetic/12-sample/cache-replayed/42% false-abstain caveats, screenshot placeholders, PowerShell/CMD/Linux Quick Start with `seed` & `reset_demo`).
  - Wrote `docs/architecture.md`, `docs/database_design.md`, `docs/api_documentation.md`, `docs/demo_script.md` (4–5 min & 2 min scripts + 15 interview Q&As), `docs/resume_bullets.md` (3 tiers + LinkedIn/GitHub copy), and all 10 final-year report chapters in `docs/report/` (citations marked `[VERIFY]`).
  - Added MIT `LICENSE` (`2026 Arati Rajendra Powar`), cleaned redundant `.gitkeep` placeholders, verified `.gitignore`/`.env.example`, and added `backend/app/database/reset_demo.py` (dev-guarded demo reset + sample document re-ingestion).

## Next Step
- **All 12 planned phases are complete.** Capture UI screenshots (`docs/screenshots/*.png`), record your demo walkthrough, verify `[VERIFY]` references in `docs/report/10_conclusion_and_references.md`, and push to GitHub.
