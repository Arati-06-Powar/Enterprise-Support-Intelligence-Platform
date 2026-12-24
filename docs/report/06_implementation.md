# Chapter 6: Implementation

## 6.1 Backend Service Implementation (`backend/app/`)

The FastAPI backend is organized into clean, typed subsystems with configuration managed centrally via Pydantic (`app/config.py` reading environment variables from `.env` without hardcoded secrets):

- **Authentication & RBAC (`app/security/`):** `passwords.py` uses Argon2id (`pwdlib[argon2]`); `jwt.py` issues and validates HS256 JWT tokens; `dependencies.py` implements `get_current_user` and `require_roles(...)` across four roles (`employee`, `support_agent`, `hr`, `admin`).
- **Ingestion & Indexing (`app/ingestion/`, `app/retrieval/indexer.py`):** `parsers.py` supports PDF (`pypdf`), DOCX (`python-docx`), and TXT; `service.py` enforces department/access-level validation, checksum deduplication, version deactivation on upgrade, and incremental indexing (unchanged chunk hashes skip re-embedding).
- **Search & Reranking (`app/retrieval/`):** `search.py` builds SQL `WHERE` ACL predicates first and supports `vector`, `keyword`, `hybrid`, and `hybrid_rerank` modes; `reranker.py` lazy-loads `CrossEncoder` safely under a thread lock.
- **LLM Wrapper (`app/llm/`):** `BaseLLM` defines `generate(messages)` with Groq (`GroqLLM`) as default (`httpx`, configurable timeout and exponential retry, returning token usage) and `FakeLLM` for offline CI/testing.
- **LangGraph Workflow (`app/agents/`):** `graph.py` wires all 9 nodes with conditional routing; `checkpointer.py` attaches `PostgresSaver` keyed by `thread_id = conversation_id`; `tools.py` restricts ticket queries by ownership and role.
- **Ticket Classifier (`app/ml/`):** `MLTicketClassifier` loads versioned `category_model.joblib` and `priority_model.joblib` behind `TicketClassifierInterface`, falling back to `StubTicketClassifier` when `CLASSIFIER_BACKEND=stub`.
- **Evaluation Pipeline (`app/evaluation/`):** Supports isolated `eval_exp` schema sweeps without touching production tables, `DiskLLMCache` for rate-limit resumability, and MLflow + `evaluation_runs` logging.

## 6.2 Frontend Implementation (`frontend/src/`)

The React 18 SPA uses `react-router-dom` and a centralized fetch client (`services/api.js`) that stores JWT tokens in memory + `sessionStorage` and triggers automatic sign-out on `401`:
- **Employee Assistant (`AssistantPage.jsx`):** Conversation sidebar, multi-turn chat, expandable source citations showing filename/page/score, highlighted abstention cards, 👍/👎 feedback (`POST /api/feedback`), quick ticket creation with ML preview, and paused HITL approval banners.
- **Tickets (`TicketsPage.jsx`):** Employee own-tickets view and support agent/admin all-tickets triage editor (`PATCH /api/tickets/{id}`).
- **Admin Panel (`AdminPage.jsx`):** Role-scoped document upload and ACL listing (`hr`/`admin`), pending approvals approve/reject workflow (`support_agent`/`admin`), and filterable audit logs (`admin`).
- **AI Evaluation Dashboard (`EvaluationPage.jsx`):** Admin-only view consuming `GET /api/admin/metrics` and `GET /api/admin/experiments` with explicit measurement caveats.

## 6.3 Containerization & CI (`docker-compose.yml`, `.github/workflows/ci.yml`)

- Multi-container Compose starts `pgvector/pgvector:pg16`, FastAPI (CPU `torch` + `entrypoint.sh` applying `alembic upgrade head` and dev-only seeding), Nginx (`5173:80` serving React + proxying `/api/`), and an optional `--profile mlflow` UI container.
- GitHub Actions runs three jobs: `backend` (Postgres `pgvector` service, synthetic ticket ML training, mocked-embedding `pytest`), `frontend` (`npm ci`, Vitest, `vite build`), and `docker` (`docker compose build backend frontend`).
