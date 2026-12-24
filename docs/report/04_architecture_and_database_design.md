# Chapter 4: System Architecture and Database Design

## 4.1 High-Level Runtime Architecture

The system follows a containerized 3-tier architecture documented in full in [docs/architecture.md](../architecture.md):

1. **Client & Reverse Proxy Tier:** React 18 SPA bundled via Vite and served by `nginx:1.27-alpine` on port `5173`. Nginx serves static bundle routes via SPA fallback and proxies `/api/*` traffic to the FastAPI container (`backend:8000`) with a `15 MB` upload limit.
2. **Application & Orchestration Tier:** FastAPI (`uvicorn`) exposes REST endpoints guarded by Argon2id/PyJWT authentication, role dependencies (`require_roles`), sliding-window rate limits, PII redaction, security headers, and a compiled LangGraph `StateGraph`.
3. **Persistence & ML Tier:** PostgreSQL 16 (`pgvector/pgvector:pg16`) stores relational tables, 384-d `HNSW` vector indexes, `GIN` full-text indexes, and LangGraph `PostgresSaver` checkpoints; trained ticket classifier pipelines (`joblib`) and MLflow experiment logs reside in mounted artifact directories.

## 4.2 LangGraph Stateful Orchestration Design

Rather than splitting logic across autonomous communicating agents (which adds coordination failure modes and non-determinism), all conversational logic lives inside **one** `StateGraph` (`backend/app/agents/graph.py`) with 9 specialized nodes:

1. `request_router` — Classifies user input into `knowledge_question`, `troubleshooting`, `new_ticket`, `ticket_status`, `sensitive_action`, or `unsupported` using strict JSON output.
2. `query_rewriter` — Rewrites follow-up queries using prior conversation turns.
3. `retriever` — Executes ACL-pre-filtered hybrid search + cross-encoder reranking and logs retrieval telemetry.
4. `confidence_gate` — Evaluates mode-aware evidence thresholds (`rerank_min_score` / `rag_min_score` / `keyword_min_score`) and short-circuits to abstention when evidence is weak.
5. `answer_generator` — Builds an injection-hardened prompt (`<untrusted_context_data>`) requiring `[n]` citations.
6. `citation_validator` — Redacts output PII, scans for system-prompt leaks, strips invalid `[n]` citations, and overrides uncited outputs with abstention.
7. `ticket_classifier` — Predicts category, priority, team, and confidence via `MLTicketClassifier` (or `StubTicketClassifier`).
8. `approval_handler` — Creates a `pending` row in `approvals` and pauses graph execution via LangGraph `interrupt()`.
9. `tool_executor` — Runs role-checked `create_ticket` or owner-scoped `get_ticket_status` operations.

## 4.3 Database Design

PostgreSQL stores **12 domain tables** managed via Alembic migrations (`0001_initial_schema.py` and `0002_audit_logs.py`) plus LangGraph checkpoint tables (detailed ER diagram in [docs/database_design.md](../database_design.md)):

- **Identity & Knowledge:** `users`, `documents` (checksum, version, department, `access_level`, `is_active`), `document_chunks` (`vector(384)` with `HNSW` cosine ops + `TSVECTOR` with `GIN` index).
- **Conversation & Telemetry:** `conversations` (`id` doubles as `thread_id`), `messages` (PII-redacted content + JSONB citations), `retrieval_logs` (mode, ranks/scores, latency, unauthorized attempt counter).
- **Ticketing & Governance:** `support_tickets`, `ticket_events`, `approvals` (requester, decider, status, reason), `feedback`, `audit_logs`.
- **Evaluation:** `evaluation_runs` storing benchmark configurations, metrics JSONB, and `mlflow_run_id`.
