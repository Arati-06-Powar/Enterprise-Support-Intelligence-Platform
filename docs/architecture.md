# System Architecture — Enterprise Support Intelligence Platform

This document describes the runtime layers, data flows, and single-graph LangGraph design of the **Enterprise Support Intelligence Platform**.

---

## 1. Layered Architecture Overview

| Layer | Responsibility | Key Modules |
|---|---|---|
| **Presentation & Edge** | Role-aware React SPA served by Nginx; `/api/` reverse proxy with 15 MB body limit | [frontend/src/App.jsx](../../frontend/src/App.jsx), [frontend/nginx.conf](../../frontend/nginx.conf) |
| **Security & Middleware** | JWT auth, 4-role RBAC, sliding-window rate limits, security headers, generic `500` masking, audit logging | [backend/app/main.py](../../backend/app/main.py), [backend/app/security/](../../backend/app/security/) |
| **Ingestion & Indexing** | PDF/DOCX/TXT extraction, text cleaning, heading/paragraph chunking (`500–700` tokens, `75` overlap), SHA-256 dedup & re-indexing, L2-normalized SentenceTransformer vectors + Postgres `tsvector` | [backend/app/ingestion/](../../backend/app/ingestion/), [backend/app/retrieval/indexer.py](../../backend/app/retrieval/indexer.py) |
| **Hybrid Retrieval Engine** | SQL ACL pre-filtering **before** ranking; `pgvector` HNSW cosine + GIN `tsvector` merged via RRF (`k=60`); `CrossEncoder` rerank of top `20` | [backend/app/retrieval/search.py](../../backend/app/retrieval/search.py), [backend/app/retrieval/reranker.py](../../backend/app/retrieval/reranker.py) |
| **Agentic Workflow** | Single stateful LangGraph `StateGraph` with `PostgresSaver` checkpointing, abstention gating, citation verification, and HITL `interrupt()` | [backend/app/agents/graph.py](../../backend/app/agents/graph.py) |
| **Ticket ML Subsystem** | Pluggable `TicketClassifierInterface` serving `LogisticRegression` (category) + `Calibrated LinearSVC` (priority) with confidence triage fallback | [backend/app/ml/](../../backend/app/ml/) |
| **Evaluation & Observability** | Ragas `0.2.15` custom Groq/SentenceTransformer adapters, disk LLM cache, isolated `eval_exp` schema, MLflow runs, `GET /api/admin/metrics` & `/api/admin/experiments` | [backend/app/evaluation/](../../backend/app/evaluation/), [experiments/](../../experiments/) |

---

## 2. Core Data Flows

### A. Document Ingestion & Indexing Flow
1. An authenticated `hr` or `admin` user submits `POST /api/documents` with `file`, `department`, `access_level` (`public`, `internal`, `hr-restricted`), optional `title`, and `version`.
2. [validation.py](../../backend/app/security/validation.py) enforces upload size (`<= 10 MB`), filename traversal safety, and file content signatures (`%PDF-`, DOCX ZIP containing `word/document.xml`, or clean UTF-8/Latin-1 text).
3. [service.py](../../backend/app/ingestion/service.py) computes SHA-256 checksum deduplication, splits pages into heading/paragraph-aware `500–700` token chunks (`75`-token overlap), deactivates prior versions when `version` increments, and saves `documents` + `document_chunks`.
4. [indexer.py](../../backend/app/retrieval/indexer.py) batches unchanged-hash-aware `all-MiniLM-L6-v2` embeddings (384-d, L2-normalized) and updates Postgres `content_tsv` (`TSVECTOR`).

### B. ACL-Pre-Filtered Hybrid Retrieval Flow
1. The user's `role` comes strictly from the verified JWT (`employee`, `support_agent`, `hr`, `admin`) and is injected into graph state in code.
2. Both `vector_search` and `keyword_search` in [search.py](../../backend/app/retrieval/search.py) filter permitted `documents.access_level` values (`public`/`internal` for standard roles; `hr-restricted` unlocked only for `hr`/`admin`) inside the SQL `WHERE` clause **before** `LIMIT` or distance ranking.
3. Reciprocal Rank Fusion merges vector and FTS ranks via:
   $$\text{RRF}(d) = \sum_{s \in \{\text{vec}, \text{fts}\}} \frac{1}{k + \text{rank}_s(d)}, \quad k = 60$$
4. Up to `RERANK_TOP_N=20` already-permitted candidates pass into `cross-encoder/ms-marco-MiniLM-L-6-v2`, returning the top `RAG_TOP_K=5` chunks and logging scores/latency to `retrieval_logs`.

### C. Chat, PII Defence & Human-in-the-Loop Flow
1. `POST /api/chat` applies per-user sliding-window rate limits (`30 / 60s`), direct prompt-injection screening (`injection.py`), and PII redaction (`pii.py`) before persisting the turn or calling the LLM.
2. The compiled LangGraph executes with `thread_id = str(conversation_id)` persisted in PostgreSQL (`PostgresSaver`).
3. If the routed intent is `sensitive_action`, `approval_handler` inserts a `pending` row in `approvals` and pauses via LangGraph `interrupt()`. A separate authorized reviewer (`support_agent` or `admin`, self-approval blocked) calls `POST /api/approvals/{id}/decision`, resuming execution with `Command(resume=...)`.

---

## 3. Single Stateful LangGraph Diagram

The entire agent workflow lives in one graph inside [`build_support_graph`](../../backend/app/agents/graph.py):

```mermaid
flowchart TD
    Start((START)) --> Router["request_router<br/>(strict JSON intent classification)"]

    Router -->|"knowledge_question / troubleshooting"| Rewriter["query_rewriter<br/>(follow-up resolution with history)"]
    Router -->|"new_ticket"| Clf["ticket_classifier<br/>(ML Category + Priority + Triage < 0.55)"]
    Router -->|"ticket_status"| Tools["tool_executor<br/>(owner-scoped lookup / create)"]
    Router -->|"sensitive_action"| Approval["approval_handler<br/>(create pending row + LangGraph interrupt)"]
    Router -->|"unsupported"| End((END))

    Rewriter --> Retriever["retriever<br/>(SQL ACL -> hybrid_rerank -> RetrievalLog)"]
    Retriever --> Gate["confidence_gate<br/>(mode-aware min score check)"]

    Gate -->|"weak evidence -> abstain"| End
    Gate -->|"sufficient evidence"| Gen["answer_generator<br/>(<untrusted_context_data> grounded prompt)"]

    Gen --> Validator["citation_validator<br/>(strip fake [n], leak check, abstain if 0 valid)"]
    Validator --> End

    Clf --> Tools
    Tools --> End

    Approval -->|"decision == approved (via Command resume)"| Tools
    Approval -->|"decision == rejected"| End
```

### Node Responsibilities & Safety Invariants
- **`request_router`:** Parses strict JSON intent (`knowledge_question`, `troubleshooting`, `new_ticket`, `ticket_status`, `sensitive_action`, `unsupported`), safely falling back if output is malformed.
- **`confidence_gate`:** Calls `should_abstain(...)` using mode-specific thresholds (`rag_min_score` for vector, `rerank_min_score` for `hybrid_rerank`, `keyword_min_score` for FTS) so low-confidence queries return the fixed refusal message **without invoking the answer LLM**.
- **`citation_validator`:** Scans PII, runs `contains_system_prompt_leak`, removes hallucinated `[n]` indices outside `1..len(retrieved_chunks)`, and forces abstention if zero valid citations remain.
- **`approval_handler`:** Guarantees privileged operations pause cleanly across process/container restarts until an authorized non-requester submits an approval decision.
