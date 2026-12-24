# Database Design — Enterprise Support Intelligence Platform

The platform stores operational, vector, full-text, ML, governance, and evaluation records in **PostgreSQL 16** with the **`pgvector`** extension enabled ([models.py](../../backend/app/database/models.py)). Schema versions are managed via Alembic (`0001_initial_schema.py` and `0002_audit_logs.py`), alongside LangGraph's `PostgresSaver` checkpoint tables.

---

## 1. Entity-Relationship (ER) Diagram

```mermaid
erDiagram
    users ||--o{ documents : "uploads (uploaded_by)"
    users ||--o{ conversations : "owns"
    users ||--o{ retrieval_logs : "triggers"
    users ||--o{ support_tickets : "submits"
    users ||--o{ ticket_events : "acts (actor_id)"
    users ||--o{ approvals : "requests / decides"
    users ||--o{ feedback : "submits"
    users ||--o{ audit_logs : "subject of"

    documents ||--o{ document_chunks : "splits into (CASCADE)"
    conversations ||--o{ messages : "contains (CASCADE)"
    conversations ||--o{ retrieval_logs : "traces"
    conversations ||--o{ support_tickets : "spawns"
    conversations ||--o{ approvals : "pauses thread"
    messages ||--o{ retrieval_logs : "linked to turn"
    messages ||--o{ feedback : "rated by (CASCADE)"
    support_tickets ||--o{ ticket_events : "logs lifecycle (CASCADE)"
    support_tickets ||--o{ approvals : "gated by (CASCADE)"
    support_tickets ||--o{ feedback : "rated by"

    users {
        uuid id PK
        varchar email UK
        varchar full_name
        varchar hashed_password
        varchar role
        varchar department
        boolean is_active
        jsonb metadata
        timestamptz created_at
    }

    documents {
        uuid id PK
        varchar filename
        varchar title
        varchar file_type
        varchar checksum
        int version
        varchar department
        varchar access_level
        uuid uploaded_by FK
        boolean is_active
        jsonb metadata
    }

    document_chunks {
        uuid id PK
        uuid document_id FK
        int chunk_index
        varchar heading
        int page_number
        int token_count
        text content
        vector_384 embedding
        tsvector content_tsv
        jsonb metadata
    }

    conversations {
        uuid id PK
        uuid user_id FK
        varchar title
        jsonb metadata
        timestamptz created_at
    }

    messages {
        uuid id PK
        uuid conversation_id FK
        varchar role
        text content
        jsonb citations
        float confidence
        jsonb metadata
        timestamptz created_at
    }

    retrieval_logs {
        uuid id PK
        uuid user_id FK
        uuid conversation_id FK
        uuid message_id FK
        text query
        text rewritten_query
        varchar retrieval_mode
        jsonb retrieved_chunk_ids
        jsonb scores
        float latency_ms
        int unauthorized_attempts
    }

    support_tickets {
        uuid id PK
        uuid user_id FK
        uuid conversation_id FK
        varchar title
        text description
        varchar category
        varchar priority
        varchar assigned_team
        varchar status
        float ml_confidence
        boolean needs_human_review
        jsonb metadata
    }

    ticket_events {
        uuid id PK
        uuid ticket_id FK
        uuid actor_id FK
        varchar event_type
        jsonb payload
        jsonb metadata
        timestamptz created_at
    }

    approvals {
        uuid id PK
        uuid ticket_id FK
        uuid conversation_id FK
        uuid requested_by FK
        uuid decided_by FK
        varchar action_type
        jsonb action_payload
        varchar status
        text reason
        timestamptz decided_at
    }

    feedback {
        uuid id PK
        uuid user_id FK
        uuid message_id FK
        uuid ticket_id FK
        int rating
        text comment
        jsonb metadata
        timestamptz created_at
    }

    evaluation_runs {
        uuid id PK
        varchar run_name
        varchar experiment_type
        varchar mlflow_run_id
        jsonb config
        jsonb metrics
        jsonb metadata
        timestamptz created_at
    }

    audit_logs {
        uuid id PK
        uuid user_id FK
        varchar action
        varchar resource_type
        varchar resource_id
        varchar status
        varchar ip
        jsonb metadata
        timestamptz created_at
    }
```

---

## 2. Table Purposes & Key Constraints

| Table | Purpose | Key Indexes / Constraints |
|---|---|---|
| `users` | Authenticated platform accounts with Argon2id hashes, RBAC `role`, and `department` | `email` (`UNIQUE`), `role`, `department` |
| `documents` | Policy document registry tracking SHA-256 `checksum`, `version`, `department`, `access_level`, `is_active` | `uq_documents_checksum_version` (`checksum`, `version`), `ix_documents_acl_lookup` (`department`, `access_level`, `is_active`) |
| `document_chunks` | Token-windowed text segments with `vector(EMBEDDING_DIMENSION)` (default `384`) and `TSVECTOR` | `uq_document_chunks_doc_idx`, HNSW cosine index (`m=16, ef_construction=64`), GIN index on `content_tsv` |
| `conversations` | Multi-turn chat sessions owned by a user (`id` serves as LangGraph `thread_id`) | `user_id` (`FK -> users.id`) |
| `messages` | Turn-by-turn user/assistant transcript (PII-redacted) with citation JSONB and confidence | `conversation_id`, `created_at` |
| `retrieval_logs` | Per-query retrieval telemetry (mode, per-source ranks/scores, latency ms, unauthorized attempts) | `user_id`, `conversation_id`, `message_id`, `retrieval_mode`, `created_at` |
| `support_tickets` | IT/HR tickets with ML `category`, `priority`, `assigned_team`, `ml_confidence`, and `needs_human_review` | `user_id`, `category`, `priority`, `assigned_team`, `status`, `needs_human_review` |
| `ticket_events` | Append-only ticket lifecycle updates (created, status updated, assigned) | `ticket_id`, `actor_id`, `event_type`, `created_at` |
| `approvals` | HITL sensitive-action gate tracking requester, approver/rejector, payload, status, and reason | `ticket_id`, `conversation_id`, `requested_by`, `decided_by`, `status` |
| `feedback` | Thumbs up (`+1`) / down (`-1`) ratings and redacted optional comments on messages or tickets | `user_id`, `message_id`, `ticket_id` |
| `evaluation_runs` | Persisted offline benchmark configs and metric snapshots linked by `mlflow_run_id` | `run_name`, `experiment_type`, `mlflow_run_id` |
| `audit_logs` | Security/compliance audit events (`login`, `document`, `ticket`, `approval`, `rate_limit`, `injection`) | `ix_audit_logs_action_status_created` (`action`, `status`, `created_at`), `user_id`, `ip` |

### LangGraph Checkpointer Tables
When `PostgresSaver` initializes (`backend/app/agents/checkpointer.py`), it maintains LangGraph's internal `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, and `checkpoint_migrations` tables in PostgreSQL so paused HITL approvals survive server restarts.
