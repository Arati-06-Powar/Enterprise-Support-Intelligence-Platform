# API Documentation — Enterprise Support Intelligence Platform

Base URLs:
- **Through Nginx (Docker Compose):** `http://localhost:5173/api/...`
- **Direct FastAPI (local dev):** `http://localhost:8000/api/...` (interactive OpenAPI docs available at `/docs`)

All protected routes expect an `Authorization: Bearer <jwt>` header obtained from `POST /api/auth/login`. Unauthorized requests return `401`; insufficient role or ownership checks return `403`.

---

## 1. Endpoints Overview

| Method & Path | Required Role | Description | Source |
|---|---|---|---|
| `GET /api/health` | Public | Database & `pgvector` connectivity probe (`200` ok / `503` degraded) | [health.py](../../backend/app/api/health.py) |
| `POST /api/auth/login` | Public (rate-limited) | Verify email/password (Argon2id), return HS256 JWT; `5` failures/`300s` -> `429` | [auth.py](../../backend/app/api/auth.py) |
| `GET /api/auth/me` | Any authenticated | Return current authenticated user profile | [auth.py](../../backend/app/api/auth.py) |
| `GET /api/auth/admin-only` | `admin` | Admin RBAC probe endpoint | [auth.py](../../backend/app/api/auth.py) |
| `POST /api/documents` | `hr`, `admin` | Upload `.pdf`/`.docx`/`.txt` (`<=10 MB`, magic-byte checked), chunk, deduplicate & index | [documents.py](../../backend/app/api/documents.py) |
| `GET /api/documents` | Any authenticated | List ACL-permitted active documents | [documents.py](../../backend/app/api/documents.py) |
| `GET /api/documents/{document_id}` | Any authenticated | Retrieve document metadata + chunks if permitted by ACL (`403` otherwise) | [documents.py](../../backend/app/api/documents.py) |
| `POST /api/search/debug` | `admin` | Inspect raw `vector`, `keyword`, `hybrid`, or `hybrid_rerank` chunks & scores | [search.py](../../backend/app/api/search.py) |
| `POST /api/chat` | Any authenticated (rate-limited) | Run stateful LangGraph turn (`30/60s` quota, injection guard, PII redaction) | [chat.py](../../backend/app/api/chat.py) |
| `GET /api/conversations` | Any authenticated | List conversations owned by the caller | [chat.py](../../backend/app/api/chat.py) |
| `GET /api/conversations/{conversation_id}` | Owner or `admin` | Fetch full message transcript for one conversation (`403` for non-owners) | [chat.py](../../backend/app/api/chat.py) |
| `POST /api/tickets/classify` | Any authenticated | Preview ML category, priority, assigned team, confidence, and triage flag | [tickets.py](../../backend/app/api/tickets.py) |
| `POST /api/tickets` | Any authenticated | Create support ticket with automatic ML classification + audit event | [tickets.py](../../backend/app/api/tickets.py) |
| `GET /api/tickets` | Any authenticated | Own tickets for `employee`/`hr`; all tickets for `support_agent`/`admin` | [tickets.py](../../backend/app/api/tickets.py) |
| `GET /api/tickets/{ticket_id}` | Owner or `support_agent`/`admin` | Fetch ticket details + lifecycle events | [tickets.py](../../backend/app/api/tickets.py) |
| `PATCH /api/tickets/{ticket_id}` | `support_agent`, `admin` | Update status, priority, or assigned team | [tickets.py](../../backend/app/api/tickets.py) |
| `GET /api/approvals` | `support_agent`, `admin` | List approvals (optional `?status=pending` filter) | [approvals.py](../../backend/app/api/approvals.py) |
| `POST /api/approvals/{approval_id}/decision` | `support_agent`, `admin` | Approve/reject paused action & resume LangGraph (`403` on self-approval) | [approvals.py](../../backend/app/api/approvals.py) |
| `POST /api/feedback` | Any authenticated | Submit thumbs rating (`1` or `-1`) + redacted comment for message/ticket | [feedback.py](../../backend/app/api/feedback.py) |
| `GET /api/admin/metrics` | `admin` | Latest frozen TEST / evaluation scorecard + live DB counters | [admin.py](../../backend/app/api/admin.py) |
| `GET /api/admin/experiments` | `admin` | Saved Phase 6/8/10 CSV & JSON experiment tables | [admin.py](../../backend/app/api/admin.py) |
| `GET /api/admin/audit` | `admin` | Paginated, filterable security & governance audit log stream | [admin.py](../../backend/app/api/admin.py) |

---

## 2. Example Requests

### Authenticate (`POST /api/auth/login`)
```bash
curl -X POST http://localhost:5173/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "employee@example.com", "password": "EmployeeTestPass123!"}'
```

### Chat with Grounded Citations (`POST /api/chat`)
```bash
curl -X POST http://localhost:5173/api/chat \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the minimum corporate SSO password length?"}'
```

Key response fields:
- `conversation_id`: UUID linking LangGraph `thread_id`
- `intent`: `knowledge_question | troubleshooting | new_ticket | ticket_status | sensitive_action | unsupported`
- `answer`: PII-redacted response containing verified `[n]` citations
- `citations`: list of `{index, chunk_id, document_id, title, filename, page, score}`
- `abstained`: `true` if confidence gate or citation validator abstained
- `approval_id` / `approval_status`: populated when paused at HITL `interrupt()`

### Classify & Create Ticket (`POST /api/tickets/classify`, `POST /api/tickets`)
```bash
curl -X POST http://localhost:5173/api/tickets/classify \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"text": "CorpVPN hangs at Waiting for MFA and I cannot reach staging DB"}'
```

### Decide a Pending Approval (`POST /api/approvals/{approval_id}/decision`)
```bash
curl -X POST http://localhost:5173/api/approvals/<APPROVAL_UUID>/decision \
  -H "Authorization: Bearer <AGENT_OR_ADMIN_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"decision": "approved", "reason": "Verified manager authorization"}'
```

### Submit Answer Feedback (`POST /api/feedback`)
```bash
curl -X POST http://localhost:5173/api/feedback \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"message_id": "<ASSISTANT_MESSAGE_UUID>", "rating": 1, "comment": "Clear citation"}'
```

---

## 3. Related Technical Reports
- **Security Controls & Test Suite:** [docs/security_report.md](./security_report.md)
- **Evaluation Methodology & Frozen TEST Report:** [docs/evaluation_report.md](./evaluation_report.md)
- **Ticket Classifier Model Card (`v1`):** [backend/ml_artifacts/ticket_classifier/v1/model_card.md](../backend/ml_artifacts/ticket_classifier/v1/model_card.md)
- **Deployment & Env Vars:** [docs/deployment.md](./deployment.md)
