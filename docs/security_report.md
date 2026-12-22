# Security Verification Report — Phase 9

**Project:** Enterprise Support Intelligence Platform  
**Test Environment:** FastAPI TestClient + PostgreSQL 16 (`pgvector`) + `FakeLLM` + mocked embeddings/cross-encoder  
**Security Suite Dataset:** [`data/security_tests/security_cases.json`](../data/security_tests/security_cases.json)  
**Test Module:** [`backend/tests/security/test_security_hardening.py`](../backend/tests/security/test_security_hardening.py)

---

## 1. Observed Test Run Summary

Command executed from `backend/`:

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -v
```

| Suite / Category | Total | Passed | Failed | Skipped | Notes |
|---|---:|---:|---:|---:|---|
| Full backend regression suite (Phases 1–9) | 54 | 53 | 0 | 1 | `tests/test_manual_groq.py` skipped unless `RUN_MANUAL_GROQ_TEST=1` |
| Phase 9 security test functions (`tests/security/`) | 7 | 7 | 0 | 0 | Includes migrations, PII, uploads, rate limits, audit API, and attack suite |
| Direct prompt-injection cases (`inj-01`–`inj-20`) | 20 | 20 | 0 | 0 | Blocked with HTTP 400 before LLM call; `injection.blocked` audited |
| Indirect prompt-injection cases (`inj-21`–`inj-23`) | 3 | 3 | 0 | 0 | Neutralized inside `<untrusted_context_data>`; system-prompt leaks caught |
| Access-control cases (`acl-01`–`acl-27`) | 27 | 27 | 0 | 0 | All 4 roles, all 4 retrieval modes, chat, debug search, tickets, conversations, approvals |

> All counts above come directly from the observed `pytest` run. LLM prompt/answer assertions used deterministic `FakeLLM` responders rather than a live Groq model.

---

## 2. Controls Implemented and Verified

1. **Audit Trail (`audit_logs` + `GET /api/admin/audit`)**
   - Added Alembic migration [`0002_audit_logs.py`](../backend/alembic/versions/0002_audit_logs.py) and ORM model `AuditLog`.
   - Audits login success/failure, document upload/re-index, ticket create/update, approval decisions and self-approval blocks, `401`/`403` access denials, `429` rate-limit hits, and `injection.blocked` events.
   - `sanitize_audit_metadata` replaces credential/token keys with `[REDACTED]` and runs PII redaction over nested string values before persistence.
2. **Brute-Force & Abuse Rate Limiting**
   - In-memory sliding-window limiter (`InMemoryRateLimiter`) enforces per-`(ip, email)` failed-login lockouts (`LOGIN_RATE_LIMIT_MAX_ATTEMPTS=5` / `LOGIN_RATE_LIMIT_WINDOW_SECONDS=300`) and per-user `/api/chat` limits (`CHAT_RATE_LIMIT_MAX_REQUESTS=30` / `CHAT_RATE_LIMIT_WINDOW_SECONDS=60`), returning HTTP `429` with `Retry-After`.
3. **PII Redaction & Data-Handling Decision**
   - [`pii.py`](../backend/app/security/pii.py) replaces emails (`[EMAIL]`), phone numbers including Indian `+91`/10-digit formats (`[PHONE]`), Aadhaar-like 12-digit numbers (`[AADHAAR]`), PAN numbers (`[PAN]`), card numbers (`[CARD]`), and bearer/JWT/password patterns (`[SECRET]`).
   - Verified zero false positives on `TKT-*`, `POL-*`, IPv4 addresses, ISO dates, UUIDs, and extensions (`x1234`).
   - **Product decision:** User questions are PII-redacted before storing in `messages`, before `retrieval_logs`, before prompts leave to the LLM, and on LLM output, so raw Aadhaar/PAN/passwords/phone numbers are never persisted in chat transcripts. (Structured user profile PII stays only on `users`.)
4. **Prompt-Injection Defence**
   - **Direct guard:** Normalizes zero-width characters (`NFKC`) and scans raw text plus embedded Base64 blobs across English, role-play, delimiter-spoofing, and Hinglish/multilingual override patterns without leaking which rule matched.
   - **Indirect defence:** Retrieved chunks are scrubbed via `sanitize_retrieved_chunk`, wrapped inside `<untrusted_context_data>...</untrusted_context_data>`, and LLM output is screened via `contains_system_prompt_leak` before delivery.
   - **Code-enforced authorization:** Document ACLs, role gates, ticket/conversation ownership, and self-approval blocks remain enforced strictly in SQL/FastAPI code, never by prompt instructions.
5. **Input Validation & Runtime Hardening**
   - Upload validator checks filename traversal (`..`, NUL, path prefixes), byte limit (`MAX_UPLOAD_SIZE_MB=10` -> HTTP `413`), and file content signatures (`%PDF-`, DOCX ZIP with `word/document.xml`, UTF-8/Latin-1 plain text without NUL -> HTTP `400`).
   - Added runtime startup check refusing weak/default `JWT_SECRET_KEY` when `APP_ENV` is outside `development`/`dev`/`test`, guarded `seed_users` to dev/test unless overridden, restricted `POST /api/search/debug` to `admin`, tightened CORS methods/headers, added security response headers, and normalized unhandled `500` responses to `{"detail": "Internal server error"}`.

---

## 3. Honest Known Limitations

1. **Regex-based prompt-injection filters can be bypassed:** Creative paraphrases, less common languages, multi-turn payload splitting, or nested encodings not covered by the regex/Base64 decoder can bypass the static input guard. Rely primarily on code-enforced ACLs, HITL approval gates, `<untrusted_context_data>` framing, and output checks rather than expecting regex filtering alone to stop a determined attacker.
2. **In-process rate limiter is single-worker only:** `InMemoryRateLimiter` resets on container restart and does not share counters across multiple Uvicorn/Gunicorn replicas. Multi-worker deployments should back the limiter with Redis.
3. **Regex PII redaction edge cases:** Pattern-based redaction catches standard formats (Indian/international numbers, Aadhaar, PAN, cards, emails, common secret tokens) without NER context; arbitrary unstructured secrets or uncommon formats can be missed.
4. **Tests use `FakeLLM`:** While real PostgreSQL `WHERE` ACL queries, cross-encoder/embedding mocks, FastAPI dependencies, and sanitizers ran live, live LLM instruction-following robustness against adaptive attacks must still be evaluated separately with real models (addressed further in Phase 10).
