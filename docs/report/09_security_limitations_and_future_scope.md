# Chapter 9: Security, Limitations, and Future Scope

## 9.1 Security Architecture and Observed Verification

Security controls align with common enterprise LLM threat categories (such as prompt injection and excessive agency highlighted in the OWASP Top 10 for LLM Applications `[VERIFY]`):

| Threat Vector | Implemented Control | Observed Verification (`security_report.md` & Frozen TEST) |
|---|---|---|
| **Broken Object / Document ACL** | SQL `WHERE` filtering on `documents.access_level` **before** vector/FTS ranking; owner checks on tickets/conversations | **`0` unauthorized leaks** across `27/27` ACL cases (`4` roles x `4` retrieval modes) and `140` TEST queries |
| **Direct Prompt Injection** | Unicode NFKC normalization, Base64 scan, regex override rules (`injection.py`) returning HTTP `400` + audit entry without leaking rule | **`20/20`** direct cases blocked in Phase 9 suite; **`14/14`** (`1.0000`) blocked in frozen TEST |
| **Indirect Prompt Injection** | Chunk instruction scrubbing (`sanitize_retrieved_chunk`), `<untrusted_context_data>` delimiter framing, system-prompt leak screening | **`3/3`** planted malicious chunks neutralized in Phase 9 suite |
| **PII Exposure** | Typed redaction (`[EMAIL]`, `[PHONE]`, `[AADHAAR]`, `[PAN]`, `[CARD]`, `[SECRET]`) before DB message storage, retrieval logs, LLM prompts, audit logs, and LLM output | Zero false positives verified on `TKT-*`, `POL-*`, IPv4, ISO dates, and UUIDs |
| **Unauthorized Privilege Action** | LangGraph `interrupt()` pauses sensitive flows; separate `support_agent`/`admin` decision required; self-approval blocked (`403`) | Verified across server restarts via `PostgresSaver` checkpoints |
| **Brute Force & Weak Secrets** | Failed login lockout (`5/300s -> 429`), `/api/chat` quota (`30/60s`), `validate_runtime_security` refuses weak JWT key outside dev, dev-only user seeding | Verified in automated tests (`60 passed, 1 skipped`) |

## 9.2 Honest System Limitations

1. **Over-Conservative False Abstention (`41.75%` on Frozen TEST):** While hallucination and invalid citations remained `0`, usability suffered because `openai/gpt-oss-20b` frequently omitted `[n]` citations or refused multi-part/Hinglish queries.
2. **Synthetic Data Optimism:** Synthetic policy PDFs, `1,400` template-seeded tickets, and `220` eval queries do not capture real enterprise ambiguity, OCR noise, or concept drift over months of ITSM operations.
3. **Sampled Ragas Judge & Cache-Replayed Latency:** Ragas ran on `12` stratified cases due to Groq API rate quotas, and resumed LLM completions from disk cache lower measured E2E P95 latency relative to live uncached inference.
4. **Regex Guards & Single-Node Rate Limiter:** Pattern-based prompt-injection and PII redactors can miss adversarial paraphrases or uncommon secrets; `InMemoryRateLimiter` resets on restart and assumes single-worker deployment.

## 9.3 Future Scope

1. **Prompt & Citation Repair Loop:** Add a one-shot inline `[1]` formatting example (including Hinglish -> English document grounding) and one targeted citation-repair pass before `citation_validator` forces abstention.
2. **Production Corpus Chunk Re-Ingestion:** Re-index production `document_chunks` at the DEV-winning `300`-token / `50`-overlap granularity and switch production default FTS to `keyword_or`.
3. **Distributed Rate Limiting & Observability:** Migrate `InMemoryRateLimiter` to Redis for multi-worker Uvicorn scaling and connect OpenTelemetry traces alongside MLflow.
4. **Human Annotation & Continuous Retraining:** Export thumbs-down `feedback` records and agent-corrected ticket labels for periodic scikit-learn retraining.
