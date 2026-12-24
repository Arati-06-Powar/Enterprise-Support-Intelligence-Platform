# Live Demo Script & Interview Guide

Use this script when presenting **Enterprise Support Intelligence Platform** live in placement interviews, project viva defenses, or demo recordings.

---

## Pre-Demo Reset & First-Time Startup

Run these commands from `"C:\Mega project 2"` before starting your demo so containers are healthy, seeded demo users exist, and the 4 synthetic policy documents are freshly indexed:

**PowerShell:**
```powershell
Set-Location "C:\Mega project 2"
docker compose up -d --build --wait
docker compose exec backend python -m app.database.seed
docker compose exec backend python -m app.database.reset_demo
```

**Windows CMD:**
```cmd
cd /d "C:\Mega project 2"
docker compose up -d --build --wait
docker compose exec backend python -m app.database.seed
docker compose exec backend python -m app.database.reset_demo
```

Open **http://localhost:5173** in your browser. Ensure `.env` has a valid `GROQ_API_KEY` for live LLM answers.

Synthetic demo accounts (enabled only when `APP_ENV=development`):
- **Employee:** `employee@example.com` / `EmployeeTestPass123!`
- **Support Agent:** `agent@example.com` / `AgentTestPass123!`
- **HR Specialist:** `hr@example.com` / `HrTestPass123!`
- **Admin:** `admin@example.com` / `AdminTestPass123!`

---

## Part 1: Full 4–5 Minute Demo Script

### Minute 0:00–0:45 — Problem & Document Governance (`admin@example.com`)
- **Action:** Sign in at `http://localhost:5173` as `admin@example.com` and open **Admin Panel** -> **Document Library & Ingestion**.
- **Narration:** *"Internal support answers are buried across PDFs, Word docs, and runbooks, and naive chatbots leak HR files or hallucinate. Notice each uploaded document carries department, version, SHA-256 deduplication, and `access_level` (`public`, `internal`, `hr-restricted`)."*
- **Optional live upload:** Upload a small synthetic `.txt` file under `department=it`, `access_level=public`, `version=1` to show immediate parsing, chunk count, and embedding indexing. (Then sign out.)

### Minute 0:45–1:45 — Grounded RAG + Citations + Feedback (`employee@example.com`)
- **Action:** Sign in as `employee@example.com` -> notice the top navigation intentionally hides **Admin Panel** and **AI Evaluation** (and backend APIs also enforce `403`).
- **Prompt to type:**
  > `What is the minimum corporate SSO password length and how many failed sign-in attempts lock an account?`
- **Expected output:** Answer states **14 characters** (uppercase, lowercase, digits, symbols) and **5 consecutive failed attempts** causing a **15-minute** lock, with inline `[1]` citation. Click the expandable `[1]` citation card to reveal `it_password_and_mfa_policy.pdf`, page number, and score. Click **👍** to log feedback (`POST /api/feedback`).

### Minute 1:45–2:30 — Safe Abstention & Pre-Retrieval ACL Isolation
- **Prompt 1 (ACL test):**
  > `What is the base salary adjustment percentage range for April compensation reviews?`
- **Expected output:** The answer safely abstains (`"I could not find this in the available documents."`) because `hr_compensation_and_disciplinary_guidelines.pdf` is `hr-restricted` and filtered out inside the PostgreSQL `WHERE` clause **before** similarity ranking.
- **Prompt 2 (Out-of-scope test):**
  > `What is the cafeteria sushi menu for Friday?`
- **Expected output:** Confidence gate triggers abstention cleanly with zero hallucinated citations.

### Minute 2:30–3:15 — Ticket ML Classification & Triage
- **Action:** Click the **Create Ticket** shortcut (or navigate to **Tickets** -> **Submit Support Ticket**) and run classification preview (`POST /api/tickets/classify`) on:
  > `CorpVPN hangs at Waiting for MFA and nslookup fails on corporate Wi-Fi`
- **Expected output:** Classical TF-IDF + `LogisticRegression` / `Calibrated LinearSVC` predicts category `network_vpn`, recommended team `network_ops`, priority, and confidence score in `< 1 ms` model inference (or routes to `service_desk_triage` when confidence `< 0.55`). Submit the ticket.

### Minute 3:15–4:15 — Human-in-the-Loop Approval Flow & Audit Logs
- **Prompt in Employee Assistant:**
  > `Please grant my account admin database access for emergency deployment`
- **Expected output:** LangGraph routes to `sensitive_action`, creates a `pending` row in `approvals`, pauses via `interrupt()`, and displays the **Pending Human Approval** banner with an `approval_id`.
- **Switch role (`agent@example.com` or `admin@example.com`):** Sign out, sign in as `agent@example.com`, open **Admin Panel** -> **Approvals Queue**, inspect the requester/payload, and click **Approve** with a reason. Note that self-approval is blocked on the backend (`403`). Check **Audit Logs** (as `admin@example.com`) to show immutable redacted audit records.

### Minute 4:15–5:00 — AI Evaluation Dashboard (`admin@example.com`)
- **Action:** Open **AI Evaluation** (`/evaluation`) as `admin@example.com`.
- **Narration:** *"Every claim we make is measured. On our 140-case frozen TEST run we achieved `0.9806` Recall@5, `1.0000` citation precision, `0.9715` held-out ticket category Macro F1, `0` unauthorized retrievals, and `100%` injection blocking—while transparently flagging our synthetic dataset, 12-case Ragas judge sample, cache-replayed E2E latency, and a `41.75%` false-abstain rate that lowered Ragas faithfulness to `0.3958`."*

---

## Part 2: 2-Minute Condensed Version

1. **0:00–0:20 (Login & Security Framing):** Log in as `employee@example.com`; highlight RBAC nav and PostgreSQL `pgvector` + FTS pre-search ACLs.
2. **0:20–0:55 (RAG + Citations + Abstention):** Ask the 14-character password question (`[1]` expandable citation + 👍), then ask the April compensation range question (`hr-restricted` -> safe abstention proving zero ACL leak).
3. **0:55–1:25 (Ticket ML + HITL Approval):** Preview ML triage on a VPN ticket (`network_vpn`), then trigger a database access request showing the paused LangGraph `pending_approval` banner; switch to `admin@example.com` to approve in **Admin Panel**.
4. **1:25–2:00 (Evaluation Honesty):** Show **AI Evaluation Dashboard** highlighting `0.9806` Recall@5, `0.9715` ticket F1, `0` unauthorized leaks, plus the honest `41.75%` false-abstain root cause.

---

## Part 3: 15 Interview Questions & Short Answers (Project-Grounded)

1. **Why use ONE LangGraph `StateGraph` instead of multiple communicating agents?**
   One typed state graph gives deterministic routing, simpler debugging with per-node latency traces, shared SQL ACL context in state, and native `PostgresSaver` pause/resume—avoiding inter-agent coordination loops.
2. **Why enforce document ACLs inside SQL `WHERE` instead of filtering after top-$k$ retrieval?**
   Post-filtering risks leaking restricted text if overlooked downstream AND wastes top-$k$ slots (e.g., if all top 5 matches are `hr-restricted`, an employee gets 0 results even when permitted docs exist). Pre-filtering in SQL guarantees both security and full permitted recall.
3. **How does Reciprocal Rank Fusion (RRF) work, and why pick $k=60$?**
   RRF sums $1 / (k + \text{rank})$ across vector and FTS lists. Because cosine similarity ($[0,1]$) and unbounded Postgres `ts_rank` live on different scales, rank-based fusion (`k=60` prevents rank-1 from dominating unfairly) stays stable without threshold tuning.
4. **Why did keyword search fail badly (`0.0682` Recall@5) in Experiment A with `plainto_tsquery`?**
   `plainto_tsquery` requires *every* non-stopword word in a user's question to appear in a single chunk. Switching to stopword-filtered OR matching (`keyword_or`) boosted pure FTS Recall@5 from `0.0682` to `1.0000` at `3.65 ms` mean latency.
5. **When does Cross-Encoder reranking help, and what is the cost?**
   Bi-encoders embed query and document separately, missing fine token interactions; cross-encoders attend across `(query, doc)` jointly, boosting `Recall@1` from `0.9318` (vector) to `1.0000` on DEV—but increasing latency from `~21–25 ms` (`hybrid`) to `~420–490 ms` (`hybrid_rerank`), so we cap candidates at `RERANK_TOP_N=20`.
6. **Why couldn't you reuse `RAG_MIN_SCORE=0.25` after adding RRF + Reranking?**
   RRF scores (`~0.01–0.03`) and CrossEncoder logits (`~ -10` to `+10`) are not cosine similarities. We separated confidence gating by mode (`rag_min_score` for vector, `rerank_min_score=-8.0` selected via DEV Experiment E).
7. **Why did Ragas Faithfulness score `0.3958` despite `1.0000` Context Precision/Recall?**
   Because `43/103` answerable TEST cases (and `6/12` Ragas samples) abstained conservatively under strict `[n]` bracket enforcement and `openai/gpt-oss-20b` refusals. Ragas assigns `0.0` faithfulness to abstention text not found in context.
8. **How do you handle a paused human approval if the backend container restarts?**
   `PostgresSaver` writes graph state checkpoints keyed by `thread_id = str(conversation_id)` into PostgreSQL. After restart, `POST /api/approvals/{id}/decision` resumes the exact graph thread with `Command(resume=...)`.
9. **Why use TF-IDF + Logistic Regression / Calibrated LinearSVC for tickets instead of an LLM or BERT?**
   Classical TF-IDF (`word 1-2` + `char_wb 3-5`) handles typos (`char_wb`), trains in `< 0.6s`, infers in `0.22–0.26 ms` per ticket with zero GPU/API cost, and achieves `0.9715` category macro F1 (`0.8129` priority macro F1) on held-out test data.
10. **Why calibrate `LinearSVC` instead of using raw decision function outputs?**
    Raw SVM margins are uncalibrated distances from hyperplanes, not probabilities. Wrapping `LinearSVC` in `CalibratedClassifierCV` outputs probabilities so `CLASSIFIER_CONFIDENCE_THRESHOLD=0.55` can trigger `needs_human_review`.
11. **What prevents prompt injection from a malicious uploaded document?**
    Retrieved chunks pass `sanitize_retrieved_chunk`, get wrapped inside explicit `<untrusted_context_data>` tags treated strictly as data, system-prompt leaks are checked on output, and ACLs + tools remain enforced in Python/SQL code.
12. **How do you protect sensitive user PII in chat logs and LLM prompts?**
    `pii.py` replaces emails, phone numbers (incl. `+91`), Aadhaar-like 12-digit IDs, PAN, card numbers, and secret tokens with placeholders (`[EMAIL]`, `[AADHAAR]`, etc.) before storing messages, logging retrieval, prompting Groq, or returning output—while testing against false positives like `TKT-*` and `POL-*`.
13. **What are the limits of your security controls today?**
    Regex injection/PII filters can be bypassed by creative obfuscation; `InMemoryRateLimiter` does not coordinate across multiple Uvicorn workers (production requires Redis); automated security tests used `FakeLLM`.
14. **Why separate DEV (`80` cases) from frozen TEST (`140` cases)?**
    Tuning chunk sizes, prompts, and abstention thresholds on TEST would leak benchmark knowledge and overstate generalization. Selecting `selected_config.json` strictly on DEV gives an honest single-run measurement on frozen TEST.
15. **What is your next engineering fix to push Ragas Faithfulness above `0.85`?**
    Keep retrieval unchanged (`Recall@5=0.9806`), add a few-shot `[1]` formatting example (including Hinglish queries) in `v3_structured_citations`, and add a single citation-repair pass before `citation_validator` forces abstention.
