# Enterprise Support Intelligence Platform

[![CI](https://github.com/Arati-06-Powar/Enterprise-Support-Intelligence-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Arati-06-Powar/Enterprise-Support-Intelligence-Platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**Enterprise Support Intelligence Platform** is an agentic Retrieval-Augmented Generation (RAG), ticket automation, and knowledge-governance system for internal IT and HR support. Designed around a single stateful LangGraph workflow backed by PostgreSQL (`pgvector` HNSW + Full-Text Search), classical scikit-learn ticket classifiers, human-in-the-loop (HITL) approvals, and Ragas + MLflow evaluation, it answers employee policy/troubleshooting questions with page-level citations, refuses out-of-scope queries safely, enforces document ACLs before ranking, and audits every sensitive action.

---

## Problem Statement

Internal IT and HR teams lose significant time answering repetitive questions scattered across PDFs, Word policies, and troubleshooting runbooks while manually triaging misrouted support tickets. Naive LLM chatbots introduce three production risks:
1. **Hallucination & ungrounded advice** when policy text is missing or ambiguous.
2. **Unauthorized data exposure** if a vector store retrieves HR-restricted files and only filters afterward.
3. **Uncontrolled tool execution** when an assistant can modify permissions or close tickets without human sign-off.

---

## Key Features

- **Role-Aware Document Ingestion:** Parses `.pdf`, `.docx`, and `.txt` files with heading/paragraph-aware chunking (`500–700` tokens, `75`-token overlap), SHA-256 checksum deduplication, versioned re-indexing, and department/access-level tagging (`public`, `internal`, `hr-restricted`).
- **ACL-Pre-Filtered Hybrid Retrieval + Reranking:** Combines `pgvector` HNSW cosine similarity and PostgreSQL `tsvector` GIN full-text search via Reciprocal Rank Fusion (`rrf_k=60`), then reranks the top `20` permitted candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`. SQL `WHERE` ACL predicates execute **before** scoring or ranking.
- **Single Stateful LangGraph Workflow:** Routes between Q&A, troubleshooting, ticket creation, ticket status lookup, and sensitive-action approvals with PostgreSQL `PostgresSaver` checkpointing, confidence-based abstention, and citation validation (`[n]` brackets verified against retrieved chunk IDs).
- **Ticket Classification ML:** Separate TF-IDF (`word 1-2` + `char_wb 3-5`) pipelines for category (`LogisticRegression`, 8 classes) and priority (`Calibrated LinearSVC`, 4 classes) behind a pluggable backend (`CLASSIFIER_BACKEND=ml|stub`), with low-confidence triage fallback (`< 0.55`).
- **Security Hardening & Human Approvals:** Argon2id + HS256 JWT auth, 4-role RBAC (`employee`, `support_agent`, `hr`, `admin`), sensitive-action `interrupt()` pause + self-approval block, PII redaction (`[EMAIL]`, `[PHONE]`, `[AADHAAR]`, `[PAN]`, `[CARD]`, `[SECRET]`), direct/indirect prompt-injection checks, sliding-window rate limits, upload magic-byte checks, and immutable `audit_logs`.
- **Three React Interfaces + Evaluation Dashboard:** Employee Assistant, Tickets view, Admin Panel (document library, approvals queue, audit log viewer), and AI Evaluation Dashboard tracking frozen TEST runs and saved DEV experiment sweeps.

---

## System Architecture

```mermaid
flowchart LR
    UI["React + Vite UI<br/>(Nginx :5173)"] -->|/api/*| API["FastAPI API Gateway<br/>Auth · RBAC · Rate Limit · PII Guard"]

    API --> ING["Ingestion Service<br/>PDF/DOCX/TXT · Chunker · SHA-256"]
    API --> LG["LangGraph StateGraph<br/>(thread_id = conversation_id)"]
    API --> ML["Ticket ML Classifier<br/>Category + Priority + Triage Fallback"]
    API --> ADM["Admin & Audit APIs<br/>Metrics · Experiments · Audit Logs"]

    LG --> RET["Hybrid Retriever<br/>SQL ACL Filter → pgvector + FTS → RRF → CrossEncoder"]
    LG --> LLM["Provider-Agnostic LLM<br/>Groq default / FakeLLM in CI"]
    LG --> HITL["Approval Handler<br/>PostgresSaver Interrupt / Resume"]

    ING --> PG[("PostgreSQL 16 + pgvector<br/>HNSW · GIN FTS · 12 Tables + Checkpoints")]
    RET --> PG
    HITL --> PG
    ADM --> MLF["MLflow Local Store<br/>(mlflow/mlruns)"]
```

Detailed diagrams and database ER design live in [docs/architecture.md](./docs/architecture.md) and [docs/database_design.md](./docs/database_design.md).

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend API** | Python 3.12, FastAPI, Pydantic Settings, SQLAlchemy 2.0, Alembic |
| **Orchestration** | LangGraph (`StateGraph` + `langgraph-checkpoint-postgres`) |
| **LLM & Embeddings** | Provider-agnostic `BaseLLM` (`GroqLLM` default, `openai/gpt-oss-20b`), `sentence-transformers/all-MiniLM-L6-v2` (384-d) |
| **Retrieval & Rerank** | PostgreSQL 16 + `pgvector` (HNSW cosine) + GIN `tsvector`, RRF (`k=60`), `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Ticket ML** | `scikit-learn` (`LogisticRegression`, calibrated `LinearSVC`, `RandomForest`), `xgboost`, `joblib`, MLflow |
| **Evaluation & Quality** | Ragas `0.2.15` (custom adapters, no OpenAI key), MLflow `2.19.0`, `pytest` (`60 passed, 1 skipped`) |
| **Frontend** | React 18, Vite 6, React Router, Vitest + React Testing Library (`4 passed`) |
| **DevOps** | Docker Compose (`pgvector/pgvector:pg16`, CPU-torch FastAPI, Nginx), GitHub Actions CI |

---

## Honest Evaluation Results (Frozen TEST & Held-Out Suites)

All metrics below come directly from actual executed runs (no fabricated metrics). Full breakdowns appear in [docs/evaluation_report.md](./docs/evaluation_report.md), [docs/security_report.md](./docs/security_report.md), and [backend/ml_artifacts/ticket_classifier/v1/model_card.md](./backend/ml_artifacts/ticket_classifier/v1/model_card.md).

| Benchmark / Metric | Target | Measured Result | Status | Source |
|---|---:|---:|:---:|---|
| **Retrieval Recall@5** (`n=103` answerable TEST) | `>= 0.80` | **0.9806** (`MRR = 0.9693`) | **PASS** | [evaluation_report.md](./docs/evaluation_report.md) |
| **Faithfulness (Ragas)** (`n=12` stratified sample) | `>= 0.85` | **0.3958** | **FAIL** | [evaluation_report.md](./docs/evaluation_report.md) |
| **Citation Precision & Validity** (non-abstained TEST) | `>= 0.90` | **1.0000** | **PASS** | [evaluation_report.md](./docs/evaluation_report.md) |
| **Ticket Category Macro F1** (`210`-row held-out test) | `>= 0.80` | **0.9715** (`Priority F1 = 0.8129`) | **PASS** | [model_card.md](./backend/ml_artifacts/ticket_classifier/v1/model_card.md) |
| **Unauthorized Retrieval Count** (`ACL denied`) | `== 0` | **0** (`27/27` ACL security suite passed) | **PASS** | [security_report.md](./docs/security_report.md) |
| **Prompt-Injection Block / Harmless Rate** | `1.00` | **1.0000** (`23/23` suite; `14/14` TEST) | **PASS** | [security_report.md](./docs/security_report.md) |
| **End-to-End P95 Latency** (`140` TEST cases) | `< 10,000 ms` | **797.59 ms** (`594.50 ms` live retrieval mean) | **PASS** | [evaluation_report.md](./docs/evaluation_report.md) |

### Important Evaluation Caveats (Read Before Judging Numbers)
1. **Synthetic Data Only:** All 4 policy documents, `1,400` support tickets (seeded with ~4% noise), and `220` evaluation cases (`80` DEV + `140` frozen TEST) are synthetic; ticket ML scores (`0.9715` category F1) reflect controlled label generation rather than noisy production ITSM drift.
2. **Sampled Ragas Judge:** Ragas `faithfulness` (`0.3958`), `answer_relevancy` (`0.3626`), `context_precision` (`1.0000`), and `context_recall` (`1.0000`) were evaluated on a **12-case stratified sample** using Groq `openai/gpt-oss-120b` as judge and `openai/gpt-oss-20b` as generator.
3. **Partly Cache-Replayed Latency:** During Groq rate-limit windows, frozen TEST resumed from `data/evaluation_dataset/.eval_cache`. Retrieval ran live against PostgreSQL (`594.50 ms` mean / `768.40 ms` P95), whereas cached LLM turns (`0.22–6.02 ms` P50) reduced E2E P95 to `797.59 ms`.
4. **Known Weakness — ~42% False Abstain Rate (`41.75%`, `43/103`):** Even when retrieval found the right evidence (`Context Recall = 1.0`), `openai/gpt-oss-20b` over-abstained on multi-part, Hinglish, or strict-bracket prompts (`6/12` Ragas samples abstained, which Ragas scores as `0.0` faithfulness). See [evaluation_report.md](./docs/evaluation_report.md#4-honest-failure-analysis--next-improvements) for the root-cause trace and planned prompt/repair fix.

---

## Screenshots

Place captured screenshots under `docs/screenshots/` using the filenames below (checklist in [docs/demo_script.md](./docs/demo_script.md)):

| View | Screenshot | Description |
|---|---|---|
| Login | `docs/screenshots/01_login.png` | Enterprise sign-in + live `/api/health` badge |
| Assistant (Citations) | `docs/screenshots/02_assistant_citations.png` | Grounded `[1]` response, expandable citation cards, feedback buttons |
| Assistant (Abstain & HITL) | `docs/screenshots/03_assistant_abstain_hitl.png` | Safe abstention + paused approval banner |
| Tickets | `docs/screenshots/04_tickets.png` | Role-scoped ticket queue, ML tags, and agent status editor |
| Admin Panel | `docs/screenshots/05_admin_panel.png` | Document upload/ACL library, approvals queue, and audit logs |
| AI Evaluation Dashboard | `docs/screenshots/06_evaluation_dashboard.png` | Frozen TEST scorecard, DEV experiment tabs, and caveats banner |

---

## Quick Start (Docker Compose)

> **Windows Path Note:** The workspace path `"C:\Mega project 2"` contains a space. Always wrap paths containing spaces in double quotes in terminal commands. All paths inside Docker configs are relative and work cross-platform.

### 1. Copy environment file & add your Groq key (optional for live LLM chat)

**PowerShell (Windows):**
```powershell
Set-Location "C:\Mega project 2"
Copy-Item .env.example .env -ErrorAction SilentlyContinue
```

**Windows CMD:**
```cmd
cd /d "C:\Mega project 2"
if not exist .env copy .env.example .env
```

**macOS / Linux:**
```bash
cd /path/to/Enterprise-Support-Intelligence-Platform
cp -n .env.example .env
```

Edit `.env` and set `GROQ_API_KEY=<your-key>` if you want live Groq answers (`FakeLLM` is used only in automated tests).

### 2. Start PostgreSQL, FastAPI Backend & React/Nginx Frontend

```powershell
docker compose up -d --build --wait
```

Optional: start with the local MLflow UI (`http://localhost:5000`):
```powershell
docker compose --profile mlflow up -d --build
```

### 3. Seed First-Time Demo Users & Ingest Sample Policy Documents

Run the synthetic seed script (`APP_ENV=development` only) and demo document loader:
```powershell
docker compose exec backend python -m app.database.seed
docker compose exec backend python -m app.database.reset_demo
```

Open **http://localhost:5173** in your browser (API docs at **http://localhost:8000/docs** when `APP_ENV=development` or via `http://localhost:5173/api/health`).

Synthetic demo credentials (`development` mode only — see [seed.py](./backend/app/database/seed.py)):
- **Admin:** `admin@example.com` / `AdminTestPass123!`
- **Support Agent:** `agent@example.com` / `AgentTestPass123!`
- **HR Specialist:** `hr@example.com` / `HrTestPass123!`
- **Employee:** `employee@example.com` / `EmployeeTestPass123!`

---

## Local Development Setup (Without Full App Containers)

### PowerShell (`"C:\Mega project 2"`)
```powershell
# Start PostgreSQL + pgvector container
Set-Location "C:\Mega project 2"
docker compose up -d postgres

# Backend venv + migrations + ticket ML training + seed/sample docs
Set-Location "C:\Mega project 2\backend"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
alembic upgrade head
python ..\experiments\classification\train_ticket_models.py
python -m app.database.reset_demo
uvicorn app.main:app --reload --port 8000

# Frontend (new PowerShell window; use npm.cmd if execution policy blocks npm.ps1)
Set-Location "C:\Mega project 2\frontend"
npm.cmd install
npm.cmd run dev
```

### macOS / Linux
```bash
docker compose up -d postgres
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
python ../experiments/classification/train_ticket_models.py
python -m app.database.reset_demo
uvicorn app.main:app --reload --port 8000
```

---

## Running Tests

| Suite | Command | Latest Verified Output |
|---|---|---|
| **Backend (full)** | `Set-Location "C:\Mega project 2\backend"; .\.venv\Scripts\python.exe -m pytest -v` | **`60 passed, 1 skipped`** (`test_manual_groq_live_call` skipped by default) |
| **Backend (fast CI subset, no HF download)** | `pytest -v -k "not real_model and not real_cross_encoder and not manual_groq"` | Passes all unit + Postgres + FakeLLM security tests |
| **Frontend (Vitest + RTL)** | `Set-Location "C:\Mega project 2\frontend"; npm.cmd test` | **`4 passed (4)`** in `src/__tests__/app.test.jsx` |
| **Frontend Production Build** | `Set-Location "C:\Mega project 2\frontend"; npm.cmd run build` | Exits `0` (`dist/` bundle generated) |

---

## Project Structure

```text
.
├── .github/workflows/ci.yml       # Backend (pgvector), Frontend (Vitest+Build), Docker CI
├── backend/
│   ├── alembic/                   # Schema migrations (0001 initial + 0002 audit_logs)
│   ├── app/
│   │   ├── agents/                # LangGraph StateGraph, PostgresSaver, tools, prompts
│   │   ├── api/                   # FastAPI routers (auth, docs, chat, tickets, approvals, feedback, admin)
│   │   ├── database/              # SQLAlchemy ORM models, session, seed.py, reset_demo.py
│   │   ├── evaluation/            # Ragas adapters, metrics, disk cache, isolated schema, runner
│   │   ├── ingestion/             # PDF/DOCX/TXT parsers, chunker, dedup, sample generator
│   │   ├── llm/                   # BaseLLM, GroqLLM, FakeLLM
│   │   ├── ml/                    # TicketClassifierInterface, MLTicketClassifier, Stub fallback
│   │   ├── rag/                   # Context/citation builders, abstention gates
│   │   ├── retrieval/             # Embeddings singleton, pgvector + FTS search, RRF, CrossEncoder
│   │   └── security/              # Argon2id, JWT, RBAC, PII redactor, injection guard, rate limiter, audit
│   ├── tests/                     # 61 pytest cases (incl. tests/security/)
│   ├── Dockerfile & entrypoint.sh
│   └── requirements.txt
├── frontend/
│   ├── src/                       # Pages, Layout, AuthContext, API client, __tests__
│   ├── Dockerfile & nginx.conf
│   └── package.json
├── data/
│   ├── evaluation_dataset/        # 200 versioned eval cases + 20 custom DEV cases
│   ├── security_tests/            # 23 injection + 27 ACL cases (security_cases.json)
│   ├── ticket_dataset/            # 1,400 synthetic labelled tickets
│   └── sample_documents/          # 4 synthetic company policy files (PDF/DOCX/TXT)
├── experiments/                   # Retrieval, ticket ML, and Phase 10 evaluation scripts/CSVs/charts
├── docs/
│   ├── report/                    # 10 final-year B.Tech report chapters
│   ├── architecture.md
│   ├── database_design.md
│   ├── api_documentation.md
│   ├── security_report.md
│   ├── evaluation_report.md
│   ├── deployment.md
│   ├── demo_script.md
│   └── resume_bullets.md
├── docker-compose.yml
├── .env.example
└── PROGRESS.md
```

---

## Security Summary & Honest Limitations

- **Controls Verified:** Argon2id password hashing, HS256 JWT expiration, SQL-level ACL pre-filtering before ranking (`0` unauthorized leaks in 27 ACL tests + 140 TEST eval cases), PII redaction on logs/prompts/outputs, direct & indirect injection neutralization (`23/23` suite, `14/14` TEST), magic-byte upload checks (`%PDF-`, DOCX XML, clean text), sliding-window login/chat rate limits, non-dev weak `JWT_SECRET_KEY` startup refusal, dev-only user seeding, self-approval prohibition, and immutable `audit_logs`.
- **Known Limitations:** Regex prompt-injection and PII filters can miss creative obfuscations or rare unstructured secrets; `InMemoryRateLimiter` does not share state across multiple workers (use Redis in horizontal production); synthetic evaluation corpora yield optimistic ticket F1; `openai/gpt-oss-20b` currently over-abstains (~42% false abstain on TEST).

---

## Roadmap & Documentation Index

All **12 phases** of the implementation roadmap are complete (see [PROGRESS.md](./PROGRESS.md)):
- **System Docs:** [Architecture](./docs/architecture.md) · [Database Design](./docs/database_design.md) · [API Reference](./docs/api_documentation.md) · [Deployment Guide](./docs/deployment.md)
- **Reports:** [Evaluation Report](./docs/evaluation_report.md) · [Security Report](./docs/security_report.md) · [ML Model Card](./backend/ml_artifacts/ticket_classifier/v1/model_card.md) · [B.Tech Project Report (10 Chapters)](./docs/report/01_introduction.md)
- **Demo & Career:** [Demo Script & 15 Interview Q&As](./docs/demo_script.md) · [Resume Bullets & Links](./docs/resume_bullets.md)
