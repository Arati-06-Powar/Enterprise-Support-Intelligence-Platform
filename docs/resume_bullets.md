# Resume Bullets & Portfolio Copy

All metrics below strictly reflect verified project runs (`docs/evaluation_report.md`, `docs/security_report.md`, `backend/ml_artifacts/ticket_classifier/v1/model_card.md`) and include transparent engineering caveats.

---

## 1. Resume Bullet Versions

### Version A — Conservative (1-Line-Friendly / Entry SDE)
- Built an **Enterprise Support Intelligence Platform** using FastAPI, React/Vite, PostgreSQL (`pgvector` HNSW + Full-Text Search), and LangGraph for policy Q&A with page-level citations and ticket automation.
- Implemented hybrid retrieval (RRF + `CrossEncoder` reranking) with SQL-level ACL pre-filtering before ranking, achieving **0.9806 Recall@5**, **1.0000 citation precision** on non-abstained answers, and **0 unauthorized document leaks** on a 140-case synthetic test set.
- Trained scikit-learn TF-IDF ticket classification pipelines (`LogisticRegression` category **0.9715 Macro F1**, `Calibrated LinearSVC` priority **0.8129 Macro F1** on 210 held-out synthetic tickets) with confidence-based human triage fallback.

### Version B — Standard (Placement-Ready AI/ML + Backend)
- Architected an **agentic RAG & ticket governance platform** (FastAPI, single stateful LangGraph `StateGraph` + `PostgresSaver`, React/Vite Nginx, Docker Compose) supporting grounded Q&A, ticket routing, and restart-safe HITL approvals.
- Designed **SQL-pre-filtered hybrid search** combining `pgvector` cosine similarity and PostgreSQL `tsvector` FTS via Reciprocal Rank Fusion (`k=60`) + `ms-marco-MiniLM-L-6-v2` reranking, hitting **0.9806 Recall@5** (`0.9693` MRR) and **797.59 ms E2E P95 latency** (retrieval live, cached LLM turns) across 140 frozen synthetic test cases.
- Built separate TF-IDF (`word + char_wb`) ticket ML models tracked in MLflow (**0.9715** category / **0.8129** priority Macro F1) and hardened APIs with Argon2id JWT RBAC, PII redaction, prompt-injection guards (**23/23** suite blocked/neutralized), rate limits, and audit logs (`60/61` pytest + `4/4` Vitest passing).

### Version C — Detailed (Systems + Evaluation Depth)
- Engineered **Enterprise Support Intelligence Platform**, a containerized full-stack agentic RAG & ITSM system (Python 3.12, FastAPI, LangGraph, PostgreSQL 16 + `pgvector`, React 18, GitHub Actions CI) with 12-table Alembic schema and role-scoped React UIs (`Assistant`, `Tickets`, `Admin Panel`, `AI Evaluation Dashboard`).
- Eliminated pre-ranking privilege leakage by enforcing RBAC `access_level` predicates inside PostgreSQL `WHERE` clauses prior to RRF (`k=60`) and `CrossEncoder` reranking (`0` leaks across `27/27` ACL security tests and `140` TEST queries; resolved FTS AND-drop from `0.0682` to `1.0000` Recall@5 via `keyword_or` on DEV).
- Implemented Ragas (`0.2.15`) custom Groq/SentenceTransformer evaluation and MLflow tracking across isolated schema sweeps (chunking, embeddings, prompts, abstention thresholds), diagnosing a `41.75%` conservative false-abstain weakness (`0.3958` Ragas faithfulness on a `12`-case sample despite `1.0000` Context Precision/Recall).
- Delivered calibrated classical ML ticket triage (`LogisticRegression` **0.9715** Macro F1, `Calibrated LinearSVC` **0.8129** Macro F1 at `< 0.3 ms`/ticket on synthetic data), LangGraph `interrupt()` human approvals, PII redaction, upload magic-byte checks, and audit logging.

---

## 2. GitHub About & Topics

- **About / Short Description (<= 160 chars):**
  `Agentic RAG & ticket triage platform with LangGraph, PostgreSQL pgvector + FTS (RRF + rerank), scikit-learn ML, HITL approvals, Ragas eval, and React UI.`
- **Suggested GitHub Topics:**
  `rag` · `langgraph` · `fastapi` · `pgvector` · `postgresql` · `react` · `scikit-learn` · `mlflow` · `ragas` · `docker-compose` · `enterprise-ai` · `hybrid-search`

---

## 3. LinkedIn Project Description

> **Enterprise Support Intelligence Platform** — Final-Year B.Tech (CSE AI & ML) Project
>
> Built a full-stack, security-first agentic RAG platform for internal IT & HR support using **FastAPI, LangGraph, PostgreSQL (`pgvector` HNSW + Full-Text Search), scikit-learn, Ragas, MLflow, React/Vite, and Docker Compose**.
>
> **Key engineering takeaways:**
> - **Security before similarity:** Document ACLs (`public`, `internal`, `hr-restricted`) filter inside SQL `WHERE` *before* vector/FTS ranking, ensuring `0` unauthorized retrievals across all tested roles and modes.
> - **Single stateful workflow:** One LangGraph `StateGraph` backed by `PostgresSaver` handles routing, query rewriting, confidence gating, `[n]` citation verification, ML ticket classification, and restart-safe human-in-the-loop approvals.
> - **Honest evaluation over vanity metrics:** On a 140-case frozen synthetic test split, hybrid+rerank hit **0.9806 Recall@5** (`1.0000` citation precision on answered queries; **0.9715** category Macro F1 for ticket triage), while sampled Ragas faithfulness (`0.3958` on 12 cases) uncovered an actionable **41.75% conservative false-abstain** prompt/citation bottleneck.
>
> Repo: https://github.com/Arati-06-Powar/Enterprise-Support-Intelligence-Platform
