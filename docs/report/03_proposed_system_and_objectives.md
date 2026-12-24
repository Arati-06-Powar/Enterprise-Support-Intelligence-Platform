# Chapter 3: Proposed System and Objectives

## 3.1 Proposed System Overview

The **Enterprise Support Intelligence Platform** unifies knowledge retrieval, support automation, access governance, and continuous quality measurement inside a modular full-stack architecture:

1. **Knowledge Management Layer:** Accepts `.pdf`, `.docx`, and `.txt` corporate documents uploaded by `hr` or `admin` users, verifies file integrity and MIME magic bytes, extracts headings and page numbers, generates `500–700` token overlapping chunks, deduplicates via SHA-256 checksums, supports versioned re-indexing, and populates both `vector(384)` embeddings and PostgreSQL `tsvector` columns.
2. **Retrieval & Grounding Layer:** Filters permitted documents in SQL **before** ranking based on the user's authenticated JWT role, fuses vector and full-text candidates using RRF, reranks top candidates via cross-encoder, and executes an evidence-threshold confidence gate (`should_abstain`) prior to calling the LLM.
3. **Single-Graph Orchestration Layer:** Executes one LangGraph `StateGraph` backed by `PostgresSaver` checkpoints to handle routing, follow-up rewriting, citation validation, ticket status lookup, ML-backed ticket creation, and persistent human approval pauses.
4. **Classical ML Ticket Classifier:** Uses separate TF-IDF (`word` + `char_wb` n-grams) + calibrated linear classifiers (`LogisticRegression` for category, `Calibrated LinearSVC` for priority) with confidence-based routing to human triage (`< 0.55`).
5. **Security & Governance Layer:** Enforces Argon2id authentication, 4-role RBAC, PII redaction, direct/indirect prompt-injection checks, rate limiting, and immutable `audit_logs`.
6. **Evaluation & UI Layer:** Provides a role-aware React UI (`Employee Assistant`, `Tickets`, `Admin Panel`, `AI Evaluation Dashboard`) backed by Ragas, deterministic IR metrics, and MLflow experiment tracking.

## 3.2 Primary Objectives

1. Achieve high retrieval coverage (**target `Recall@5 >= 0.80`**) over internal IT/HR documents while maintaining **`0` unauthorized restricted-document retrievals** across all retrieval modes.
2. Enforce strict claim provenance (**target `Citation Precision >= 0.90`**) via `[n]` bracket verification against retrieved chunk IDs, safely abstaining when context or citations are missing.
3. Automate ticket triage across 8 enterprise categories (**target `Category Macro F1 >= 0.80`**) and 4 priority levels using reproducible scikit-learn pipelines and explicit low-confidence human review routing.
4. Guarantee zero-bypass human approval pauses (`interrupt` / `Command(resume)`) for sensitive actions, blocking requester self-approval and surviving server restarts via PostgreSQL checkpoints.
5. Maintain practical interactive latency (**target `End-to-End P95 < 10,000 ms`**) and document honest failure modes and trade-offs across all experiments without fabricated numbers.
