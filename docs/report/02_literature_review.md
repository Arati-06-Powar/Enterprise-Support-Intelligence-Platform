# Chapter 2: Literature Review and Existing Systems

## 2.1 Evolution of Enterprise Question Answering

Early enterprise knowledge bases relied on keyword inverted indexes (TF-IDF / BM25) over FAQ portals. While exact-code lookup (`802.1X`, `EAP-TLS`, error strings) is fast and deterministic, lexical search fails on vocabulary mismatches (paraphrased employee questions).

Retrieval-Augmented Generation (RAG), formalized by Lewis et al. (2020) `[VERIFY]`, addresses static parametric knowledge by retrieving relevant non-parametric passages from a document store at inference time and conditioning answer generation on those passages. Dense passage representations using bi-encoder transformers such as Sentence-BERT (Reimers & Gurevych, 2019) `[VERIFY]` capture semantic similarity across paraphrases, while Approximate Nearest Neighbor (ANN) graph structures such as Hierarchical Navigable Small World (HNSW) graphs (Malkov & Yashunin, 2018) `[VERIFY]` keep vector search sub-linear at query time inside PostgreSQL via `pgvector` `[VERIFY]`.

## 2.2 Hybrid Search, Fusion, and Cross-Encoder Reranking

Dense retrieval alone can miss rare identifiers, policy numbers, or CLI commands (`ipconfig /flushdns`, `nslookup`). Combining dense semantic similarity with sparse PostgreSQL full-text search (`tsvector` + `ts_rank`) recovers both semantic intent and exact lexical matches.

Score normalization between cosine similarity ($[0, 1]$) and unbounded lexical `ts_rank` scores is fragile. Reciprocal Rank Fusion (RRF), proposed by Cormack, Clarke, and Buettcher (2009) `[VERIFY]`, avoids score-calibration issues by combining document ranks via $\sum 1 / (k + r_i)$ with $k=60$. Following fast dual-index candidate generation, cross-encoder architectures (e.g., MiniLM cross-encoders trained on MS MARCO `[VERIFY]`) jointly encode `(query, passage)` pairs with full token-level cross-attention, improving top-rank precision at the cost of higher per-candidate latency.

## 2.3 Agentic Workflows and Automated Evaluation

Stateless RAG chains struggle when a single user interface must support multi-turn follow-ups, conditional abstention, automated ticket creation, and human sign-off. Stateful graph frameworks such as LangGraph `[VERIFY]` model execution as explicit typed state transitions with durable checkpointing for human-in-the-loop interrupts.

Evaluating RAG pipelines remains challenging with string-overlap metrics (`BLEU`, `ROUGE`) alone. LLM-as-a-judge frameworks such as Ragas (Es et al., 2023) `[VERIFY]` decompose evaluation into reference-free faithfulness (claims grounded in retrieved context), answer relevancy, context precision, and context recall, complementing deterministic Information Retrieval metrics (`Recall@k`, `MRR`).

## 2.4 Existing Enterprise Systems and Research Gaps

| Approach / System Type | Strengths | Limitations Addressed by This Project |
|---|---|---|
| **Static Keyword FAQ Search** | Zero hallucination, millisecond latency | Fails on paraphrased employee questions; no synthesis or action routing |
| **Vanilla Dense-Only RAG Bot** | Understands paraphrased questions | Drops exact error codes; lacks citation checks, abstention gates, and pre-search ACL filtering |
| **Multi-Agent Swarm Frameworks** | Flexible open-ended planning | Higher latency, unpredictable routing, difficult auditability in compliance-sensitive IT/HR workflows |
| **Standalone ITSM Portals** | Structured ticket queues & SLAs | Manual categorization/prioritization; employees must leave chat to file tickets |

This project closes these gaps with a **single deterministic LangGraph `StateGraph`**, SQL-level ACL pre-filtering inside PostgreSQL before ranking, hybrid RRF + cross-encoder reranking, classical ML ticket triage with confidence fallback, and transparent security/evaluation reporting.
