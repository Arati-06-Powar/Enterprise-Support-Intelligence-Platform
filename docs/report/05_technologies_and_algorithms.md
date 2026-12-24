# Chapter 5: Technologies and Algorithms

## 5.1 Document Chunking and Indexing

Documents are normalized (`cleaner.py`) to fix hyphenated line breaks and irregular whitespace while preserving paragraph and heading structure (`parsers.py`). `chunker.py` segments text using deterministic token-window splitting (`500–700` tokens per chunk with `75`-token overlap in production ingestion), retaining page numbers and headings for citation metadata. SHA-256 checksum deduplication skips identical active documents and sets `is_active=False` on superseded versions during re-indexing.

## 5.2 Dense Embeddings, Full-Text Search, RRF, and Reranking

1. **Dense Vector Search:** Passages and queries are encoded using `sentence-transformers/all-MiniLM-L6-v2` (384-d) with L2 normalization (`||v||_2 = 1`), enabling cosine distance search via `pgvector`'s HNSW index (`<=>` operator).
2. **PostgreSQL Full-Text Search (FTS):** Chunks maintain a `TSVECTOR` column indexed with `GIN`. During evaluation (Experiment A), we compared `plainto_tsquery` (conjunctive AND across all tokens) against stopword-filtered OR matching (`keyword_or`), observing dramatic lexical recall recovery (`0.0682` -> `1.0000`) on multi-word natural queries.
3. **Reciprocal Rank Fusion (RRF):** Vector rank $r_{\text{vec}}(d)$ and keyword rank $r_{\text{fts}}(d)$ are merged over candidate pools without needing score normalization:
   $$\text{RRF}(d) = \sum_{s \in \{\text{vec}, \text{fts}\}} \frac{1}{k + r_s(d)}, \quad k = 60$$
4. **Cross-Encoder Reranking:** Top $N = 20$ fused candidates are scored jointly as `(query, chunk.content)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2`, producing logits used both for final top-$k$ ordering (`k = 5`) and mode-aware abstention gating.

## 5.3 Classical ML Algorithms for Ticket Triage

Because short enterprise tickets follow strong domain terminology, typos, and character-level signatures (`VPN`, `mfa`, `550 error`, `dock`), classical feature extraction paired with linear/ensemble models achieves low sub-millisecond inference latency without GPU inference overhead:
- **Features:** Union of TF-IDF word n-grams (`1–2`) and character-boundary n-grams (`char_wb 3–5`).
- **Algorithms Compared:** Multinomial/OVR `LogisticRegression` (baseline), `CalibratedClassifierCV(LinearSVC)` (Platt/sigmoid calibration providing probability scores for confidence gating), `RandomForestClassifier`, and `XGBClassifier`.
- **Confidence Gating:** Predictions whose `min(category_confidence, priority_confidence) < 0.55` set `needs_human_review=True` and route to `service_desk_triage`.

## 5.4 Evaluation Metrics and Ragas Framework

- **Information Retrieval:** `Recall@k` ($k \in \{1, 3, 5\}$) and Mean Reciprocal Rank ($\text{MRR} = \frac{1}{|Q|}\sum \frac{1}{\text{rank}_i}$).
- **Ticket Classification:** Accuracy, Macro Precision, Macro Recall, and **Macro F1** (weighting every category/priority equally despite class imbalance).
- **Citation Precision & Validity:** Deterministic verification that every inline `[n]` bracket maps to a retrieved chunk index and matches supporting content tokens.
- **Ragas (`0.2.15`):** Custom adapter classes (`EnterpriseRagasLLM` wrapping `GroqLLM` and `EnterpriseRagasEmbeddings` wrapping `SentenceTransformer`) evaluate `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall` without requiring an external OpenAI API key.
