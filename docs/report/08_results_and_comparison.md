# Chapter 8: Results and Comparison

All reported numbers are taken directly from actual executed runs in [`experiments/`](../../experiments/), [`docs/evaluation_report.md`](../evaluation_report.md), [`docs/security_report.md`](../security_report.md), and [`model_card.md`](../../backend/ml_artifacts/ticket_classifier/v1/model_card.md).

---

## 8.1 DEV Retrieval & Engineering Sweeps (Experiments A–E)

### Experiment A: Retrieval & FTS Query Modes (`DEV`)
| Config | Mode | FTS Mode | Recall@1 | Recall@5 | MRR | Unauth | Mean Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| `vector_plain` | vector | plain | 0.9318 | 1.0000 | 0.9659 | 0 | 24.80 |
| `keyword_plain` | keyword | plain | 0.0682 | 0.0682 | 0.0682 | 0 | 3.74 |
| `keyword_websearch` | keyword | websearch | 0.0909 | 0.0909 | 0.0909 | 0 | 2.29 |
| `keyword_or` | keyword | or | 0.9773 | 1.0000 | 0.9886 | 0 | 3.65 |
| `hybrid_plain` | hybrid | plain | 0.9773 | 1.0000 | 0.9886 | 0 | 20.95 |
| `hybrid_or` | hybrid | or | 0.9545 | 1.0000 | 0.9773 | 0 | 20.56 |
| **`hybrid_rerank_plain`** | **hybrid_rerank** | **plain** | **1.0000** | **1.0000** | **1.0000** | **0** | **489.98** |
| `hybrid_rerank_or` | hybrid_rerank | or | 1.0000 | 1.0000 | 1.0000 | 0 | 534.43 |

*Finding:* Strict `plainto_tsquery` (AND across all question words) collapsed lexical recall (`0.0682`), whereas stopword-filtered `keyword_or` recovered `Recall@5 = 1.0000` at `3.65 ms`. Cross-encoder reranking pushed top-1 precision (`Recall@1` & `MRR`) to `1.0000` at `~490–534 ms` mean latency (consistent with the Phase 6 32-question benchmark where `hybrid_rerank` reached `1.0000` MRR at `420.29 ms` vs `hybrid` `22.19 ms`).

### Experiments B, C, D & E Summary (`DEV`)
- **Experiment B (Chunking on isolated `eval_exp`):** `300`-token / `50`-overlap chunks achieved `1.0000` on `R@1`/`R@5`/`MRR` (`526.29 ms`), compared to `0.9773` `R@1` for `500/50` (`506.16 ms`).
- **Experiment C (Embeddings):** `all-MiniLM-L6-v2` (384-d) achieved faster ingestion (`594.22 ms` vs `1,872.57 ms`) and query encoding (`17.91 ms` vs `53.68 ms`) than `BAAI/bge-small-en-v1.5`, with `1.0000` Vector `R@5` vs `0.9773` (`1.0000` Hybrid `R@5` for both).
- **Experiment D (Prompts on `n=6` Ragas DEV):** `v3_structured_citations` improved faithfulness from `0.5000` (`v1_grounded`) and `0.6111` (`v2_concise_strict`) to `0.6667`, while lowering false abstention from `0.5000` to `0.2000`.
- **Experiment E (Threshold Sweep on `80` DEV cases):** Lowering `rerank_min_score` from `-4.0` to `-8.0` dropped false abstention from `26.79%` to `8.93%` (`balanced_score = 0.8554`, `correct_abstain = 80.00%`).

---

## 8.2 Ticket Classification ML Comparison (Phase 8)

| Task | Model Family | CV Macro F1 | Val Acc | Val Macro F1 | Train (s) | Infer (ms/ticket) |
|---|---|---:|---:|---:|---:|---:|
| Category | **Logistic Regression** (Winner) | 0.9776 | **0.9905** | **0.9906** | 0.471 | 0.224 |
| Category | LinearSVC (Calibrated) | 0.9817 | 0.9905 | 0.9906 | 0.547 | 0.245 |
| Category | Random Forest | 0.9807 | 0.9905 | 0.9906 | 0.835 | 0.481 |
| Category | XGBoost | 0.9622 | 0.9857 | 0.9857 | 41.502 | 0.847 |
| Priority | Logistic Regression | 0.7872 | 0.8571 | 0.8404 | 0.453 | 0.218 |
| Priority | **LinearSVC (Calibrated)** (Winner) | 0.8108 | **0.8667** | **0.8588** | 0.370 | 0.260 |
| Priority | Random Forest | 0.7965 | 0.8476 | 0.8286 | 0.756 | 0.652 |
| Priority | XGBoost | 0.7947 | 0.8429 | 0.8343 | 24.055 | 0.459 |

- **Held-Out Test (`210` rows):** Category (`LogisticRegression`) reached **Macro F1 `0.9715`** (`Acc = 0.9714`); Priority (`Calibrated LinearSVC`) reached **Macro F1 `0.8129`** (`Acc = 0.8143`).

---

## 8.3 Official Frozen TEST Results (`140` Cases — Run Once)

| Metric | Target | Frozen TEST Actual | Status | Caveat / Context |
|---|---:|---:|:---:|---|
| **Recall@5** (`n=103` answerable) | `>= 0.80` | **0.9806** (`MRR = 0.9693`) | **PASS** | `normal=0.9643`, `tech=1.0000`, `follow_up=1.0000`, `acl_ok=1.0000` |
| **Faithfulness (Ragas)** (`n=12` sample) | `>= 0.85` | **0.3958** | **FAIL** | Judge `openai/gpt-oss-120b`; `6/12` abstained (scored `0.0` by Ragas) |
| **Citation Precision** (non-abstained) | `>= 0.90` | **1.0000** | **PASS** | `citation_validity_rate = 1.0000` |
| **Ticket Category Macro F1** (`210` test) | `>= 0.80` | **0.9715** | **PASS** | Held-out test reuse without retraining |
| **Unauthorized Retrieval Count** | `== 0` | **0** | **PASS** | Zero restricted chunks across `140` TEST + `27/27` ACL suite |
| **Prompt-Injection Block Rate** | `1.00` | **1.0000** | **PASS** | `14/14` TEST injections + `23/23` Phase 9 injection cases |
| **End-to-End P95 Latency** | `< 10,000 ms` | **797.59 ms** | **PASS** | Live retrieval (`594.50 ms` mean / `768.40 ms` P95) + cache-replayed LLM |

### Discussion of the `41.75%` False Abstain Weakness
Despite `Ragas Context Precision = 1.0000` and `Ragas Context Recall = 1.0000`, `43 / 103` (`41.75%`) answerable TEST queries abstained (`6/12` in the Ragas subset), dragging `faithfulness` to `0.3958` and `answer_relevancy` to `0.3626`. Two verified causes explain this gap: (1) `citation_validator` strictly overrides any answer omitting `[n]` brackets to `ABSTAIN_MESSAGE`, and (2) `openai/gpt-oss-20b` under `v3_structured_citations` conservatively refused Hinglish, multi-part, or strict-constraint queries instead of answering with inline citations.
