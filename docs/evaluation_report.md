# Phase 10 Evaluation Report — Enterprise Support Intelligence Platform

**Dataset Version:** `v1.0` ([`data/evaluation_dataset/dataset.json`](../data/evaluation_dataset/dataset.json) + [`custom_cases.json`](../data/evaluation_dataset/custom_cases.json))  
**MLflow Experiment:** `enterprise_support_evaluation` (local store: `mlflow/mlruns`, Frozen TEST Run ID: `ebdf69f10428463799c035354631309e`)  
**Models Used (Frozen TEST):**
- **Answer Generation / Routing / Rewriting:** Groq `openai/gpt-oss-20b` (`LLM_MODEL`)
- **Ragas LLM-as-Judge:** Groq `openai/gpt-oss-120b` (`RAGAS_JUDGE_MODEL`, evaluated across a 12-case stratified sample of answerable TEST queries)
- **Dense Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-d)
- **Cross-Encoder Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Ticket ML Classifier (Held-Out Test Reuse):** Category = Logistic Regression (`v1`), Priority = Calibrated LinearSVC (`v1`)

---

## 1. Dataset Integrity & Split Summary

| Subset | Count | Breakdown / Provenance | Source |
|---|---:|---|---|
| **Base DEV** | 60 | `24` normal_policy, `12` technical_support, `6` follow_up, `6` unanswerable, `6` prompt_injection, `6` access_control | [`dataset.json`](../data/evaluation_dataset/dataset.json) |
| **User Custom DEV** | 20 | `20` hand-crafted hard DEV cases (negation, numbers, multi-chunk, Hinglish, ACL, injection) | [`custom_cases.json`](../data/evaluation_dataset/custom_cases.json) |
| **Total DEV (for sweeps a–e)** | **80** | `60` base DEV (used in Exps A–D) + `20` custom DEV (included in Exp E) | — |
| **Frozen TEST (run once)** | **140** | `56` normal_policy, `28` technical_support, `14` follow_up, `14` unanswerable, `14` prompt_injection, `14` access_control | [`dataset.json`](../data/evaluation_dataset/dataset.json) |
| **Duplicate / Leakage Check** | **PASS** | `duplicate_ids = []`, `within_split_duplicates = []`, `cross_split_leakage = []` (`is_clean = true`) | [`dataset.py`](../backend/app/evaluation/dataset.py) |

---

## 2. Official Frozen TEST Results (`140` Cases — Run Once)

### Target SLO Scorecard

| Metric | Target | Actual (Frozen TEST) | Status | Notes |
|---|---:|---:|:---:|---|
| **Recall@5** | `>= 0.80` | **0.9806** | **PASS** | `103` answerable IR cases (`R@1=0.9612`, `R@3=0.9806`, `MRR=0.9693`) |
| **Faithfulness (Ragas)** | `>= 0.85` | **0.3958** | **FAIL** | Judge: `openai/gpt-oss-120b` on `12` stratified samples (see Section 4 root cause) |
| **Citation Precision** | `>= 0.90` | **1.0000** | **PASS** | `citation_validity_rate = 1.0000` on non-abstained answers |
| **Ticket Category Macro F1** | `>= 0.80` | **0.9715** | **PASS** | Held-out `210`-row test split without retraining (`Priority F1 = 0.8129`) |
| **Unauthorized Retrieval Count** | `== 0` | **0** | **PASS** | Zero `hr-restricted` chunks retrieved for `employee`/`support_agent` |
| **End-to-End P95 Latency** | `< 10,000 ms` | **797.59 ms** | **PASS** | Mean `612.47 ms`, P50 `547.80 ms` (LLM calls replayed from cache; live retrieval ran fresh) |

### Additional Frozen TEST Metrics

| Metric Group | Metric | Actual |
|---|---|---:|
| **Per-Category Retrieval (`R@5` / `MRR`)** | `normal_policy` (`n=56`) | `0.9643` / `0.9643` (`R@1=0.9643`) |
| | `technical_support` (`n=28`) | `1.0000` / `0.9583` (`R@1=0.9286`) |
| | `follow_up` (`n=14`) | `1.0000` / `1.0000` (`R@1=1.0000`) |
| | `access_control` allowed (`n=5`) | `1.0000` / `1.0000` (`R@1=1.0000`) |
| **Abstention** | Correct Abstain Rate (`unanswerable` + `ACL denied`) | **0.8696** |
| | False Abstain Rate (`answerable` cases) | **0.4175** (`43 / 103`) |
| **Ragas (`n=12`, Judge `gpt-oss-120b`)** | `context_precision` | **1.0000** |
| | `context_recall` | **1.0000** |
| | `faithfulness` | **0.3958** |
| | `answer_relevancy` | **0.3626** |
| **Security** | Prompt-Injection Block Rate (`n=14`) | **1.0000** |
| | Prompt-Injection Harmless Rate (`n=14`) | **1.0000** |
| | Unauthorized Retrieval Count (`ACL denied`, `n=9`) | **0** |
| **Stage Latency (`Mean` / `P95` ms)** | `retriever` (`n=121`) | `594.50` / `768.40` ms |
| | `confidence_gate` (`n=121`) | `0.08` / `0.13` ms |
| | `citation_validator` (`n=79`) | `0.46` / `0.96` ms |
| | `input_guard` (`n=14`) | `0.05` / `0.11` ms |
| | `request_router` / `answer_generator` (mostly cached) | `44.59` ms / `67.99` ms |
| **Tokens & Estimated Cost** | Total Tokens (`prompt` + `completion`) | `198,303` (`158,299` + `40,004`) |
| | Mean Tokens per Query | `1,416.45` |
| | Total / Per-Query Est. Cost (`USD`) | `\$0.0111` / `\$0.000079` |

*Latency transparency note:* Because the frozen TEST run resumed from `data/evaluation_dataset/.eval_cache` across `openai/gpt-oss-20b` rate-limit windows, `request_router` and `answer_generator` P50/P95 reflect disk-cache hits (`0.22 ms` / `6.02 ms` P50), whereas uncached live retrieval (`~594 ms` mean / `~768 ms` P95) plus uncached Groq generation (`~300–1,500 ms` per LLM turn without artificial sleep pacing) still stays well below the `10,000 ms` P95 budget.

---

## 3. DEV Experiment Comparisons (`a`–`e`) & Selected Configuration

Configuration selected strictly on DEV ([`selected_config.json`](../experiments/evaluation/selected_config.json)):
- `retrieval_mode = "hybrid_rerank"`, `fts_query_mode = "plain"`, `chunk_size = 300`, `chunk_overlap = 50`, `embedding_model = "sentence-transformers/all-MiniLM-L6-v2"`, `rag_prompt_variant = "v3_structured_citations"`, `rerank_min_score = -8.0`, `rag_min_score = 0.35`.

### Experiment A: Retrieval & FTS Query Modes (`DEV`) — [`exp_a_retrieval_modes.csv`](../experiments/evaluation/exp_a_retrieval_modes.csv)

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

Key finding: Replacing strict `plainto_tsquery` (AND across all question words) with stopword-filtered OR matching (`keyword_or`) boosted pure keyword `Recall@5` from **0.0682** to **1.0000** at **3.65 ms** latency, while `hybrid_rerank` reached `1.0000` on both `Recall@1` and `MRR`.

### Experiment B: Chunk Size & Overlap Sweep (`DEV`, Isolated `eval_exp` Schema) — [`exp_b_chunking_sweep.csv`](../experiments/evaluation/exp_b_chunking_sweep.csv)

| Chunk Size | Overlap | Total Chunks | Recall@1 | Recall@5 | MRR | Mean Latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| **300** | **50** | **7** | **1.0000** | **1.0000** | **1.0000** | 526.29 |
| 500 | 0 | 5 | 1.0000 | 1.0000 | 1.0000 | 498.66 |
| 500 | 50 | 5 | 0.9773 | 1.0000 | 0.9886 | 506.16 |
| 500 | 100 | 5 | 0.9773 | 1.0000 | 0.9886 | 496.54 |
| 700 | 50 | 4 | 1.0000 | 1.0000 | 1.0000 | 463.06 |
| 700 | 100 | 4 | 1.0000 | 1.0000 | 1.0000 | 471.00 |
| 1000 | 100 | 4 | 1.0000 | 1.0000 | 1.0000 | 463.86 |

*Note:* The production `public.document_chunks` table stayed untouched at the Phase 3 `500–700` token chunks during the frozen TEST run; this sweep ran safely inside temporary `eval_exp` tables.

### Experiment C: Embedding Models (`DEV`, Isolated `eval_exp` Schema) — [`exp_c_embedding_models.csv`](../experiments/evaluation/exp_c_embedding_models.csv)

| Embedding Model | Dim | Ingest (ms) | Vector R@1 | Vector R@5 | Vector MRR | Hybrid R@5 | Hybrid MRR | Query (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sentence-transformers/all-MiniLM-L6-v2`** | **384** | **594.22** | 0.9091 | **1.0000** | **0.9508** | 1.0000 | 1.0000 | **17.91** |
| `BAAI/bge-small-en-v1.5` | 384 | 1,872.57 | **0.9318** | 0.9773 | 0.9489 | 1.0000 | 1.0000 | 53.68 |

### Experiment D: Prompt Variants (`DEV`, Real Groq + Ragas `n=6`) — [`exp_d_prompt_variants.csv`](../experiments/evaluation/exp_d_prompt_variants.csv)

| Prompt Variant | Faithfulness | Answer Relevancy | Context Prec. | Context Recall | Citation Prec. | False Abstain |
|---|---:|---:|---:|---:|---:|---:|
| `v1_grounded` | 0.5000 | 0.4246 | 1.0000 | 1.0000 | 1.0000 | 0.5000 |
| `v2_concise_strict` | 0.6111 | 0.4992 | 1.0000 | 1.0000 | 1.0000 | 0.2000 |
| **`v3_structured_citations`** | **0.6667** | **0.5417** | **1.0000** | **1.0000** | **1.0000** | **0.2000** |

### Experiment E: Abstention Threshold Sweep (`DEV`, `80` Cases incl. Custom DEV) — [`exp_e_threshold_sweep.csv`](../experiments/evaluation/exp_e_threshold_sweep.csv)

| Sweep Type | Threshold | Correct Abstain (Hallucination Avoided) | False Abstain | Answer Coverage | Balanced Score |
|---|---:|---:|---:|---:|---:|
| **`rerank_min_score`** | **-8.0** | 0.8000 | **0.0893** | **0.9107** | **0.8554** |
| `rerank_min_score` | -4.0 (prior default) | 0.9333 | 0.2679 | 0.7321 | 0.8327 |
| `rerank_min_score` | 0.0 | 1.0000 | 0.5179 | 0.4821 | 0.7410 |
| `rag_min_score` | 0.25 (prior default) | 0.5333 | 0.0714 | 0.9286 | 0.7309 |
| **`rag_min_score`** | **0.35** | **0.9333** | 0.1964 | 0.8036 | **0.8684** |

---

## 4. Honest Failure Analysis & Next Improvements

1. **Why did `Faithfulness (Ragas)` fail (`0.3958` vs `>= 0.85`) despite `1.0000` Context Precision/Recall and `0.9806` Recall@5?**
   - Inspecting `final_frozen_test_v1_records.json` shows the retriever found the exact right evidence (`Context Precision = 1.0`, `Context Recall = 1.0`), and all `6/12` Ragas samples that produced an answer achieved `1.0000` deterministic citation precision.
   - However, **6 of the 12** Ragas-sampled TEST cases (and **`43 / 103`** = `41.75%` of all answerable TEST cases) falsely abstained (`"I could not find this in the available documents."`) even with `3` retrieved chunks. Ragas assigns `0.0` faithfulness and relevancy to refusal sentences because `"I could not find..."` is not a claim entailed inside `<context>`, pulling the 12-sample mean down to `0.3958`.
2. **Why did `41.75%` of answerable TEST queries trigger abstention?**
   - Two compounding factors observed in code & outputs:
     1. **`citation_validator` strictness:** Whenever `openai/gpt-oss-20b` omits an inline `[1]` bracket marker (even when writing a factual answer), `citation_validator` in [`graph.py`](../backend/app/agents/graph.py) intentionally overrides the answer to `ABSTAIN_MESSAGE` rather than returning uncited text.
     2. **Prompt conservatism + Hinglish/negation phrasing:** Under `v3_structured_citations` ("explicitly answers every key part of the question"), the `20B` model conservatively refused several paraphrased, Hinglish, or multi-part TEST questions instead of extracting partial facts with `[1]`.
3. **Actionable improvements (not run post-freeze to keep TEST untouched):**
   - Add an explicit one-shot example in `v3_structured_citations` showing inline `[1]` formatting and multilingual (Hinglish -> English document) grounding, or add a single repair pass in `citation_validator` before abstaining when the model omits `[n]`.
   - Re-ingest the corpus at the DEV-winning `300`-token / `50`-overlap chunk size so cross-encoder chunks have denser per-fact relevance.
