# Retrieval Experiments (Phase 6 Dev Benchmark)

> [!NOTE]
> **Separate from Phase 10 Final Evaluation:** `dev_questions.json` is a **32-question development benchmark** built strictly from our synthetic documents in `data/sample_documents/` for tuning and comparing the 4 retrieval modes (`vector`, `keyword`, `hybrid`, `hybrid_rerank`). The full ~200-example multi-category evaluation suite (including Ragas, prompt-injection, access-control, and P95 latency tracking in MLflow) belongs to **Phase 10**.

## Metrics Measured
- **Recall@1 / Recall@3 / Recall@5:** Fraction of dev queries where the expected source document and expected answer evidence appear within the top 1, 3, or 5 retrieved chunks.
- **MRR (Mean Reciprocal Rank):** Average of `1 / rank` of the first matching chunk (0 if not found in top 5).
- **Mean Latency (ms):** Average per-query retrieval latency in milliseconds (measured after a 1-query model warmup so lazy model loading does not skew the first mode).

## How to Run (from `"C:\Mega project 2"`)
PowerShell:
```powershell
cd "C:\Mega project 2\backend"
.\.venv\Scripts\Activate.ps1
python ..\experiments\retrieval\run_retrieval_experiment.py
```

Outputs generated:
- `experiments/retrieval/results.csv`
- `experiments/retrieval/results_chart.png`

## TODO (Phase 10)
- Compare chunk sizes (e.g., 300 vs 500-700 vs 1000 tokens).
- Compare embedding models (e.g., `all-MiniLM-L6-v2` vs `bge-small-en-v1.5`).
- Log retrieval & RAG experiments to MLflow and run Ragas faithfulness/recall metrics on the ~200-example evaluation dataset.
