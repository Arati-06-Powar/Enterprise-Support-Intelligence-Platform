"""Compare vector, keyword, hybrid (RRF), and hybrid_rerank on the Phase 6 dev set.

Outputs:
- Formatted stdout comparison table
- experiments/retrieval/results.csv
- experiments/retrieval/results_chart.png

TODO (Phase 10): Extend with chunk-size sweeps, embedding-model comparisons,
Ragas metrics, and MLflow run logging on the 200-example evaluation set.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sqlalchemy import select  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.database.models import Document  # noqa: E402
from app.database.session import get_engine, get_session_factory  # noqa: E402
from app.ingestion.generate_samples import (  # noqa: E402
    SYNTHETIC_SAMPLE_DOCS,
    generate_sample_documents,
)
from app.ingestion.service import ingest_document  # noqa: E402
from app.retrieval.hybrid import retrieve  # noqa: E402
from app.retrieval.search import RetrievalMode, SearchResult  # noqa: E402

MODES: tuple[RetrievalMode, ...] = ("vector", "keyword", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class ModeMetrics:
    """Aggregated retrieval metrics for a single mode."""

    mode: str
    num_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    mean_latency_ms: float


def _ensure_sample_corpus(db) -> None:
    """Ingest synthetic sample documents if they are not already active in Postgres."""
    sample_dir = REPO_ROOT / "data" / "sample_documents"
    paths = generate_sample_documents(output_dir=sample_dir)
    spec_by_name = {spec.filename: spec for spec in SYNTHETIC_SAMPLE_DOCS}

    for path in paths:
        spec = spec_by_name[path.name]
        ingest_document(
            db,
            filename=path.name,
            content=path.read_bytes(),
            department=spec.department,
            access_level=spec.access_level,
            title=spec.title,
        )


def _is_relevant(result: SearchResult, expected_filename: str, expected_substrings: list[str]) -> bool:
    """Check whether a retrieved chunk came from the expected document and contains evidence."""
    filename = (result.filename or result.title).lower()
    if expected_filename.lower() not in filename:
        return False
    lowered_content = result.content.lower()
    return any(sub.lower() in lowered_content for sub in expected_substrings)


def evaluate_mode(
    db,
    questions: list[dict],
    mode: RetrievalMode,
    *,
    top_k: int = 5,
) -> ModeMetrics:
    """Evaluate one retrieval mode across all dev questions."""
    settings = get_settings()
    r1 = 0
    r3 = 0
    r5 = 0
    rr_sum = 0.0
    latencies_ms: list[float] = []

    for q in questions:
        t0 = time.perf_counter()
        results = retrieve(
            db,
            query=q["query"],
            user_role=q["user_role"],
            mode=mode,
            top_k=top_k,
            settings=settings,
            log_to_db=False,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        first_match_rank: int | None = None
        for idx, res in enumerate(results[:top_k], start=1):
            if _is_relevant(res, q["expected_filename"], q["expected_substrings"]):
                first_match_rank = idx
                break

        if first_match_rank is not None:
            if first_match_rank <= 1:
                r1 += 1
            if first_match_rank <= 3:
                r3 += 1
            if first_match_rank <= 5:
                r5 += 1
            rr_sum += 1.0 / first_match_rank

    n = len(questions)
    return ModeMetrics(
        mode=mode,
        num_queries=n,
        recall_at_1=round(r1 / n, 4),
        recall_at_3=round(r3 / n, 4),
        recall_at_5=round(r5 / n, 4),
        mrr=round(rr_sum / n, 4),
        mean_latency_ms=round(sum(latencies_ms) / n, 2),
    )


def _save_csv(metrics_list: list[ModeMetrics], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["mode", "num_queries", "recall_at_1", "recall_at_3", "recall_at_5", "mrr", "mean_latency_ms"]
        )
        for m in metrics_list:
            writer.writerow(
                [m.mode, m.num_queries, m.recall_at_1, m.recall_at_3, m.recall_at_5, m.mrr, m.mean_latency_ms]
            )


def _save_chart(metrics_list: list[ModeMetrics], output_path: Path) -> None:
    modes = [m.mode for m in metrics_list]
    r1 = [m.recall_at_1 for m in metrics_list]
    r3 = [m.recall_at_3 for m in metrics_list]
    r5 = [m.recall_at_5 for m in metrics_list]
    mrr = [m.mrr for m in metrics_list]

    x = list(range(len(modes)))
    width = 0.19

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar([i - 1.5 * width for i in x], r1, width, label="Recall@1")
    ax.bar([i - 0.5 * width for i in x], r3, width, label="Recall@3")
    ax.bar([i + 0.5 * width for i in x], r5, width, label="Recall@5")
    ax.bar([i + 1.5 * width for i in x], mrr, width, label="MRR")

    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("Phase 6 Retrieval Mode Comparison (32-Question Synthetic Dev Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    for idx, m in enumerate(metrics_list):
        ax.text(
            idx,
            1.04,
            f"{m.mean_latency_ms:.1f} ms",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#334155",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run all 4 retrieval modes against the dev set, print table, and write CSV + PNG."""
    exp_dir = Path(__file__).resolve().parent
    questions_path = exp_dir / "dev_questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    settings = get_settings()
    engine = get_engine(settings.database_url)
    session_local = get_session_factory(engine)

    with session_local() as db:
        _ensure_sample_corpus(db)
        active_docs = db.scalars(select(Document).where(Document.is_active.is_(True))).all()
        print(f"Active indexed documents: {len(active_docs)} | Dev questions: {len(questions)}")

        # Warm up embedding and cross-encoder models so cold load does not skew timings.
        retrieve(
            db,
            query="warmup password policy",
            user_role="employee",
            mode="hybrid_rerank",
            top_k=5,
            settings=settings,
            log_to_db=False,
        )

        results: list[ModeMetrics] = []
        for mode in MODES:
            metrics = evaluate_mode(db, questions, mode, top_k=5)
            results.append(metrics)

    print("\n| Mode | N | Recall@1 | Recall@3 | Recall@5 | MRR | Mean Latency (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in results:
        print(
            f"| {m.mode} | {m.num_queries} | {m.recall_at_1:.4f} | "
            f"{m.recall_at_3:.4f} | {m.recall_at_5:.4f} | {m.mrr:.4f} | {m.mean_latency_ms:.2f} |"
        )

    csv_path = exp_dir / "results.csv"
    chart_path = exp_dir / "results_chart.png"
    _save_csv(results, csv_path)
    _save_chart(results, chart_path)
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved Chart: {chart_path}")


if __name__ == "__main__":
    main()
