"""Run the single official Phase 10 evaluation on the frozen 140-case TEST split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.database.seed import seed_users  # noqa: E402
from app.database.session import get_engine, get_session_factory  # noqa: E402
from app.evaluation.runner import run_full_pipeline_evaluation  # noqa: E402
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents  # noqa: E402
from app.ingestion.service import ingest_document  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def _alembic_config() -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


def _ensure_sample_docs(db) -> None:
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


def _save_scorecard_chart(summary, png_path: Path) -> None:
    metrics = [
        ("Recall@1", summary.recall_at_1),
        ("Recall@3", summary.recall_at_3),
        ("Recall@5", summary.recall_at_5),
        ("MRR", summary.mrr),
        ("Citation Prec.", summary.citation_precision or 0.0),
        ("Correct Abstain", summary.correct_abstain_rate or 0.0),
        ("Inj. Block Rate", summary.injection_block_rate or 0.0),
        ("Ragas Faithfulness", summary.ragas_faithfulness or 0.0),
        ("Ragas Relevancy", summary.ragas_answer_relevancy or 0.0),
        ("Ticket Cat. F1", summary.ticket_category_macro_f1 or 0.0),
    ]
    labels = [m[0] for m in metrics]
    values = [m[1] for m in metrics]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(labels, values)
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(1.03, val + 0.02),
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Phase 10 Frozen TEST Evaluation Scorecard (140 Cases)")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single official frozen TEST evaluation.")
    parser.add_argument("--ragas-sample-size", type=int, default=20)
    parser.add_argument("--min-llm-interval", type=float, default=2.2)
    parser.add_argument("--llm-backend", choices=["groq", "fake"], default="groq")
    args = parser.parse_args()

    base_settings = get_settings()
    selected_path = OUT_DIR / "selected_config.json"
    if selected_path.exists():
        sel = json.loads(selected_path.read_text(encoding="utf-8"))
        cfg = base_settings.model_copy(
            update={
                "retrieval_mode": sel.get("retrieval_mode", base_settings.retrieval_mode),
                "fts_query_mode": sel.get("fts_query_mode", base_settings.fts_query_mode),
                "rag_prompt_variant": sel.get("rag_prompt_variant", base_settings.rag_prompt_variant),
                "rerank_min_score": float(sel.get("rerank_min_score", base_settings.rerank_min_score)),
                "rag_min_score": float(sel.get("rag_min_score", base_settings.rag_min_score)),
            }
        )
    else:
        cfg = base_settings

    command.upgrade(_alembic_config(), "head")
    engine = get_engine(cfg.database_url)
    session_local = get_session_factory(engine)

    with session_local() as db:
        seed_users(db)
        _ensure_sample_docs(db)
        summary, _ = run_full_pipeline_evaluation(
            db,
            split="test",
            run_name="final_frozen_test_v1",
            experiment_type="frozen_test",
            settings=cfg,
            llm_backend=args.llm_backend,
            run_ragas=True,
            ragas_sample_size=args.ragas_sample_size,
            min_llm_interval_seconds=args.min_llm_interval,
            log_to_mlflow=True,
            persist_to_db=True,
            artifacts_dir=OUT_DIR,
        )

    chart_path = OUT_DIR / "final_test_scorecard.png"
    _save_scorecard_chart(summary, chart_path)
    print("Frozen TEST evaluation complete.")
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
