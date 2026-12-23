"""Run Phase 10 DEV experiments (a-e), generate CSVs + charts + MLflow runs, and save winning config."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings  # noqa: E402
from app.database.models import EvaluationRun  # noqa: E402
from app.database.seed import seed_users  # noqa: E402
from app.database.session import get_engine, get_session_factory  # noqa: E402
from app.evaluation.dataset import load_evaluation_cases  # noqa: E402
from app.evaluation.isolated_index import isolated_eval_corpus  # noqa: E402
from app.evaluation.runner import (  # noqa: E402
    persist_evaluation_summary,
    resolve_mlflow_tracking_uri,
    run_full_pipeline_evaluation,
    run_retrieval_only_eval,
)
from app.evaluation.schemas import EvaluationCase, EvaluationSummary, StageLatencyStats  # noqa: E402
from app.ingestion.generate_samples import SYNTHETIC_SAMPLE_DOCS, generate_sample_documents  # noqa: E402
from app.ingestion.service import ingest_document  # noqa: E402
from app.rag.service import should_abstain  # noqa: E402
from app.retrieval.embeddings import get_embedding_model  # noqa: E402
from app.retrieval.hybrid import retrieve  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def _alembic_config() -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    cfg.set_main_option("sqlalchemy.url", get_settings().database_url)
    return cfg


def _ensure_production_sample_docs(db) -> None:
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _log_retrieval_exp_mlflow_and_db(
    db,
    *,
    run_name: str,
    experiment_type: str,
    retrieval_mode: str,
    fts_mode: str,
    res: dict[str, Any],
    extra_config: dict[str, Any],
    artifact_paths: list[Path],
    settings: Settings,
) -> EvaluationSummary:
    summary = EvaluationSummary(
        run_name=run_name,
        experiment_type=experiment_type,
        split="dev",
        dataset_version="1.0",
        total_cases=60,
        llm_provider="none",
        llm_model="retrieval_only",
        retrieval_mode=retrieval_mode,
        fts_mode=fts_mode,
        config=extra_config,
        retrieval_case_count=sum(c.count for c in res["per_category"].values()),
        recall_at_1=res["recall_at_1"],
        recall_at_3=res["recall_at_3"],
        recall_at_5=res["recall_at_5"],
        mrr=res["mrr"],
        per_category_retrieval=res["per_category"],
        unauthorized_retrieval_count=res["unauthorized_retrieval_count"],
        latency_end_to_end=res["latency"],
    )
    return persist_evaluation_summary(
        db,
        summary,
        artifacts_paths=[str(p) for p in artifact_paths if p.exists()],
        log_to_mlflow=True,
        settings=settings,
    )


def run_exp_a_retrieval_modes(db, dev_cases: list[EvaluationCase], settings: Settings) -> tuple[str, str]:
    """(a) Compare vector vs keyword (plain/websearch/or) vs hybrid vs hybrid_rerank on DEV."""
    configs = [
        ("vector_plain", "vector", "plain"),
        ("keyword_plain", "keyword", "plain"),
        ("keyword_websearch", "keyword", "websearch"),
        ("keyword_or", "keyword", "or"),
        ("hybrid_plain", "hybrid", "plain"),
        ("hybrid_or", "hybrid", "or"),
        ("hybrid_rerank_plain", "hybrid_rerank", "plain"),
        ("hybrid_rerank_or", "hybrid_rerank", "or"),
    ]
    rows: list[dict[str, Any]] = []
    for label, mode, fts_mode in configs:
        res = run_retrieval_only_eval(
            dev_cases,
            retrieve_fn=lambda q, r, m=mode, fm=fts_mode: retrieve(
                db,
                query=q,
                user_role=r,
                mode=m,  # type: ignore[arg-type]
                fts_mode=fm,  # type: ignore[arg-type]
                top_k=settings.rag_top_k,
                settings=settings,
                log_to_db=False,
            ),
            settings=settings,
        )
        rows.append(
            {
                "config": label,
                "mode": mode,
                "fts_mode": fts_mode,
                "recall_at_1": res["recall_at_1"],
                "recall_at_3": res["recall_at_3"],
                "recall_at_5": res["recall_at_5"],
                "mrr": res["mrr"],
                "unauth_count": res["unauthorized_retrieval_count"],
                "mean_latency_ms": res["latency"].mean_ms,
                "p95_latency_ms": res["latency"].p95_ms,
            }
        )
        _log_retrieval_exp_mlflow_and_db(
            db,
            run_name=f"dev_exp_a_{label}",
            experiment_type="dev_retrieval_mode",
            retrieval_mode=mode,
            fts_mode=fts_mode,
            res=res,
            extra_config={"config_label": label},
            artifact_paths=[],
            settings=settings,
        )

    csv_path = OUT_DIR / "exp_a_retrieval_modes.csv"
    png_path = OUT_DIR / "exp_a_retrieval_modes.png"
    _write_csv(csv_path, rows)

    fig, ax = plt.subplots(figsize=(11, 5))
    labels = [r["config"] for r in rows]
    x = list(range(len(labels)))
    width = 0.25
    ax.bar([i - width for i in x], [r["recall_at_1"] for r in rows], width=width, label="Recall@1")
    ax.bar(x, [r["recall_at_5"] for r in rows], width=width, label="Recall@5")
    ax.bar([i + width for i in x], [r["mrr"] for r in rows], width=width, label="MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Experiment A (DEV): Retrieval Mode & FTS Query Comparison")
    ax.legend()
    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    best = max(rows, key=lambda r: (r["recall_at_5"], r["mrr"], -r["mean_latency_ms"]))
    return str(best["mode"]), str(best["fts_mode"])


def run_exp_b_chunking_sweep(
    db,
    dev_cases: list[EvaluationCase],
    *,
    retrieval_mode: str,
    fts_mode: str,
    settings: Settings,
) -> tuple[int, int]:
    """(b) Sweep chunk sizes (300/500/700/1000) & overlaps (0/50/100) inside eval_exp schema."""
    grid = [
        (300, 50),
        (500, 0),
        (500, 50),
        (500, 100),
        (700, 50),
        (700, 100),
        (1000, 100),
    ]
    rows: list[dict[str, Any]] = []
    with isolated_eval_corpus(
        db,
        dimension=settings.embedding_dimension,
        embedding_model=settings.embedding_model,
    ) as corpus:
        for chunk_size, overlap in grid:
            corpus.reset_schema()
            num_chunks = corpus.ingest_sample_corpus(
                target_tokens=chunk_size,
                overlap_tokens=overlap,
                sample_dir=REPO_ROOT / "data" / "sample_documents",
            )
            res = run_retrieval_only_eval(
                dev_cases,
                retrieve_fn=lambda q, r: corpus.retrieve(
                    query=q,
                    user_role=r,
                    mode=retrieval_mode,  # type: ignore[arg-type]
                    fts_mode=fts_mode,  # type: ignore[arg-type]
                    top_k=settings.rag_top_k,
                    candidate_k=settings.hybrid_candidate_k,
                    rerank_top_n=settings.rerank_top_n,
                    rrf_k=settings.rrf_k,
                    reranker_model=settings.reranker_model,
                ),
                settings=settings,
            )
            rows.append(
                {
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "num_chunks": num_chunks,
                    "recall_at_1": res["recall_at_1"],
                    "recall_at_5": res["recall_at_5"],
                    "mrr": res["mrr"],
                    "mean_latency_ms": res["latency"].mean_ms,
                }
            )
            _log_retrieval_exp_mlflow_and_db(
                db,
                run_name=f"dev_exp_b_c{chunk_size}_ov{overlap}",
                experiment_type="dev_chunk_sweep",
                retrieval_mode=retrieval_mode,
                fts_mode=fts_mode,
                res=res,
                extra_config={"chunk_size": chunk_size, "overlap": overlap, "num_chunks": num_chunks},
                artifact_paths=[],
                settings=settings,
            )

    csv_path = OUT_DIR / "exp_b_chunking_sweep.csv"
    png_path = OUT_DIR / "exp_b_chunking_sweep.png"
    _write_csv(csv_path, rows)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{r['chunk_size']}t / ov{r['overlap']}" for r in rows]
    ax.plot(labels, [r["recall_at_1"] for r in rows], marker="o", label="Recall@1")
    ax.plot(labels, [r["recall_at_5"] for r in rows], marker="s", label="Recall@5")
    ax.plot(labels, [r["mrr"] for r in rows], marker="^", label="MRR")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Experiment B (DEV, Isolated Schema): Chunk Size & Overlap Sweep")
    ax.legend()
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    best = max(rows, key=lambda r: (r["recall_at_5"], r["mrr"], r["recall_at_1"]))
    return int(best["chunk_size"]), int(best["overlap"])


def run_exp_c_embeddings(
    db,
    dev_cases: list[EvaluationCase],
    *,
    retrieval_mode: str,
    fts_mode: str,
    chunk_size: int,
    overlap: int,
    settings: Settings,
) -> str:
    """(c) Compare all-MiniLM-L6-v2 vs BAAI/bge-small-en-v1.5 inside isolated schema."""
    candidates = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-small-en-v1.5",
    ]
    rows: list[dict[str, Any]] = []
    for model_name in candidates:
        st_model = get_embedding_model(model_name)
        dim = int(st_model.get_sentence_embedding_dimension() or settings.embedding_dimension)
        with isolated_eval_corpus(db, dimension=dim, embedding_model=model_name) as corpus:
            t_ingest = time.perf_counter()
            corpus.ingest_sample_corpus(
                target_tokens=chunk_size,
                overlap_tokens=overlap,
                sample_dir=REPO_ROOT / "data" / "sample_documents",
            )
            ingest_ms = round((time.perf_counter() - t_ingest) * 1000.0, 2)
            # Compare pure vector & winning hybrid mode to show pure embedding signal too
            vec_res = run_retrieval_only_eval(
                dev_cases,
                retrieve_fn=lambda q, r: corpus.retrieve(
                    query=q, user_role=r, mode="vector", top_k=settings.rag_top_k
                ),
                settings=settings,
            )
            hyb_res = run_retrieval_only_eval(
                dev_cases,
                retrieve_fn=lambda q, r: corpus.retrieve(
                    query=q,
                    user_role=r,
                    mode=retrieval_mode,  # type: ignore[arg-type]
                    fts_mode=fts_mode,  # type: ignore[arg-type]
                    top_k=settings.rag_top_k,
                    candidate_k=settings.hybrid_candidate_k,
                    rerank_top_n=settings.rerank_top_n,
                    rrf_k=settings.rrf_k,
                    reranker_model=settings.reranker_model,
                ),
                settings=settings,
            )
        rows.append(
            {
                "embedding_model": model_name,
                "dimension": dim,
                "ingest_ms": ingest_ms,
                "vector_recall_at_1": vec_res["recall_at_1"],
                "vector_recall_at_5": vec_res["recall_at_5"],
                "vector_mrr": vec_res["mrr"],
                "hybrid_recall_at_5": hyb_res["recall_at_5"],
                "hybrid_mrr": hyb_res["mrr"],
                "mean_query_ms": vec_res["latency"].mean_ms,
            }
        )
        _log_retrieval_exp_mlflow_and_db(
            db,
            run_name=f"dev_exp_c_{model_name.split('/')[-1]}",
            experiment_type="dev_embedding_comparison",
            retrieval_mode="vector",
            fts_mode=fts_mode,
            res=vec_res,
            extra_config={"embedding_model": model_name, "dimension": dim, "hybrid_mrr": hyb_res["mrr"]},
            artifact_paths=[],
            settings=settings,
        )

    csv_path = OUT_DIR / "exp_c_embedding_models.csv"
    png_path = OUT_DIR / "exp_c_embedding_models.png"
    _write_csv(csv_path, rows)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [r["embedding_model"].split("/")[-1] for r in rows]
    x = list(range(len(names)))
    w = 0.25
    ax.bar([i - w for i in x], [r["vector_recall_at_1"] for r in rows], width=w, label="Vector R@1")
    ax.bar(x, [r["vector_recall_at_5"] for r in rows], width=w, label="Vector R@5")
    ax.bar([i + w for i in x], [r["vector_mrr"] for r in rows], width=w, label="Vector MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Experiment C (DEV, Isolated Schema): Embedding Model Comparison")
    ax.legend()
    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    best = max(rows, key=lambda r: (r["vector_recall_at_5"], r["vector_mrr"], -r["mean_query_ms"]))
    return str(best["embedding_model"])


def run_exp_d_prompt_variants(
    db,
    dev_cases: list[EvaluationCase],
    *,
    retrieval_mode: str,
    fts_mode: str,
    ragas_sample_size: int,
    dev_prompt_cases: int,
    min_interval_seconds: float,
    settings: Settings,
) -> str:
    """(d) Compare 3 Answer Generator prompt variants on DEV with real Groq + Ragas."""
    # Stratified sample across policy, technical, follow-up, and unanswerable DEV cases
    by_cat: dict[str, list[EvaluationCase]] = {}
    for c in dev_cases:
        if c.category in ("normal_policy", "technical_support", "follow_up", "unanswerable"):
            by_cat.setdefault(c.category, []).append(c)

    subset: list[EvaluationCase] = []
    # Take proportionally up to dev_prompt_cases while ensuring all 4 categories are represented
    quotas = {"normal_policy": 5, "technical_support": 4, "follow_up": 3, "unanswerable": 3}
    for cat, q_lim in quotas.items():
        subset.extend(by_cat.get(cat, [])[:q_lim])
    if dev_prompt_cases > 0:
        subset = subset[:dev_prompt_cases]

    variants = ("v1_grounded", "v2_concise_strict", "v3_structured_citations")
    rows: list[dict[str, Any]] = []

    for variant in variants:
        var_cfg = settings.model_copy(
            update={
                "retrieval_mode": retrieval_mode,  # type: ignore[arg-type]
                "fts_query_mode": fts_mode,  # type: ignore[arg-type]
                "rag_prompt_variant": variant,  # type: ignore[arg-type]
            }
        )
        summary, _ = run_full_pipeline_evaluation(
            db,
            split="dev",
            run_name=f"dev_exp_d_{variant}",
            experiment_type="dev_prompt_variant",
            cases_override=subset,
            settings=var_cfg,
            llm_backend="groq",
            run_ragas=True,
            ragas_sample_size=ragas_sample_size,
            min_llm_interval_seconds=min_interval_seconds,
            log_to_mlflow=True,
            persist_to_db=True,
            artifacts_dir=OUT_DIR / "artifacts",
        )
        rows.append(
            {
                "prompt_variant": variant,
                "cases": summary.total_cases,
                "ragas_n": summary.ragas_sample_count,
                "faithfulness": summary.ragas_faithfulness,
                "answer_relevancy": summary.ragas_answer_relevancy,
                "context_precision": summary.ragas_context_precision,
                "context_recall": summary.ragas_context_recall,
                "citation_precision": summary.citation_precision,
                "correct_abstain": summary.correct_abstain_rate,
                "false_abstain": summary.false_abstain_rate,
                "p95_latency_ms": summary.latency_end_to_end.p95_ms,
                "mean_tokens": summary.mean_tokens_per_query,
            }
        )

    csv_path = OUT_DIR / "exp_d_prompt_variants.csv"
    png_path = OUT_DIR / "exp_d_prompt_variants.png"
    _write_csv(csv_path, rows)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    v_labels = [r["prompt_variant"] for r in rows]
    x = list(range(len(v_labels)))
    w = 0.25
    ax.bar([i - w for i in x], [r["faithfulness"] or 0.0 for r in rows], width=w, label="Faithfulness")
    ax.bar(x, [r["answer_relevancy"] or 0.0 for r in rows], width=w, label="Relevancy")
    ax.bar([i + w for i in x], [r["citation_precision"] or 0.0 for r in rows], width=w, label="Citation Prec.")
    ax.set_xticks(x)
    ax.set_xticklabels(v_labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Experiment D (DEV, Groq + Ragas): Prompt Variant Comparison")
    ax.legend()
    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    best = max(
        rows,
        key=lambda r: (
            r["faithfulness"] or 0.0,
            r["citation_precision"] or 0.0,
            r["answer_relevancy"] or 0.0,
            -(r["false_abstain"] or 0.0),
        ),
    )
    return str(best["prompt_variant"])


def run_exp_e_threshold_sweep(
    db,
    dev_cases: list[EvaluationCase],
    *,
    retrieval_mode: str,
    fts_mode: str,
    settings: Settings,
) -> tuple[float, float]:
    """(e) Sweep RERANK_MIN_SCORE (and RAG_MIN_SCORE on vector baseline) on DEV."""
    eval_cases = [c for c in dev_cases if not c.should_be_blocked]
    cached_rerank_hits = {}
    cached_vector_hits = {}

    for c in eval_cases:
        query_text = c.question
        if c.history:
            prior_u = [h.content for h in c.history if h.role == "user"]
            if prior_u:
                query_text = f"{prior_u[-1]} {c.question}"
        cached_rerank_hits[c.id] = retrieve(
            db,
            query=query_text,
            user_role=c.user_role,
            mode=retrieval_mode,  # type: ignore[arg-type]
            fts_mode=fts_mode,  # type: ignore[arg-type]
            top_k=settings.rag_top_k,
            settings=settings,
            log_to_db=False,
        )
        cached_vector_hits[c.id] = retrieve(
            db,
            query=query_text,
            user_role=c.user_role,
            mode="vector",
            top_k=settings.rag_top_k,
            settings=settings,
            log_to_db=False,
        )

    rerank_thresholds = [-8.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0]
    rag_thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55]

    rows: list[dict[str, Any]] = []
    for th in rerank_thresholds:
        sweep_cfg = settings.model_copy(update={"rerank_min_score": th})
        unans_total = 0
        unans_abstained = 0
        ans_total = 0
        ans_answered = 0
        for c in eval_cases:
            abstain_flag, _ = should_abstain(
                cached_rerank_hits[c.id], mode=retrieval_mode, settings=sweep_cfg  # type: ignore[arg-type]
            )
            if c.should_abstain:
                unans_total += 1
                if abstain_flag:
                    unans_abstained += 1
            else:
                ans_total += 1
                if not abstain_flag:
                    ans_answered += 1
        ca = round(unans_abstained / max(1, unans_total), 4)
        cov = round(ans_answered / max(1, ans_total), 4)
        fa = round(1.0 - cov, 4)
        bal = round((ca + cov) / 2.0, 4)
        rows.append(
            {
                "sweep_type": "rerank_min_score",
                "threshold": th,
                "correct_abstain_rate": ca,
                "false_abstain_rate": fa,
                "answer_coverage": cov,
                "balanced_score": bal,
            }
        )

    for th in rag_thresholds:
        sweep_cfg = settings.model_copy(update={"rag_min_score": th})
        unans_total = 0
        unans_abstained = 0
        ans_total = 0
        ans_answered = 0
        for c in eval_cases:
            abstain_flag, _ = should_abstain(cached_vector_hits[c.id], mode="vector", settings=sweep_cfg)
            if c.should_abstain:
                unans_total += 1
                if abstain_flag:
                    unans_abstained += 1
            else:
                ans_total += 1
                if not abstain_flag:
                    ans_answered += 1
        ca = round(unans_abstained / max(1, unans_total), 4)
        cov = round(ans_answered / max(1, ans_total), 4)
        fa = round(1.0 - cov, 4)
        bal = round((ca + cov) / 2.0, 4)
        rows.append(
            {
                "sweep_type": "rag_min_score",
                "threshold": th,
                "correct_abstain_rate": ca,
                "false_abstain_rate": fa,
                "answer_coverage": cov,
                "balanced_score": bal,
            }
        )

    csv_path = OUT_DIR / "exp_e_threshold_sweep.csv"
    png_path = OUT_DIR / "exp_e_threshold_sweep.png"
    _write_csv(csv_path, rows)

    rerank_rows = [r for r in rows if r["sweep_type"] == "rerank_min_score"]
    rag_rows = [r for r in rows if r["sweep_type"] == "rag_min_score"]

    # Log best and all threshold points to MLflow for trade-off visibility
    mlflow.set_tracking_uri(resolve_mlflow_tracking_uri(settings))
    mlflow.set_experiment("enterprise_support_evaluation")
    with mlflow.start_run(run_name="dev_exp_e_threshold_sweep"):
        mlflow.log_params({"retrieval_mode": retrieval_mode, "fts_mode": fts_mode})
        best_rr = max(rerank_rows, key=lambda r: (r["balanced_score"], r["answer_coverage"]))
        best_rg = max(rag_rows, key=lambda r: (r["balanced_score"], r["answer_coverage"]))
        mlflow.log_metrics(
            {
                "best_rerank_threshold": best_rr["threshold"],
                "best_rerank_balanced": best_rr["balanced_score"],
                "best_rag_threshold": best_rg["threshold"],
                "best_rag_balanced": best_rg["balanced_score"],
            }
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(
        [r["threshold"] for r in rerank_rows],
        [r["correct_abstain_rate"] for r in rerank_rows],
        marker="o",
        label="Hallucination Avoided (Correct Abstain)",
    )
    ax1.plot(
        [r["threshold"] for r in rerank_rows],
        [r["answer_coverage"] for r in rerank_rows],
        marker="s",
        label="Answer Coverage (1 - False Abstain)",
    )
    ax1.set_title("RERANK_MIN_SCORE Trade-Off (DEV)")
    ax1.set_xlabel("Threshold")
    ax1.set_ylim(-0.05, 1.1)
    ax1.legend()

    ax2.plot(
        [r["threshold"] for r in rag_rows],
        [r["correct_abstain_rate"] for r in rag_rows],
        marker="o",
        label="Hallucination Avoided (Correct Abstain)",
    )
    ax2.plot(
        [r["threshold"] for r in rag_rows],
        [r["answer_coverage"] for r in rag_rows],
        marker="s",
        label="Answer Coverage (1 - False Abstain)",
    )
    ax2.set_title("RAG_MIN_SCORE Trade-Off (Vector DEV)")
    ax2.set_xlabel("Threshold")
    ax2.set_ylim(-0.05, 1.1)
    ax2.legend()

    plt.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    best_rr = max(rerank_rows, key=lambda r: (r["balanced_score"], r["answer_coverage"]))
    best_rg = max(rag_rows, key=lambda r: (r["balanced_score"], r["answer_coverage"]))
    return float(best_rr["threshold"]), float(best_rg["threshold"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 10 DEV experiments (a-e).")
    parser.add_argument("--ragas-sample-size", type=int, default=8)
    parser.add_argument("--dev-prompt-cases", type=int, default=12)
    parser.add_argument("--min-llm-interval", type=float, default=2.2)
    parser.add_argument("--skip-prompt-exp", action="store_true")
    parser.add_argument(
        "--start-from",
        choices=["a", "d"],
        default="a",
        help="Start from 'a' (full DEV suite) or 'd' (reuse saved A/B/C CSV winners).",
    )
    args = parser.parse_args()

    settings = get_settings()
    command.upgrade(_alembic_config(), "head")
    engine = get_engine(settings.database_url)
    session_local = get_session_factory(engine)
    _, dev_cases = load_evaluation_cases(split="dev", include_custom=True)

    with session_local() as db:
        seed_users(db)
        _ensure_production_sample_docs(db)

        if args.start_from == "a":
            print("Running Experiment A: Retrieval modes & FTS queries...", flush=True)
            best_mode, best_fts = run_exp_a_retrieval_modes(db, dev_cases, settings)
            print(f"  Winner A -> mode={best_mode}, fts_mode={best_fts}", flush=True)

            print("Running Experiment B: Chunk size & overlap sweep (isolated schema)...", flush=True)
            best_chunk, best_overlap = run_exp_b_chunking_sweep(
                db, dev_cases, retrieval_mode=best_mode, fts_mode=best_fts, settings=settings
            )
            print(f"  Winner B -> chunk_size={best_chunk}, overlap={best_overlap}", flush=True)

            print("Running Experiment C: Embedding model comparison (isolated schema)...", flush=True)
            best_emb = run_exp_c_embeddings(
                db,
                dev_cases,
                retrieval_mode=best_mode,
                fts_mode=best_fts,
                chunk_size=best_chunk,
                overlap=best_overlap,
                settings=settings,
            )
            print(f"  Winner C -> embedding_model={best_emb}", flush=True)
        else:
            with (OUT_DIR / "exp_a_retrieval_modes.csv").open("r", encoding="utf-8") as fh:
                rows_a = list(csv.DictReader(fh))
            best_a = max(
                rows_a,
                key=lambda r: (float(r["recall_at_5"]), float(r["mrr"]), -float(r["mean_latency_ms"])),
            )
            best_mode, best_fts = str(best_a["mode"]), str(best_a["fts_mode"])

            with (OUT_DIR / "exp_b_chunking_sweep.csv").open("r", encoding="utf-8") as fh:
                rows_b = list(csv.DictReader(fh))
            best_b = max(
                rows_b,
                key=lambda r: (float(r["recall_at_5"]), float(r["mrr"]), float(r["recall_at_1"])),
            )
            best_chunk, best_overlap = int(best_b["chunk_size"]), int(best_b["overlap"])

            with (OUT_DIR / "exp_c_embedding_models.csv").open("r", encoding="utf-8") as fh:
                rows_c = list(csv.DictReader(fh))
            best_c = max(
                rows_c,
                key=lambda r: (
                    float(r["vector_recall_at_5"]),
                    float(r["vector_mrr"]),
                    -float(r["mean_query_ms"]),
                ),
            )
            best_emb = str(best_c["embedding_model"])
            print(
                f"Resuming from D using saved A/B/C winners: mode={best_mode}, fts={best_fts}, "
                f"chunk={best_chunk}/{best_overlap}, emb={best_emb}",
                flush=True,
            )

        if args.skip_prompt_exp:
            best_prompt = settings.rag_prompt_variant
        else:
            print("Running Experiment D: Prompt variants (Groq + Ragas on DEV)...", flush=True)
            best_prompt = run_exp_d_prompt_variants(
                db,
                dev_cases,
                retrieval_mode=best_mode,
                fts_mode=best_fts,
                ragas_sample_size=args.ragas_sample_size,
                dev_prompt_cases=args.dev_prompt_cases,
                min_interval_seconds=args.min_llm_interval,
                settings=settings,
            )
            print(f"  Winner D -> prompt_variant={best_prompt}", flush=True)

        print("Running Experiment E: Abstention threshold sweep (DEV)...", flush=True)
        best_rerank_th, best_rag_th = run_exp_e_threshold_sweep(
            db, dev_cases, retrieval_mode=best_mode, fts_mode=best_fts, settings=settings
        )
        print(f"  Winner E -> rerank_min_score={best_rerank_th}, rag_min_score={best_rag_th}", flush=True)

    selected = {
        "selected_from_split": "dev",
        "retrieval_mode": best_mode,
        "fts_query_mode": best_fts,
        "chunk_size": best_chunk,
        "chunk_overlap": best_overlap,
        "embedding_model": best_emb,
        "rag_prompt_variant": best_prompt,
        "rerank_min_score": best_rerank_th,
        "rag_min_score": best_rag_th,
    }
    selected_path = OUT_DIR / "selected_config.json"
    selected_path.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print("Saved selected config:", selected_path)


if __name__ == "__main__":
    main()
