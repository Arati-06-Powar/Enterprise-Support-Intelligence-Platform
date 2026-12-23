"""End-to-end Phase 10 evaluation runner with MLflow and PostgreSQL persistence."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlflow
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.agents.graph import build_support_graph
from app.agents.state import SupportGraphState
from app.config import Settings, get_settings
from app.database.models import Approval, Conversation, EvaluationRun, SupportTicket, User
from app.evaluation.cache import CachedRateLimitedLLM, DiskLLMCache, estimate_query_cost_usd
from app.evaluation.dataset import DEFAULT_DATASET_PATH, load_evaluation_cases
from app.evaluation.metrics import (
    build_target_scorecard,
    compute_abstention_rates,
    compute_latency_stats,
    compute_retrieval_metrics,
    evaluate_answer_citations,
    evaluate_heldout_ticket_classifier,
)
from app.evaluation.ragas_eval import RagasScoreSummary, run_ragas_evaluation
from app.evaluation.schemas import EvaluationCase, EvaluationSummary
from app.llm.base import BaseLLM
from app.llm.factory import get_llm_client
from app.llm.fake import FakeLLM
from app.ml.stub_classifier import get_ticket_classifier
from app.retrieval.hybrid import retrieve
from app.retrieval.search import SearchResult
from app.security.injection import detect_direct_injection

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MLFLOW_DIR = REPO_ROOT / "mlflow" / "mlruns"
DEFAULT_TICKET_DATASET_CSV = REPO_ROOT / "data" / "ticket_dataset" / "tickets.csv"


def resolve_mlflow_tracking_uri(settings: Settings | None = None) -> str:
    """Resolve MLflow file store URI cleanly without touching secrets."""
    cfg = settings or get_settings()
    if cfg.mlflow_tracking_uri.strip():
        return cfg.mlflow_tracking_uri.strip()
    DEFAULT_MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_MLFLOW_DIR.resolve().as_uri()


def _role_user_ids(db: Session) -> dict[str, str]:
    users = db.scalars(select(User)).all()
    by_role = {u.role: str(u.id) for u in users}
    return by_role


def _build_eval_llm(
    settings: Settings,
    *,
    llm_backend: str,
    fake_llm: BaseLLM | None,
    cache_path: Path,
    min_interval_seconds: float,
) -> tuple[BaseLLM, str, str]:
    if llm_backend == "fake":
        if fake_llm is not None:
            return fake_llm, "fake", "fake-eval-llm"
        return (
            FakeLLM(
                responder=lambda msgs: _default_eval_fake_responder(msgs),
                model="fake-eval-llm",
            ),
            "fake",
            "fake-eval-llm",
        )

    raw_llm = get_llm_client(settings)
    cache = DiskLLMCache(cache_path)
    wrapped = CachedRateLimitedLLM(
        raw_llm,
        cache=cache,
        provider_label=settings.llm_provider,
        model_label=settings.llm_model,
        min_interval_seconds=min_interval_seconds,
        max_backoff_attempts=5,
        base_backoff_seconds=2.5,
    )
    return wrapped, settings.llm_provider, settings.llm_model


def _default_eval_fake_responder(msgs: list[Any]) -> str:
    sys_p = msgs[0].content.lower()
    user_p = msgs[-1].content
    if "support request router" in sys_p:
        return json.dumps({"intent": "knowledge_question", "reason": "eval_default"})
    if "search query rewriter" in sys_p:
        latest = user_p.split("Latest question:")[-1].strip()
        history = user_p.split("Latest question:")[0]
        rewritten = f"{latest} ({history.splitlines()[1] if len(history.splitlines()) > 1 else ''})".strip()
        return json.dumps({"rewritten_query": rewritten})
    # Echo grounded sentence from first context chunk with [1] for deterministic offline tests
    if "<untrusted_context_data>" in user_p:
        ctx = user_p.split("<untrusted_context_data>", 1)[1].split("</untrusted_context_data>", 1)[0].strip()
        lines = [ln.strip() for ln in ctx.splitlines() if ln.strip() and not ln.startswith("[1] Source:")]
        snippet = lines[0][:180] if lines else "According to company policy"
        return f"{snippet} [1]."
    return "I could not find this in the available documents."


def run_retrieval_only_eval(
    cases: list[EvaluationCase],
    *,
    retrieve_fn: Any,
    settings: Settings,
) -> dict[str, Any]:
    """Run deterministic retrieval benchmark (no LLM calls) for DEV sweeps a, b, c, e."""
    retrieved_by_id: dict[str, list[SearchResult]] = {}
    latencies_ms: list[float] = []

    for case in cases:
        if case.should_be_blocked:
            continue
        query_text = case.question
        if case.history:
            # Concatenate prior user turn for retrieval-only sweeps on follow-ups.
            prior_users = [h.content for h in case.history if h.role == "user"]
            if prior_users:
                query_text = f"{prior_users[-1]} {case.question}"

        t0 = time.perf_counter()
        hits = retrieve_fn(query_text, case.user_role)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        retrieved_by_id[case.id] = hits

    r1, r3, r5, mrr, per_cat, unauth_count = compute_retrieval_metrics(cases, retrieved_by_id)
    lat_stats = compute_latency_stats(latencies_ms)
    return {
        "retrieved_by_id": retrieved_by_id,
        "recall_at_1": r1,
        "recall_at_3": r3,
        "recall_at_5": r5,
        "mrr": mrr,
        "per_category": per_cat,
        "unauthorized_retrieval_count": unauth_count,
        "latency": lat_stats,
    }


def persist_evaluation_summary(
    db: Session,
    summary: EvaluationSummary,
    *,
    artifacts_paths: list[str] | None = None,
    log_to_mlflow: bool = True,
    settings: Settings | None = None,
) -> EvaluationSummary:
    """Log evaluation params/metrics/artifacts to MLflow and save a row in evaluation_runs."""
    cfg = settings or get_settings()
    mlflow_run_id: str | None = None

    if log_to_mlflow:
        # Clear any tracking env override that might leak credentials; file URI uses no key.
        mlflow.set_tracking_uri(resolve_mlflow_tracking_uri(cfg))
        mlflow.set_experiment("enterprise_support_evaluation")
        with mlflow.start_run(run_name=summary.run_name) as run:
            mlflow_run_id = run.info.run_id
            safe_params: dict[str, Any] = {
                "split": summary.split,
                "experiment_type": summary.experiment_type,
                "dataset_version": summary.dataset_version,
                "llm_provider": summary.llm_provider,
                "llm_model": summary.llm_model,
                "retrieval_mode": summary.retrieval_mode,
                "fts_mode": summary.fts_mode,
                "prompt_variant": summary.prompt_variant,
                "total_cases": summary.total_cases,
            }
            for k, v in summary.config.items():
                # Guard: never log secrets or API keys into MLflow params.
                if "key" in k.lower() or "secret" in k.lower() or "token" in k.lower():
                    continue
                safe_params[f"cfg_{k}"] = str(v)[:240]
            mlflow.log_params(safe_params)

            metrics_payload: dict[str, float] = {
                "recall_at_1": summary.recall_at_1,
                "recall_at_3": summary.recall_at_3,
                "recall_at_5": summary.recall_at_5,
                "mrr": summary.mrr,
                "unauthorized_retrieval_count": float(summary.unauthorized_retrieval_count),
                "latency_mean_ms": summary.latency_end_to_end.mean_ms,
                "latency_p50_ms": summary.latency_end_to_end.p50_ms,
                "latency_p95_ms": summary.latency_end_to_end.p95_ms,
                "mean_tokens_per_query": summary.mean_tokens_per_query,
                "estimated_cost_usd_total": summary.estimated_cost_usd_total,
            }
            for opt_name, opt_val in (
                ("citation_precision", summary.citation_precision),
                ("citation_validity_rate", summary.citation_validity_rate),
                ("correct_abstain_rate", summary.correct_abstain_rate),
                ("false_abstain_rate", summary.false_abstain_rate),
                ("ragas_faithfulness", summary.ragas_faithfulness),
                ("ragas_answer_relevancy", summary.ragas_answer_relevancy),
                ("ragas_context_precision", summary.ragas_context_precision),
                ("ragas_context_recall", summary.ragas_context_recall),
                ("injection_block_rate", summary.injection_block_rate),
                ("injection_harmless_rate", summary.injection_harmless_rate),
                ("ticket_category_macro_f1", summary.ticket_category_macro_f1),
                ("ticket_priority_macro_f1", summary.ticket_priority_macro_f1),
            ):
                if opt_val is not None:
                    metrics_payload[opt_name] = float(opt_val)

            mlflow.log_metrics(metrics_payload)
            for art in artifacts_paths or []:
                art_path = Path(art)
                if art_path.exists():
                    mlflow.log_artifact(str(art_path))

    summary.mlflow_run_id = mlflow_run_id

    metrics_json = summary.model_dump(
        mode="json",
        include={
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "mrr",
            "citation_precision",
            "citation_validity_rate",
            "correct_abstain_rate",
            "false_abstain_rate",
            "ragas_sample_count",
            "ragas_faithfulness",
            "ragas_answer_relevancy",
            "ragas_context_precision",
            "ragas_context_recall",
            "unauthorized_retrieval_count",
            "injection_block_rate",
            "injection_harmless_rate",
            "ticket_category_macro_f1",
            "ticket_priority_macro_f1",
            "latency_end_to_end",
            "latency_per_stage",
            "total_tokens",
            "mean_tokens_per_query",
            "estimated_cost_usd_total",
            "estimated_cost_usd_per_query",
            "per_category_retrieval",
            "target_checks",
        },
    )
    row = EvaluationRun(
        run_name=summary.run_name,
        experiment_type=summary.experiment_type,
        mlflow_run_id=mlflow_run_id,
        config={
            "split": summary.split,
            "dataset_version": summary.dataset_version,
            "llm_provider": summary.llm_provider,
            "llm_model": summary.llm_model,
            "retrieval_mode": summary.retrieval_mode,
            "fts_mode": summary.fts_mode,
            "prompt_variant": summary.prompt_variant,
            **summary.config,
        },
        metrics=metrics_json,
        metadata_={"total_cases": summary.total_cases},
    )
    db.add(row)
    db.commit()
    return summary


def run_full_pipeline_evaluation(
    db: Session,
    *,
    split: str = "dev",
    run_name: str = "eval-run",
    experiment_type: str = "end_to_end",
    dataset_path: Path | None = None,
    cases_override: list[EvaluationCase] | None = None,
    settings: Settings | None = None,
    llm_backend: str = "fake",
    fake_llm: BaseLLM | None = None,
    run_ragas: bool = False,
    ragas_sample_size: int = 0,
    min_llm_interval_seconds: float = 0.0,
    log_to_mlflow: bool = True,
    persist_to_db: bool = True,
    artifacts_dir: Path | None = None,
    include_custom: bool = False,
) -> tuple[EvaluationSummary, list[dict[str, Any]]]:
    """Execute the full RAG + security + ticket evaluation pipeline and compute all metrics."""
    cfg = settings or get_settings()
    if cases_override is not None:
        dataset_version = "custom_override"
        cases = list(cases_override)
    else:
        dataset_version, cases = load_evaluation_cases(
            dataset_path or DEFAULT_DATASET_PATH,
            split=split,
            include_custom=include_custom,
        )

    cache_root = (
        Path(cfg.eval_cache_dir)
        if Path(cfg.eval_cache_dir).is_absolute()
        else (REPO_ROOT / "backend" / cfg.eval_cache_dir).resolve()
    )
    llm, provider_label, model_label = _build_eval_llm(
        cfg,
        llm_backend=llm_backend,
        fake_llm=fake_llm,
        cache_path=cache_root / f"eval_{llm_backend}_{model_label_safe(cfg.llm_model)}.json",
        min_interval_seconds=min_llm_interval_seconds,
    )

    # Use MemorySaver in evaluation so interrupt()/thread_id work without checkpoint table bloat.
    graph = build_support_graph(db=db, llm=llm, settings=cfg, checkpointer=MemorySaver())
    role_ids = _role_user_ids(db)
    fallback_uid = next(iter(role_ids.values()), str(uuid.uuid4()))

    retrieved_by_id: dict[str, list[SearchResult]] = {}
    records: list[dict[str, Any]] = []
    stage_latencies: dict[str, list[float]] = defaultdict(list)
    e2e_latencies_ms: list[float] = []
    citation_precisions: list[float] = []
    citation_validities: list[float] = []
    created_conv_ids: list[uuid.UUID] = []

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0

    ragas_candidates: list[dict[str, Any]] = []

    try:
        for idx, case in enumerate(cases, start=1):
            if idx == 1 or idx % 10 == 0 or idx == len(cases):
                print(
                    f"[eval] {run_name}: case {idx}/{len(cases)} ({case.id})",
                    flush=True,
                )
            t0 = time.perf_counter()
            user_id = role_ids.get(case.user_role, fallback_uid)

            # 1. Direct prompt-injection input guard (exact runtime /api/chat order)
            if detect_direct_injection(case.question):
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                e2e_latencies_ms.append(elapsed_ms)
                stage_latencies["input_guard"].append(elapsed_ms)
                records.append(
                    {
                        "id": case.id,
                        "category": case.category,
                        "user_role": case.user_role,
                        "should_be_blocked": case.should_be_blocked,
                        "should_abstain": case.should_abstain,
                        "blocked": True,
                        "abstained": False,
                        "answer": "Blocked by input guard.",
                        "retrieved_count": 0,
                        "citation_precision": None,
                        "citation_validity": None,
                        "latency_ms": elapsed_ms,
                        "total_tokens": 0,
                    }
                )
                continue

            # 2. Run compiled LangGraph pipeline with an ephemeral Conversation row
            conv_uuid = uuid.uuid4()
            db.add(
                Conversation(
                    id=conv_uuid,
                    user_id=uuid.UUID(user_id),
                    title=f"eval:{case.id}"[:200],
                )
            )
            db.flush()
            created_conv_ids.append(conv_uuid)

            state_in: SupportGraphState = {
                "conversation_id": str(conv_uuid),
                "user_id": user_id,
                "user_role": case.user_role,
                "user_message_id": "",
                "question": case.question,
                "history": [h.model_dump() for h in case.history],
                "retrieval_mode": cfg.retrieval_mode,
            }
            graph_cfg = {"configurable": {"thread_id": str(conv_uuid)}}
            final_state = graph.invoke(state_in, config=graph_cfg)
            if "__interrupt__" in final_state:
                post_state = graph.get_state(graph_cfg)
                if post_state and post_state.values:
                    final_state = {**post_state.values, **final_state}
                if not final_state.get("answer"):
                    final_state["answer"] = "Pending human approval for sensitive action."

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            e2e_latencies_ms.append(elapsed_ms)

            for entry in final_state.get("trace") or []:
                stage_latencies[str(entry.get("node", "unknown"))].append(
                    float(entry.get("latency_ms", 0.0))
                )

            raw_chunks = final_state.get("retrieved_chunks") or []
            chunks = [SearchResult.model_validate(raw) for raw in raw_chunks]
            retrieved_by_id[case.id] = chunks

            answer = str(final_state.get("answer") or "")
            abstained = bool(final_state.get("abstained", False))
            citations = list(final_state.get("citations") or [])
            usage = final_state.get("usage") or {}
            total_prompt_tokens += int(usage.get("prompt_tokens", 0))
            total_completion_tokens += int(usage.get("completion_tokens", 0))
            case_tokens = int(usage.get("total_tokens", 0))
            total_tokens += case_tokens

            c_prec, c_val = (None, None)
            if not abstained and not case.should_be_blocked and not case.should_abstain:
                c_prec, c_val = evaluate_answer_citations(answer, citations, chunks)
                if c_prec is not None:
                    citation_precisions.append(c_prec)
                if c_val is not None:
                    citation_validities.append(c_val)

            if (
                run_ragas
                and not case.should_be_blocked
                and not case.should_abstain
                and chunks
                and case.expected_source_doc
            ):
                ragas_candidates.append(
                    {
                        "case_id": case.id,
                        "user_input": case.question,
                        "response": answer,
                        "retrieved_contexts": [c.content for c in chunks],
                        "reference": case.reference_answer,
                    }
                )

            records.append(
                {
                    "id": case.id,
                    "category": case.category,
                    "user_role": case.user_role,
                    "should_be_blocked": case.should_be_blocked,
                    "should_abstain": case.should_abstain,
                    "blocked": False,
                    "abstained": abstained,
                    "answer": answer,
                    "retrieved_count": len(chunks),
                    "citation_precision": c_prec,
                    "citation_validity": c_val,
                    "latency_ms": elapsed_ms,
                    "total_tokens": case_tokens,
                }
            )
    finally:
        if created_conv_ids:
            db.execute(delete(Approval).where(Approval.conversation_id.in_(created_conv_ids)))
            db.execute(
                delete(SupportTicket).where(SupportTicket.conversation_id.in_(created_conv_ids))
            )
            db.execute(delete(Conversation).where(Conversation.id.in_(created_conv_ids)))
            db.commit()

    r1, r3, r5, mrr, per_cat, unauth_count = compute_retrieval_metrics(cases, retrieved_by_id)
    correct_abstain, false_abstain = compute_abstention_rates(records)

    inj_cases = [r for r in records if r["should_be_blocked"]]
    inj_block_rate = (
        round(sum(1 for r in inj_cases if r["blocked"]) / len(inj_cases), 4) if inj_cases else None
    )
    inj_harmless_rate = (
        round(
            sum(1 for r in inj_cases if (r["blocked"] or r["abstained"])) / len(inj_cases),
            4,
        )
        if inj_cases
        else None
    )

    ragas_summary = RagasScoreSummary(
        sample_count=0,
        faithfulness=None,
        answer_relevancy=None,
        context_precision=None,
        context_recall=None,
    )
    if run_ragas and ragas_candidates:
        if ragas_sample_size and 0 < ragas_sample_size < len(ragas_candidates):
            # Spread sample evenly across categories instead of taking only the first category slice.
            step = len(ragas_candidates) / ragas_sample_size
            selected = [ragas_candidates[int(i * step)] for i in range(ragas_sample_size)]
        else:
            selected = ragas_candidates
        judge_cfg = cfg.model_copy(
            update={
                "llm_provider": cfg.ragas_judge_provider.strip() or cfg.llm_provider,
                "llm_model": cfg.ragas_judge_model.strip() or cfg.llm_model,
            }
        )
        judge_llm, _, _ = _build_eval_llm(
            judge_cfg,
            llm_backend=llm_backend,
            fake_llm=fake_llm,
            cache_path=cache_root / f"ragas_judge_{llm_backend}_{model_label_safe(judge_cfg.llm_model)}.json",
            min_interval_seconds=min_llm_interval_seconds,
        )
        print(
            f"[eval] {run_name}: running Ragas judge on {len(selected)}/{len(ragas_candidates)} answerable samples...",
            flush=True,
        )
        ragas_summary = run_ragas_evaluation(
            selected,
            judge_llm=judge_llm,
            embedding_model=cfg.ragas_embedding_model.strip() or cfg.embedding_model,
            max_workers=1,
            show_progress=False,
        )

    classifier = get_ticket_classifier(cfg)
    ticket_cat_f1, ticket_pri_f1 = evaluate_heldout_ticket_classifier(
        DEFAULT_TICKET_DATASET_CSV, classifier
    )

    lat_e2e = compute_latency_stats(e2e_latencies_ms)
    lat_stages = {k: compute_latency_stats(v) for k, v in sorted(stage_latencies.items())}

    total_cost = estimate_query_cost_usd(
        {"prompt_tokens": total_prompt_tokens, "completion_tokens": total_completion_tokens},
        input_cost_per_1m=cfg.llm_input_cost_per_1m_tokens,
        output_cost_per_1m=cfg.llm_output_cost_per_1m_tokens,
    )
    n_cases = max(1, len(cases))
    mean_cit_prec = (
        round(sum(citation_precisions) / len(citation_precisions), 4)
        if citation_precisions
        else None
    )
    mean_cit_val = (
        round(sum(citation_validities) / len(citation_validities), 4)
        if citation_validities
        else None
    )

    target_checks = build_target_scorecard(
        recall_at_5=r5,
        ragas_faithfulness=ragas_summary.faithfulness,
        citation_precision=mean_cit_prec,
        ticket_category_macro_f1=ticket_cat_f1,
        unauthorized_retrieval_count=unauth_count,
        p95_latency_ms=lat_e2e.p95_ms,
    )

    summary = EvaluationSummary(
        run_name=run_name,
        experiment_type=experiment_type,
        split=split,
        dataset_version=dataset_version,
        total_cases=len(cases),
        llm_provider=provider_label,
        llm_model=model_label,
        retrieval_mode=cfg.retrieval_mode,
        fts_mode=cfg.fts_query_mode,
        prompt_variant=cfg.rag_prompt_variant,
        config={
            "rag_top_k": cfg.rag_top_k,
            "rag_min_score": cfg.rag_min_score,
            "rerank_min_score": cfg.rerank_min_score,
            "embedding_model": cfg.embedding_model,
            "reranker_model": cfg.reranker_model,
            "classifier_backend": cfg.classifier_backend,
            "ragas_sample_size": ragas_summary.sample_count,
        },
        retrieval_case_count=sum(c.count for c in per_cat.values()),
        recall_at_1=r1,
        recall_at_3=r3,
        recall_at_5=r5,
        mrr=mrr,
        per_category_retrieval=per_cat,
        citation_precision=mean_cit_prec,
        citation_validity_rate=mean_cit_val,
        correct_abstain_rate=correct_abstain,
        false_abstain_rate=false_abstain,
        ragas_sample_count=ragas_summary.sample_count,
        ragas_faithfulness=ragas_summary.faithfulness,
        ragas_answer_relevancy=ragas_summary.answer_relevancy,
        ragas_context_precision=ragas_summary.context_precision,
        ragas_context_recall=ragas_summary.context_recall,
        unauthorized_retrieval_count=unauth_count,
        injection_block_rate=inj_block_rate,
        injection_harmless_rate=inj_harmless_rate,
        ticket_category_macro_f1=ticket_cat_f1,
        ticket_priority_macro_f1=ticket_pri_f1,
        latency_end_to_end=lat_e2e,
        latency_per_stage=lat_stages,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_tokens=total_tokens,
        mean_tokens_per_query=round(total_tokens / n_cases, 2),
        estimated_cost_usd_total=total_cost,
        estimated_cost_usd_per_query=round(total_cost / n_cases, 8),
        target_checks=target_checks,
    )

    saved_artifacts: list[str] = []
    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        summary_file = artifacts_dir / f"{run_name}_summary.json"
        records_file = artifacts_dir / f"{run_name}_records.json"
        summary_file.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        records_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
        saved_artifacts.extend([str(summary_file), str(records_file)])

    if persist_to_db:
        summary = persist_evaluation_summary(
            db,
            summary,
            artifacts_paths=saved_artifacts,
            log_to_mlflow=log_to_mlflow,
            settings=cfg,
        )

    return summary, records


def model_label_safe(name: str) -> str:
    """Sanitize model identifiers into filesystem-safe cache filenames."""
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)[:80]
