"""Admin-only audit log, operational metrics, and saved experiment endpoints."""

import csv
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import (
    Approval,
    AuditLog,
    Document,
    DocumentChunk,
    EvaluationRun,
    Feedback,
    Message,
    RetrievalLog,
    SupportTicket,
    User,
)
from app.database.session import get_db
from app.evaluation.metrics import compute_latency_stats
from app.security.dependencies import UserRole, require_roles

router = APIRouter(prefix="/api/admin", tags=["admin"])


class AuditLogOut(BaseModel):
    """Serialized security audit log record."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID | None
    action: str
    resource_type: str
    resource_id: str | None
    status: str
    ip: str | None
    metadata_: dict[str, Any]
    created_at: datetime


class AuditLogListResponse(BaseModel):
    """Paginated audit log query response."""

    total: int
    limit: int
    offset: int
    items: list[AuditLogOut]


class EvaluationRunOut(BaseModel):
    """Serialized offline/CI evaluation benchmark run."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_name: str
    experiment_type: str
    mlflow_run_id: str | None
    config: dict[str, Any]
    metrics: dict[str, Any]
    metadata_: dict[str, Any]
    created_at: datetime


class AdminMetricsResponse(BaseModel):
    """Admin metrics overview combining live system telemetry and evaluation runs."""

    system_counts: dict[str, Any]
    ticket_counts_by_category: dict[str, int]
    ticket_counts_by_status: dict[str, int]
    latest_test_run: EvaluationRunOut | None
    recent_evaluation_runs: list[EvaluationRunOut]


@router.get("/metrics", response_model=AdminMetricsResponse)
def get_admin_metrics(
    runs_limit: int = Query(15, ge=1, le=50),
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> AdminMetricsResponse:
    """Return operational system counts and evaluation benchmark runs (admin only)."""
    _ = current_user
    total_documents = int(db.scalar(select(func.count(Document.id)).where(Document.is_active.is_(True))) or 0)
    total_chunks = int(db.scalar(select(func.count(DocumentChunk.id))) or 0)
    total_tickets = int(db.scalar(select(func.count(SupportTicket.id))) or 0)
    pending_approvals = int(
        db.scalar(select(func.count(Approval.id)).where(Approval.status == "pending")) or 0
    )
    total_retrievals = int(db.scalar(select(func.count(RetrievalLog.id))) or 0)
    mean_retrieval_ms_raw = db.scalar(select(func.avg(RetrievalLog.latency_ms)))
    mean_retrieval_ms = (
        round(float(mean_retrieval_ms_raw), 2) if mean_retrieval_ms_raw is not None else None
    )
    total_unauthorized_attempts = int(
        db.scalar(select(func.coalesce(func.sum(RetrievalLog.unauthorized_attempts), 0))) or 0
    )
    total_chats = int(
        db.scalar(select(func.count(Message.id)).where(Message.role == "assistant")) or 0
    )
    assistant_metas = db.scalars(
        select(Message.metadata_).where(Message.role == "assistant")
    ).all()
    abstain_count = sum(1 for m in assistant_metas if isinstance(m, dict) and m.get("abstained") is True)
    live_abstention_rate = round(abstain_count / total_chats, 4) if total_chats > 0 else 0.0

    retrieval_latencies = [
        float(v)
        for v in db.scalars(
            select(RetrievalLog.latency_ms)
            .where(RetrievalLog.latency_ms.is_not(None))
            .order_by(RetrievalLog.created_at.desc())
            .limit(500)
        ).all()
    ]
    live_p95_retrieval_ms = compute_latency_stats(retrieval_latencies).p95_ms if retrieval_latencies else None

    avg_feedback_raw = db.scalar(select(func.avg(Feedback.rating)))
    avg_feedback_rating = round(float(avg_feedback_raw), 2) if avg_feedback_raw is not None else None
    feedback_total = int(db.scalar(select(func.count(Feedback.id))) or 0)
    feedback_positive = int(
        db.scalar(select(func.count(Feedback.id)).where(Feedback.rating > 0)) or 0
    )
    feedback_negative = int(
        db.scalar(select(func.count(Feedback.id)).where(Feedback.rating < 0)) or 0
    )
    feedback_positive_ratio = (
        round(feedback_positive / feedback_total, 4) if feedback_total > 0 else None
    )

    cat_rows = db.execute(
        select(SupportTicket.category, func.count(SupportTicket.id)).group_by(SupportTicket.category)
    ).all()
    status_rows = db.execute(
        select(SupportTicket.status, func.count(SupportTicket.id)).group_by(SupportTicket.status)
    ).all()

    recent_runs = db.scalars(
        select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(runs_limit)
    ).all()
    latest_test = db.scalar(
        select(EvaluationRun)
        .where(EvaluationRun.experiment_type.in_(["frozen_test", "final_test"]))
        .order_by(EvaluationRun.created_at.desc())
        .limit(1)
    )

    return AdminMetricsResponse(
        system_counts={
            "active_documents": total_documents,
            "indexed_chunks": total_chunks,
            "support_tickets": total_tickets,
            "pending_approvals": pending_approvals,
            "retrieval_events": total_retrievals,
            "mean_retrieval_latency_ms": mean_retrieval_ms,
            "live_p95_retrieval_ms": live_p95_retrieval_ms,
            "unauthorized_retrieval_attempts": total_unauthorized_attempts,
            "total_chats": total_chats,
            "live_abstention_rate": live_abstention_rate,
            "avg_feedback_rating": avg_feedback_rating,
            "feedback_total": feedback_total,
            "feedback_positive": feedback_positive,
            "feedback_negative": feedback_negative,
            "feedback_positive_ratio": feedback_positive_ratio,
        },
        ticket_counts_by_category={str(cat): int(cnt) for cat, cnt in cat_rows},
        ticket_counts_by_status={str(st): int(cnt) for st, cnt in status_rows},
        latest_test_run=EvaluationRunOut.model_validate(latest_test) if latest_test else None,
        recent_evaluation_runs=[EvaluationRunOut.model_validate(r) for r in recent_runs],
    )


def _resolve_repo_root() -> Path:
    """Resolve directory containing experiments/ across local checkout and Docker container."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "experiments").is_dir():
            return parent
    return here.parents[3]


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        rows: list[dict[str, Any]] = []
        for raw in csv.DictReader(fh):
            parsed: dict[str, Any] = {}
            for k, v in raw.items():
                if v in ("", None):
                    parsed[k] = None
                else:
                    try:
                        parsed[k] = float(v) if "." in v or v.lstrip("-").isdigit() else v
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
        return rows


def _read_json_obj(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


@router.get("/experiments")
def get_saved_experiments(
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
) -> dict[str, Any]:
    """Serve precomputed Phase 8/10 experiment CSVs & JSON without recomputing (admin only)."""
    _ = current_user
    root = _resolve_repo_root()
    eval_dir = root / "experiments" / "evaluation"
    cls_dir = root / "experiments" / "classification"
    ml_meta_candidates = [
        root / "backend" / "ml_artifacts" / "ticket_classifier" / "v1" / "metadata.json",
        Path(__file__).resolve().parents[2] / "ml_artifacts" / "ticket_classifier" / "v1" / "metadata.json",
    ]
    ml_meta = next((_read_json_obj(p) for p in ml_meta_candidates if p.exists()), None)

    return {
        "selected_config": _read_json_obj(eval_dir / "selected_config.json"),
        "frozen_test_summary": _read_json_obj(eval_dir / "final_frozen_test_v1_summary.json"),
        "retrieval_modes": _read_csv_rows(eval_dir / "exp_a_retrieval_modes.csv"),
        "chunking_sweep": _read_csv_rows(eval_dir / "exp_b_chunking_sweep.csv"),
        "embedding_models": _read_csv_rows(eval_dir / "exp_c_embedding_models.csv"),
        "prompt_variants": _read_csv_rows(eval_dir / "exp_d_prompt_variants.csv"),
        "threshold_sweep": _read_csv_rows(eval_dir / "exp_e_threshold_sweep.csv"),
        "ticket_classification": _read_csv_rows(cls_dir / "classification_results.csv"),
        "ticket_model_metadata": ml_meta,
    }


@router.get("/audit", response_model=AuditLogListResponse)
def list_audit_logs(
    action: str | None = Query(None, max_length=64),
    resource_type: str | None = Query(None, max_length=64),
    status_filter: str | None = Query(None, alias="status", max_length=32),
    user_id: uuid.UUID | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> AuditLogListResponse:
    """List security audit events with filters and pagination (admin only)."""
    _ = current_user
    base_stmt = select(AuditLog)
    count_stmt = select(func.count(AuditLog.id))

    if action:
        cleaned_action = action.strip()
        base_stmt = base_stmt.where(AuditLog.action == cleaned_action)
        count_stmt = count_stmt.where(AuditLog.action == cleaned_action)
    if resource_type:
        cleaned_resource = resource_type.strip()
        base_stmt = base_stmt.where(AuditLog.resource_type == cleaned_resource)
        count_stmt = count_stmt.where(AuditLog.resource_type == cleaned_resource)
    if status_filter:
        cleaned_status = status_filter.strip()
        base_stmt = base_stmt.where(AuditLog.status == cleaned_status)
        count_stmt = count_stmt.where(AuditLog.status == cleaned_status)
    if user_id is not None:
        base_stmt = base_stmt.where(AuditLog.user_id == user_id)
        count_stmt = count_stmt.where(AuditLog.user_id == user_id)

    total = int(db.scalar(count_stmt) or 0)
    rows = db.scalars(
        base_stmt.order_by(AuditLog.created_at.desc()).offset(offset).limit(limit)
    ).all()

    return AuditLogListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[AuditLogOut.model_validate(row) for row in rows],
    )
