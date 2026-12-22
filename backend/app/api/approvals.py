"""Human-in-the-loop approval queue and LangGraph resume endpoints."""

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.runner import GraphChatResult, resume_approval_in_graph
from app.config import Settings, get_settings
from app.database.models import Approval, User
from app.database.session import get_db
from app.llm.base import BaseLLM
from app.llm.factory import get_llm_client
from app.security.audit import extract_client_ip, record_audit_event
from app.security.dependencies import UserRole, get_current_user, require_roles

router = APIRouter(prefix="/api/approvals", tags=["approvals"])

REVIEWER_ROLES = frozenset({str(UserRole.SUPPORT_AGENT), str(UserRole.ADMIN)})


class ApprovalOut(BaseModel):
    """Serialized human-in-the-loop approval record."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ticket_id: uuid.UUID | None
    conversation_id: uuid.UUID | None
    requested_by: uuid.UUID | None
    decided_by: uuid.UUID | None
    action_type: str
    action_payload: dict[str, Any]
    status: str
    reason: str | None
    created_at: datetime
    decided_at: datetime | None


class ApprovalDecisionRequest(BaseModel):
    """Payload submitted by an authorized reviewer to approve or reject a pending action."""

    decision: Literal["approved", "rejected"]
    reason: str | None = Field(default=None, max_length=500)


class ApprovalDecisionResponse(BaseModel):
    """Updated approval record and resumed graph outcome."""

    approval: ApprovalOut
    resumed_message: GraphChatResult | None = None


@router.get("", response_model=list[ApprovalOut])
def list_approvals(
    status_filter: str | None = Query(None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ApprovalOut]:
    """List approval requests (all for support_agent/admin; own requests otherwise)."""
    stmt = select(Approval)
    if current_user.role not in REVIEWER_ROLES:
        stmt = stmt.where(Approval.requested_by == current_user.id)
    if status_filter:
        stmt = stmt.where(Approval.status == status_filter.strip().lower())

    rows = db.scalars(stmt.order_by(Approval.created_at.desc())).all()
    return [ApprovalOut.model_validate(row) for row in rows]


@router.post("/{approval_id}/decision", response_model=ApprovalDecisionResponse)
def decide_approval(
    approval_id: uuid.UUID,
    payload: ApprovalDecisionRequest,
    request: Request,
    current_user: User = Depends(require_roles(UserRole.SUPPORT_AGENT, UserRole.ADMIN)),
    llm: BaseLLM = Depends(get_llm_client),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ApprovalDecisionResponse:
    """Approve or reject a pending sensitive action and resume the paused LangGraph thread."""
    client_ip = extract_client_ip(request)
    approval = db.scalar(select(Approval).where(Approval.id == approval_id))
    if approval is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approval not found")

    if approval.requested_by == current_user.id:
        record_audit_event(
            db,
            action="approval.self_approve_blocked",
            resource_type="approval",
            resource_id=str(approval.id),
            status="denied",
            user_id=current_user.id,
            ip=client_ip,
            metadata={"reason": "self_approval_forbidden"},
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Self-approval is forbidden: another reviewer must decide this request.",
        )

    if approval.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Approval has already been decided ({approval.status}).",
        )

    approval.status = payload.decision
    approval.decided_by = current_user.id
    approval.decided_at = datetime.now(timezone.utc)
    approval.reason = payload.reason
    db.commit()
    db.refresh(approval)

    record_audit_event(
        db,
        action="approval.decision",
        resource_type="approval",
        resource_id=str(approval.id),
        status=payload.decision,
        user_id=current_user.id,
        ip=client_ip,
        metadata={
            "action_type": approval.action_type,
            "decision": payload.decision,
            "reason": payload.reason or "",
        },
    )

    resumed = resume_approval_in_graph(
        db,
        approval=approval,
        reviewer=current_user,
        decision=payload.decision,
        reason=payload.reason,
        llm=llm,
        settings=settings,
    )
    db.refresh(approval)
    return ApprovalDecisionResponse(
        approval=ApprovalOut.model_validate(approval),
        resumed_message=resumed,
    )
