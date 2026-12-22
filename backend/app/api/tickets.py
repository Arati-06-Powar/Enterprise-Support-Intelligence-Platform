"""Support ticket listing, detail, and agent/admin update endpoints."""

import uuid
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.tools import create_ticket_tool
from app.config import Settings, get_settings
from app.database.models import SupportTicket, TicketEvent, User
from app.database.session import get_db
from app.ml.stub_classifier import get_ticket_classifier
from app.security.audit import extract_client_ip, record_audit_event
from app.security.dependencies import UserRole, get_current_user, require_roles

router = APIRouter(prefix="/api/tickets", tags=["tickets"])

PRIVILEGED_ROLES = frozenset({str(UserRole.SUPPORT_AGENT), str(UserRole.ADMIN)})


class TicketOut(BaseModel):
    """Serialized support ticket summary."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID | None
    conversation_id: uuid.UUID | None
    title: str
    description: str
    category: str
    priority: str
    assigned_team: str | None
    status: str
    ml_confidence: float | None
    needs_human_review: bool
    metadata_: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class TicketEventOut(BaseModel):
    """Serialized ticket lifecycle event."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ticket_id: uuid.UUID
    actor_id: uuid.UUID | None
    event_type: str
    payload: dict[str, Any]
    created_at: datetime


class TicketDetailOut(BaseModel):
    """Ticket details with chronological lifecycle events."""

    ticket: TicketOut
    events: list[TicketEventOut]


class TicketPatchRequest(BaseModel):
    """Fields an agent or admin can update on a ticket."""

    status: Literal["open", "pending_approval", "in_progress", "resolved", "closed"] | None = None
    priority: Literal["low", "medium", "high", "critical"] | None = None
    assigned_team: str | None = None
    comment: str | None = None


class TicketClassifyRequest(BaseModel):
    """Input text submitted to POST /api/tickets/classify."""

    text: str = Field(..., min_length=3, max_length=4000)


class TicketClassifyResponse(BaseModel):
    """ML prediction response for POST /api/tickets/classify."""

    category: str
    priority: str
    team: str
    confidence: float
    needs_human_review: bool
    classifier_source: str
    model_version: str | None = None


class TicketCreateRequest(BaseModel):
    """Payload to create and auto-classify a ticket directly via REST."""

    title: str = Field(..., min_length=3, max_length=255)
    description: str = Field(..., min_length=3, max_length=4000)


@router.post("/classify", response_model=TicketClassifyResponse)
def classify_ticket(
    payload: TicketClassifyRequest,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
) -> TicketClassifyResponse:
    """Predict category, priority, team, and review flag for ticket text (login required)."""
    _ = current_user
    classifier = get_ticket_classifier(settings)
    pred = classifier.predict(payload.text)
    return TicketClassifyResponse(
        category=pred.category,
        priority=pred.priority,
        team=pred.assigned_team,
        confidence=pred.confidence,
        needs_human_review=pred.needs_human_review,
        classifier_source=pred.classifier_source,
        model_version=pred.model_version,
    )


@router.post("", response_model=TicketOut, status_code=status.HTTP_201_CREATED)
def create_ticket(
    payload: TicketCreateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TicketOut:
    """Create a support ticket and auto-classify it using the configured classifier."""
    classifier = get_ticket_classifier(settings)
    pred = classifier.predict(f"{payload.title}. {payload.description}")
    created = create_ticket_tool(
        db,
        user_id=current_user.id,
        user_role=current_user.role,
        conversation_id=None,
        title=payload.title,
        description=payload.description,
        prediction=pred,
    )
    record_audit_event(
        db,
        action="ticket.create",
        resource_type="support_ticket",
        resource_id=created["id"],
        status="success",
        user_id=current_user.id,
        ip=extract_client_ip(request),
        metadata={
            "category": created["category"],
            "priority": created["priority"],
            "assigned_team": created["assigned_team"],
            "needs_human_review": created["needs_human_review"],
        },
    )
    row = db.scalar(select(SupportTicket).where(SupportTicket.id == uuid.UUID(created["id"])))
    return TicketOut.model_validate(row)


@router.get("", response_model=list[TicketOut])
def list_tickets(
    status_filter: str | None = Query(None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[TicketOut]:
    """List support tickets (own tickets for employees/HR; all tickets for agents/admins)."""
    stmt = select(SupportTicket)
    if current_user.role not in PRIVILEGED_ROLES:
        stmt = stmt.where(SupportTicket.user_id == current_user.id)
    if status_filter:
        stmt = stmt.where(SupportTicket.status == status_filter.strip().lower())

    rows = db.scalars(stmt.order_by(SupportTicket.created_at.desc())).all()
    return [TicketOut.model_validate(row) for row in rows]


@router.get("/{ticket_id}", response_model=TicketDetailOut)
def get_ticket(
    ticket_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketDetailOut:
    """Fetch a ticket and its events (owner or support_agent/admin only)."""
    ticket = db.scalar(select(SupportTicket).where(SupportTicket.id == ticket_id))
    if ticket is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")

    if current_user.role not in PRIVILEGED_ROLES and ticket.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to view this ticket",
        )

    events = db.scalars(
        select(TicketEvent)
        .where(TicketEvent.ticket_id == ticket.id)
        .order_by(TicketEvent.created_at.asc())
    ).all()
    return TicketDetailOut(
        ticket=TicketOut.model_validate(ticket),
        events=[TicketEventOut.model_validate(e) for e in events],
    )


@router.patch("/{ticket_id}", response_model=TicketOut)
def update_ticket(
    ticket_id: uuid.UUID,
    payload: TicketPatchRequest,
    request: Request,
    current_user: User = Depends(require_roles(UserRole.SUPPORT_AGENT, UserRole.ADMIN)),
    db: Session = Depends(get_db),
) -> TicketOut:
    """Update ticket status, priority, or assigned team (support_agent/admin only)."""
    ticket = db.scalar(select(SupportTicket).where(SupportTicket.id == ticket_id))
    if ticket is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found")

    changes: dict[str, Any] = {}
    if payload.status is not None and payload.status != ticket.status:
        changes["status"] = {"from": ticket.status, "to": payload.status}
        ticket.status = payload.status
    if payload.priority is not None and payload.priority != ticket.priority:
        changes["priority"] = {"from": ticket.priority, "to": payload.priority}
        ticket.priority = payload.priority
    if payload.assigned_team is not None:
        cleaned_team = payload.assigned_team.strip()
        if cleaned_team and cleaned_team != ticket.assigned_team:
            changes["assigned_team"] = {"from": ticket.assigned_team, "to": cleaned_team}
            ticket.assigned_team = cleaned_team
    if payload.comment:
        changes["comment"] = payload.comment.strip()

    if changes:
        db.add(
            TicketEvent(
                ticket_id=ticket.id,
                actor_id=current_user.id,
                event_type="updated",
                payload=changes,
                metadata_={},
            )
        )
        db.commit()
        db.refresh(ticket)
        record_audit_event(
            db,
            action="ticket.update",
            resource_type="support_ticket",
            resource_id=str(ticket.id),
            status="success",
            user_id=current_user.id,
            ip=extract_client_ip(request),
            metadata={"changed_fields": list(changes.keys())},
        )

    return TicketOut.model_validate(ticket)
