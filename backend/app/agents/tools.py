"""Role-gated ticket and sensitive-action tools executed by the Tool Executor node."""

import re
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import SupportTicket, TicketEvent
from app.ml.interface import TicketPrediction
from app.security.dependencies import UserRole

ALLOWED_TICKET_CREATE_ROLES: frozenset[str] = frozenset(
    {
        str(UserRole.EMPLOYEE),
        str(UserRole.SUPPORT_AGENT),
        str(UserRole.HR),
        str(UserRole.ADMIN),
    }
)
ALLOWED_TICKET_STATUS_ROLES: frozenset[str] = ALLOWED_TICKET_CREATE_ROLES
PRIVILEGED_TICKET_VIEW_ROLES: frozenset[str] = frozenset(
    {str(UserRole.SUPPORT_AGENT), str(UserRole.ADMIN)}
)

_UUID_PATTERN = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)


def _serialize_ticket(ticket: SupportTicket) -> dict[str, Any]:
    return {
        "id": str(ticket.id),
        "user_id": str(ticket.user_id) if ticket.user_id else None,
        "conversation_id": str(ticket.conversation_id) if ticket.conversation_id else None,
        "title": ticket.title,
        "description": ticket.description,
        "category": ticket.category,
        "priority": ticket.priority,
        "assigned_team": ticket.assigned_team,
        "status": ticket.status,
        "ml_confidence": ticket.ml_confidence,
        "needs_human_review": ticket.needs_human_review,
        "created_at": ticket.created_at.isoformat() if ticket.created_at else None,
    }


def create_ticket_tool(
    db: Session,
    *,
    user_id: uuid.UUID,
    user_role: str,
    conversation_id: uuid.UUID | None,
    title: str,
    description: str,
    prediction: TicketPrediction,
    initial_status: str = "open",
) -> dict[str, Any]:
    """Create a support ticket and initial lifecycle TicketEvents in PostgreSQL."""
    if user_role.strip().lower() not in ALLOWED_TICKET_CREATE_ROLES:
        raise PermissionError("Role is not permitted to create support tickets.")

    ticket = SupportTicket(
        user_id=user_id,
        conversation_id=conversation_id,
        title=title.strip()[:255] or "Support Request",
        description=description.strip(),
        category=prediction.category,
        priority=prediction.priority,
        assigned_team=prediction.assigned_team,
        status=initial_status,
        ml_confidence=prediction.confidence,
        needs_human_review=prediction.needs_human_review,
        metadata_={
            "classifier_source": prediction.classifier_source,
            "model_version": prediction.model_version,
            "ml_confidence": prediction.confidence,
        },
    )
    db.add(ticket)
    db.flush()

    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            actor_id=user_id,
            event_type="created",
            payload={"status": ticket.status, "title": ticket.title},
            metadata_={},
        )
    )
    db.add(
        TicketEvent(
            ticket_id=ticket.id,
            actor_id=None,
            event_type="classified",
            payload=prediction.model_dump(),
            metadata_={},
        )
    )
    db.commit()
    db.refresh(ticket)
    return _serialize_ticket(ticket)


def get_ticket_status_tool(
    db: Session,
    *,
    user_id: uuid.UUID,
    user_role: str,
    query: str,
) -> dict[str, Any]:
    """Fetch a specific ticket by UUID in query or list the caller's recent tickets.

    Employees/HR can only see their own tickets; support_agent/admin can view any ticket.
    """
    normalized_role = user_role.strip().lower()
    if normalized_role not in ALLOWED_TICKET_STATUS_ROLES:
        raise PermissionError("Role is not permitted to view ticket status.")

    is_privileged = normalized_role in PRIVILEGED_TICKET_VIEW_ROLES
    match = _UUID_PATTERN.search(query)

    if match:
        target_id = uuid.UUID(match.group(0))
        ticket = db.scalar(select(SupportTicket).where(SupportTicket.id == target_id))
        if ticket is None:
            return {"found": False, "tickets": [], "message": f"Ticket {target_id} was not found."}
        if not is_privileged and ticket.user_id != user_id:
            raise PermissionError("You do not have permission to view another user's ticket.")
        return {
            "found": True,
            "tickets": [_serialize_ticket(ticket)],
            "message": f"Ticket {ticket.id} ({ticket.title}) is currently '{ticket.status}' "
            f"(priority: {ticket.priority}, team: {ticket.assigned_team}).",
        }

    stmt = select(SupportTicket).order_by(SupportTicket.created_at.desc()).limit(5)
    if not is_privileged:
        stmt = stmt.where(SupportTicket.user_id == user_id)

    tickets = db.scalars(stmt).all()
    if not tickets:
        return {"found": False, "tickets": [], "message": "You have no support tickets yet."}

    summaries = "; ".join(
        f"{t.id} ({t.title}: {t.status}, {t.priority})" for t in tickets
    )
    return {
        "found": True,
        "tickets": [_serialize_ticket(t) for t in tickets],
        "message": f"Recent tickets: {summaries}.",
    }
