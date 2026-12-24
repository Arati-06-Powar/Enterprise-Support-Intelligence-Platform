"""User feedback endpoints for assistant messages and support tickets."""

import uuid
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Conversation, Feedback, Message, SupportTicket, User
from app.database.session import get_db
from app.security.audit import extract_client_ip, record_audit_event
from app.security.dependencies import UserRole, get_current_user
from app.security.pii import redact_pii

router = APIRouter(prefix="/api/feedback", tags=["feedback"])


class FeedbackCreateRequest(BaseModel):
    """Thumbs up (+1) or thumbs down (-1) feedback linked to a message or ticket."""

    message_id: uuid.UUID | None = None
    ticket_id: uuid.UUID | None = None
    rating: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def _require_target(self) -> "FeedbackCreateRequest":
        if self.message_id is None and self.ticket_id is None:
            raise ValueError("Either message_id or ticket_id must be provided.")
        return self


class FeedbackOut(BaseModel):
    """Serialized feedback record."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID | None
    message_id: uuid.UUID | None
    ticket_id: uuid.UUID | None
    rating: int
    comment: str | None
    created_at: datetime


@router.post("", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED)
def submit_feedback(
    payload: FeedbackCreateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FeedbackOut:
    """Record thumbs-up/down feedback on a user's assistant message or ticket."""
    if payload.message_id is not None:
        msg = db.scalar(select(Message).where(Message.id == payload.message_id))
        if msg is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Message not found",
            )
        conv = db.scalar(select(Conversation).where(Conversation.id == msg.conversation_id))
        if conv is None or conv.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to rate this message",
            )

    if payload.ticket_id is not None:
        ticket = db.scalar(select(SupportTicket).where(SupportTicket.id == payload.ticket_id))
        if ticket is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Ticket not found",
            )
        privileged = {str(UserRole.SUPPORT_AGENT), str(UserRole.ADMIN)}
        if current_user.role not in privileged and ticket.user_id != current_user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to rate this ticket",
            )

    safe_comment = redact_pii(payload.comment.strip()) if payload.comment else None
    row = Feedback(
        user_id=current_user.id,
        message_id=payload.message_id,
        ticket_id=payload.ticket_id,
        rating=int(payload.rating),
        comment=safe_comment,
        metadata_={},
    )
    db.add(row)
    db.commit()
    db.refresh(row)

    record_audit_event(
        db,
        action="feedback.submit",
        resource_type="feedback",
        resource_id=str(row.id),
        status="success",
        user_id=current_user.id,
        ip=extract_client_ip(request),
        metadata={
            "rating": row.rating,
            "has_message": payload.message_id is not None,
            "has_ticket": payload.ticket_id is not None,
        },
    )
    return FeedbackOut.model_validate(row)
