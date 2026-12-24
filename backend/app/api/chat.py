"""Chat and conversation history endpoints with rate limiting, injection guard, and LangGraph."""

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.runner import PendingApprovalConflictError, run_support_graph_chat
from app.config import Settings, get_settings
from app.database.models import Conversation, Message, User
from app.database.session import get_db
from app.llm.base import BaseLLM, LLMError, TokenUsage
from app.llm.factory import get_llm_client
from app.rag.service import ConversationForbiddenError, ConversationNotFoundError
from app.security.audit import extract_client_ip, record_audit_event
from app.security.dependencies import get_current_user
from app.security.injection import detect_direct_injection
from app.security.rate_limit import rate_limiter

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    """Payload submitted to POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=2000)
    conversation_id: uuid.UUID | None = None


class ChatResponse(BaseModel):
    """LangGraph chat response with answer, citations, intent, ticket, approval, and trace."""

    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    abstained: bool
    intent: str
    retrieval_mode: str
    citations: list[Any]
    rewritten_query: str | None = None
    ticket_info: dict[str, Any] | None = None
    approval_id: uuid.UUID | None = None
    approval_status: str | None = None
    usage: TokenUsage
    debug_trace: list[dict[str, Any]] | None = None


class MessageOut(BaseModel):
    """Serialized conversation turn returned by GET /api/conversations/{id}."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: str
    content: str
    citations: list[dict[str, Any]]
    confidence: float | None
    metadata_: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ConversationSummaryOut(BaseModel):
    """Summary entry for listing the current user's conversations."""

    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime
    message_count: int


class ConversationDetailResponse(BaseModel):
    """Owner-scoped conversation history."""

    id: uuid.UUID
    user_id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime
    messages: list[MessageOut]


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    llm: BaseLLM = Depends(get_llm_client),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    """Process a user message through security guards and the LangGraph workflow."""
    client_ip = extract_client_ip(request)

    if settings.rate_limit_enabled:
        rl = rate_limiter.check_and_consume(
            bucket="chat",
            key=str(current_user.id),
            limit=settings.chat_rate_limit_max_requests,
            window_seconds=settings.chat_rate_limit_window_seconds,
        )
        if not rl.allowed:
            record_audit_event(
                db,
                action="rate_limit.hit",
                resource_type="endpoint",
                resource_id="/api/chat",
                user_id=current_user.id,
                status="rate_limited",
                ip=client_ip,
                metadata={"retry_after_seconds": rl.retry_after_seconds},
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded for chat requests. Please wait before retrying.",
                headers={"Retry-After": str(rl.retry_after_seconds)},
            )

    if detect_direct_injection(payload.message):
        record_audit_event(
            db,
            action="injection.blocked",
            resource_type="chat",
            resource_id=str(payload.conversation_id) if payload.conversation_id else None,
            user_id=current_user.id,
            status="blocked",
            ip=client_ip,
            metadata={"preview": payload.message[:120]},
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request blocked by security policy.",
        )

    try:
        result = run_support_graph_chat(
            db,
            user=current_user,
            question=payload.message,
            llm=llm,
            settings=settings,
            conversation_id=payload.conversation_id,
        )
    except ConversationNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ConversationForbiddenError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except PendingApprovalConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
        ) from exc

    if result.intent == "new_ticket" and result.ticket_info:
        record_audit_event(
            db,
            action="ticket.create",
            resource_type="ticket",
            resource_id=str(result.ticket_info.get("id")),
            user_id=current_user.id,
            status="success",
            ip=client_ip,
            metadata={
                "source": "chat",
                "category": result.ticket_info.get("category"),
                "priority": result.ticket_info.get("priority"),
            },
        )
    elif result.approval_status == "pending" and result.approval_id:
        record_audit_event(
            db,
            action="approval.requested",
            resource_type="approval",
            resource_id=str(result.approval_id),
            user_id=current_user.id,
            status="pending",
            ip=client_ip,
            metadata={"conversation_id": str(result.conversation_id)},
        )

    return ChatResponse(**result.model_dump())


@router.get("/conversations", response_model=list[ConversationSummaryOut])
def list_conversations(
    limit: int = Query(30, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ConversationSummaryOut]:
    """List the authenticated user's conversations ordered by latest activity."""
    rows = db.execute(
        select(
            Conversation.id,
            Conversation.title,
            Conversation.created_at,
            Conversation.updated_at,
            func.count(Message.id).label("message_count"),
        )
        .outerjoin(Message, Message.conversation_id == Conversation.id)
        .where(Conversation.user_id == current_user.id)
        .group_by(Conversation.id)
        .order_by(Conversation.updated_at.desc())
        .limit(limit)
    ).all()

    return [
        ConversationSummaryOut(
            id=row.id,
            title=row.title,
            created_at=row.created_at,
            updated_at=row.updated_at,
            message_count=int(row.message_count),
        )
        for row in rows
    ]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation(
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationDetailResponse:
    """Retrieve conversation message history (owner-only)."""
    conversation = db.scalar(select(Conversation).where(Conversation.id == conversation_id))
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    if conversation.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to view this conversation",
        )

    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc())
    ).all()

    return ConversationDetailResponse(
        id=conversation.id,
        user_id=conversation.user_id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        messages=[MessageOut.model_validate(msg) for msg in messages],
    )
