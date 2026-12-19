"""Chat and conversation history endpoints backed by the LangGraph workflow."""

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.runner import PendingApprovalConflictError, run_support_graph_chat
from app.config import Settings, get_settings
from app.database.models import Conversation, Message, User
from app.database.session import get_db
from app.llm.base import BaseLLM, LLMError, TokenUsage
from app.llm.factory import get_llm_client
from app.rag.service import (
    CitationItem,
    ConversationForbiddenError,
    ConversationNotFoundError,
)
from app.security.dependencies import get_current_user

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
    citations: list[CitationItem]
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
    created_at: datetime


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
    current_user: User = Depends(get_current_user),
    llm: BaseLLM = Depends(get_llm_client),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    """Process a user message through the stateful LangGraph support workflow."""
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

    return ChatResponse(**result.model_dump())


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
