"""Graph execution and persistence runner bridging FastAPI endpoints and LangGraph."""

import uuid
from typing import Any

from langgraph.types import Command
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.checkpointer import get_postgres_checkpointer
from app.agents.graph import build_support_graph
from app.config import Settings
from app.database.models import Approval, Conversation, Message, RetrievalLog, User
from app.llm.base import BaseLLM, TokenUsage
from app.rag.service import (
    CitationItem,
    ConversationForbiddenError,
    ConversationNotFoundError,
    _load_or_create_conversation,
    _load_recent_history,
)
from app.retrieval.search import SearchResult, build_retrieval_metadata
from app.security.dependencies import UserRole
from app.security.pii import redact_pii


class PendingApprovalConflictError(RuntimeError):
    """Raised if a user sends a new chat turn while an approval is pending on the thread."""


class GraphChatResult(BaseModel):
    """Structured response returned by graph-backed chat or approval resume."""

    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    abstained: bool
    intent: str
    retrieval_mode: str
    citations: list[CitationItem] = Field(default_factory=list)
    rewritten_query: str | None = None
    ticket_info: dict[str, Any] | None = None
    approval_id: uuid.UUID | None = None
    approval_status: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    debug_trace: list[dict[str, Any]] | None = None


def _persist_assistant_turn(
    db: Session,
    *,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    question: str,
    final_state: dict[str, Any],
    turn_trace: list[dict[str, Any]],
    settings: Settings,
    viewer_role: str,
) -> GraphChatResult:
    citations = [
        CitationItem.model_validate(item) for item in (final_state.get("citations") or [])
    ]
    usage = TokenUsage.model_validate(final_state.get("usage") or {})
    mode = str(final_state.get("retrieval_mode") or settings.retrieval_mode)
    abstained = bool(final_state.get("abstained", False))
    confidence = float(final_state.get("confidence", 0.0))
    intent = str(final_state.get("intent") or "knowledge_question")
    approval_id_raw = final_state.get("approval_id")
    approval_status = final_state.get("approval_status")
    ticket_info = final_state.get("ticket_info")

    assistant_msg = Message(
        conversation_id=conversation_id,
        role="assistant",
        content=redact_pii(str(final_state.get("answer") or "")),
        citations=[c.model_dump(mode="json") for c in citations],
        confidence=confidence,
        metadata_={
            "intent": intent,
            "abstained": abstained,
            "retrieval_mode": mode,
            "model": final_state.get("model_name") or settings.llm_model,
            "usage": usage.model_dump(),
            "ticket_info": ticket_info,
            "approval_id": approval_id_raw,
            "approval_status": approval_status,
            "trace": turn_trace,
        },
    )
    db.add(assistant_msg)
    db.flush()

    raw_chunks = final_state.get("retrieved_chunks") or []
    if raw_chunks or intent in ("knowledge_question", "troubleshooting"):
        parsed_chunks = [SearchResult.model_validate(item) for item in raw_chunks]
        log_meta = build_retrieval_metadata(parsed_chunks)
        log_meta["abstained"] = abstained
        log_meta["intent"] = intent
        log_meta["trace"] = turn_trace
        db.add(
            RetrievalLog(
                user_id=user_id,
                conversation_id=conversation_id,
                message_id=assistant_msg.id,
                query=redact_pii(question),
                rewritten_query=(
                    redact_pii(final_state["rewritten_query"])
                    if final_state.get("rewritten_query")
                    else None
                ),
                retrieval_mode=mode,
                retrieved_chunk_ids=[str(c.chunk_id) for c in parsed_chunks],
                scores={str(c.chunk_id): c.score for c in parsed_chunks},
                latency_ms=float(final_state.get("retrieval_latency_ms") or 0.0),
                unauthorized_attempts=0,
                metadata_=log_meta,
            )
        )

    db.commit()
    return GraphChatResult(
        conversation_id=conversation_id,
        message_id=assistant_msg.id,
        answer=assistant_msg.content,
        abstained=abstained,
        intent=intent,
        retrieval_mode=mode,
        citations=citations,
        rewritten_query=final_state.get("rewritten_query"),
        ticket_info=ticket_info,
        approval_id=uuid.UUID(approval_id_raw) if approval_id_raw else None,
        approval_status=approval_status,
        usage=usage,
        debug_trace=turn_trace if viewer_role == str(UserRole.ADMIN) else None,
    )


def run_support_graph_chat(
    db: Session,
    *,
    user: User,
    question: str,
    llm: BaseLLM,
    settings: Settings,
    conversation_id: uuid.UUID | None = None,
) -> GraphChatResult:
    """Run one turn through the persisted LangGraph workflow."""
    # Redact PII before storing in messages so raw secrets/PII never persist in chat history.
    cleaned_question = redact_pii(question.strip())
    conversation = _load_or_create_conversation(
        db,
        user=user,
        conversation_id=conversation_id,
        first_question=cleaned_question,
    )
    history = _load_recent_history(
        db,
        conversation_id=conversation.id,
        max_turns=settings.rag_history_turns,
    )

    checkpointer = get_postgres_checkpointer(settings.database_url)
    graph = build_support_graph(db=db, llm=llm, settings=settings, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": str(conversation.id)}}

    existing_state = graph.get_state(config)
    if existing_state and existing_state.next:
        raise PendingApprovalConflictError(
            "This conversation is paused awaiting an approval decision."
        )
    prev_trace_len = len((existing_state.values or {}).get("trace") or []) if existing_state else 0

    user_msg = Message(
        conversation_id=conversation.id,
        role="user",
        content=cleaned_question,
        citations=[],
        metadata_={},
    )
    db.add(user_msg)
    db.flush()

    initial_state = {
        "user_id": str(user.id),
        "user_role": user.role,
        "conversation_id": str(conversation.id),
        "user_message_id": str(user_msg.id),
        "question": cleaned_question,
        "history": [msg.model_dump() for msg in history],
        "rewritten_query": None,
        "retrieval_mode": settings.retrieval_mode,
        "retrieved_chunks": [],
        "retrieval_latency_ms": 0.0,
        "abstained": False,
        "confidence": 0.0,
        "answer": "",
        "citations": [],
        "invalid_citations": [],
        "citation_valid": False,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "model_name": settings.llm_model,
        "ticket_classification": None,
        "ticket_info": None,
        "approval_id": None,
        "approval_status": None,
        "approval_action_type": None,
        "approval_payload": None,
    }

    output_state = graph.invoke(initial_state, config=config)

    # Detect LangGraph interrupt() pause via either __interrupt__ or persisted state tasks.
    interrupts = list(output_state.get("__interrupt__") or [])
    post_state = graph.get_state(config)
    if not interrupts and post_state and post_state.tasks:
        for task in post_state.tasks:
            interrupts.extend(getattr(task, "interrupts", ()) or ())
        if post_state.values:
            output_state = {**post_state.values, **output_state}

    if interrupts:
        interrupt_val = interrupts[0].value if hasattr(interrupts[0], "value") else interrupts[0]
        approval_id_str = str(interrupt_val["approval_id"])
        action_type = str(interrupt_val["action_type"])
        output_state = {
            **output_state,
            "approval_id": approval_id_str,
            "approval_status": "pending",
            "approval_action_type": action_type,
            "answer": (
                f"Your {action_type} request requires human approval before execution "
                f"(approval_id: {approval_id_str})."
            ),
            "abstained": False,
            "citations": [],
        }

    full_trace = list(output_state.get("trace") or [])
    turn_trace = full_trace[prev_trace_len:]
    return _persist_assistant_turn(
        db,
        user_id=user.id,
        conversation_id=conversation.id,
        question=cleaned_question,
        final_state=output_state,
        turn_trace=turn_trace,
        settings=settings,
        viewer_role=user.role,
    )


def resume_approval_in_graph(
    db: Session,
    *,
    approval: Approval,
    reviewer: User,
    decision: str,
    reason: str | None,
    llm: BaseLLM,
    settings: Settings,
) -> GraphChatResult | None:
    """Resume a paused LangGraph conversation after an approval decision."""
    if approval.conversation_id is None:
        return None

    conv = db.scalar(select(Conversation).where(Conversation.id == approval.conversation_id))
    if conv is None:
        return None

    checkpointer = get_postgres_checkpointer(settings.database_url)
    graph = build_support_graph(db=db, llm=llm, settings=settings, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": str(approval.conversation_id)}}

    snapshot = graph.get_state(config)
    prev_trace_len = len((snapshot.values or {}).get("trace") or []) if snapshot else 0
    question = str((snapshot.values or {}).get("question") or "")

    output_state = graph.invoke(
        Command(
            resume={
                "decision": decision,
                "decided_by": str(reviewer.id),
                "reason": reason,
            }
        ),
        config=config,
    )
    full_trace = list(output_state.get("trace") or [])
    turn_trace = full_trace[prev_trace_len:]

    return _persist_assistant_turn(
        db,
        user_id=conv.user_id,
        conversation_id=conv.id,
        question=question,
        final_state=output_state,
        turn_trace=turn_trace,
        settings=settings,
        viewer_role=reviewer.role,
    )
