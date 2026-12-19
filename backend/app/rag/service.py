"""Basic RAG orchestration service using ACL-filtered vector search and memory."""

import re
import time
import uuid

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.models import Conversation, Message, RetrievalLog, User
from app.llm.base import BaseLLM, ChatMessage, TokenUsage
from app.rag.prompts import ABSTAIN_MESSAGE, build_rag_messages
from app.retrieval.search import SearchResult, vector_search

_FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|that|this|they|them|those|same|above|previous|more)\b",
    re.IGNORECASE,
)
_CITATION_INDEX_PATTERN = re.compile(r"\[(\d+)\]")


class ConversationNotFoundError(LookupError):
    """Raised when a requested conversation_id does not exist."""


class ConversationForbiddenError(PermissionError):
    """Raised when a user tries to access another user's conversation."""


class CitationItem(BaseModel):
    """Source citation mapped to a retrieved document chunk."""

    index: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    title: str
    filename: str
    page: int | None
    score: float


class RagChatResult(BaseModel):
    """Output returned by run_basic_rag_chat."""

    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    abstained: bool
    citations: list[CitationItem]
    rewritten_query: str | None
    usage: TokenUsage


def rewrite_followup_query(question: str, history: list[ChatMessage]) -> str | None:
    """Heuristically expand anaphoric/short follow-up questions with the prior user turn."""
    prior_user_turns = [msg.content.strip() for msg in history if msg.role == "user"]
    if not prior_user_turns:
        return None

    stripped = question.strip()
    is_short = len(stripped.split()) <= 5
    has_pronoun_ref = bool(_FOLLOWUP_PATTERN.search(stripped))
    if is_short or has_pronoun_ref:
        return f"{prior_user_turns[-1]} {stripped}"
    return None


def _select_citations(answer: str, results: list[SearchResult]) -> list[CitationItem]:
    """Map [n] citations in the answer to SearchResults; fall back to all retrieved chunks."""
    cited_indices: list[int] = []
    for raw_idx in _CITATION_INDEX_PATTERN.findall(answer):
        idx = int(raw_idx)
        if 1 <= idx <= len(results) and idx not in cited_indices:
            cited_indices.append(idx)

    chosen_indices = cited_indices if cited_indices else list(range(1, len(results) + 1))
    citations: list[CitationItem] = []
    for idx in chosen_indices:
        chunk = results[idx - 1]
        citations.append(
            CitationItem(
                index=idx,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                filename=chunk.filename or chunk.title,
                page=chunk.page_no,
                score=chunk.score,
            )
        )
    return citations


def _load_or_create_conversation(
    db: Session,
    *,
    user: User,
    conversation_id: uuid.UUID | None,
    first_question: str,
) -> Conversation:
    if conversation_id is None:
        conversation = Conversation(
            user_id=user.id,
            title=first_question.strip()[:80],
            metadata_={"phase": "basic_rag"},
        )
        db.add(conversation)
        db.flush()
        return conversation

    conversation = db.scalar(select(Conversation).where(Conversation.id == conversation_id))
    if conversation is None:
        raise ConversationNotFoundError("Conversation not found")
    if conversation.user_id != user.id:
        raise ConversationForbiddenError("You do not have access to this conversation")
    return conversation


def _load_recent_history(
    db: Session, *, conversation_id: uuid.UUID, max_turns: int
) -> list[ChatMessage]:
    """Load up to the last max_turns user/assistant pairs in chronological order."""
    if max_turns <= 0:
        return []
    rows = db.scalars(
        select(Message)
        .where(
            Message.conversation_id == conversation_id,
            Message.role.in_(("user", "assistant")),
        )
        .order_by(Message.created_at.desc())
        .limit(max_turns * 2)
    ).all()
    ordered = list(reversed(rows))
    return [
        ChatMessage(
            role="user" if msg.role == "user" else "assistant",
            content=msg.content,
        )
        for msg in ordered
    ]


def run_basic_rag_chat(
    db: Session,
    *,
    user: User,
    question: str,
    llm: BaseLLM,
    settings: Settings,
    conversation_id: uuid.UUID | None = None,
) -> RagChatResult:
    """Execute ACL-filtered vector RAG with conversation memory and abstention."""
    cleaned_question = question.strip()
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

    user_msg = Message(
        conversation_id=conversation.id,
        role="user",
        content=cleaned_question,
        citations=[],
        metadata_={},
    )
    db.add(user_msg)
    db.flush()

    rewritten_query = rewrite_followup_query(cleaned_question, history)
    retrieval_query = rewritten_query or cleaned_question

    start = time.perf_counter()
    results = vector_search(
        db,
        query=retrieval_query,
        user_role=user.role,
        user_id=user.id,
        top_k=settings.rag_top_k,
        log_to_db=False,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0

    best_score = results[0].score if results else 0.0
    if not results or best_score < settings.rag_min_score:
        # Abstain directly without calling the LLM when no sufficiently relevant chunk exists.
        answer = ABSTAIN_MESSAGE
        abstained = True
        citations: list[CitationItem] = []
        usage = TokenUsage()
        model_name = "abstained"
    else:
        prompt_messages = build_rag_messages(
            question=cleaned_question,
            results=results,
            history=history,
        )
        llm_response = llm.generate(prompt_messages)
        answer = llm_response.content
        usage = llm_response.usage
        model_name = llm_response.model

        if ABSTAIN_MESSAGE.rstrip(".").lower() in answer.lower():
            abstained = True
            citations = []
        else:
            abstained = False
            citations = _select_citations(answer, results)

    assistant_msg = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=answer,
        citations=[c.model_dump(mode="json") for c in citations],
        confidence=best_score,
        metadata_={
            "abstained": abstained,
            "model": model_name,
            "usage": usage.model_dump(),
        },
    )
    db.add(assistant_msg)
    db.flush()

    db.add(
        RetrievalLog(
            user_id=user.id,
            conversation_id=conversation.id,
            message_id=assistant_msg.id,
            query=cleaned_question,
            rewritten_query=rewritten_query,
            retrieval_mode="vector",
            retrieved_chunk_ids=[str(item.chunk_id) for item in results],
            scores={str(item.chunk_id): item.score for item in results},
            latency_ms=round(latency_ms, 2),
            unauthorized_attempts=0,
            metadata_={
                "result_count": len(results),
                "abstained": abstained,
                "min_score_threshold": settings.rag_min_score,
            },
        )
    )
    db.commit()

    return RagChatResult(
        conversation_id=conversation.id,
        message_id=assistant_msg.id,
        answer=answer,
        abstained=abstained,
        citations=citations,
        rewritten_query=rewritten_query,
        usage=usage,
    )
