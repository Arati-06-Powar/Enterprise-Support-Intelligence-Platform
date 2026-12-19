"""Shared LangGraph state definition for the Enterprise Support Intelligence workflow."""

import operator
from typing import Annotated, Any, Literal, TypedDict

IntentType = Literal[
    "knowledge_question",
    "troubleshooting",
    "new_ticket",
    "ticket_status",
    "sensitive_action",
    "unsupported",
]


class SupportGraphState(TypedDict, total=False):
    """Mutable state passed across all nodes of the single support StateGraph."""

    # Auth & conversation context (populated from JWT, never by the LLM)
    user_id: str
    user_role: str
    conversation_id: str
    user_message_id: str
    question: str
    history: list[dict[str, str]]

    # Routing & query rewriting
    intent: IntentType
    router_reason: str
    rewritten_query: str | None

    # Retrieval & RAG generation
    retrieval_mode: str
    retrieved_chunks: list[dict[str, Any]]
    retrieval_latency_ms: float
    abstained: bool
    confidence: float
    answer: str
    citations: list[dict[str, Any]]
    invalid_citations: list[int]
    citation_valid: bool
    usage: dict[str, int]
    model_name: str

    # Ticket classification & tool outputs
    ticket_classification: dict[str, Any] | None
    ticket_info: dict[str, Any] | None

    # Human-in-the-loop approval state
    approval_id: str | None
    approval_status: str | None
    approval_action_type: str | None
    approval_payload: dict[str, Any] | None

    # Execution trace appended per node
    trace: Annotated[list[dict[str, Any]], operator.add]
