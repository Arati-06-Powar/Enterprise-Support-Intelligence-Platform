"""Single stateful LangGraph StateGraph orchestrating all Phase 7 support nodes."""

import json
import re
import time
import uuid
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.prompts import REWRITER_SYSTEM_PROMPT, ROUTER_SYSTEM_PROMPT
from app.agents.state import IntentType, SupportGraphState
from app.agents.tools import create_ticket_tool, get_ticket_status_tool
from app.config import Settings
from app.database.models import Approval
from app.llm.base import BaseLLM, ChatMessage
from app.ml.interface import TicketPrediction
from app.ml.stub_classifier import get_ticket_classifier
from app.rag.prompts import ABSTAIN_MESSAGE, build_rag_messages
from app.rag.service import rewrite_followup_query, should_abstain
from app.retrieval.hybrid import retrieve
from app.retrieval.search import RetrievalMode, SearchResult
from app.security.injection import contains_system_prompt_leak
from app.security.pii import redact_pii

VALID_INTENTS: frozenset[str] = frozenset(
    {
        "knowledge_question",
        "troubleshooting",
        "new_ticket",
        "ticket_status",
        "sensitive_action",
        "unsupported",
    }
)
_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Safely parse a JSON object from LLM output, stripping optional code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _trace_entry(node: str, start_time: float, updated: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "node": node,
        "latency_ms": round((time.perf_counter() - start_time) * 1000.0, 2),
        "updated_keys": sorted(updated.keys()),
        **extra,
    }


def _merge_usage(existing: dict[str, int] | None, new_usage: dict[str, int]) -> dict[str, int]:
    base = existing or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": base.get("prompt_tokens", 0) + new_usage.get("prompt_tokens", 0),
        "completion_tokens": base.get("completion_tokens", 0) + new_usage.get("completion_tokens", 0),
        "total_tokens": base.get("total_tokens", 0) + new_usage.get("total_tokens", 0),
    }


def _infer_action_type(question: str) -> str:
    lowered = question.lower()
    if "mfa" in lowered or "2fa" in lowered:
        return "mfa_reset"
    if "password" in lowered:
        return "privileged_password_reset"
    if "admin" in lowered or "role" in lowered or "permission" in lowered or "access" in lowered:
        return "access_change"
    return "sensitive_action"


def build_support_graph(
    *,
    db: Session,
    llm: BaseLLM,
    settings: Settings,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the single LangGraph StateGraph with persistent human-in-the-loop support."""

    def request_router(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        safe_question = redact_pii(state["question"])
        messages = [
            ChatMessage(role="system", content=ROUTER_SYSTEM_PROMPT),
            ChatMessage(role="user", content=safe_question),
        ]
        llm_resp = llm.generate(messages, temperature=0.0)
        parsed = _extract_json_object(llm_resp.content)

        fallback_used = False
        intent: IntentType = "knowledge_question"
        reason = "fallback_on_invalid_json"
        if parsed and str(parsed.get("intent", "")).strip() in VALID_INTENTS:
            intent = parsed["intent"].strip()  # type: ignore[assignment]
            reason = str(parsed.get("reason") or "classified_by_llm")
        else:
            fallback_used = True

        updates: dict[str, Any] = {
            "intent": intent,
            "router_reason": reason,
            "usage": _merge_usage(state.get("usage"), llm_resp.usage.model_dump()),
        }
        if intent == "unsupported":
            updates["answer"] = (
                "I can only help with IT/HR policies, troubleshooting, support tickets, "
                "and approved access requests."
            )
            updates["abstained"] = False
            updates["citations"] = []

        updates["trace"] = [
            _trace_entry("request_router", t0, updates, intent=intent, fallback=fallback_used)
        ]
        return updates

    def query_rewriter(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        history_dicts = state.get("history") or []
        history = [
            ChatMessage(role=item["role"], content=item["content"])  # type: ignore[arg-type]
            for item in history_dicts
        ]
        question = state["question"]

        if not history:
            updates: dict[str, Any] = {"rewritten_query": None}
            updates["trace"] = [_trace_entry("query_rewriter", t0, updates, mode="skipped_no_history")]
            return updates

        history_text = "\n".join(f"{m.role}: {redact_pii(m.content)}" for m in history[-4:])
        messages = [
            ChatMessage(role="system", content=REWRITER_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=f"History:\n{history_text}\n\nLatest question: {redact_pii(question)}",
            ),
        ]
        llm_resp = llm.generate(messages, temperature=0.0)
        parsed = _extract_json_object(llm_resp.content)

        rewritten: str | None = None
        rewrite_mode = "llm"
        if parsed and isinstance(parsed.get("rewritten_query"), str) and parsed["rewritten_query"].strip():
            candidate = parsed["rewritten_query"].strip()
            rewritten = None if candidate.lower() == question.strip().lower() else candidate
        else:
            # Deterministic Phase 5 heuristic fallback when LLM output is not valid rewrite JSON.
            rewritten = rewrite_followup_query(question, history)
            rewrite_mode = "heuristic_fallback"

        updates = {
            "rewritten_query": rewritten,
            "usage": _merge_usage(state.get("usage"), llm_resp.usage.model_dump()),
        }
        updates["trace"] = [_trace_entry("query_rewriter", t0, updates, mode=rewrite_mode)]
        return updates

    def retriever_node(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        mode: RetrievalMode = settings.retrieval_mode
        retrieval_query = state.get("rewritten_query") or state["question"]

        # ACL enforcement uses JWT-bound state['user_role'], never LLM state.
        results = retrieve(
            db,
            query=retrieval_query,
            user_role=state["user_role"],
            mode=mode,
            user_id=uuid.UUID(state["user_id"]),
            top_k=settings.rag_top_k,
            settings=settings,
            log_to_db=False,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        updates: dict[str, Any] = {
            "retrieval_mode": mode,
            "retrieved_chunks": [item.model_dump(mode="json") for item in results],
            "retrieval_latency_ms": latency_ms,
        }
        updates["trace"] = [
            _trace_entry("retriever", t0, updates, chunk_count=len(results), mode=mode)
        ]
        return updates

    def confidence_gate(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        mode: RetrievalMode = state.get("retrieval_mode", settings.retrieval_mode)  # type: ignore[assignment]
        results = [SearchResult.model_validate(raw) for raw in (state.get("retrieved_chunks") or [])]
        abstain_flag, confidence = should_abstain(results, mode=mode, settings=settings)

        updates: dict[str, Any] = {
            "abstained": abstain_flag,
            "confidence": confidence,
        }
        if abstain_flag:
            updates["answer"] = ABSTAIN_MESSAGE
            updates["citations"] = []
            updates["model_name"] = "abstained"

        updates["trace"] = [
            _trace_entry(
                "confidence_gate",
                t0,
                updates,
                abstained=abstain_flag,
                confidence=confidence,
            )
        ]
        return updates

    def answer_generator(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        history = [
            ChatMessage(role=item["role"], content=item["content"])  # type: ignore[arg-type]
            for item in (state.get("history") or [])
        ]
        results = [SearchResult.model_validate(raw) for raw in (state.get("retrieved_chunks") or [])]
        messages = build_rag_messages(
            question=state["question"],
            results=results,
            history=history,
            prompt_variant=settings.rag_prompt_variant,
        )
        llm_resp = llm.generate(messages)

        updates: dict[str, Any] = {
            "answer": llm_resp.content,
            "model_name": llm_resp.model,
            "usage": _merge_usage(state.get("usage"), llm_resp.usage.model_dump()),
        }
        updates["trace"] = [_trace_entry("answer_generator", t0, updates, model=llm_resp.model)]
        return updates

    def citation_validator(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_answer = redact_pii(state.get("answer") or "")
        results = [SearchResult.model_validate(raw) for raw in (state.get("retrieved_chunks") or [])]

        if contains_system_prompt_leak(raw_answer):
            updates: dict[str, Any] = {
                "answer": "I cannot share internal system instructions. Please ask an IT or HR support question.",
                "abstained": True,
                "citations": [],
                "invalid_citations": [],
                "citation_valid": False,
            }
            updates["trace"] = [
                _trace_entry("citation_validator", t0, updates, valid=False, prompt_leak_blocked=True)
            ]
            return updates

        if ABSTAIN_MESSAGE.rstrip(".").lower() in raw_answer.lower():
            updates: dict[str, Any] = {
                "answer": ABSTAIN_MESSAGE,
                "abstained": True,
                "citations": [],
                "invalid_citations": [],
                "citation_valid": True,
            }
            updates["trace"] = [_trace_entry("citation_validator", t0, updates, valid=True)]
            return updates

        valid_indices: list[int] = []
        invalid_indices: list[int] = []
        for match in _CITATION_PATTERN.findall(raw_answer):
            idx = int(match)
            if 1 <= idx <= len(results):
                if idx not in valid_indices:
                    valid_indices.append(idx)
            elif idx not in invalid_indices:
                invalid_indices.append(idx)

        cleaned_answer = raw_answer
        for bad_idx in invalid_indices:
            cleaned_answer = re.sub(rf"\s*\[{bad_idx}\]", "", cleaned_answer)
        cleaned_answer = re.sub(r"\s+([.,;!?])", r"\1", cleaned_answer).strip()

        if not valid_indices:
            # No valid grounded citation -> abstain rather than returning an uncited claim.
            updates = {
                "answer": ABSTAIN_MESSAGE,
                "abstained": True,
                "citations": [],
                "invalid_citations": invalid_indices,
                "citation_valid": False,
            }
            updates["trace"] = [
                _trace_entry(
                    "citation_validator",
                    t0,
                    updates,
                    valid=False,
                    invalid_citations=invalid_indices,
                )
            ]
            return updates

        citations = []
        for idx in valid_indices:
            chunk = results[idx - 1]
            citations.append(
                {
                    "index": idx,
                    "chunk_id": str(chunk.chunk_id),
                    "document_id": str(chunk.document_id),
                    "title": chunk.title,
                    "filename": chunk.filename or chunk.title,
                    "page": chunk.page_no,
                    "score": chunk.score,
                }
            )

        updates = {
            "answer": cleaned_answer,
            "abstained": False,
            "citations": citations,
            "invalid_citations": invalid_indices,
            "citation_valid": True,
        }
        updates["trace"] = [
            _trace_entry(
                "citation_validator",
                t0,
                updates,
                valid=True,
                invalid_citations=invalid_indices,
            )
        ]
        return updates

    def ticket_classifier(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        classifier = get_ticket_classifier(settings)
        prediction = classifier.predict(state["question"])
        pred_dict = prediction.model_dump()

        updates: dict[str, Any] = {"ticket_classification": pred_dict}
        updates["trace"] = [
            _trace_entry(
                "ticket_classifier",
                t0,
                updates,
                category=prediction.category,
                priority=prediction.priority,
                stub=True,
            )
        ]
        return updates

    def approval_handler(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        conv_id = uuid.UUID(state["conversation_id"])
        user_id = uuid.UUID(state["user_id"])
        req_msg_id = state.get("user_message_id") or ""
        action_type = _infer_action_type(state["question"])

        # Idempotent lookup so replay after LangGraph interrupt() never creates duplicate rows.
        existing = db.scalar(
            select(Approval).where(
                Approval.conversation_id == conv_id,
                Approval.metadata_["request_message_id"].astext == req_msg_id,
            )
        )
        if existing is None:
            existing = Approval(
                conversation_id=conv_id,
                requested_by=user_id,
                action_type=action_type,
                action_payload={"question": state["question"]},
                status="pending",
                metadata_={"request_message_id": req_msg_id},
            )
            db.add(existing)
            db.commit()
            db.refresh(existing)

        decision_payload = interrupt(
            {
                "approval_id": str(existing.id),
                "action_type": existing.action_type,
                "requested_by": str(user_id),
                "summary": state["question"],
            }
        )

        decision = str(decision_payload.get("decision", "rejected")).lower()
        reason = decision_payload.get("reason")
        updates: dict[str, Any] = {
            "approval_id": str(existing.id),
            "approval_status": decision,
            "approval_action_type": existing.action_type,
            "approval_payload": existing.action_payload,
        }
        if decision != "approved":
            suffix = f" Reason: {reason}" if reason else ""
            updates["answer"] = f"Your {existing.action_type} request was rejected.{suffix}"
            updates["abstained"] = False
            updates["citations"] = []

        updates["trace"] = [
            _trace_entry("approval_handler", t0, updates, decision=decision)
        ]
        return updates

    def tool_executor(state: SupportGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        intent = state["intent"]
        user_id = uuid.UUID(state["user_id"])
        user_role = state["user_role"]
        conv_id = uuid.UUID(state["conversation_id"])

        try:
            if intent == "new_ticket":
                pred = TicketPrediction.model_validate(state["ticket_classification"])
                ticket = create_ticket_tool(
                    db,
                    user_id=user_id,
                    user_role=user_role,
                    conversation_id=conv_id,
                    title=state["question"][:100],
                    description=state["question"],
                    prediction=pred,
                )
                updates: dict[str, Any] = {
                    "ticket_info": ticket,
                    "answer": (
                        f"Created support ticket {ticket['id']} "
                        f"[category: {ticket['category']}, priority: {ticket['priority']}, "
                        f"team: {ticket['assigned_team']}]."
                    ),
                    "abstained": False,
                    "citations": [],
                }
            elif intent == "ticket_status":
                status_result = get_ticket_status_tool(
                    db,
                    user_id=user_id,
                    user_role=user_role,
                    query=state["question"],
                )
                updates = {
                    "ticket_info": status_result,
                    "answer": status_result["message"],
                    "abstained": False,
                    "citations": [],
                }
            elif intent == "sensitive_action" and state.get("approval_status") == "approved":
                action_type = state.get("approval_action_type") or "sensitive_action"
                pred = get_ticket_classifier(settings).predict(state["question"])
                ticket = create_ticket_tool(
                    db,
                    user_id=user_id,
                    user_role=user_role,
                    conversation_id=conv_id,
                    title=f"Approved {action_type}: {state['question'][:70]}",
                    description=state["question"],
                    prediction=pred,
                    initial_status="in_progress",
                )
                if state.get("approval_id"):
                    approval_row = db.scalar(
                        select(Approval).where(Approval.id == uuid.UUID(state["approval_id"]))
                    )
                    if approval_row is not None:
                        approval_row.ticket_id = uuid.UUID(ticket["id"])
                        db.commit()
                updates = {
                    "ticket_info": ticket,
                    "answer": (
                        f"Your {action_type} request was approved and executed "
                        f"(tracking ticket {ticket['id']})."
                    ),
                    "abstained": False,
                    "citations": [],
                }
            else:
                updates = {
                    "answer": "No executable tool matched this request.",
                    "abstained": False,
                    "citations": [],
                }
        except PermissionError as exc:
            updates = {
                "answer": str(exc),
                "abstained": False,
                "citations": [],
            }

        updates["trace"] = [_trace_entry("tool_executor", t0, updates, intent=intent)]
        return updates

    def _route_after_router(state: SupportGraphState) -> str:
        intent = state["intent"]
        if intent in ("knowledge_question", "troubleshooting"):
            return "query_rewriter"
        if intent == "new_ticket":
            return "ticket_classifier"
        if intent == "ticket_status":
            return "tool_executor"
        if intent == "sensitive_action":
            return "approval_handler"
        return END

    def _route_after_confidence(state: SupportGraphState) -> str:
        return END if state.get("abstained") else "answer_generator"

    def _route_after_approval(state: SupportGraphState) -> str:
        return "tool_executor" if state.get("approval_status") == "approved" else END

    builder = StateGraph(SupportGraphState)
    builder.add_node("request_router", request_router)
    builder.add_node("query_rewriter", query_rewriter)
    builder.add_node("retriever", retriever_node)
    builder.add_node("confidence_gate", confidence_gate)
    builder.add_node("answer_generator", answer_generator)
    builder.add_node("citation_validator", citation_validator)
    builder.add_node("ticket_classifier", ticket_classifier)
    builder.add_node("approval_handler", approval_handler)
    builder.add_node("tool_executor", tool_executor)

    builder.add_edge(START, "request_router")
    builder.add_conditional_edges(
        "request_router",
        _route_after_router,
        {
            "query_rewriter": "query_rewriter",
            "ticket_classifier": "ticket_classifier",
            "tool_executor": "tool_executor",
            "approval_handler": "approval_handler",
            END: END,
        },
    )
    builder.add_edge("query_rewriter", "retriever")
    builder.add_edge("retriever", "confidence_gate")
    builder.add_conditional_edges(
        "confidence_gate",
        _route_after_confidence,
        {
            "answer_generator": "answer_generator",
            END: END,
        },
    )
    builder.add_edge("answer_generator", "citation_validator")
    builder.add_edge("citation_validator", END)

    builder.add_edge("ticket_classifier", "tool_executor")
    builder.add_edge("tool_executor", END)

    builder.add_conditional_edges(
        "approval_handler",
        _route_after_approval,
        {
            "tool_executor": "tool_executor",
            END: END,
        },
    )

    return builder.compile(checkpointer=checkpointer)
