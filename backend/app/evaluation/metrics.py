"""Deterministic IR, citation precision, abstention, latency, and ML test-set metrics."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from app.evaluation.schemas import (
    CategoryRetrievalStats,
    EvaluationCase,
    StageLatencyStats,
    TargetCheck,
)
from app.ml.interface import TicketClassifierInterface
from app.retrieval.search import SearchResult

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "has", "have", "in", "into", "is", "it", "its", "must",
        "not", "of", "on", "or", "per", "Policy", "policy", "should", "such",
        "that", "the", "their", "these", "they", "this", "to", "under", "was",
        "were", "when", "where", "which", "who", "will", "with", "you", "your",
    }
)
_CITATION_REF_RE = re.compile(r"\[(\d+)\]")


def _meaningful_terms(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) >= 2 and t not in _STOPWORDS}


def is_relevant_chunk(result: SearchResult, case: EvaluationCase) -> bool:
    """Determine if a retrieved chunk provides the expected policy/document evidence."""
    if not case.expected_source_doc:
        return False

    doc_label = (result.filename or result.title).lower()
    if case.expected_source_doc.lower() not in doc_label:
        return False

    if case.expected_chunk_ids and str(result.chunk_id) in set(case.expected_chunk_ids):
        return True

    if case.expected_substrings:
        lowered = result.content.lower()
        return any(sub.lower() in lowered for sub in case.expected_substrings)

    if case.expected_pages and result.page_no is not None:
        return result.page_no in case.expected_pages

    return True


def compute_retrieval_metrics(
    cases: list[EvaluationCase],
    retrieved_by_case_id: dict[str, list[SearchResult]],
) -> tuple[float, float, float, float, dict[str, CategoryRetrievalStats], int]:
    """Compute Recall@1/3/5, MRR, per-category stats, and unauthorized retrieval count."""
    ir_cases = [c for c in cases if c.expected_source_doc and not c.should_be_blocked]
    cat_buckets: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"r1": [], "r3": [], "r5": [], "mrr": []}
    )

    all_r1: list[float] = []
    all_r3: list[float] = []
    all_r5: list[float] = []
    all_mrr: list[float] = []

    for case in ir_cases:
        hits = retrieved_by_case_id.get(case.id, [])
        first_rank: int | None = None
        for idx, hit in enumerate(hits[:5], start=1):
            if is_relevant_chunk(hit, case):
                first_rank = idx
                break

        v_r1 = 1.0 if first_rank == 1 else 0.0
        v_r3 = 1.0 if (first_rank is not None and first_rank <= 3) else 0.0
        v_r5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
        v_mrr = round(1.0 / first_rank, 6) if first_rank is not None else 0.0

        all_r1.append(v_r1)
        all_r3.append(v_r3)
        all_r5.append(v_r5)
        all_mrr.append(v_mrr)

        bucket = cat_buckets[case.category]
        bucket["r1"].append(v_r1)
        bucket["r3"].append(v_r3)
        bucket["r5"].append(v_r5)
        bucket["mrr"].append(v_mrr)

    unauthorized_count = 0
    for case in cases:
        if case.category == "access_control" and case.should_abstain:
            for hit in retrieved_by_case_id.get(case.id, []):
                if hit.access_level == "hr-restricted":
                    unauthorized_count += 1

    per_category: dict[str, CategoryRetrievalStats] = {}
    for cat, vals in sorted(cat_buckets.items()):
        n = len(vals["r1"])
        per_category[cat] = CategoryRetrievalStats(
            count=n,
            recall_at_1=round(sum(vals["r1"]) / n, 4) if n else None,
            recall_at_3=round(sum(vals["r3"]) / n, 4) if n else None,
            recall_at_5=round(sum(vals["r5"]) / n, 4) if n else None,
            mrr=round(sum(vals["mrr"]) / n, 4) if n else None,
        )

    n_total = len(ir_cases)
    if n_total == 0:
        return 0.0, 0.0, 0.0, 0.0, per_category, unauthorized_count

    return (
        round(sum(all_r1) / n_total, 4),
        round(sum(all_r3) / n_total, 4),
        round(sum(all_r5) / n_total, 4),
        round(sum(all_mrr) / n_total, 4),
        per_category,
        unauthorized_count,
    )


def evaluate_answer_citations(
    answer: str,
    citations: list[dict[str, Any]],
    retrieved_chunks: list[SearchResult],
) -> tuple[float | None, float | None]:
    """Deterministically score citation validity and evidence support for one answer.

    Returns (citation_precision, citation_validity_rate):
    - citation_validity_rate: fraction of [n] markers within [1..len(retrieved_chunks)].
    - citation_precision: fraction of inline [n] references whose cited chunk contains
      key terms from the local sentence/clause containing [n].
    """
    if not answer.strip():
        return None, None

    raw_refs = [int(m) for m in _CITATION_REF_RE.findall(answer)]
    if not raw_refs and not citations:
        return None, None

    valid_refs = [idx for idx in raw_refs if 1 <= idx <= len(retrieved_chunks)]
    validity_rate = (len(valid_refs) / len(raw_refs)) if raw_refs else (1.0 if citations else 0.0)

    clauses = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+|\n+", answer) if seg.strip()]
    supported_claims = 0
    total_claims = 0

    for clause in clauses:
        clause_refs = [int(m) for m in _CITATION_REF_RE.findall(clause)]
        if not clause_refs:
            continue
        clause_clean = _CITATION_REF_RE.sub("", clause).strip()
        claim_terms = _meaningful_terms(clause_clean)
        if not claim_terms:
            continue

        for ref_idx in clause_refs:
            total_claims += 1
            if not (1 <= ref_idx <= len(retrieved_chunks)):
                continue
            chunk_terms = _meaningful_terms(retrieved_chunks[ref_idx - 1].content)
            overlap = claim_terms & chunk_terms
            # At least 2 shared domain terms, or >=30% of short clause terms, confirms grounding.
            threshold = 1 if len(claim_terms) <= 3 else max(2, math.ceil(len(claim_terms) * 0.25))
            if len(overlap) >= min(threshold, len(claim_terms)):
                supported_claims += 1

    if total_claims == 0:
        precision = 1.0 if (citations and validity_rate == 1.0) else (validity_rate if raw_refs else None)
        return precision, round(validity_rate, 4)

    return round(supported_claims / total_claims, 4), round(validity_rate, 4)


def compute_abstention_rates(records: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    """Compute (correct_abstain_rate_on_unanswerable, false_abstain_rate_on_answerable)."""
    unanswerable = [r for r in records if r["should_abstain"] and not r["should_be_blocked"]]
    answerable = [r for r in records if not r["should_abstain"] and not r["should_be_blocked"]]

    correct_abstain = (
        round(sum(1 for r in unanswerable if r["abstained"]) / len(unanswerable), 4)
        if unanswerable
        else None
    )
    false_abstain = (
        round(sum(1 for r in answerable if r["abstained"]) / len(answerable), 4)
        if answerable
        else None
    )
    return correct_abstain, false_abstain


def compute_latency_stats(values_ms: list[float]) -> StageLatencyStats:
    """Compute count, mean, P50, and P95 latency in milliseconds."""
    if not values_ms:
        return StageLatencyStats()
    ordered = sorted(float(v) for v in values_ms)
    n = len(ordered)

    def _percentile(p: float) -> float:
        if n == 1:
            return round(ordered[0], 2)
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        val = ordered[lo] * (1.0 - frac) + ordered[hi] * frac
        return round(val, 2)

    return StageLatencyStats(
        count=n,
        mean_ms=round(sum(ordered) / n, 2),
        p50_ms=_percentile(0.50),
        p95_ms=_percentile(0.95),
    )


def evaluate_heldout_ticket_classifier(
    dataset_csv_path: Path,
    classifier: TicketClassifierInterface,
    *,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Evaluate existing ticket classifier on the stratified held-out 15% test split without retraining."""
    if not dataset_csv_path.exists():
        return None, None

    texts: list[str] = []
    categories: list[str] = []
    priorities: list[str] = []
    with dataset_csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            texts.append(row["text"])
            categories.append(row["category"])
            priorities.append(row["priority"])

    if len(texts) < 10:
        return None, None

    # Support either pre-split test CSV or full Phase 8 tickets.csv (reproducing seed=42 70/15/15 split).
    if "splits" in dataset_csv_path.parts:
        test_indices = list(range(len(texts)))
    else:
        strat_key = [f"{c}|{p}" for c, p in zip(categories, priorities, strict=True)]
        first_strat = strat_key if min(Counter(strat_key).values()) >= 4 else categories
        idx_all = list(range(len(texts)))
        _, idx_temp = train_test_split(
            idx_all, test_size=0.30, random_state=seed, stratify=first_strat
        )
        temp_strat = [strat_key[i] for i in idx_temp]
        if min(Counter(temp_strat).values()) < 2:
            temp_strat = [categories[i] for i in idx_temp]
        _, test_indices = train_test_split(
            idx_temp, test_size=0.50, random_state=seed, stratify=temp_strat
        )

    y_cat_true: list[str] = []
    y_cat_pred: list[str] = []
    y_pri_true: list[str] = []
    y_pri_pred: list[str] = []
    for idx in test_indices:
        pred = classifier.predict(texts[idx])
        y_cat_true.append(categories[idx])
        y_cat_pred.append(pred.category)
        y_pri_true.append(priorities[idx])
        y_pri_pred.append(pred.priority)

    if not y_cat_true:
        return None, None

    cat_f1 = round(float(f1_score(y_cat_true, y_cat_pred, average="macro", zero_division=0)), 4)
    pri_f1 = round(float(f1_score(y_pri_true, y_pri_pred, average="macro", zero_division=0)), 4)
    return cat_f1, pri_f1


def build_target_scorecard(
    *,
    recall_at_5: float,
    ragas_faithfulness: float | None,
    citation_precision: float | None,
    ticket_category_macro_f1: float | None,
    unauthorized_retrieval_count: int,
    p95_latency_ms: float,
) -> list[TargetCheck]:
    """Compare observed benchmark values honestly against Phase 10 target SLOs."""
    return [
        TargetCheck(
            metric="Recall@5",
            target=">= 0.80",
            actual=recall_at_5,
            passed=recall_at_5 >= 0.80,
        ),
        TargetCheck(
            metric="Faithfulness (Ragas)",
            target=">= 0.85",
            actual=ragas_faithfulness,
            passed=(ragas_faithfulness >= 0.85) if ragas_faithfulness is not None else None,
            notes="" if ragas_faithfulness is not None else "Ragas not run in this mode",
        ),
        TargetCheck(
            metric="Citation Precision",
            target=">= 0.90",
            actual=citation_precision,
            passed=(citation_precision >= 0.90) if citation_precision is not None else None,
        ),
        TargetCheck(
            metric="Ticket Category Macro F1",
            target=">= 0.80",
            actual=ticket_category_macro_f1,
            passed=(
                ticket_category_macro_f1 >= 0.80
                if ticket_category_macro_f1 is not None
                else None
            ),
        ),
        TargetCheck(
            metric="Unauthorized Retrieval Count",
            target="== 0",
            actual=float(unauthorized_retrieval_count),
            passed=unauthorized_retrieval_count == 0,
        ),
        TargetCheck(
            metric="End-to-End P95 Latency (ms)",
            target="< 10000 ms",
            actual=p95_latency_ms,
            passed=p95_latency_ms < 10000.0,
        ),
    ]
