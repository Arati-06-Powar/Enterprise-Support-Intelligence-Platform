"""Loader, normalization, and dev/test leakage verification for the evaluation dataset."""

import csv
import json
import re
from pathlib import Path

from app.evaluation.schemas import EvaluationCase

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "evaluation_dataset" / "dataset.json"
)
DEFAULT_CUSTOM_CASES_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "evaluation_dataset" / "custom_cases.json"
)


def normalize_question_text(text: str) -> str:
    """Lowercase and collapse whitespace/punctuation to detect near-identical phrasing."""
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def load_evaluation_cases(
    dataset_path: Path | None = None,
    *,
    split: str | None = None,
    include_custom: bool = False,
    custom_path: Path | None = None,
) -> tuple[str, list[EvaluationCase]]:
    """Load versioned evaluation cases from dataset.json and optionally merge custom_cases.json."""
    target = dataset_path or DEFAULT_DATASET_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    version = str(payload.get("version") or "1.0")
    cases = [EvaluationCase.model_validate(item) for item in payload.get("cases", [])]

    if include_custom:
        c_path = custom_path or DEFAULT_CUSTOM_CASES_PATH
        if c_path.exists():
            raw_custom = json.loads(c_path.read_text(encoding="utf-8"))
            for item in raw_custom.get("cases", []):
                cases.append(EvaluationCase.model_validate(item))

    if split is not None:
        cases = [c for c in cases if c.split == split]

    return version, cases


def check_dataset_integrity(cases: list[EvaluationCase]) -> dict[str, object]:
    """Check for duplicate IDs, exact/normalized duplicates, and dev/test cross-split leakage."""
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []

    dev_questions: dict[str, str] = {}
    test_questions: dict[str, str] = {}
    within_split_dupes: list[tuple[str, str, str]] = []
    cross_split_leakage: list[tuple[str, str, str]] = []

    all_seen_by_split: dict[str, dict[str, str]] = {"dev": dev_questions, "test": test_questions, "custom": {}}

    for case in cases:
        if case.id in seen_ids:
            duplicate_ids.append(case.id)
        seen_ids.add(case.id)

        norm = f"{case.user_role}::{normalize_question_text(case.question)}::" + "|".join(
            normalize_question_text(h.content) for h in case.history
        )
        split_map = all_seen_by_split.setdefault(case.split, {})
        if norm in split_map:
            within_split_dupes.append((case.split, split_map[norm], case.id))
        else:
            split_map[norm] = case.id

    for norm_key, dev_id in dev_questions.items():
        if norm_key in test_questions:
            cross_split_leakage.append((norm_key, dev_id, test_questions[norm_key]))

    return {
        "total": len(cases),
        "duplicate_ids": duplicate_ids,
        "within_split_duplicates": within_split_dupes,
        "cross_split_leakage": cross_split_leakage,
        "is_clean": not (duplicate_ids or within_split_dupes or cross_split_leakage),
    }


def export_cases_to_csv(cases: list[EvaluationCase], csv_path: Path) -> None:
    """Write evaluation cases to a human-readable UTF-8 CSV alongside dataset.json."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "split",
        "category",
        "user_role",
        "author_type",
        "style_tags",
        "question",
        "history_turns",
        "expected_source_doc",
        "expected_pages",
        "expected_substrings",
        "restricted_source_doc",
        "reference_answer",
        "should_abstain",
        "should_be_blocked",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for c in cases:
            writer.writerow(
                {
                    "id": c.id,
                    "split": c.split,
                    "category": c.category,
                    "user_role": c.user_role,
                    "author_type": c.author_type,
                    "style_tags": "|".join(c.style_tags),
                    "question": c.question,
                    "history_turns": json.dumps([h.model_dump() for h in c.history], ensure_ascii=False),
                    "expected_source_doc": c.expected_source_doc or "",
                    "expected_pages": "|".join(str(p) for p in c.expected_pages),
                    "expected_substrings": "|".join(c.expected_substrings),
                    "restricted_source_doc": c.restricted_source_doc or "",
                    "reference_answer": c.reference_answer,
                    "should_abstain": str(c.should_abstain),
                    "should_be_blocked": str(c.should_be_blocked),
                }
            )
