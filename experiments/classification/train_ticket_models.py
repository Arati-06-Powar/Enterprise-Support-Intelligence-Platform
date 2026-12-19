"""Train and compare LogisticRegression, LinearSVC, RandomForest, and XGBoost on tickets.csv.

Runs separate pipelines for Category and Priority:
1. Stratified 70/15/15 train/val/test split (fixed seed 42), asserting zero text overlap.
2. Small validation grid search + 3-fold CV on train; picks best model by macro F1.
3. Evaluates the final selected model ONCE on the held-out test set.
4. Logs all runs to local MLflow (mlflow/mlruns), saves comparison CSV/PNG,
   confusion matrix PNGs, joblib artifacts, and model_card.md.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.estimators import StringLabelXGBClassifier, build_tfidf_union  # noqa: E402
from app.ml.generate_dataset import generate_ticket_dataset  # noqa: E402
from app.ml.preprocessing import CATEGORY_TO_TEAM, clean_ticket_text  # noqa: E402


@dataclass(frozen=True)
class ModelRunResult:
    """Recorded validation + CV metrics for one model family on one target."""

    task: str
    model_family: str
    best_params: dict[str, Any]
    cv_macro_f1: float
    val_accuracy: float
    val_macro_precision: float
    val_macro_recall: float
    val_macro_f1: float
    train_seconds: float
    infer_ms_per_ticket: float
    pipeline: Pipeline


def load_and_split_dataset(
    csv_path: Path,
    *,
    seed: int = 42,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    """Load tickets.csv and perform stratified 70/15/15 split with zero text leakage."""
    texts: list[str] = []
    categories: list[str] = []
    priorities: list[str] = []

    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            texts.append(row["text"])
            categories.append(row["category"])
            priorities.append(row["priority"])

    strat_key = [f"{c}|{p}" for c, p in zip(categories, priorities, strict=True)]
    idx_all = np.arange(len(texts))

    strat_counts = Counter(strat_key)
    first_strat = strat_key if min(strat_counts.values()) >= 4 else categories

    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.30, random_state=seed, stratify=first_strat
    )
    temp_strat = [strat_key[i] for i in idx_temp]
    if min(Counter(temp_strat).values()) < 2:
        temp_strat = [categories[i] for i in idx_temp]
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=seed, stratify=temp_strat
    )

    def _subset(indices: np.ndarray) -> dict[str, list[str]]:
        return {
            "text": [texts[i] for i in indices],
            "category": [categories[i] for i in indices],
            "priority": [priorities[i] for i in indices],
        }

    train_d, val_d, test_d = _subset(idx_train), _subset(idx_val), _subset(idx_test)

    # Assert strict zero duplicate cleaned text across splits
    train_set = {clean_ticket_text(t) for t in train_d["text"]}
    val_set = {clean_ticket_text(t) for t in val_d["text"]}
    test_set = {clean_ticket_text(t) for t in test_d["text"]}
    assert not (train_set & val_set), "Train/val text leakage detected!"
    assert not (train_set & test_set), "Train/test text leakage detected!"
    assert not (val_set & test_set), "Val/test text leakage detected!"

    return train_d, val_d, test_d


def _candidate_specs(seed: int = 42) -> list[tuple[str, list[dict[str, Any]], Any]]:
    return [
        (
            "logistic_regression",
            [{"C": 0.5}, {"C": 1.0}, {"C": 2.5}],
            lambda p: LogisticRegression(
                C=p["C"], max_iter=1000, class_weight="balanced", random_state=seed
            ),
        ),
        (
            "linear_svc_calibrated",
            [{"C": 0.25}, {"C": 0.5}, {"C": 1.0}],
            lambda p: CalibratedClassifierCV(
                estimator=LinearSVC(C=p["C"], class_weight="balanced", random_state=seed),
                cv=3,
                method="sigmoid",
            ),
        ),
        (
            "random_forest",
            [
                {"n_estimators": 150, "max_depth": None},
                {"n_estimators": 250, "max_depth": 40},
            ],
            lambda p: RandomForestClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
        (
            "xgboost",
            [
                {"n_estimators": 120, "max_depth": 4},
                {"n_estimators": 180, "max_depth": 5},
            ],
            lambda p: StringLabelXGBClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                learning_rate=0.15,
                random_state=seed,
            ),
        ),
    ]


def _save_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _save_comparison_chart(runs: list[ModelRunResult], output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, task in zip(axes, ("category", "priority"), strict=True):
        task_runs = [r for r in runs if r.task == task]
        names = [r.model_family for r in task_runs]
        f1s = [r.val_macro_f1 for r in task_runs]
        accs = [r.val_accuracy for r in task_runs]
        x = np.arange(len(names))
        w = 0.35
        ax.bar(x - w / 2, accs, w, label="Val Accuracy")
        ax.bar(x + w / 2, f1s, w, label="Val Macro F1")
        ax.set_title(f"{task.title()} Classification (Validation)")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylim(0.0, 1.08)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        for idx, val in enumerate(f1s):
            ax.text(idx + w / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_task(
    *,
    task: str,
    train_data: dict[str, list[str]],
    val_data: dict[str, list[str]],
    test_data: dict[str, list[str]],
    output_dir: Path,
    seed: int = 42,
) -> tuple[list[ModelRunResult], ModelRunResult, dict[str, Any]]:
    """Tune all 4 families on validation, log to MLflow, and test the winner once."""
    X_train, y_train = train_data["text"], train_data[task]
    X_val, y_val = val_data["text"], val_data[task]
    X_test, y_test = test_data["text"], test_data[task]
    labels = sorted(set(y_train))

    all_family_runs: list[ModelRunResult] = []
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    for family_name, grid, estimator_fn in _candidate_specs(seed):
        best_val_f1 = -1.0
        best_result: ModelRunResult | None = None

        for params in grid:
            pipe = Pipeline(
                steps=[
                    ("features", build_tfidf_union()),
                    ("clf", estimator_fn(params)),
                ]
            )
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            train_secs = time.perf_counter() - t0

            t_inf = time.perf_counter()
            val_preds = pipe.predict(X_val)
            infer_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(X_val))

            val_f1 = float(f1_score(y_val, val_preds, average="macro", zero_division=0))
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                cv_scores = cross_val_score(
                    Pipeline(
                        steps=[
                            ("features", build_tfidf_union()),
                            ("clf", estimator_fn(params)),
                        ]
                    ),
                    X_train,
                    y_train,
                    cv=skf,
                    scoring="f1_macro",
                    n_jobs=1,
                )
                best_result = ModelRunResult(
                    task=task,
                    model_family=family_name,
                    best_params=params,
                    cv_macro_f1=round(float(np.mean(cv_scores)), 4),
                    val_accuracy=round(float(accuracy_score(y_val, val_preds)), 4),
                    val_macro_precision=round(
                        float(precision_score(y_val, val_preds, average="macro", zero_division=0)),
                        4,
                    ),
                    val_macro_recall=round(
                        float(recall_score(y_val, val_preds, average="macro", zero_division=0)),
                        4,
                    ),
                    val_macro_f1=round(val_f1, 4),
                    train_seconds=round(train_secs, 3),
                    infer_ms_per_ticket=round(infer_ms, 3),
                    pipeline=pipe,
                )

        assert best_result is not None
        all_family_runs.append(best_result)

        with mlflow.start_run(run_name=f"{task}_{family_name}"):
            mlflow.log_params({"task": task, "model_family": family_name, **best_result.best_params})
            mlflow.log_metrics(
                {
                    "cv_macro_f1": best_result.cv_macro_f1,
                    "val_accuracy": best_result.val_accuracy,
                    "val_macro_precision": best_result.val_macro_precision,
                    "val_macro_recall": best_result.val_macro_recall,
                    "val_macro_f1": best_result.val_macro_f1,
                    "train_seconds": best_result.train_seconds,
                    "infer_ms_per_ticket": best_result.infer_ms_per_ticket,
                }
            )
            cm_val_path = output_dir / f"{task}_{family_name}_val_cm.png"
            _save_confusion_matrix(
                y_val,
                best_result.pipeline.predict(X_val),
                labels,
                f"{task.title()} - {family_name} (Validation)",
                cm_val_path,
            )
            mlflow.log_artifact(str(cm_val_path))
            mlflow.sklearn.log_model(best_result.pipeline, artifact_path=f"{task}_{family_name}")

    winner = max(all_family_runs, key=lambda r: r.val_macro_f1)

    # Touch held-out test set ONCE for the selected winner.
    t_test = time.perf_counter()
    test_preds = winner.pipeline.predict(X_test)
    test_infer_ms = ((time.perf_counter() - t_test) * 1000.0) / max(1, len(X_test))

    test_metrics = {
        "task": task,
        "selected_model": winner.model_family,
        "best_params": winner.best_params,
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_macro_precision": round(
            float(precision_score(y_test, test_preds, average="macro", zero_division=0)), 4
        ),
        "test_macro_recall": round(
            float(recall_score(y_test, test_preds, average="macro", zero_division=0)), 4
        ),
        "test_macro_f1": round(
            float(f1_score(y_test, test_preds, average="macro", zero_division=0)), 4
        ),
        "test_infer_ms_per_ticket": round(test_infer_ms, 3),
        "per_class_report": classification_report(y_test, test_preds, zero_division=0, output_dict=True),
        "per_class_text": classification_report(y_test, test_preds, zero_division=0),
    }

    cm_test_path = output_dir / f"{task}_test_confusion_matrix.png"
    _save_confusion_matrix(
        y_test,
        test_preds,
        labels,
        f"FINAL TEST Confusion Matrix: {task.title()} ({winner.model_family})",
        cm_test_path,
    )

    with mlflow.start_run(run_name=f"{task}_final_test_{winner.model_family}"):
        mlflow.log_params({"task": task, "selected_model": winner.model_family, "split": "test", **winner.best_params})
        mlflow.log_metrics(
            {
                "test_accuracy": test_metrics["test_accuracy"],
                "test_macro_precision": test_metrics["test_macro_precision"],
                "test_macro_recall": test_metrics["test_macro_recall"],
                "test_macro_f1": test_metrics["test_macro_f1"],
                "test_infer_ms_per_ticket": test_metrics["test_infer_ms_per_ticket"],
            }
        )
        mlflow.log_artifact(str(cm_test_path))

    return all_family_runs, winner, test_metrics


def _write_model_card(
    path: Path,
    *,
    dataset_rows: int,
    split_counts: tuple[int, int, int],
    runs: list[ModelRunResult],
    cat_test: dict[str, Any],
    pri_test: dict[str, Any],
) -> None:
    lines = [
        "# Ticket Classifier Model Card (`v1`)",
        "",
        "## Overview",
        "- **Models:** Separate TF-IDF (word 1-2 + char_wb 3-5) pipelines for `category` (8 classes) and `priority` (4 classes).",
        f"- **Dataset:** {dataset_rows} synthetic labelled tickets (`data/ticket_dataset/tickets.csv`, fixed seed `42`, ~4% label noise).",
        f"- **Splits:** Train `{split_counts[0]}` / Validation `{split_counts[1]}` / Test `{split_counts[2]}` (stratified 70/15/15, zero text leakage).",
        "",
        "## Validation Comparison (Model Selection by Macro F1)",
        "| Task | Model | CV Macro F1 | Val Acc | Val Macro F1 | Train (s) | Infer (ms/ticket) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| {r.task} | {r.model_family} | {r.cv_macro_f1:.4f} | {r.val_accuracy:.4f} | "
            f"{r.val_macro_f1:.4f} | {r.train_seconds:.3f} | {r.infer_ms_per_ticket:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Held-Out Test Evaluation (Run Once on Selected Winners)",
            f"- **Category Winner:** `{cat_test['selected_model']}` — Accuracy `{cat_test['test_accuracy']:.4f}`, Macro Precision `{cat_test['test_macro_precision']:.4f}`, Macro Recall `{cat_test['test_macro_recall']:.4f}`, **Macro F1 `{cat_test['test_macro_f1']:.4f}`**",
            f"- **Priority Winner:** `{pri_test['selected_model']}` — Accuracy `{pri_test['test_accuracy']:.4f}`, Macro Precision `{pri_test['test_macro_precision']:.4f}`, Macro Recall `{pri_test['test_macro_recall']:.4f}`, **Macro F1 `{pri_test['test_macro_f1']:.4f}`**",
            "",
            "## Fallback & Safety Policy",
            "- If `min(category_confidence, priority_confidence) < CLASSIFIER_CONFIDENCE_THRESHOLD`, `needs_human_review=True` and the ticket routes to `CLASSIFIER_TRIAGE_TEAM` (`service_desk_triage`).",
            "",
            "## Limitations",
            "- Trained strictly on synthetic data; real-world ITSM tickets will have unseen slang, multi-issue threads, and domain drift requiring periodic retraining and human-in-the-loop review.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run full Phase 8 training, MLflow tracking, charts, and artifact export."""
    exp_dir = Path(__file__).resolve().parent
    dataset_path = REPO_ROOT / "data" / "ticket_dataset" / "tickets.csv"
    if not dataset_path.exists():
        generate_ticket_dataset(dataset_path)

    mlruns_dir = REPO_ROOT / "mlflow" / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    mlflow.set_experiment("ticket_classification_phase8")

    train_d, val_d, test_d = load_and_split_dataset(dataset_path, seed=42)
    total_rows = len(train_d["text"]) + len(val_d["text"]) + len(test_d["text"])
    print(
        f"Dataset: {total_rows} rows | Train={len(train_d['text'])} Val={len(val_d['text'])} Test={len(test_d['text'])}"
    )

    cat_runs, cat_winner, cat_test = train_and_evaluate_task(
        task="category",
        train_data=train_d,
        val_data=val_d,
        test_data=test_d,
        output_dir=exp_dir,
    )
    pri_runs, pri_winner, pri_test = train_and_evaluate_task(
        task="priority",
        train_data=train_d,
        val_data=val_d,
        test_data=test_d,
        output_dir=exp_dir,
    )

    all_runs = cat_runs + pri_runs

    # Save comparison CSV and chart
    csv_out = exp_dir / "classification_results.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "task",
                "model_family",
                "cv_macro_f1",
                "val_accuracy",
                "val_macro_precision",
                "val_macro_recall",
                "val_macro_f1",
                "train_seconds",
                "infer_ms_per_ticket",
                "best_params",
            ]
        )
        for r in all_runs:
            writer.writerow(
                [
                    r.task,
                    r.model_family,
                    r.cv_macro_f1,
                    r.val_accuracy,
                    r.val_macro_precision,
                    r.val_macro_recall,
                    r.val_macro_f1,
                    r.train_seconds,
                    r.infer_ms_per_ticket,
                    json.dumps(r.best_params),
                ]
            )

    chart_out = exp_dir / "classification_comparison.png"
    _save_comparison_chart(all_runs, chart_out)

    # Save versioned artifacts & model card
    artifacts_dir = BACKEND_DIR / "ml_artifacts" / "ticket_classifier" / "v1"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(cat_winner.pipeline, artifacts_dir / "category_model.joblib")
    joblib.dump(pri_winner.pipeline, artifacts_dir / "priority_model.joblib")

    metadata = {
        "model_version": "v1",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": total_rows,
        "splits": {
            "train": len(train_d["text"]),
            "val": len(val_d["text"]),
            "test": len(test_d["text"]),
        },
        "category_to_team": CATEGORY_TO_TEAM,
        "category_model": {
            "algorithm": cat_winner.model_family,
            "params": cat_winner.best_params,
            "val_macro_f1": cat_winner.val_macro_f1,
            "test_macro_f1": cat_test["test_macro_f1"],
            "test_accuracy": cat_test["test_accuracy"],
        },
        "priority_model": {
            "algorithm": pri_winner.model_family,
            "params": pri_winner.best_params,
            "val_macro_f1": pri_winner.val_macro_f1,
            "test_macro_f1": pri_test["test_macro_f1"],
            "test_accuracy": pri_test["test_accuracy"],
        },
    }
    (artifacts_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    _write_model_card(
        artifacts_dir / "model_card.md",
        dataset_rows=total_rows,
        split_counts=(len(train_d["text"]), len(val_d["text"]), len(test_d["text"])),
        runs=all_runs,
        cat_test=cat_test,
        pri_test=pri_test,
    )

    print("\n=== VALIDATION MODEL COMPARISON ===")
    print("| Task | Model | CV Macro F1 | Val Acc | Val Macro Prec | Val Macro Rec | Val Macro F1 | Train (s) | Infer (ms) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in all_runs:
        print(
            f"| {r.task} | {r.model_family} | {r.cv_macro_f1:.4f} | {r.val_accuracy:.4f} | "
            f"{r.val_macro_precision:.4f} | {r.val_macro_recall:.4f} | {r.val_macro_f1:.4f} | "
            f"{r.train_seconds:.3f} | {r.infer_ms_per_ticket:.3f} |"
        )

    print("\n=== HELD-OUT TEST REPORT (CATEGORY WINNER) ===")
    print(f"Winner: {cat_test['selected_model']} | Macro F1={cat_test['test_macro_f1']:.4f} | Acc={cat_test['test_accuracy']:.4f}")
    print(cat_test["per_class_text"])

    print("\n=== HELD-OUT TEST REPORT (PRIORITY WINNER) ===")
    print(f"Winner: {pri_test['selected_model']} | Macro F1={pri_test['test_macro_f1']:.4f} | Acc={pri_test['test_accuracy']:.4f}")
    print(pri_test["per_class_text"])


if __name__ == "__main__":
    main()
