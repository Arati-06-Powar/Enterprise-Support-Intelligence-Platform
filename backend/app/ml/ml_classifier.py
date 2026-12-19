"""Scikit-learn/XGBoost ML ticket classifier loaded from versioned joblib artifacts."""

import json
import threading
from pathlib import Path
from typing import Any

import joblib

from app.config import Settings, get_settings
from app.ml.interface import TicketClassifierInterface, TicketPrediction
from app.ml.preprocessing import CATEGORY_TO_TEAM

_ARTIFACT_LOCK = threading.Lock()
_ARTIFACT_CACHE: dict[str, tuple[Any, Any, dict[str, Any]]] = {}


def resolve_artifacts_dir(configured_path: str) -> Path:
    """Resolve relative artifact path cleanly from backend/ or repository root."""
    candidate = Path(configured_path)
    if candidate.is_absolute():
        return candidate
    backend_root = Path(__file__).resolve().parents[2]
    in_backend = backend_root / candidate
    if in_backend.exists():
        return in_backend
    repo_root = backend_root.parent
    in_repo = repo_root / candidate
    if in_repo.exists():
        return in_repo
    return in_backend


def _load_artifacts(artifacts_dir: Path) -> tuple[Any, Any, dict[str, Any]]:
    key = str(artifacts_dir.resolve())
    with _ARTIFACT_LOCK:
        if key not in _ARTIFACT_CACHE:
            cat_path = artifacts_dir / "category_model.joblib"
            pri_path = artifacts_dir / "priority_model.joblib"
            meta_path = artifacts_dir / "metadata.json"
            if not cat_path.exists() or not pri_path.exists():
                raise FileNotFoundError(
                    f"Trained ticket model artifacts not found in {artifacts_dir}. "
                    "Run experiments/classification/train_ticket_models.py first."
                )
            cat_model = joblib.load(cat_path)
            pri_model = joblib.load(pri_path)
            metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            _ARTIFACT_CACHE[key] = (cat_model, pri_model, metadata)
        return _ARTIFACT_CACHE[key]


def clear_ml_artifact_cache() -> None:
    """Clear cached joblib pipelines (used in tests)."""
    with _ARTIFACT_LOCK:
        _ARTIFACT_CACHE.clear()


class MLTicketClassifier(TicketClassifierInterface):
    """Production ticket classifier backed by trained TF-IDF + ML models."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        category_model: Any | None = None,
        priority_model: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if category_model is not None and priority_model is not None:
            self._cat_model = category_model
            self._pri_model = priority_model
            self._metadata = metadata or {"model_version": "test"}
        else:
            art_dir = resolve_artifacts_dir(self.settings.classifier_artifacts_dir)
            self._cat_model, self._pri_model, self._metadata = _load_artifacts(art_dir)

    def predict(self, text: str) -> TicketPrediction:
        """Predict category, priority, team, and confidence with threshold fallback."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Ticket text must not be empty.")

        cat_probs = self._cat_model.predict_proba([cleaned])[0]
        cat_idx = int(cat_probs.argmax())
        category = str(self._cat_model.classes_[cat_idx])
        cat_conf = float(cat_probs[cat_idx])

        pri_probs = self._pri_model.predict_proba([cleaned])[0]
        pri_idx = int(pri_probs.argmax())
        priority = str(self._pri_model.classes_[pri_idx])
        pri_conf = float(pri_probs[pri_idx])

        confidence = round(min(cat_conf, pri_conf), 4)
        needs_review = confidence < self.settings.classifier_confidence_threshold

        team_map = self._metadata.get("category_to_team") or CATEGORY_TO_TEAM
        assigned_team = (
            self.settings.classifier_triage_team
            if needs_review
            else str(team_map.get(category, self.settings.classifier_triage_team))
        )
        cat_algo = (self._metadata.get("category_model") or {}).get("algorithm", "ml")
        version = str(self._metadata.get("model_version") or "v1")

        return TicketPrediction(
            category=category,
            priority=priority,
            assigned_team=assigned_team,
            confidence=confidence,
            needs_human_review=needs_review,
            classifier_source=f"ml_{cat_algo}",
            model_version=version,
        )
