"""Stable interface for ticket classification (implemented as stub in Phase 7, ML in Phase 8)."""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class TicketPrediction(BaseModel):
    """Structured ticket prediction returned by stub or ML classifiers."""

    category: str
    priority: str
    assigned_team: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_human_review: bool
    classifier_source: str
    model_version: str | None = None


class TicketClassifierInterface(ABC):
    """Contract allowing Phase 8 ML models to replace the Phase 7 stub seamlessly."""

    @abstractmethod
    def predict(self, text: str) -> TicketPrediction:
        """Predict category, priority, team, and confidence from ticket text."""
