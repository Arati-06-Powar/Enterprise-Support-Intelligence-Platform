"""STUB rule-based ticket classifier for Phase 7 only (replaced by scikit-learn ML in Phase 8)."""

import re

from app.ml.interface import TicketClassifierInterface, TicketPrediction

_CATEGORY_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("access_identity", "iam_security", ("password", "mfa", "2fa", "login", "locked", "access", "permission", "sso")),
    ("network_vpn", "network_ops", ("wifi", "wi-fi", "vpn", "corpnet", "network", "dns", "certificate", "internet")),
    ("hardware_equipment", "workplace_it", ("laptop", "monitor", "keyboard", "chair", "headset", "dock", "hardware")),
    ("hr_policy", "hr_operations", ("wfh", "remote", "stipend", "leave", "payroll", "hr", "onboarding")),
    ("software_app", "app_support", ("install", "license", "slack", "email", "outlook", "crash", "error")),
)

_HIGH_PRIORITY_KEYWORDS = ("urgent", "outage", "locked out", "cannot login", "blocked", "critical", "down")
_LOW_PRIORITY_KEYWORDS = ("question", "request", "stipend", "when convenient", "minor")


def _contains_keyword(text: str, keyword: str) -> bool:
    return bool(re.search(rf"\b{re.escape(keyword)}\b", text))


class StubTicketClassifier(TicketClassifierInterface):
    """STUB ONLY: simple keyword classifier used until Phase 8 trains real ML models."""

    def predict(self, text: str) -> TicketPrediction:
        """Classify ticket category, priority, and team using deterministic keyword rules."""
        lowered = text.lower()

        category = "general_it"
        team = "service_desk"
        confidence = 0.45

        for cat, mapped_team, keywords in _CATEGORY_RULES:
            if any(_contains_keyword(lowered, kw) for kw in keywords):
                category = cat
                team = mapped_team
                confidence = 0.78
                break

        if any(_contains_keyword(lowered, kw) for kw in _HIGH_PRIORITY_KEYWORDS):
            priority = "high"
        elif any(_contains_keyword(lowered, kw) for kw in _LOW_PRIORITY_KEYWORDS):
            priority = "low"
        else:
            priority = "medium"

        return TicketPrediction(
            category=category,
            priority=priority,
            assigned_team=team,
            confidence=confidence,
            needs_human_review=confidence < 0.6,
            classifier_source="stub_keyword_v1",
        )


def get_ticket_classifier(settings=None) -> TicketClassifierInterface:
    """Return the configured ticket classifier ('ml' default or 'stub' fallback)."""
    from app.config import get_settings

    cfg = settings or get_settings()
    backend = cfg.classifier_backend.strip().lower()
    if backend == "stub":
        return StubTicketClassifier()
    if backend == "ml":
        from app.ml.ml_classifier import MLTicketClassifier

        return MLTicketClassifier(settings=cfg)
    raise ValueError(f"Unsupported CLASSIFIER_BACKEND '{cfg.classifier_backend}'")
