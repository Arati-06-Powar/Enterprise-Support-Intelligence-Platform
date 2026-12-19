"""Shared ticket text preprocessing and canonical category/team/priority mappings."""

import re
import unicodedata

CATEGORY_TO_TEAM: dict[str, str] = {
    "network_vpn": "network_ops",
    "password_access": "iam_security",
    "hardware": "workplace_it",
    "software": "app_support",
    "email": "messaging_ops",
    "security_incident": "soc_security",
    "hr_request": "hr_operations",
    "other": "service_desk",
}

CATEGORIES: tuple[str, ...] = tuple(CATEGORY_TO_TEAM.keys())
PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "critical")


def clean_ticket_text(text: str) -> str:
    """Normalize Unicode, lowercase, and collapse redundant whitespace for TF-IDF."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()
