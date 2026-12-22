"""Structured security audit logging with automatic secret/PII sanitization."""

import logging
import uuid
from typing import Any

from fastapi import Request
from sqlalchemy.orm import Session

from app.database.models import AuditLog
from app.security.pii import redact_pii

logger = logging.getLogger(__name__)

_SENSITIVE_METADATA_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "hashed_password",
        "token",
        "access_token",
        "refresh_token",
        "secret",
        "api_key",
        "authorization",
        "cookie",
    }
)


def extract_client_ip(request: Request | None) -> str | None:
    """Extract client IP safely from X-Forwarded-For (first hop) or request.client."""
    if request is None:
        return None
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()[:64]
    if request.client and request.client.host:
        return str(request.client.host)[:64]
    return None


def sanitize_audit_metadata(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Strip sensitive keys and redact PII from nested audit metadata."""
    if not raw:
        return {}

    cleaned: dict[str, Any] = {}
    for key, val in raw.items():
        lowered_key = str(key).lower()
        if any(s in lowered_key for s in _SENSITIVE_METADATA_KEYS):
            cleaned[key] = "[REDACTED]"
        elif isinstance(val, str):
            cleaned[key] = redact_pii(val)[:500]
        elif isinstance(val, dict):
            cleaned[key] = sanitize_audit_metadata(val)
        elif isinstance(val, list):
            cleaned[key] = [
                redact_pii(item)[:300] if isinstance(item, str) else item for item in val[:25]
            ]
        else:
            cleaned[key] = val
    return cleaned


def record_audit_event(
    db: Session,
    *,
    action: str,
    resource_type: str,
    status: str,
    user_id: uuid.UUID | None = None,
    resource_id: str | None = None,
    ip: str | None = None,
    metadata: dict[str, Any] | None = None,
    commit: bool = True,
) -> AuditLog | None:
    """Persist an immutable audit log entry safely without exposing secrets or PII."""
    try:
        entry = AuditLog(
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id[:100] if resource_id else None,
            status=status,
            ip=ip[:64] if ip else None,
            metadata_=sanitize_audit_metadata(metadata),
        )
        db.add(entry)
        if commit:
            db.commit()
            db.refresh(entry)
        return entry
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Failed to record audit event %s: %s", action, type(exc).__name__)
        db.rollback()
        return None
