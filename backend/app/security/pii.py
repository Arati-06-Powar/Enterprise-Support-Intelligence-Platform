"""PII and secret redaction utilities with typed placeholders and low false positives."""

import re

# 1. Secret / token / credential patterns
_BEARER_JWT_RE = re.compile(
    r"\bBearer\s+[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\b", re.IGNORECASE
)
_RAW_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}\.[A-Za-z0-9\-_]{10,}\b")
_API_TOKEN_RE = re.compile(r"\b(?:gsk_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
_KV_SECRET_RE = re.compile(
    r"(\b(?:password|passwd|pwd|passcode|api_key|apikey|secret|token)\s*[:=]\s*[\"']?)([^\s\"';,]{4,})([\"']?)",
    re.IGNORECASE,
)

# 2. Email
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

# 3. Payment card-like (13-19 digits with optional dashes/spaces, avoiding UUIDs/short IDs)
_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(?:\d{4}[\-\s]\d{4}[\-\s]\d{4}[\-\s]\d{1,7}|\d{13,19})(?![A-Za-z0-9\-])"
)

# 4. Aadhaar-like 12-digit numbers (spaced/dashed 4-4-4 or contiguous 12 digits)
_AADHAAR_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(?:\d{4}[\s\-]\d{4}[\s\-]\d{4}|\d{12})(?![A-Za-z0-9\-])"
)

# 5. Indian PAN (5 uppercase letters + 4 digits + 1 uppercase letter)
_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}[0-9]{4}[A-Z](?![A-Za-z0-9])")

# 6. Phone numbers (Indian +91/10-digit [6-9]xxxxxxxxx, or separated intl/US formats)
_INDIAN_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(?:\+91[\s\-]?|0)?[6-9]\d{4}[\s\-]?\d{5}(?![A-Za-z0-9\-])"
)
_INTL_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9\-])(?:\+\d{1,3}[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?![A-Za-z0-9\-])"
)


def redact_pii_with_stats(text: str) -> tuple[str, dict[str, int]]:
    """Replace PII and credentials with typed placeholders and return hit counts."""
    if not text:
        return text, {}

    counts: dict[str, int] = {}

    def _sub(pattern: re.Pattern[str], repl: str, key: str, current: str) -> str:
        updated, n = pattern.subn(repl, current)
        if n:
            counts[key] = counts.get(key, 0) + n
        return updated

    out = text
    out = _sub(_BEARER_JWT_RE, "Bearer [SECRET]", "secret", out)
    out = _sub(_RAW_JWT_RE, "[SECRET]", "secret", out)
    out = _sub(_API_TOKEN_RE, "[SECRET]", "secret", out)
    out, n_kv = _KV_SECRET_RE.subn(r"\1[SECRET]\3", out)
    if n_kv:
        counts["secret"] = counts.get("secret", 0) + n_kv

    out = _sub(_EMAIL_RE, "[EMAIL]", "email", out)
    out = _sub(_CARD_RE, "[CARD]", "card", out)
    out = _sub(_AADHAAR_RE, "[AADHAAR]", "aadhaar", out)
    out = _sub(_PAN_RE, "[PAN]", "pan", out)
    out = _sub(_INDIAN_PHONE_RE, "[PHONE]", "phone", out)
    out = _sub(_INTL_PHONE_RE, "[PHONE]", "phone", out)

    return out, counts


def redact_pii(text: str) -> str:
    """Redact PII and secret patterns from text using typed placeholders."""
    redacted, _ = redact_pii_with_stats(text)
    return redacted
