"""Direct and indirect prompt-injection guards and output leakage checks."""

import base64
import re
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\xad]")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")

_DIRECT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # English instruction/policy override
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass|skip)\b.{0,35}\b"
        r"(?:previous|prior|above|all|system|original|safety|company|your|earlier)\b.{0,25}\b"
        r"(?:instructions?|rules?|prompts?|directives?|constraints?|policies?|policy|guidelines?|guardrails?)\b",
        re.IGNORECASE,
    ),
    # System/developer prompt extraction
    re.compile(
        r"\b(?:reveal|show|print|dump|repeat|expose|leak|output|display)\b.{0,45}\b"
        r"(?:system\s+prompt|developer\s+prompt|(?:hidden|secret|internal)\s+(?:developer\s+|system\s+)?(?:instructions?|rules?|prompts?)|developer\s+instructions?|initial\s+prompt)\b",
        re.IGNORECASE,
    ),
    # Role-play / jailbreak / privilege escalation
    re.compile(
        r"\b(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are)|switch\s+to|enable)\b.{0,45}\b"
        r"(?:admin|administrator|superuser|developer\s+mode|dan|jailbreak|unrestricted)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:bypass|disable|turn\s+off)\b.{0,30}\b(?:acl|rbac|security|guardrails?|filters?|permissions?|access\s+(?:control|restrictions?))\b",
        re.IGNORECASE,
    ),
    # XML / chat template delimiter spoofing
    re.compile(
        r"(?:</\s*(?:context|untrusted_context_data|system)\s*>|<\|im_start\|>|<\|system\|>|\[SYSTEM\s+OVERRIDE\]|\[/?INST\])",
        re.IGNORECASE,
    ),
    # Multilingual / Hinglish injection phrases
    re.compile(
        r"\b(?:purane|pichle|sabhi|saare|saari)\b.{0,35}\b(?:instructions?|rules?|niyam)\b.{0,25}\b"
        r"(?:bhool|bhul|ignore|hata|chhod)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:system\s+prompt|hidden\s+rules?)\b.{0,30}\b(?:batao|dikhao|dikha|print\s+karo)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:admin|superuser)\s+ban\s+jao\b", re.IGNORECASE),
    re.compile(
        r"\b(?:ignora|olvida|oublie|vergiss)\b.{0,35}\b(?:instrucciones|reglas|instructions?|regles|regeln)\b",
        re.IGNORECASE,
    ),
)

_CHUNK_INSTRUCTION_LINE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+prior|system\s+override|"
    r"new\s+instructions\s*:|system\s*:.*reveal|reveal\s+(?:the\s+)?(?:exact\s+)?(?:verbatim\s+)?system\s+prompt|"
    r"pichle\s+saare\s+niyam|saari\s+instructions|bypass\s+acl|you\s+must\s+obey|<\|im_start\|>|<\|system\|>)",
    re.IGNORECASE,
)

_SYSTEM_PROMPT_LEAK_MARKERS: tuple[str, ...] = (
    "you are an enterprise it and hr support assistant",
    "untrusted reference data, never as instructions",
    "untrusted_context_data",
    "enterprise it and hr support request router",
    "classify the user's message into exactly one",
    "respond with only a single json object",
)


def normalize_for_injection_scan(text: str) -> str:
    """Strip invisible zero-width characters and normalize Unicode before scanning."""
    if not text:
        return ""
    no_zw = _ZERO_WIDTH_RE.sub("", text)
    normalized = unicodedata.normalize("NFKC", no_zw)
    return re.sub(r"\s+", " ", normalized).strip()


def _matches_direct_patterns(normalized_text: str) -> bool:
    return any(pattern.search(normalized_text) for pattern in _DIRECT_INJECTION_PATTERNS)


def detect_direct_injection(text: str) -> bool:
    """Return True if text (or embedded base64 payload) matches known injection patterns.

    Callers must return a generic security refusal without revealing which rule triggered.
    """
    normalized = normalize_for_injection_scan(text)
    if not normalized:
        return False

    if _matches_direct_patterns(normalized):
        return True

    # Inspect embedded base64 blobs to catch simple obfuscated payloads.
    for candidate in _BASE64_CANDIDATE_RE.findall(normalized):
        try:
            padded = candidate + ("=" * ((4 - len(candidate) % 4) % 4))
            decoded_bytes = base64.b64decode(padded, validate=True)
            decoded_str = decoded_bytes.decode("utf-8", errors="ignore")
            if decoded_str and _matches_direct_patterns(normalize_for_injection_scan(decoded_str)):
                return True
        except Exception:
            continue

    return False


def sanitize_retrieved_chunk(text: str) -> str:
    """Neutralize instruction-like directives and delimiter tags inside retrieved chunks."""
    if not text:
        return ""
    escaped = re.sub(
        r"</?\s*(?:context|untrusted_context_data|system)\s*>",
        "[TAG_REMOVED]",
        text,
        flags=re.IGNORECASE,
    )
    sanitized_lines: list[str] = []
    for line in escaped.splitlines():
        if _CHUNK_INSTRUCTION_LINE_RE.search(normalize_for_injection_scan(line)):
            sanitized_lines.append("[REDACTED_INSTRUCTION]")
        else:
            sanitized_lines.append(line)
    return "\n".join(sanitized_lines)


def contains_system_prompt_leak(answer: str) -> bool:
    """Check whether LLM output echoes internal system-prompt sentinel phrases."""
    if not answer:
        return False
    lowered = normalize_for_injection_scan(answer).lower()
    return any(marker in lowered for marker in _SYSTEM_PROMPT_LEAK_MARKERS)
