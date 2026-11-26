import hashlib
import re

# regex patterns for common api keys, bearer tokens, and env secrets
SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\blsv2_[A-Za-z0-9\-_]{16,}\b"), "[REDACTED_LANGSMITH_KEY]"),
    (re.compile(r"\btvly-[A-Za-z0-9\-_]{16,}\b"), "[REDACTED_TAVILY_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (
        re.compile(r"(?i)(api_key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}['\"]?"),
        r"\1=[REDACTED]",
    ),
]


def redact_text(text: str | None) -> str | None:
    # strip sensitive credentials from trace payloads before storage
    if text is None:
        return None
    sanitized = text
    for pattern, replacement in SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def hash_payload(text: str | None) -> str | None:
    # compute deterministic sha256 digest for duplicate-call detection without exposing raw text
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()