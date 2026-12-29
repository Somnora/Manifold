"""Takes secrets out of a text: the datasets made from agent sessions (Phase 123)
and the errors of jobs (Phase 405). Pure."""

from __future__ import annotations

import re
from typing import Sequence

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private keys
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    # Authorization / Bearer headers
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    # Anthropic / OpenAI / HuggingFace / GitHub / AWS prefixes
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # .env-style key=value assignments for secret-named variables
    re.compile(
        r"(?i)(\b[A-Z0-9_]*(?:API_KEY|API_TOKEN|PROXY_KEY|AUTH_TOKEN|ACCESS_TOKEN|"
        r"SECRET_KEY|PRIVATE_KEY|PASSWORD|SECRET|TOKEN)\s*=\s*['\"]?)"
        r"([^\s'\",;]{6,})(['\"]?)"
    ),
)


def redact_secrets(
    text: str, *, extra_secrets: Sequence[str] = ()
) -> tuple[str, int]:
    """Redact known secret patterns and literal env secrets from `text`.
    Returns `(redacted_text, exact_redaction_count)`."""
    if not text:
        return text, 0
    total = 0
    out = text

    # Literal secrets first (longest first so substrings don't partially match).
    literals = sorted(
        {s for s in extra_secrets if isinstance(s, str) and len(s) >= 8},
        key=len,
        reverse=True,
    )
    for secret in literals:
        count = out.count(secret)
        if count:
            out = out.replace(secret, "[REDACTED]")
            total += count

    # Pattern-based redaction.
    for idx, pat in enumerate(_SECRET_PATTERNS):
        if idx == 1:  # Bearer <token>
            out, n = pat.subn(r"\1[REDACTED]", out)
        elif idx == 7:  # ENV_VAR=value
            def _count_env(s: str) -> tuple[str, int]:
                hits = 0

                def _cb(m: re.Match) -> str:
                    nonlocal hits
                    if m.group(2) == "[REDACTED]":
                        return m.group(0)
                    hits += 1
                    return f"{m.group(1)}[REDACTED]{m.group(3)}"

                return pat.sub(_cb, s), hits

            out, n = _count_env(out)
        else:
            out, n = pat.subn("[REDACTED]", out)
        total += n
    return out, total
