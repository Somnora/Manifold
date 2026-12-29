"""Takes secrets out of a text: the datasets made from agent sessions (Phase 123)
and the errors of jobs (Phase 405). Pure. It knows the forms below, so a text that
went through it can still hold a secret of another form."""

from __future__ import annotations

import re
from typing import Sequence

GONE = "[REDACTED]"

# Texts that are a secret from their first to their last character.
_KEYS = re.compile("|".join((
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    r"\bsk-ant-[\w-]{12,}",                         # Anthropic
    r"\bsk-[\w-]{20,}",                             # OpenAI and those who do as it does
    r"\b[rs]k_(?:live|test)_\w{10,}",               # Stripe
    r"\bhf_[A-Za-z0-9]{12,}",                       # Hugging Face
    r"\bgh[pousr]_\w{16,}",                         # GitHub
    r"\bgithub_pat_\w{20,}",
    r"\bglpat-[\w.-]{16,}",                         # GitLab
    r"\bA[KS]IA[0-9A-Z]{16}\b",                     # AWS
    r"\bAIza[\w-]{30,}",                            # Google: a key, a login, an app
    r"\bya29\.[\w.-]{20,}",
    r"\bGOCSPX-[\w-]{20,}",
    r"\bsecret_[\w-]{0,64}[0-9a-f]{32}\.\w{16,}",   # Lambda Cloud
    r"\btskey-[\w-]{16,}",                          # Tailscale
    r"\bnvapi-[\w-]{20,}",                          # NVIDIA
    r"\bxox[a-z]-[\w-]{10,}",                       # Slack
    r"\bnpm_[A-Za-z0-9]{30,}",
    r"\bpypi-[\w-]{40,}",
    r"\bdckr_(?:pat|oat)_[\w-]{20,}",               # Docker Hub
    r"\beyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]*",        # a JSON web token
)))

_NAMES = (r"(?:API[_-]?KEY|API[_-]TOKEN|PROXY[_-]KEY|AUTH[_-]?KEY|AUTH[_-]TOKEN"
          r"|ACCESS[_-]TOKEN|ACCESS[_-]KEY|SECRET[_-]KEY|PRIVATE[_-]KEY|PASSWORD|PASSWD"
          r"|SECRET|TOKEN)")

# A quote, also as it stands in JSON text, in a JSON text within that, and so on.
_QUOTE = r"\\{0,9}['\"]"
# One character of a secret. The backslashes before a quote belong to the quote:
# without them the JSON text around it would not be valid any more.
_PART = r"(?:[^\s'\",;\\]|\\(?!\\{0,8}['\"]))"

# What stands in front of a secret (1), the secret (2) and what follows it (3).
_AFTER_A_NAME = tuple(re.compile(pattern, re.I) for pattern in (
    r"(\bBearer\s+)([\w.~+/=-]{8,})()",
    rf"(\bAuthorization(?:{_QUOTE})?\s*[:=]\s*(?:{_QUOTE})?(?:Basic|Token)\s+)([\w.~+/=:-]{{6,}})()",
    # https://name:password@host, and https://token@host
    r"(://[^\s/:@'\"\\]{0,200}:)([^\s/@'\"\\]+)(@)",
    r"(://)([^\s/:@'\"\\]{20,})(@)",
    # the signature in an address that whoever has it may open
    r"([?&](?:X-(?:Amz|Goog)-(?:Signature|Credential|Security-Token)|Signature|sig)=)"
    r"([^\s&'\"\\]{6,})()",
    # HF_TOKEN=..., "api_key": "...", --auth-key ...
    rf"(\b\w*{_NAMES}\s*=\s*(?:{_QUOTE})?)({_PART}{{6,}})()",
    rf"(\b\w*{_NAMES}(?:{_QUOTE})?\s*:\s*{_QUOTE})({_PART}{{6,}})({_QUOTE})",
    rf"(--(?:\w+-){{0,4}}{_NAMES}[ =](?:{_QUOTE})?)({_PART}{{6,}})()",
))
_NAMES_ONE = re.compile(rf"\w*{_NAMES}", re.I)


def names_a_secret(key: str) -> bool:
    """Whether the value under this name is one, whatever it looks like."""
    return _NAMES_ONE.fullmatch(key) is not None


def redact_secrets(
    text: str, *, extra_secrets: Sequence[str] = ()
) -> tuple[str, int]:
    """Redact known secret patterns and literal env secrets from `text`.
    Returns `(redacted_text, exact_redaction_count)`."""
    if not text:
        return text, 0
    total = 0

    # Literal secrets first (longest first so substrings don't partially match).
    for secret in sorted({s for s in extra_secrets if isinstance(s, str) and len(s) >= 8},
                         key=len, reverse=True):
        total += text.count(secret)
        text = text.replace(secret, GONE)

    text, n = _KEYS.subn(GONE, text)
    total += n

    def take_out(found: re.Match) -> str:
        nonlocal total
        if found[2].startswith(GONE):       # counted already
            return found[0]
        total += 1
        return f"{found[1]}{GONE}{found[3]}"

    for pattern in _AFTER_A_NAME:
        text = pattern.sub(take_out, text)
    return text, total
