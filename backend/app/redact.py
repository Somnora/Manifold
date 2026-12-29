"""Takes secrets out of a text: the datasets made from agent sessions (Phase 123), the
errors of jobs (Phase 405) and what a viewer reads (Phase 413). It knows the forms
below, so a text that went through it can still hold a secret of another form."""

from __future__ import annotations

import os
import re
from typing import Any, Sequence

GONE = "[REDACTED]"

# Our own ones from .env. Their values are looked for word for word, whatever they look
# like.
OWN_SECRETS = (
    "MANIFOLD_API_TOKEN",
    "MANIFOLD_PROXY_KEY",
    "HF_TOKEN",
    "LAMBDA_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "SHADEFORM_API_KEY",
    "S3_ACCESS_KEY_ID",
    "S3_SECRET_ACCESS_KEY",
    "TAILSCALE_AUTHKEY",
)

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
# Tokens of a text, not of a login: a tokenizer's own, and the next one of an answer.
_NAME = (r"\b(?!(?:bos|eos|unk|sep|pad|cls|mask|special|stop|next)_token\b)"
         rf"\w*{_NAMES}")

# A quote, also as it stands in JSON text, in a JSON text within that, and so on.
_QUOTE = r"\\{0,9}['\"]"
# One character of a secret. The backslashes before a quote belong to the quote:
# without them the JSON text around it would not be valid any more.
_PART = r"(?:[^\s'\",;\\]|\\(?!\\{0,8}['\"]))"

# What stands where a secret would and only says where it is, or that one belongs
# there. Without these two, `token = os.environ["HF_TOKEN"]` lost its middle, and a
# model that learns from such rows writes it like that. Doubt counts as a secret.
_PLACE = "(?:" + "|".join((
    r"\$(?-i:[A-Z_][A-Z0-9_]*|[a-z_]+)", r"\$env:\w+", r"%\w+%",        # $HF_TOKEN
    r"\$\{\w+(?::?[-?+=])?\}", r"\$?\{\{?[\w. ]+\}\}?",               # ${HF_TOKEN}, {token}
    r"\{env:\w+\}", r"\$\([^()\n]{0,300}\)",                         # $(cat file)
    r"<[^<>\n]{1,60}>", r"\[[A-Z_]{2,12}\]",                          # <your key>, [MASK]
    r"(?-i:your[-_][a-z_-]+|YOUR[-_][A-Z_-]+|not[-_]needed|unused)",
)) + ")"
_IDENT = r"[A-Za-z_]\w*"
_PATH = rf"(?:{_IDENT}\.)*{_IDENT}"
_ARGS = r"[^()\n]"            # what stands in the brackets of a call, with calls in it
for _ in range(3):
    _ARGS = rf"(?:[^()\n]|\({_ARGS}{{0,99}}\))"
_CODE = r"\(?(?:" + "|".join((
    # get_token(), os.environ["HF_TOKEN"], os.getenv( at the end of a line
    rf"{_PATH}\({_ARGS}{{0,300}}\)", rf"{_PATH}\[(?:{_QUOTE})?[\w.-]{{1,99}}(?:{_QUOTE})?\]",
    rf"(?:{_IDENT}\.)+{_IDENT}\((?=\s*(?:\\n|\n|$))",
    # settings.api_key, args.key, api_key=api_key
    rf"(?:{_IDENT}\.)+\w*{_NAMES}",
    rf"(?:self|this|args|config|cfg|settings|options|request|response|process\.env)(?:\.{_IDENT})+",
    r"(?-i:(?:[a-z]+_){0,3}(?:token|api_key))", r"none|null|true|false",
    r"(?-i:password|passwd|(?:client_)?secret|(?:secret|access|private)_key)",
)) + rf")(?:\.{_IDENT}\({_ARGS}{{0,99}}\)|\[[\w:-]{{1,20}}\])*"
# Where the value has to end then: a password can begin like one of them ($O(hXyG?).
_END = r"[)\]}]*(?:[\s'\",`]|\\+[nrt'\"]|[;:.&|](?=\s|\\|$)|&(?=\w+=)|$)"
_NO_PLACE = rf"(?!{_PLACE}{_END})"
_NO_CODE = rf"(?!{_CODE}{_END})"      # never between quotes: there it is a text

# What stands in front of a secret (1), the secret (2) and what follows it (3).
_AFTER_A_NAME = tuple(re.compile(pattern, re.I) for pattern in (
    r"(\bBearer\s+)(?!(?:authentication|authorization|credentials)\b(?![.~+/=-]))"
    r"([\w.~+/=-]{8,})()",
    rf"(\bAuthorization(?:{_QUOTE})?\s*[:=]\s*(?:{_QUOTE})?(?:Basic|Token)\s+)([\w.~+/=:-]{{6,}})()",
    # https://name:password@host, and https://token@host
    rf"(://[^\s/:@'\"\\]{{0,200}}:)(?!{_PLACE}@)([^\s/@'\"\\]+)(@)",
    rf"(://)(?!{_PLACE}@)([^\s/:@'\"\\]{{20,}})(@)",
    # the signature in an address that whoever has it may open
    r"([?&](?:X-(?:Amz|Goog)-(?:Signature|Credential|Security-Token)|Signature|sig)=)"
    r"([^\s&'\"\\]{6,})()",
    # HF_TOKEN=..., "api_key": "...", --auth-key ...
    rf"({_NAME}\s*=\s*{_NO_CODE}(?:{_QUOTE})?){_NO_PLACE}({_PART}{{6,}})()",
    rf"({_NAME}(?:{_QUOTE})?\s*:\s*{_QUOTE}){_NO_PLACE}({_PART}{{6,}})({_QUOTE})",
    rf"(--(?:\w+-){{0,4}}{_NAMES}[ =](?:{_QUOTE})?){_NO_PLACE}({_PART}{{6,}})()",
))
_NAMES_ONE = re.compile(_NAME, re.I)
_ONLY_A_PLACE = re.compile(_PLACE, re.I)


def is_secret(name: str, value: str) -> bool:
    """Whether the value under this name is one, whatever it looks like."""
    return (len(value) >= 6 and _NAMES_ONE.fullmatch(name) is not None
            and _ONLY_A_PLACE.fullmatch(value) is None)


def without_known_keys(text: str) -> str:
    """The text without what is a key by its own form. For a record that is kept
    for ever and has to say what was done: nothing in it is taken out on a guess."""
    return _KEYS.sub(GONE, text)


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


def live_env_secrets() -> tuple[str, ...]:
    vals: list[str] = []
    for k in OWN_SECRETS:
        v = os.environ.get(k, "").strip()
        if len(v) >= 8:
            vals.append(v)
    return tuple(vals)


def redact_value(
    value: Any, *, extra_secrets: Sequence[str] = ()
) -> tuple[Any, int]:
    """Recursively redact every string inside a JSON-serializable structure."""
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, list):
        total = 0
        out = []
        for item in value:
            c, n = redact_value(item, extra_secrets=extra_secrets)
            out.append(c)
            total += n
        return out, total
    if isinstance(value, dict):
        total = 0
        out_d = {}
        for k, v in value.items():
            ck, nk = redact_secrets(str(k), extra_secrets=extra_secrets)
            cv, nv = redact_value(v, extra_secrets=extra_secrets)
            if isinstance(v, str) and not nv and is_secret(str(k), v):
                cv, nv = GONE, 1
            out_d[ck] = cv
            total += nk + nv
        return out_d, total
    return value, 0
