"""What today's frontier APIs accept, and which of their models are gone. Pure.

Anthropic, OpenAI and Google all answer at an OpenAI-style address, and each
refuses something that another one wants (Phase 227; read in their own pages
in December 2026):

- Current Claude, GPT and Gemini models choose their own `temperature`. Claude
  answers a request that names one with an error 400.
- OpenAI's models want `max_completion_tokens` where everybody else reads
  `max_tokens`, and two of them take tools here only without thinking.
- Gemini signs its tool calls. A conversation that comes back without the
  signature is refused, so an agent would get one step far.

`fit_request` turns a request that is right for vLLM or Ollama into one that
these three take. scripts/check-frontier-models.py asks their pages every week
whether the models we start with are still offered.
"""

from __future__ import annotations

from datetime import date
from urllib.parse import urlsplit

ANTHROPIC = "api.anthropic.com"
OPENAI = "api.openai.com"
GOOGLE = "generativelanguage.googleapis.com"

# Models that Manifold itself wrote into config.yaml, which is written once
# and never again: the day their maker stops offering them, and the successor
# that the maker names.
RETIRED = {
    "claude-sonnet-4-5": (date(2026, 11, 30), "claude-sonnet-5-6"),
    "gemini-2.5-pro": (date(2026, 12, 1), "gemini-3.8-flash"),
    "gpt-4o": (date(2027, 1, 14), "gpt-6-luna"),
}

# The last ones that let the caller choose a temperature. A list of the old
# ones, because every new one has refused it.
_TAKES_TEMPERATURE = ("claude-opus-4-5", "claude-opus-4-6", "claude-sonnet-4-6",
                      "claude-haiku-4-5", "gpt-3.5", "gpt-4", "chatgpt-")
_SAMPLING = ("temperature", "top_p", "top_k")

# "Chat Completions supports function calling only with `reasoning_effort` set
# to `none`", says OpenAI's page of each. Others refuse tools altogether; the
# harness then writes its calls as text (`tools_unsupported`).
TOOLS_WITHOUT_THINKING = ("gpt-6-luna", "gpt-6-sol")

# The one Gemini left that does not sign.
_UNSIGNED = ("gemini-2.5-flash-lite",)
# Google's own word for a call that another model made, or that lost its
# signature on the way (a /v1 client does not send it back).
_NO_SIGNATURE = "skip_thought_signature_validator"

# What these models think counts as output. A limit that was meant for a short
# answer alone would be used up before the answer begins.
_ROOM_TO_THINK = 14336

# How much of a conversation an agent session keeps before it sums up, when
# its user names no number. Most of these models take a million tokens, all
# but the oldest GPTs at least 200,000. Not the million: every step sends the
# whole conversation and is paid for, and OpenAI charges more for all of it
# above 272,000.
_WORKING_WINDOW = 200_000
_SMALLER = ("gpt-3.5", "gpt-4", "chatgpt-")


def _host(base_url: str) -> str:
    return (urlsplit(base_url).hostname or "").lower()


def is_frontier(base_url: str) -> bool:
    return _host(base_url) in (ANTHROPIC, OPENAI, GOOGLE)


def model_of_today(model: str, today: date) -> str:
    """`model`, or its successor from the day on which it is gone."""
    gone, successor = RETIRED.get(model, (date.max, model))
    return successor if today >= gone else model


def limit_with_thinking(client: object, answer: int) -> int:
    """`max_tokens` for an answer of at most `answer` tokens from the model
    behind `client`."""
    room = _ROOM_TO_THINK if is_frontier(getattr(client, "base_url", "")) else 0
    return answer + room


def working_window(client: object, model: str) -> int | None:
    """The context window to work with for `model` behind `client`; None when
    this is none of the three, or an old model."""
    if not is_frontier(getattr(client, "base_url", "")) or model.startswith(_SMALLER):
        return None
    return _WORKING_WINDOW


def fit_request(base_url: str, payload: dict) -> dict:
    """The chat request as the API at `base_url` takes it. Unchanged for
    every address that is not one of the three."""
    if not is_frontier(base_url):
        return payload
    host = _host(base_url)
    model = str(payload.get("model") or "").removeprefix("models/")
    out = dict(payload)
    if not model.startswith(_TAKES_TEMPERATURE):
        for key in _SAMPLING:
            out.pop(key, None)
    if host == OPENAI:
        limit = out.pop("max_tokens", None)
        if limit is not None:
            out.setdefault("max_completion_tokens", limit)
        if out.get("tools") and model.startswith(TOOLS_WITHOUT_THINKING):
            out["reasoning_effort"] = "none"
    signs = host == GOOGLE and not model.startswith(_UNSIGNED)
    if isinstance(out.get("messages"), list):
        out["messages"] = [_with_signature(m) if signs else _without_extras(m)
                           for m in out["messages"]]
    return out


def _calls(message: object) -> list[dict]:
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    return [c for c in calls if isinstance(c, dict)] if isinstance(calls, list) else []


def _with_signature(message: dict) -> dict:
    """Only the first call of a reply is signed, and only it is looked at."""
    calls = _calls(message)
    if not calls:
        return message
    extra = calls[0].get("extra_content")
    google = extra.get("google") if isinstance(extra, dict) else None
    if isinstance(google, dict) and google.get("thought_signature"):
        return message
    first = {**calls[0], "extra_content": {
        "google": {"thought_signature": _NO_SIGNATURE}}}
    return {**message, "tool_calls": [first, *calls[1:]]}


def _without_extras(message: dict) -> dict:
    """Google's signature means nothing to the others, and OpenAI refuses a
    field that it does not know."""
    calls = _calls(message)
    if not any("extra_content" in call for call in calls):
        return message
    return {**message, "tool_calls": [
        {key: value for key, value in call.items() if key != "extra_content"}
        for call in calls]}
