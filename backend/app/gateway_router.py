"""The /v1 gateway's router (Phase 116): which model server answers a
request, and what was learned from answering it.

One request, four questions:

    1. WHAT did the client ask for?   resolve()      (pure)
    2. WHICH replica serves it?       gateway_balance (pure) + cached /metrics
    3. DID it work, or who is next?   Gateway.chat_completion / chat_stream
    4. WHAT happened?                 RequestLog -> the proxy_requests table

Resolution order for the request's `model` (the long form is in
DECISIONS.md):

    1. an instance id            ("i-abc", or "i-abc:8001" for one port)
    2. a name a server answers to: its served ids as its own /v1/models
       lists them (base models AND LoRA adapters), or the model id Manifold
       registered it under
       (2b. an autowake alias, Phase 117: a name that may LAUNCH its
       pinned machine when nothing serves it. Decided by autowake.py,
       called from Gateway.plan; never by the pure resolve() below.)
    3. a configured alias        ("manifold/coder" -> an ordered list of
       targets; the first usable one answers, the next is the fallback)
    4. a local engine ref        ("local:ollama/qwen3:8b")
    5. the only model there is   (lenient: a single-model fleet answers to
       any name, which is what lets Claude Code's "claude-sonnet-5-6" land
       on your one local model. With two different names served, an unknown
       name is a 404, never a guess.)

Two rules that are easy to break and must not be:

    - A LoRA adapter keeps its name. When the request named an adapter, the
      adapter's name goes upstream (in the engine's own spelling), never
      the base model's. Before this phase every request was rewritten to
      the base model id, so an adapter could not be reached at all.
    - A paid frontier API is never a silent fallback. An "api:" target is
      usable only inside an alias whose config says allow_paid: true, and
      "api:<name>" cannot be requested directly.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import AsyncIterator, Callable, Mapping, Sequence

from .chat_templates import cure_for, name_empty_replies, one_system_first
from .circles import IN_THOUGHT, Circles
from .config import GatewaySettings
from .frontier import ROOM_TO_THINK
from .gateway_anthropic import (
    context_overflow_message,
    parse_context_overflow,
)
from .gateway_middleware import (ThinkSplitter, Usage, answer_only, estimate_tokens,
                                 sse_data)
from .gateway_balance import (
    Balance,
    ReplicaLoad,
    choose_replica,
    parse_prometheus_load,
)
from .local_runners import model_in, named_now, not_running
from .loras import (
    LoraError,
    confine_lora_path,
    engine_for_template,
    takes_loras,
    upstream_model_name,
    validate_lora_name,
)
from .model_client import (
    ModelClientError,
    engine_hint,
    served_models,
    upstream_error_message,
)

logger = logging.getLogger("manifold.gateway")

# ---------------------------------------------------------------------------
# what is being served
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Endpoint:
    """One model server on a connected instance, with what is known about
    it right now. served is its own /v1/models listing as (id, parent)
    pairs, or None when that is not known (still loading, not answering)."""
    instance_id: str
    port: int
    task_id: str
    model_id: str                  # what Manifold registered it under
    template: str | None = None
    # The bundled job that the template is, or is a copy of.
    original: str | None = None
    registered: bool = False
    since: str | None = None
    ready: bool = False
    error: str | None = None
    served: tuple[tuple[str, str | None], ...] | None = None
    # What the server itself says it is ("vllm" / "sglang"), when it says.
    engine_hint: str | None = None
    # It was asked, and it cannot chat (Phase 398). False: not known to be one.
    gives_embeddings: bool = False

    @property
    def key(self) -> str:
        return f"{self.instance_id}:{self.port}"

    @property
    def engine(self) -> str | None:
        """The bundled template says which engine it runs. A registered
        server or a custom template cannot, so the server's own word is
        used: SGLang names adapters differently from vLLM, and guessing
        wrong sends an adapter request to the base model."""
        return engine_for_template(self.original or self.template) or self.engine_hint

    @property
    def served_ids(self) -> tuple[str, ...]:
        """Every name this server answers to, as far as is known."""
        if self.served is None:
            return (self.model_id,)
        return tuple(i for i, _ in self.served)

    @property
    def base_name(self) -> str:
        """The name the server answers to for its BASE model. The server's
        own listing wins over the registry: vllm-serve can be started with
        a served name that differs from the model id."""
        if self.served is None:
            return self.model_id
        ids = [i for i, _ in self.served]
        if self.model_id in ids:
            return self.model_id
        bases = [i for i, parent in self.served if parent is None]
        return bases[0] if bases else self.model_id

    def parent_of(self, served_id: str) -> str | None:
        for i, parent in self.served or ():
            if i == served_id:
                return parent
        return None


@dataclass(frozen=True)
class Target:
    """One replica that could answer, and the name to use with it."""
    endpoint: Endpoint
    upstream_model: str
    adapter: str | None = None


@dataclass(frozen=True)
class Resolution:
    kind: str                           # "instance" | "local" | "api"
    requested: str
    how: str                            # which rule matched
    targets: tuple[Target, ...] = ()    # kind == "instance"
    brain_ref: str | None = None        # kind == "local" / "api"
    alias: str | None = None


class RouteError(Exception):
    """The request cannot be routed or served. Protocol handlers turn it
    into their own error envelope. `code` is OpenAI-style."""

    def __init__(self, status: int, message: str, code: str,
                 kind: str = "invalid_request_error", *,
                 retry_after: int | None = None, upstream: bool = False,
                 extra: dict | None = None, lost: bool = False,
                 on_its_way: bool = False):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.kind = kind
        self.retry_after = retry_after
        # Structured fields that go INSIDE the client's error object, next
        # to the message (Phase 117: {"autowake": {...}} for a waking
        # alias). Never anything a model server said.
        self.extra = extra
        # True when `message` is a model server's own text. Such text can
        # quote the request back (validation errors do), so it goes to the
        # client that sent the request and is NOT kept in the request log.
        self.upstream = upstream
        # The server had the request, and its answer never came or broke off. It
        # may have worked on it, so only who can afford that sends it again.
        self.lost = lost
        # A model that Manifold downloads or loads on this computer. Waiting for it
        # costs nothing, and ends by itself: it comes, or its server has ended.
        self.on_its_way = on_its_way


def _targets_for_name(requested: str,
                      endpoints: Sequence[Endpoint]) -> tuple[list[Target], str]:
    """Rule 2: every endpoint that answers to `requested`."""
    targets: list[Target] = []
    how = "served_id"
    for ep in endpoints:
        if ep.served is not None and requested in ep.served_ids:
            parent = ep.parent_of(requested)
            if parent is not None:
                # A LoRA adapter: it keeps its own name, spelled the way
                # this server's engine selects adapters.
                targets.append(Target(
                    ep, upstream_model_name(ep.engine, parent, requested),
                    adapter=requested))
            else:
                targets.append(Target(ep, requested))
        elif ep.model_id == requested:
            # Registered under this id; the server may answer to another
            # name (served_model_name), or has not been asked yet.
            targets.append(Target(ep, ep.base_name))
            if not any(t.endpoint.served is not None
                       and requested in t.endpoint.served_ids
                       for t in targets):
                how = "model_id"
    return targets, how


def resolve_served(requested: str,
                   endpoints: Sequence[Endpoint]) -> Resolution | None:
    """Rules 1 and 2. None when no instance-served model has that name."""
    if not requested:
        return None
    for ep in endpoints:                              # 1. pin by instance
        if requested in (ep.instance_id, ep.key):
            return Resolution("instance", requested, "instance_id",
                              (Target(ep, ep.base_name),))
    targets, how = _targets_for_name(requested, endpoints)
    if targets:
        return Resolution("instance", requested, how, tuple(targets))
    return None


def distinct_served_names(endpoints: Sequence[Endpoint]) -> set[str]:
    names: set[str] = set()
    for ep in endpoints:
        names.update(ep.served_ids)
    return names


def resolve_only_model(requested: str,
                       endpoints: Sequence[Endpoint]) -> Resolution | None:
    """Rule 5, the lenient fallback: exactly one name is served across the
    whole fleet (one server, or replicas of one model with no adapters),
    so there is nothing else `requested` could have meant."""
    if not endpoints or len(distinct_served_names(endpoints)) != 1:
        return None
    return Resolution("instance", requested, "only_model",
                      tuple(Target(ep, ep.base_name) for ep in endpoints))


# ---------------------------------------------------------------------------
# aliases
# ---------------------------------------------------------------------------

PREFS_KEY = "gateway"
MAX_LOGGED_MODEL_CHARS = 256      # of a requested model name, in the log
ALIAS_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$")
_REF_PREFIXES = ("local:", "api:", "cli:", "instance:")
MAX_ALIASES = 64
MAX_TARGETS = 8


class AliasConfigError(ValueError):
    """The alias configuration is not acceptable; the message says why."""


def default_gateway_config() -> dict:
    return {"aliases": {}, "include_local_engines": False}


def validate_gateway_config(raw, *, api_names: Sequence[str] = ()) -> dict:
    """The alias configuration, checked and normalised.

        {"aliases": {"manifold/coder": {"targets": ["Qwen/Qwen3.5-4B",
                                                    "local:ollama/qwen3:8b"],
                                        "allow_paid": false}},
         "include_local_engines": false}

    A target is a model name (anything rule 1 or 2 resolves), a
    "local:<endpoint>/<model>" ref, or "api:<name>" for a configured
    frontier API. An alias that lists an api: target MUST carry
    allow_paid: true; that flag is the explicit opt-in to spending on a
    paid API, and it is refused here rather than ignored at request time.
    """
    if not isinstance(raw, dict):
        raise AliasConfigError("expected an object with an 'aliases' map")
    unknown = set(raw) - {"aliases", "include_local_engines"}
    if unknown:
        raise AliasConfigError(
            f"unknown field(s): {', '.join(sorted(unknown))}")
    aliases = raw.get("aliases", {})
    if not isinstance(aliases, dict):
        raise AliasConfigError("'aliases' must be an object")
    if len(aliases) > MAX_ALIASES:
        raise AliasConfigError(f"at most {MAX_ALIASES} aliases")
    include_local = raw.get("include_local_engines", False)
    if not isinstance(include_local, bool):
        raise AliasConfigError("'include_local_engines' must be true or false")
    out: dict = {}
    for name, spec in aliases.items():
        if not isinstance(name, str) or not ALIAS_NAME_RE.match(name):
            raise AliasConfigError(
                f"alias name {name!r}: use 1-128 characters from letters, "
                f"digits and . _ : / @ -, starting with a letter or digit")
        if name.startswith(_REF_PREFIXES):
            raise AliasConfigError(
                f"alias name {name!r} may not start with "
                f"{', '.join(_REF_PREFIXES)}")
        if not isinstance(spec, dict):
            raise AliasConfigError(f"alias {name!r}: expected an object")
        extra = set(spec) - {"targets", "allow_paid"}
        if extra:
            raise AliasConfigError(
                f"alias {name!r}: unknown field(s) {', '.join(sorted(extra))}")
        targets = spec.get("targets")
        if isinstance(targets, str):
            targets = [targets]
        if not isinstance(targets, list) or not targets \
                or len(targets) > MAX_TARGETS:
            raise AliasConfigError(
                f"alias {name!r}: 'targets' must list 1-{MAX_TARGETS} "
                f"targets, in fallback order")
        allow_paid = spec.get("allow_paid", False)
        if not isinstance(allow_paid, bool):
            raise AliasConfigError(
                f"alias {name!r}: 'allow_paid' must be true or false")
        clean: list[str] = []
        for target in targets:
            if not isinstance(target, str) or not target.strip():
                raise AliasConfigError(
                    f"alias {name!r}: every target must be a non-empty string")
            target = target.strip()
            if target.startswith("cli:"):
                raise AliasConfigError(
                    f"alias {name!r}: a CLI brain ({target}) cannot serve "
                    f"API requests")
            if target.startswith("api:"):
                if not allow_paid:
                    raise AliasConfigError(
                        f"alias {name!r}: target {target} is a paid "
                        f"frontier API. Set allow_paid: true on this "
                        f"alias to opt in; it is never used otherwise.")
                provider, sep, model_override = target[4:].partition("/")
                if provider not in api_names:
                    raise AliasConfigError(
                        f"alias {name!r}: no frontier API named "
                        f"{provider!r} is configured (hub.api_brains: "
                        f"{', '.join(api_names) or 'none'})")
                if sep and (not model_override
                            or any(c.isspace() or ord(c) < 32
                                   for c in model_override)):
                    raise AliasConfigError(
                        f"alias {name!r}: invalid model override in {target!r}")
            if target.startswith("local:") and "/" not in target[6:]:
                raise AliasConfigError(
                    f"alias {name!r}: a local target looks like "
                    f"local:<endpoint>/<model>, got {target!r}")
            if target == name or target in aliases:
                raise AliasConfigError(
                    f"alias {name!r}: a target may not be an alias "
                    f"({target!r})")
            clean.append(target)
        out[name] = {"targets": clean, "allow_paid": allow_paid}
    return {"aliases": out, "include_local_engines": include_local}


def resolve(requested: str, endpoints: Sequence[Endpoint], config: Mapping, *,
            local_refs: Sequence[str] = (),
            api_refs: Sequence[str] = (),
            embeddings: bool = False) -> list[Resolution]:
    """The ordered list of resolutions to try for `requested` (more than
    one only for an alias with fallbacks). Raises RouteError when there is
    nothing to try.

    local_refs: the local engine refs that are answering right now.
    api_refs: the frontier API refs whose key is configured.
    """
    def answers(ref: str) -> str | None:
        return next((r for r in (ref, named_now(ref)) if r in local_refs), None)

    requested = requested or ""
    served = resolve_served(requested, endpoints)             # rules 1, 2
    if served is not None:
        return [served]

    broken = (config.get("invalid") or {}).get(requested)
    if broken is not None:
        raise RouteError(
            503, f"Alias '{requested}' is configured but cannot be used: "
                 f"{broken} Fix it in Manifold under Settings, Names for models, "
                 f"or with PATCH /gateway/aliases.",
            "alias_misconfigured", "api_error")
    alias = (config.get("aliases") or {}).get(requested)      # rule 3
    if alias is not None:
        plan: list[Resolution] = []
        skipped: list[str] = []
        for target in alias["targets"]:
            if target.startswith("api:"):
                if not alias.get("allow_paid"):
                    skipped.append(f"{target} (paid API; this alias does "
                                   f"not set allow_paid)")
                elif target.split("/", 1)[0] not in api_refs:
                    skipped.append(f"{target} (no API key configured)")
                else:
                    plan.append(Resolution("api", requested, "alias",
                                           brain_ref=target, alias=requested))
            elif target.startswith("local:"):
                if (ref := answers(target)):
                    plan.append(Resolution("local", requested, "alias",
                                           brain_ref=ref, alias=requested))
                else:
                    skipped.append(f"{target} (not answering)")
            else:
                hit = resolve_served(target, endpoints)
                if hit is None:
                    skipped.append(f"{target} (not being served)")
                else:
                    plan.append(Resolution("instance", requested, "alias",
                                           hit.targets, alias=requested))
        if plan:
            return plan
        raise RouteError(
            503, f"Alias '{requested}' has no usable target right now: "
                 + "; ".join(skipped) + ".",
            "alias_unavailable", "api_error")

    if requested.startswith("local:"):                        # rule 4
        if (ref := answers(requested)):
            return [Resolution("local", requested, "local_ref", brain_ref=ref)]
        if (model := model_in(requested)):
            raise RouteError(
                404, not_running(model), "model_not_found")
        raise RouteError(
            404, f"'{requested}' does not answer now. "
                 f"These do: {', '.join(local_refs) or 'none'}.",
            "model_not_found")
    if requested.startswith("api:"):
        raise RouteError(
            403, f"'{requested}' is a paid frontier API. The gateway only "
                 f"sends a request to one through an alias that sets "
                 f"allow_paid: true. In Manifold: Settings, Keys for models.",
            "paid_api_not_allowed", "permission_error")
    if requested.startswith("cli:"):
        raise RouteError(
            400, f"'{requested}' is a CLI brain; it cannot serve API "
                 f"requests.", "model_not_found")

    unknown = [ep for ep in endpoints if ep.served is None]
    if unknown and len(endpoints) > 1:
        # Some server has not said what it serves yet (still loading, or
        # one probe failed). `requested` may be an adapter or a served name
        # on exactly that server, so neither "not found" nor "the only
        # model" can be said truthfully. It can be said in a moment.
        raise RouteError(
            503, f"Cannot tell yet whether '{requested}' is being served: "
                 + ", ".join(ep.key for ep in unknown)
                 + " has not listed its models (still loading). Try again "
                   "shortly.", "model_loading", "api_error", retry_after=5)
    # An embedding model beside a chat model is no second one to choose from.
    fitting = [ep for ep in endpoints if ep.gives_embeddings == embeddings]
    only = resolve_only_model(requested, fitting if any(      # rule 5
        ep.gives_embeddings for ep in endpoints) else endpoints)
    if only is not None:
        return [only]
    if not endpoints:
        raise RouteError(
            503, "No model is being served. Start a vllm-serve job on a "
                 "connected instance first.", "no_model_served", "api_error")
    names = sorted(distinct_served_names(endpoints)
                   | set((config.get("aliases") or {})))
    raise RouteError(
        404, f"Model '{requested}' is not being served. Available: "
             f"{', '.join(names)}.", "model_not_found")


LOCAL_REFS_NAMED = 5


def no_model_served_message(requested: str, local_refs: Sequence[str]) -> str:
    """The "no model is being served" refusal when a local engine IS
    answering on this machine.

    A local model is reached by its local: ref (rule 4), and is not what the
    lenient rule 5 falls back to, so a request for any other name is still
    refused. The plain message sent the reader to start a vllm-serve job
    on a GPU while the model they wanted was running beside them. This one
    names the refs that would work."""
    named = ", ".join(local_refs[:LOCAL_REFS_NAMED])
    more = len(local_refs) - LOCAL_REFS_NAMED
    if more > 0:
        named += f" and {more} more"
    return (f"No model named '{requested}' is being served, and no GPU "
            f"instance is serving one. Local models answering on this "
            f"machine: {named}. Ask for one by that exact name, or start a "
            f"vllm-serve job on a connected instance.")


# ---------------------------------------------------------------------------
# telemetry
# ---------------------------------------------------------------------------

PROTOCOLS = ("openai_chat", "anthropic_messages", "openai_responses",
             "embeddings")


def tokens_per_second(completion_tokens, ttft_ms, total_ms) -> float | None:
    """Generation speed, or None when it was not measured.

    Only a streamed request has a time-to-first-token, and only with one
    can generation time be told apart from queueing and prompt processing.
    So: completion tokens over (total - ttft), and nothing at all when any
    of the three is missing or the window is empty. Never 0 for "unknown".
    """
    if completion_tokens is None or ttft_ms is None or total_ms is None:
        return None
    window_ms = total_ms - ttft_ms
    if window_ms <= 0 or completion_tokens <= 0:
        return None
    return round(completion_tokens * 1000.0 / window_ms, 2)


@dataclass
class RequestLog:
    """What is known about one gateway request. Every field is a
    measurement or None; row() is what goes to the proxy_requests table."""
    request_id: str
    protocol: str
    requested_model: str
    principal: str
    stream: bool
    created_at: str
    started: float                       # monotonic
    resolved_model: str | None = None
    instance_id: str | None = None
    status_code: int | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    ttft_ms: int | None = None
    total_ms: int | None = None
    tool_calls_count: int | None = None
    tool_repairs_count: int | None = None
    error: str | None = None
    error_code: str | None = None
    finished: bool = False

    def set_usage(self, usage) -> None:
        """From a gateway_middleware.Usage; unknown counts stay None."""
        if usage is None:
            return
        self.prompt_tokens = usage.prompt_tokens
        self.cached_tokens = usage.cached_tokens
        self.completion_tokens = usage.completion_tokens

    def row(self) -> dict:
        return {
            "request_id": self.request_id, "protocol": self.protocol,
            "requested_model": self.requested_model,
            "resolved_model": self.resolved_model,
            "instance_id": self.instance_id, "principal": self.principal,
            "status_code": self.status_code,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_ms": self.ttft_ms, "total_ms": self.total_ms,
            "tokens_per_sec": tokens_per_second(
                self.completion_tokens, self.ttft_ms, self.total_ms),
            "tool_calls_count": self.tool_calls_count,
            "tool_repairs_count": self.tool_repairs_count,
            "stream": self.stream, "error": self.error,
            "error_code": self.error_code,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# upstream failures
# ---------------------------------------------------------------------------

# The server said "not now": another replica (or the next alias target)
# may well serve the same request.
_RETRIABLE = (502, 503, 504, 529)


def is_retriable(exc: ModelClientError) -> bool:
    """Whether the same request may be sent somewhere else.

    Yes when it provably never reached a server (no SSH session, the
    connect failed), or a server answered that it cannot take it now. NOT
    when it was sent and then timed out or lost its connection: it may
    have run, or be what killed the server, and replaying it on the next
    replica (or the next alias target, which can be a paid API) would run
    it twice.
    """
    return exc.unreachable or exc.status in _RETRIABLE


def route_error_from_upstream(exc: ModelClientError) -> RouteError:
    """A model server's failure, as the client should see it.

    The server's own 4xx is the client's answer (a prompt that does not
    fit, a bad parameter), so its status and words are kept. Its auth
    failures are OUR misconfiguration, not the client's credentials, and
    anything else is a bad gateway.
    """
    theirs = upstream_error_message(exc.body)
    message = theirs or str(exc)
    quoted = theirs is not None      # the server's words, not ours
    overflow = context_overflow_message(message)
    if overflow is not None:
        return RouteError(400, message, "context_length_exceeded",
                          upstream=quoted)
    status = exc.status
    if status in (400, 404, 409, 413, 422):
        return RouteError(status, message, "upstream_rejected",
                          upstream=quoted)
    if status == 429:
        return RouteError(429, message, "rate_limit_exceeded",
                          "rate_limit_error", retry_after=5, upstream=quoted)
    if status in (503, 529):
        return RouteError(503, message, "upstream_unavailable", "api_error",
                          retry_after=5, upstream=quoted)
    return RouteError(502, message, "upstream_error", "api_error",
                      upstream=quoted,
                      retry_after=5 if exc.unreachable else None,
                      lost=not exc.unreachable and (status is None or status >= 500))


# Tokens left unasked-for when max_tokens is cut to fit the context: the
# server's own count of the prompt can move by a token or two between the
# refusal and the retry (a date in the template, a generation prompt).
CLAMP_MARGIN_TOKENS = 16

# How often one request is changed for a server that says what is wrong with
# it: the form of the conversation, at most twice, and the size of the answer.
MAX_CHANGES = 3


def clamped_max_tokens(exc: ModelClientError, payload: dict) -> int | None:
    """A smaller max_tokens that makes `payload` fit, or None.

    Model servers refuse a request whose prompt plus max_tokens exceeds
    the context window. Clients set max_tokens to a fixed ceiling (Claude
    Code asks for 32,000), so against a 32K model EVERY request is refused
    although its prompt fits with room to spare. max_tokens is an upper
    bound in every protocol, so asking for what actually fits is within
    what the client requested. This applies only when the server's refusal
    itself shows the prompt fits; a prompt that is too long on its own is
    not something a smaller max_tokens can cure, and stays an error.
    """
    if exc.status != 400:
        return None
    found = parse_context_overflow(upstream_error_message(exc.body)
                                   or str(exc))
    if not found or found["limit"] is None or found["prompt"] is None:
        return None
    room = found["limit"] - found["prompt"] - CLAMP_MARGIN_TOKENS
    if room < 1:
        return None
    asked = None
    for key in ("max_tokens", "max_completion_tokens"):
        value = payload.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            asked = value if asked is None else min(asked, value)
    if asked is not None and asked <= room:
        return None                  # not what made it too long
    return room


def with_max_tokens(body: dict, limit: int) -> dict:
    out = dict(body)
    out.pop("max_completion_tokens", None)
    out["max_tokens"] = limit
    return out


def error_in_event(event: str) -> ModelClientError | None:
    """A server's refusal delivered as its FIRST stream event (a 200, then
    `data: {"error": ...}`), as the error it is. SGLang reports some
    refusals this way; treated like any other early failure they reach the
    client as a real HTTP error in its own protocol."""
    data = sse_data(event)
    if not data:
        return None
    from app.safe_json import safe_json_loads
    try:
        chunk = safe_json_loads(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(chunk, dict) or not chunk.get("error") \
            or chunk.get("choices"):
        return None
    error = chunk["error"]
    message = error.get("message") if isinstance(error, dict) else error
    code = error.get("code") if isinstance(error, dict) else None
    status = code if isinstance(code, int) and 400 <= code <= 599 else None
    return ModelClientError(
        str(message), status=status,
        body=json.dumps({"error": {"message": str(message)}}))


@dataclass(frozen=True)
class ShortAnswer:
    text: str
    cut: bool                # it ended at a limit and not by itself
    window_full: bool = False       # and that limit was what the window had left
    tokens: int = 0                 # the request and all that came back
    estimated: bool = False         # the server did not say how many


def cured(exc: ModelClientError, payload: dict) -> dict | None:
    """The same conversation in the form that the model's chat template asks
    for, when that is why the server refused it, or None. Nothing has run
    then. The words decide and not the number: vLLM says 400, others 500."""
    messages = payload.get("messages")
    if (exc.status is None or not isinstance(messages, list)
            or not all(isinstance(m, dict) for m in messages)):
        return None
    cure = cure_for(upstream_error_message(exc.body) or str(exc))
    if cure is None:
        return None
    changed = cure(messages)
    return None if changed == messages else {**payload, "messages": changed}


async def short_answer(client, port: int, payload: dict, tokens: int,
                       silence: float | None = None) -> ShortAnswer:
    """One answer of about `tokens` at most, with room beside it for what the
    model thinks first: every server counts that as output too. For those who
    ask a brain for one thing, Autopilot and the config writer (Phase 336).
    What the model thought is never part of the answer, also when its server
    leaves it in the text: Autopilot carried out an action that was only
    considered there (Phase 372).
    TimeoutError when nothing came from it for `silence` seconds, however long
    the whole answer takes: a slow model that thinks is at work (Phase 350)."""
    body = {**payload, "max_tokens": tokens + ROOM_TO_THINK,
            "stream_options": {"include_usage": True}}
    smaller = False
    while True:
        try:
            reply = await _read_short(client, port, body, tokens, silence)
            return replace(reply, window_full=reply.cut) if smaller else reply
        except ModelClientError as exc:
            fits = None if smaller else clamped_max_tokens(exc, body)
            again = (cured(exc, body) if fits is None
                     else with_max_tokens(body, fits))
            if again is None:
                raise
            body, smaller = again, smaller or fits is not None


async def _read_short(client, port: int, body: dict, tokens: int,
                      silence: float | None) -> ShortAnswer:
    text, cut, odd, thought = "", False, None, Circles(IN_THOUGHT)
    splitter = ThinkSplitter()
    clock = asyncio.get_running_loop().time
    written, usage = "", Usage()

    def answer(cut: bool) -> ShortAnswer:
        if usage.prompt_tokens and usage.completion_tokens:
            return ShortAnswer(text, cut, tokens=usage.prompt_tokens + usage.completion_tokens)
        return ShortAnswer(text, cut, estimated=True, tokens=estimate_tokens(
            {"messages": [*body["messages"], {"role": "assistant", "content": written}]}))

    async with (asyncio.timeout(silence) as limit,
                contextlib.aclosing(client.chat_stream(port, body)) as events):
        async for event in events:
            if silence is not None:
                limit.reschedule(clock() + silence)
            data = sse_data(event)
            if data is None or data.strip() == "[DONE]":
                continue
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if not isinstance(chunk, dict):
                continue
            if chunk.get("usage"):
                usage = Usage.from_openai(chunk["usage"])
            choices = chunk.get("choices")
            if not choices:
                if chunk.get("error"):
                    raise (error_in_event(event)
                           or ModelClientError(str(chunk["error"])))
                if choices is None:
                    odd = chunk
                continue
            odd = None
            delta = choices[0].get("delta") or {}
            thinks = delta.get("reasoning_content") or delta.get("reasoning")
            pieces = [("reasoning", thinks)] if isinstance(thinks, str) else []
            written += "".join(piece for _, piece in pieces) + (delta.get("content") or "")
            for kind, piece in pieces + splitter.feed(delta.get("content") or ""):
                if kind == "text":
                    text += piece
                elif thought.add(piece):
                    return answer(cut=True)
            cut = cut or choices[0].get("finish_reason") == "length"
            # The room is for thoughts. A small model that repeats itself
            # would fill it with its answer.
            if len(text) > tokens * 5:
                return answer(cut=True)
    text += "".join(piece for kind, piece in splitter.finish() if kind == "text")
    if not splitter.split:
        text = answer_only(text)        # perhaps with a closing tag alone
    if odd is not None and not text:
        raise ModelClientError(
            f"it answered in an unexpected shape: {str(odd)[:200]}")
    return answer(cut)


def _route_missing(exc: ModelClientError) -> bool:
    """Whether a 404/405 means "this server has no such route" rather than
    "the route answered 404". A model server's own not-found (vLLM: the
    adapter path does not exist) arrives in its error envelope; a missing
    route is the web framework's bare {"detail": "Not Found"}."""
    if exc.status not in (404, 405):
        return False
    try:
        from app.safe_json import safe_json_loads
        body = safe_json_loads(exc.body or "")
    except ValueError:
        return True
    except RecursionError:
        # JSON too deep to read: the route answered with a body of its
        # own, which a framework's bare not-found never is (round 4).
        return False
    return not (isinstance(body, dict)
                and ("error" in body or "success" in body))


# ---------------------------------------------------------------------------
# the gateway
# ---------------------------------------------------------------------------


# The tunables live with the rest of the configuration (config.yaml's
# `gateway:` section); the name used throughout this module is kept.
GatewayTunables = GatewaySettings


@dataclass
class Attempt:
    """One concrete place to send the request: a client, a port and the
    model name to use there."""
    client: object
    port: int
    upstream_model: str
    kind: str                            # "instance" | "local" | "api"
    label: str                           # resolved_model for the log
    instance_id: str | None = None
    endpoint_key: str | None = None
    task_id: str | None = None
    adapter: str | None = None
    engine: str | None = None


@dataclass
class Plan:
    requested: str
    attempts: list[Attempt]
    alias: str | None = None
    balance: Balance | None = None       # set when replicas were balanced
    how: str = ""
    # Set when max_tokens was cut to fit the model's context window.
    clamped_max_tokens: int | None = None
    as_sent: bool = False                # X-Manifold-Raw: the messages stay as they are


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Gateway:
    """Routing, replica choice, failover and telemetry for /v1.

    The dependencies are plain callables so this is testable without the
    app: list_endpoints() -> the serving registry's endpoints (objects with
    instance_id, port, task_id, model_id, template, registered, since);
    readiness(instance_id, task_id, port) -> the dispatcher's readiness
    view; model_client_for(instance_id) -> ModelClient or None; brains ->
    the BrainRegistry (local engines and frontier APIs); may_come() -> whether
    a GPU machine is there that could still serve a model.
    """

    def __init__(self, *, list_endpoints: Callable[[], Sequence],
                 readiness: Callable, model_client_for: Callable,
                 db, brains=None, api_names: Sequence[str] = (),
                 tunables: GatewayTunables | None = None,
                 touch_activity: Callable[[str], None] | None = None,
                 invalidate_readiness: Callable[[str], None] | None = None,
                 may_come: Callable[[], bool] = lambda: True,
                 monotonic: Callable[[], float] = time.monotonic,
                 now: Callable[[], str] = _utc_now):
        self._list_endpoints = list_endpoints
        self._readiness = readiness
        self._model_client_for = model_client_for
        self._db = db
        self._brains = brains
        self._api_names = tuple(api_names)
        self.tunables = tunables or GatewayTunables()
        self._touch = touch_activity or (lambda instance_id: None)
        self._invalidate = invalidate_readiness or (lambda task_id: None)
        self._may_come = may_come
        self._monotonic = monotonic
        self._now = now
        # Scale-from-zero aliases (Phase 117): autowake.Autowake, set by
        # main.py after both exist. None = the feature is not wired (unit
        # tests of the router), and no alias can wake anything.
        self.autowake = None
        self._loads: dict[str, tuple[float, ReplicaLoad | None]] = {}
        self._load_tasks: dict[str, asyncio.Task] = {}  # key -> /metrics read
        self._probes: dict[str, asyncio.Task] = {}      # task id -> probe
        self._views: dict[str, dict] = {}               # last known view

    # -- configuration ---------------------------------------------------------

    def config(self) -> dict:
        """The saved alias configuration, as it can be used right now.

        Stored aliases are re-checked one by one, because what they point
        at can change underneath them (an API brain removed from
        config.yaml, a row edited by hand). One that no longer validates
        is NOT used, and is not forgotten either: it is listed under
        "invalid" with the reason, GET /gateway/aliases shows it, and a
        request for its name is refused instead of being answered by
        whatever model happens to be running. The others keep working.
        """
        raw = self._db.get_preferences(PREFS_KEY)
        out = default_gateway_config()
        if raw is None:
            return out
        if isinstance(raw.get("include_local_engines"), bool):
            out["include_local_engines"] = raw["include_local_engines"]
        stored = raw.get("aliases")
        invalid: dict[str, str] = {}
        for name, spec in (stored.items() if isinstance(stored, dict)
                           else []):
            try:
                clean = validate_gateway_config(
                    {"aliases": {name: spec}}, api_names=self._api_names)
            except AliasConfigError as exc:
                invalid[str(name)] = str(exc)
                continue
            # A target that names another stored alias is caught here, not
            # by the one-at-a-time check above.
            if any(t in stored for t in clean["aliases"][name]["targets"]):
                invalid[str(name)] = (f"alias {name!r}: a target may not "
                                      f"be an alias")
                continue
            out["aliases"].update(clean["aliases"])
        if invalid:
            out["invalid"] = invalid
        return out

    def save_config(self, raw) -> dict:
        clean = validate_gateway_config(raw, api_names=self._api_names)
        self._db.set_preferences(PREFS_KEY, clean)
        return clean

    def change_config(self, raw) -> dict:
        """Change only the aliases that `raw` names (None takes one away) and
        the setting for local engines when it is there (Phase 452). What it
        does not name stays, an alias that cannot be used right now as well."""
        if not isinstance(raw, dict) or not isinstance(raw.get("aliases", {}), dict):
            raise AliasConfigError("expected an object with an 'aliases' map")
        now = self.config()
        named = raw.get("aliases", {})
        usable = {name: spec for name, spec in {**now["aliases"], **named}.items()
                  if spec is not None}
        clean = validate_gateway_config({
            "include_local_engines": now["include_local_engines"], **raw,
            "aliases": usable}, api_names=self._api_names)
        stored = (self._db.get_preferences(PREFS_KEY) or {}).get("aliases") or {}
        unusable = {name: stored[name] for name in now.get("invalid", {})
                    if name in stored and name not in named}
        self._db.set_preferences(
            PREFS_KEY, {**clean, "aliases": {**unusable, **clean["aliases"]}})
        return self.config()

    # -- what is served ----------------------------------------------------------

    async def _view(self, ep) -> dict:
        """One server's readiness, without letting a server that does not
        answer hold up requests for the others.

        The dispatcher's probe is cached but can take its full timeout
        against a hung server. So the probe runs as its own task: this
        waits for it only briefly, then goes on with what was last known
        (or "not ready" when nothing is), and the probe finishes in the
        background for the next request. A fresh answer is always preferred
        when it arrives in time.
        """
        task = self._probes.get(ep.task_id)
        if task is None:
            task = asyncio.ensure_future(
                self._readiness(ep.instance_id, ep.task_id, ep.port))
            self._probes[ep.task_id] = task
            task.add_done_callback(
                lambda done, key=ep.task_id: self._probe_done(key, done))
            wait = self.tunables.readiness_wait_seconds
        else:
            # Already being probed for an earlier request: do not queue up
            # behind it when there is something to go on.
            wait = (0 if ep.task_id in self._views
                    else self.tunables.readiness_wait_seconds)
        if wait > 0 and not task.done():
            await asyncio.wait({task}, timeout=wait)
        if task.done() and not task.cancelled() and task.exception() is None:
            return task.result()
        known = self._views.get(ep.task_id)
        if known is not None:
            return known
        return {"ready": False, "info": None, "served": None,
                "error": "the readiness probe has not answered yet"}

    def _probe_done(self, task_id: str, task: asyncio.Task) -> None:
        if self._probes.get(task_id) is task:
            del self._probes[task_id]
        if not task.cancelled() and task.exception() is None:
            self._views[task_id] = task.result()

    async def endpoints(self) -> list[Endpoint]:
        """Every model server on a connected instance, with readiness and
        its own served-id listing (the dispatcher's cached probe). Servers
        are asked concurrently."""
        registry = list(self._list_endpoints())
        views = await asyncio.gather(*(self._view(ep) for ep in registry))
        live = {ep.task_id for ep in registry}
        for gone in [key for key in self._views if key not in live]:
            del self._views[gone]
        out: list[Endpoint] = []
        for ep, view in zip(registry, views):
            served = view.get("served")
            if served is None:
                served = served_models(view.get("info"))
            out.append(Endpoint(
                instance_id=ep.instance_id, port=ep.port, task_id=ep.task_id,
                model_id=ep.model_id, template=ep.template,
                original=ep.original,
                registered=ep.registered, since=getattr(ep, "since", None),
                ready=bool(view.get("ready")), error=view.get("error"),
                served=tuple(tuple(pair) for pair in served)
                if served is not None else None,
                engine_hint=view.get("engine")
                or engine_hint(view.get("info")),
                gives_embeddings=bool(view.get("gives_embeddings"))))
        return out

    async def _local_refs(self) -> list[str]:
        if self._brains is None:
            return []
        return [b.ref for b in await self._brains.local_brains()
                if getattr(b, "ready", True)]

    async def _loading_here(self, refs: Sequence[str]) -> str | None:
        """What to say of the model among these that Manifold has started on this
        computer, and that does not answer yet."""
        asked = {name for ref in refs if model_in(ref) for name in (ref, named_now(ref))}
        if self._brains is None or not asked:
            return None
        for brain in await self._brains.loading_brains():
            if brain.ref in asked:
                return (f"{brain.model} is still "
                        f"{await self._brains.local_runners.how_far(brain.ref)}. "
                        "It answers when it is loaded.")
        return None

    async def _managed_local_refs(self) -> list[str]:
        """Ready refs for local runners explicitly started by Manifold, and for the
        servers that somebody added under Settings (Phase 567).

        Unmanaged third-party engines (Ollama, LM Studio) remain opt-in via
        `include_local_engines`, whereas a runner the user started through
        POST /local-runners/start is Manifold-owned and immediately routable
        on /v1/models once ready.
        """
        if self._brains is None:
            return []
        mgr = getattr(self._brains, "local_runners", None)
        managed_eps = {ep["name"] for ep in mgr.running_endpoints()} if mgr else set()
        own_servers = getattr(self._brains, "own_servers", None)
        managed_eps |= own_servers() if own_servers else set()
        if not managed_eps:
            return []
        refs: list[str] = []
        for b in await self._brains.local_brains():
            if not getattr(b, "ready", True) or not b.ref.startswith("local:"):
                continue
            ep_part = b.ref[len("local:"):].split("/", 1)[0]
            if ep_part in managed_eps:
                refs.append(b.ref)
        return refs

    def _api_refs(self) -> list[str]:
        if self._brains is None:
            return []
        return [b.ref for b in self._brains.api_brains()]

    def _answering(self, config: Mapping, ready: Sequence[Endpoint],
                   local_refs: Sequence[str]) -> list[str]:
        """The aliases with a target that can be used."""
        names = []
        for name in config["aliases"]:
            try:
                resolve(name, ready, config, local_refs=local_refs,
                        api_refs=self._api_refs())
            except RouteError:
                continue
            names.append(name)
        return names

    async def answering_aliases(self) -> list[str]:
        """The aliases that somebody can use right now (Phase 450)."""
        config = self.config()
        if not config["aliases"]:
            return []
        return self._answering(
            config, [ep for ep in await self.endpoints() if ep.ready],
            await self._local_refs())

    async def list_models(self) -> list[dict]:
        """GET /v1/models: every name a client can use right now. Only
        servers that are answering are listed; a model still loading is
        simply not there yet. `paid_api` marks an alias that can send to a
        paid API: whoever picks a model for somebody leaves it out."""
        config = self.config()
        endpoints = await self.endpoints()
        seen: set[str] = set()
        data: list[dict] = []

        def add(model_id: str, owner: str, **extra) -> None:
            if model_id in seen:
                return
            seen.add(model_id)
            data.append({"id": model_id, "object": "model",
                         "owned_by": owner, **extra})

        for ep in endpoints:
            if not ep.ready:
                continue
            owner = f"manifold:{ep.instance_id[:12]}"
            created = _epoch(ep.since)
            extra = {"created": created} if created is not None else {}
            if ep.served is None:
                add(ep.model_id, owner, **extra)
                continue
            for served_id, parent in ep.served:
                add(served_id, owner, **extra,
                    **({"parent": parent} if parent else {}))
        ready = [ep for ep in endpoints if ep.ready]
        managed_local_refs = await self._managed_local_refs()
        local_refs = await self._local_refs() \
            if (config["aliases"] or config["include_local_engines"]) \
            else managed_local_refs
        for name in self._answering(config, ready, local_refs):
            paid = any(target.startswith("api:")
                       for target in config["aliases"][name]["targets"])
            add(name, "manifold:alias", **({"paid_api": True} if paid else {}))
        if config["include_local_engines"]:
            for ref in local_refs:
                add(ref, "manifold:local")
        else:
            for ref in managed_local_refs:
                add(ref, "manifold:local")
        return data

    # -- replica load ------------------------------------------------------------

    async def _load_of(self, attempt: Attempt) -> ReplicaLoad | None:
        try:
            # asyncio.timeout, not wait_for: on Python 3.11 wait_for can swallow a
            # cancel that arrives just after the call finished (review round 25).
            async with asyncio.timeout(self.tunables.metrics_timeout_seconds):
                text = await attempt.client.metrics_text(attempt.port)
        except (ModelClientError, asyncio.TimeoutError):
            return None                  # unreadable: unknown, not idle
        return parse_prometheus_load(text)

    async def replica_loads(self, attempts: Sequence[Attempt], *,
                            wait: bool = False
                            ) -> dict[str, ReplicaLoad | None]:
        """Each replica's own /metrics gauges, at most metrics_ttl_seconds
        old. A page that could not be read is cached as None for the same
        time, so a broken replica is not asked again on every request.
        `wait` is for who wants to know the load, and not to send a request:
        an old reading is then waited for as well."""
        now = self._monotonic()
        ttl = self.tunables.metrics_ttl_seconds
        waiting: list[asyncio.Task] = []
        for attempt in attempts:
            key = attempt.endpoint_key
            entry = self._loads.get(key)
            if entry is not None and now - entry[0] < ttl:
                continue                       # fresh
            task = self._load_tasks.get(key)
            if task is None:                   # one read at a time each
                task = asyncio.ensure_future(self._load_of(attempt))
                self._load_tasks[key] = task
                task.add_done_callback(
                    lambda done, key=key: self._load_read(key, done))
            if entry is None or wait:
                waiting.append(task)           # nothing to go on yet
        if waiting:
            # Only a replica never read before is waited for. One with an
            # older reading is refreshed in the background, so a replica
            # whose /metrics hangs delays nobody after the first request.
            await asyncio.wait(
                waiting, timeout=self.tunables.metrics_timeout_seconds + 0.5)
        out: dict[str, ReplicaLoad | None] = {}
        for attempt in attempts:
            entry = self._loads.get(attempt.endpoint_key)
            # A reading several TTLs old says nothing about now.
            out[attempt.endpoint_key] = (
                entry[1] if entry is not None
                and self._monotonic() - entry[0] < 3 * ttl else None)
        return out

    async def load_of_each(self) -> list[tuple[Endpoint, ReplicaLoad | None]]:
        """Every model server and how busy it says it is now. None: it is not
        ready, or its /metrics could not be read (llama.cpp has none unless
        it was started with it)."""
        endpoints = await self.endpoints()
        attempts = []
        for ep in endpoints:
            client = self._model_client_for(ep.instance_id) if ep.ready else None
            if client is not None:
                attempts.append(Attempt(
                    client=client, port=ep.port, upstream_model=ep.model_id,
                    kind="instance", label=ep.model_id,
                    instance_id=ep.instance_id, endpoint_key=ep.key))
        loads = await self.replica_loads(attempts, wait=True)
        return [(ep, loads.get(ep.key)) for ep in endpoints]

    def _load_read(self, key: str, task: asyncio.Task) -> None:
        if self._load_tasks.get(key) is task:
            del self._load_tasks[key]
        load = None
        if not task.cancelled() and task.exception() is None:
            load = task.result()
        self._loads[key] = (self._monotonic(), load)

    def loads_snapshot(self) -> dict[str, dict]:
        """The replica gauges last read, for GET /gateway/metrics:
        {"<instance>:<port>": {"load": {...} | null, "age_seconds": n}}.

        load is null when that replica's /metrics could not be read.
        age_seconds says how old the reading is: loads are read only while
        a model has two or more replicas, so a reading can be minutes old
        and must not be taken for the present. A replica whose server is
        no longer registered is dropped, not reported.
        """
        live = {f"{ep.instance_id}:{ep.port}"
                for ep in self._list_endpoints()}
        for gone in [key for key in self._loads if key not in live]:
            del self._loads[gone]
        now = self._monotonic()
        return {key: {"load": load.to_dict() if load is not None else None,
                      "age_seconds": round(max(0.0, now - stamp), 1)}
                for key, (stamp, load) in sorted(self._loads.items())}

    # -- planning ----------------------------------------------------------------

    def _brain_attempt(self, resolution: Resolution) -> Attempt:
        try:
            client, model, port = self._brains.resolve(resolution.brain_ref)
        except ValueError as exc:
            raise RouteError(503, str(exc), "model_unavailable", "api_error")
        return Attempt(client=client, port=port, upstream_model=model,
                       kind=resolution.kind, label=resolution.brain_ref)

    async def _instance_attempts(self, resolution: Resolution,
                                 affinity: str | None
                                 ) -> tuple[list[Attempt], Balance | None,
                                            RouteError | None]:
        attempts: dict[str, Attempt] = {}
        loading: list[Target] = []
        lost: list[str] = []
        for target in resolution.targets:
            ep = target.endpoint
            if not ep.ready:
                loading.append(target)
                continue
            client = self._model_client_for(ep.instance_id)
            if client is None:
                lost.append(ep.instance_id)
                continue
            attempts[ep.key] = Attempt(
                client=client, port=ep.port,
                upstream_model=target.upstream_model, kind="instance",
                label=target.upstream_model, instance_id=ep.instance_id,
                endpoint_key=ep.key, task_id=ep.task_id,
                adapter=target.adapter, engine=ep.engine)
        if not attempts:
            if loading:
                ep = loading[0].endpoint
                return [], None, RouteError(
                    503, f"Model '{ep.model_id}' is still loading "
                         f"({ep.error}). Try again shortly.",
                    "model_loading", "api_error", retry_after=5)
            return [], None, RouteError(
                503, f"Lost connection to {', '.join(lost)}.",
                "connection_lost", "api_error", retry_after=5)
        if len(attempts) == 1 or affinity is None:
            return list(attempts.values()), None, None
        loads = await self.replica_loads(list(attempts.values()))
        balance = choose_replica(
            list(attempts), affinity, loads,
            shed_waiting=self.tunables.shed_waiting,
            shed_kv_usage=self.tunables.shed_kv_usage)
        if balance.spilled:
            # Leaving home costs the session its cached prefix; say why.
            logger.info("gateway: session moved off replica %s to %s (%s)",
                        balance.home, balance.order[0], balance.reason)
        return [attempts[key] for key in balance.order], balance, None

    async def plan(self, requested: str, *,
                   affinity: str | None = None,
                   principal: str | None = None,
                   wake: bool = False,
                   embeddings: bool = False) -> Plan:
        """Where to send a request for `requested`, in the order to try.
        Raises RouteError when nothing can serve it.

        principal and wake matter only for an autowake alias (Phase 117).
        wake=True is passed by the chat routes alone: it lets a request
        for a SLEEPING alias start that alias's guarded launch. The
        request itself still gets a 503 saying the model is waking;
        nothing here waits for a machine to boot.
        """
        config = self.config()
        endpoints = await self.endpoints()
        if self.autowake is not None \
                and resolve_served(requested, endpoints) is None \
                and self.autowake.has(requested):
            # Rules 1 and 2 still win: a name a running server answers to
            # is that server, alias or not. Otherwise the alias decides,
            # and raises the 503 that says where its wake has got to.
            resolutions = [await self.autowake.route(
                requested, endpoints, principal=principal or "anonymous",
                allow_wake=wake)]
        else:
            local = [t for t in (requested, *(config["aliases"].get(requested) or {}).get(
                         "targets", ())) if t.startswith("local:")]
            try:
                resolutions = resolve(
                    requested, endpoints, config,
                    local_refs=await self._local_refs() if local else (),
                    api_refs=self._api_refs(), embeddings=embeddings)
            except RouteError as exc:
                if local and (message := await self._loading_here(local)):
                    raise RouteError(503, message, "model_loading", "api_error",
                                     retry_after=5, on_its_way=True) from None
                if exc.code != "no_model_served":
                    raise
                # Read only now, on the refusal: asking the local engines
                # what they serve on every request would slow each one.
                answering = await self._local_refs()
                message = (no_model_served_message(requested, answering)
                           if answering else exc.message)
                if self._may_come():
                    raise RouteError(exc.status, message, exc.code, exc.kind) from None
                # A 503 asks for the same request again. Claude Code does so for
                # minutes without a word, and nobody can answer it (Phase 356).
                raise RouteError(404, message, exc.code) from None
        if not embeddings:
            chatting = [r for r in resolutions if r.kind != "instance" or not all(
                target.endpoint.gives_embeddings for target in r.targets)]
            if not chatting:
                raise RouteError(
                    400, f"'{requested}' is an embedding model. It answers at "
                         f"/v1/embeddings and cannot chat.", "embedding_model")
            resolutions = chatting
        attempts: list[Attempt] = []
        balance: Balance | None = None
        first_error: RouteError | None = None
        for resolution in resolutions:
            if resolution.kind == "instance":
                found, picked, error = await self._instance_attempts(
                    resolution, affinity)
                attempts.extend(found)
                balance = balance or picked
                first_error = first_error or error
            else:
                try:
                    attempts.append(self._brain_attempt(resolution))
                except RouteError as exc:
                    first_error = first_error or exc
        if not attempts:
            raise first_error or RouteError(
                503, f"Nothing can serve '{requested}' right now.",
                "model_unavailable", "api_error")
        return Plan(requested=requested, attempts=attempts,
                    alias=resolutions[0].alias, balance=balance,
                    how=resolutions[0].how)

    # -- telemetry ---------------------------------------------------------------

    def start_log(self, *, request_id: str, protocol: str,
                  requested_model: str, principal: str,
                  stream: bool) -> RequestLog:
        if len(requested_model) > MAX_LOGGED_MODEL_CHARS:
            requested_model = requested_model[:MAX_LOGGED_MODEL_CHARS]
        return RequestLog(request_id=request_id, protocol=protocol,
                          requested_model=requested_model,
                          principal=principal, stream=stream,
                          created_at=self._now(), started=self._monotonic())

    def mark_first_token(self, log: RequestLog) -> None:
        if log.stream and log.ttft_ms is None:
            log.ttft_ms = int((self._monotonic() - log.started) * 1000)

    def finish_log(self, log: RequestLog, status_code: int | None, *,
                   error: str | None = None,
                   failure: "RouteError | None" = None,
                   code: str | None = None) -> None:
        """Record the request once. A telemetry write that fails must never
        fail the request it describes.

        A failure is recorded as error_code (always) and error (a
        sentence). Pass a RouteError as `failure` and both are taken from
        it, except that a model server's OWN words are not stored: they
        can quote the request back, and this log outlives the request and
        is read by other people. The client that sent the request still
        gets them. `error` is for the gateway's own sentences.
        """
        if log.finished:
            return
        log.finished = True
        log.status_code = status_code
        if failure is not None:
            code = failure.code
            error = (f"the model server refused the request "
                     f"({failure.status}); its message was returned to the "
                     f"client and is not kept here"
                     if failure.upstream else failure.message)
        log.error = error[:500] if error else None
        log.error_code = code or log.error_code or (
            "error" if log.error else None)
        log.total_ms = int((self._monotonic() - log.started) * 1000)
        try:
            self._db.record_proxy_request(
                log.row(), keep=self.tunables.request_log_keep)
        except Exception:
            logger.exception(
                "could not record proxy request %s", log.request_id)

    def _gave_up_on(self, attempt: Attempt) -> None:
        """A replica failed in a way that sent the request elsewhere.
        Forget what was known about it, so the next request asks whether
        it is alive instead of trying it first again for as long as the
        old "ready" verdict would have lasted."""
        if attempt.task_id is not None:
            self._invalidate(attempt.task_id)
            self._views.pop(attempt.task_id, None)

    def _using(self, log: RequestLog | None, attempt: Attempt) -> None:
        if attempt.instance_id:
            self._touch(attempt.instance_id)
        if log is not None:
            log.resolved_model = attempt.label
            log.instance_id = attempt.instance_id

    # -- calls, with failover ------------------------------------------------------

    async def _call(self, plan: Plan, log: RequestLog | None, send) -> dict:
        last: ModelClientError | None = None
        for attempt in plan.attempts:
            self._using(log, attempt)
            try:
                return await send(attempt)
            except ModelClientError as exc:
                last = exc
                if not is_retriable(exc):
                    break
                self._gave_up_on(attempt)
        raise route_error_from_upstream(last)

    @staticmethod
    def _body(plan: Plan, attempt: Attempt, payload: dict) -> dict:
        """The request as this server's chat template takes it. The APIs of
        Anthropic, OpenAI and Google have none, and get what was said."""
        body = {**payload, "model": attempt.upstream_model}
        if attempt.kind != "api" and not plan.as_sent and "messages" in body:
            body["messages"] = name_empty_replies(
                one_system_first(body["messages"]))
        return body

    @staticmethod
    def _again(exc: ModelClientError, plan: Plan, attempt: Attempt,
               body: dict) -> dict | None:
        """The request as the server that just refused it would take it, or
        None when there is nothing that we may change."""
        fits = clamped_max_tokens(exc, body)
        if fits is not None:
            # The prompt fits; only the requested output did not.
            plan.clamped_max_tokens = fits
            return with_max_tokens(body, fits)
        if attempt.kind == "api" or plan.as_sent:
            return None
        return cured(exc, body)

    async def _until_taken(self, plan: Plan, attempt: Attempt, body: dict, ask):
        """What `ask` returns for this request, which is sent again as long as
        the server names something that we can change. Each change is made
        once, so a server that repeats itself ends this."""
        for _ in range(MAX_CHANGES):
            try:
                return await ask(body)
            except ModelClientError as exc:
                again = self._again(exc, plan, attempt, body)
                if again is None:
                    raise
                body = again
        return await ask(body)

    async def chat_completion(self, plan: Plan, payload: dict,
                              log: RequestLog | None = None) -> dict:
        """One non-streamed chat completion. A replica that is unreachable
        or says "not now" is skipped for the next one; an answer the model
        server gave on purpose (a 400) is final."""
        async def send(attempt: Attempt) -> dict:
            body = self._body(plan, attempt, payload)
            body.pop("stream", None)
            # vLLM refuses stream_options on a request that does not stream.
            body.pop("stream_options", None)
            return await self._until_taken(
                plan, attempt, body,
                lambda body: attempt.client.chat_completion(attempt.port, body))
        return await self._call(plan, log, send)

    async def embeddings(self, plan: Plan, payload: dict,
                         log: RequestLog | None = None) -> dict:
        async def send(attempt: Attempt) -> dict:
            if not hasattr(attempt.client, "embeddings"):
                raise ModelClientError(
                    f"{attempt.label} cannot serve embeddings", status=501)
            return await attempt.client.embeddings(
                attempt.port, {**payload, "model": attempt.upstream_model})
        return await self._call(plan, log, send)

    async def count_tokens(self, plan: Plan, payload: dict) -> int | None:
        """The prompt's token count by the model server's own tokenizer,
        or None when no server in the plan can count (the caller then
        says its number is an estimate)."""
        for attempt in plan.attempts:
            if not hasattr(attempt.client, "tokenize"):
                continue
            try:
                result = await self._until_taken(
                    plan, attempt, self._body(plan, attempt, payload),
                    lambda body: attempt.client.tokenize(attempt.port, body))
            except ModelClientError:
                continue
            count = result.get("count") if isinstance(result, dict) else None
            if isinstance(count, int) and not isinstance(count, bool):
                return count
        return None

    async def chat_stream(self, plan: Plan, payload: dict,
                          log: RequestLog | None = None
                          ) -> AsyncIterator[str]:
        """A streamed chat completion as whole SSE events.

        Failover happens only BEFORE the first event: once a replica has
        started answering, its stream is the stream, and a failure after
        that is raised to the caller (who reports it in its protocol's own
        way). The upstream is always asked for a final usage chunk; the
        protocol encoders decide whether the client sees it.
        """
        last: ModelClientError | None = None
        for attempt in plan.attempts:
            self._using(log, attempt)
            options = payload.get("stream_options")
            options = dict(options) if isinstance(options, dict) else {}
            options["include_usage"] = True
            body = {**self._body(plan, attempt, payload), "stream_options": options}
            body.pop("stream", None)

            async def begin(body: dict):
                stream = attempt.client.chat_stream(attempt.port, body)
                return stream, await self._first_event(stream)

            try:
                stream, first = await self._until_taken(plan, attempt, body, begin)
            except StopAsyncIteration:
                return
            except ModelClientError as exc:
                last = exc
                if is_retriable(exc):
                    self._gave_up_on(attempt)
                    continue
                raise route_error_from_upstream(exc)
            try:
                yield first
                async for event in stream:
                    if attempt.instance_id:
                        self._touch(attempt.instance_id)
                    yield event
            except ModelClientError as exc:
                # Mid-reply: no failover (the client has already been told
                # things), but it IS an upstream failure and is reported
                # as one, in the caller's protocol.
                raise route_error_from_upstream(exc)
            finally:
                # A caller that stopped reading ends the model server's
                # request here, not when the generator is collected.
                await stream.aclose()
            return
        raise route_error_from_upstream(last)

    # -- runtime LoRA adapters ---------------------------------------------------

    def _lora_endpoint(self, instance_id: str, port: int | None):
        """The model server on `instance_id` a LoRA call is meant for."""
        on_box = [ep for ep in self._list_endpoints()
                  if ep.instance_id == instance_id]
        if not on_box:
            raise RouteError(
                404, f"No model server is running on {instance_id}.",
                "no_model_served")
        if port is not None:
            match = [ep for ep in on_box if ep.port == port]
            if not match:
                raise RouteError(
                    404, f"No model server on {instance_id} listens on port "
                         f"{port} (serving: "
                         f"{', '.join(str(ep.port) for ep in on_box)}).",
                    "no_model_served")
            return match[0]
        if len(on_box) == 1:
            return on_box[0]
        # Several servers: the ones that cannot load adapters are not what
        # was meant. Registered endpoints (no template) might be anything.
        capable = [ep for ep in on_box
                   if ep.template is None
                   or engine_for_template(ep.original or ep.template) is not None]
        if len(capable) == 1:
            return capable[0]
        raise RouteError(
            409, f"{instance_id} runs several model servers (ports "
                 f"{', '.join(str(ep.port) for ep in on_box)}); say which "
                 f"with \"port\".", "ambiguous_endpoint")

    async def servers_on(self, instance_id: str) -> list[dict]:
        """The model servers of one instance and the adapters each has."""
        found = []
        for ep in await self.endpoints():
            if ep.instance_id != instance_id:
                continue
            task = None if ep.registered else self._db.get_task(ep.task_id)
            found.append({
                "port": ep.port, "model": ep.base_name, "ready": ep.ready,
                # None: it is not answering, or its list says nothing.
                "loras": [name for name, parent in ep.served if parent]
                if ep.ready and ep.served is not None else None,
                "takes_loras": takes_loras(
                    ep.original or ep.template, task and task["parameters"])})
        return found

    async def lora(self, action: str, instance_id: str, *, name,
                   path=None, port: int | None = None) -> dict:
        """Load or unload a LoRA adapter on a running model server.

        The name and (for a load) the path are checked HERE, before
        anything is sent: the path must be inside /data/outputs/ or
        /data/models/ as the serving container sees them. After a change
        the server's readiness entry is dropped, so its new model list is
        read on the very next request and the adapter is routable (or
        gone) at once.
        """
        try:
            name = validate_lora_name(name)
            if action == "load":
                path = confine_lora_path(path)
        except LoraError as exc:
            raise RouteError(422, str(exc), "invalid_lora")
        ep = self._lora_endpoint(instance_id, port)
        if action == "load":
            await self._refuse_taken_name(name, ep)
        engine = engine_for_template(ep.original or ep.template)
        if (ep.original or ep.template) == "llamacpp-serve":
            raise RouteError(
                409, f"The llamacpp-serve server on port {ep.port} cannot "
                     f"load LoRA adapters while running (vllm-serve and "
                     f"sglang-serve can).", "lora_unsupported")
        if engine is None:
            # A registered server or a custom template: ask the server
            # what it is before trying each dialect in turn.
            view = self._views.get(ep.task_id) or {}
            engine = view.get("engine") or engine_hint(view.get("info"))
        client = self._model_client_for(instance_id)
        if client is None:
            raise RouteError(503, f"Lost connection to {instance_id}.",
                             "connection_lost", "api_error", retry_after=5)
        engines = [engine] if engine else ["vllm", "sglang"]
        result = None
        try:
            for candidate in engines:
                try:
                    if action == "load":
                        result = await client.load_lora_adapter(
                            ep.port, name, path, engine=candidate)
                    else:
                        result = await client.unload_lora_adapter(
                            ep.port, name, engine=candidate)
                    break
                except ModelClientError as exc:
                    if _route_missing(exc) and candidate != engines[-1]:
                        continue      # not this engine's route: try the next
                    raise self._lora_error(exc, action, name, ep)
        finally:
            # Whatever happened, the server's model list may have changed
            # (a load that timed out here can still finish there): ask
            # again on the next request.
            self._invalidate(ep.task_id)
            self._views.pop(ep.task_id, None)
        self._touch(instance_id)
        out = {"instance_id": instance_id, "port": ep.port,
               "lora_name": name, "engine": result.get("engine"),
               "action": action}
        if action == "load":
            out["lora_path"] = path
        return out

    async def _refuse_taken_name(self, name: str, target) -> None:
        """A LoRA name becomes a model name the gateway routes by, so it
        must not already mean something else:

        - an instance id or "<id>:<port>": rule 1 would send requests for
          it to that instance's base model, and the adapter could never be
          reached;
        - a name another server answers to, or is registered under:
          traffic for that name would be split between two different
          models;
        - an alias (usable or not): an operator loading an adapter must
          not be able to take over a name an admin pointed elsewhere.

        The same name already loaded on THIS server is the server's to
        refuse (it knows whether it is the same adapter).
        """
        aliases = self._db.get_preferences(PREFS_KEY) or {}
        aliases = aliases.get("aliases")
        if isinstance(aliases, dict) and name in aliases:
            raise RouteError(
                409, f"'{name}' is a configured gateway alias. Pick another "
                     f"lora_name.", "lora_name_taken")
        for ep in await self.endpoints():
            if name in (ep.instance_id, ep.key):
                raise RouteError(
                    409, f"'{name}' is an instance id. Requests for it are "
                         f"pinned to that instance's base model, so an "
                         f"adapter by that name could never be reached. "
                         f"Pick another lora_name.", "lora_name_taken")
            same_server = (ep.instance_id == target.instance_id
                           and ep.port == target.port)
            if same_server:
                if name in (ep.base_name, ep.model_id):
                    raise RouteError(
                        409, f"'{name}' is this server's base model. Pick "
                             f"another lora_name.", "lora_name_taken")
                continue
            if name == ep.model_id or name in ep.served_ids:
                raise RouteError(
                    409, f"'{name}' is already a model name on {ep.key}. "
                         f"Two different models under one name would split "
                         f"requests between them. Pick another lora_name, "
                         f"or load the same adapter by that name there too "
                         f"only if it IS the same adapter.",
                    "lora_name_taken")

    @staticmethod
    def _lora_error(exc: ModelClientError, action: str, name: str,
                    ep) -> RouteError:
        message = upstream_error_message(exc.body) or str(exc)
        if _route_missing(exc):
            # The route itself is missing: the server was not started with
            # runtime LoRA loading (vllm-serve: enable_lora).
            return RouteError(
                409, f"The model server on port {ep.port} does not accept "
                     f"LoRA {action}s. Start it with enable_lora set.",
                "lora_unsupported")
        if action == "load" and ("already been loaded" in message
                                 or "already exists" in message):
            # The server's own advice names an option that we do not have.
            return RouteError(
                exc.status, f"An adapter named '{name}' is already loaded on "
                f"port {ep.port}. To load it again, for example after another "
                f"training, unload it first.", "lora_rejected")
        if exc.status in (400, 404, 409, 422):
            return RouteError(exc.status,
                              f"Could not {action} LoRA adapter "
                              f"'{name}': {message}", "lora_rejected")
        if exc.status in (401, 403):
            return RouteError(
                409, f"The model server on port {ep.port} refused the LoRA "
                     f"{action} ({message}). An SGLang server only accepts "
                     f"it when started by sglang-serve with enable_lora "
                     f"set.", "lora_unsupported")
        return route_error_from_upstream(exc)

    @staticmethod
    async def _first_event(stream) -> str:
        """The stream's first event; a refusal sent as that event is raised
        like one that came as an HTTP error (and the stream is closed)."""
        first = await stream.__anext__()
        refusal = error_in_event(first)
        if refusal is not None:
            try:
                await stream.aclose()
            except Exception:
                pass
            raise refusal
        return first

    # -- /v1/responses conversation store -------------------------------------------

    def load_conversation(self, response_id, principal: str) -> list[dict]:
        """The chat messages behind previous_response_id. A response that
        does not exist, has expired, or belongs to another principal is the
        same 404: whether someone else's id exists is not this caller's to
        learn."""
        row = None
        if isinstance(response_id, str) and response_id:
            row = self._db.get_gateway_response(response_id, now=self._now())
        if row is None or row["principal"] != principal:
            raise RouteError(
                404, f"Previous response with id '{response_id}' not found. "
                     f"This gateway keeps a response for "
                     f"{self.tunables.response_ttl_hours:g} hours, and only "
                     f"when the request did not set store: false.",
                "previous_response_not_found")
        return row["messages"]

    def can_store(self, messages: list[dict], *,
                  headroom: bool = True) -> bool:
        """Whether a conversation this size will be kept. Asked BEFORE the
        response starts, so its `store` field says what will happen; a
        quarter of the limit is left for the reply that is not written
        yet, so a conversation that just fits before it still fits after.
        """
        if self.tunables.response_ttl_hours <= 0:
            return False             # nothing is kept: say so up front
        # Measured as it is stored (ASCII-escaped JSON), so the limit
        # bounds what actually lands in the database.
        size = len(json.dumps(messages))
        limit = self.tunables.response_max_bytes
        return size <= (limit - limit // 4 if headroom else limit)

    def store_conversation(self, response_id: str, principal: str,
                           model: str, messages: list[dict]) -> bool:
        """Keep a finished response's conversation for previous_response_id.
        False when it was not kept (too large once the reply was added, or
        the write failed); the response itself is unaffected."""
        from datetime import timedelta
        if not self.can_store(messages, headroom=False):
            return False
        now = datetime.fromisoformat(self._now())
        expires = now + timedelta(hours=self.tunables.response_ttl_hours)
        try:
            self._db.put_gateway_response(
                response_id, principal=principal, model=model,
                messages=messages, created_at=now.isoformat(),
                expires_at=expires.isoformat(),
                max_total_bytes=self.tunables.response_store_max_bytes)
        except Exception:
            logger.exception(
                "could not store response %s", response_id)
            return False
        return True


def _epoch(iso: str | None) -> int | None:
    """An ISO timestamp as Unix seconds, or None when there is none."""
    if not iso:
        return None
    try:
        when = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return int(when.timestamp())
