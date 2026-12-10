"""Replica choice for the /v1 gateway (Phase 116): pure decisions.

When two or more healthy servers answer to the same model name, a request
could go to any of them. Which one matters, because a model server reuses
the KV cache of a prompt prefix it has already seen: the second turn of an
agent session costs a fraction of the first IF it lands on the replica
that served the first.

So the choice is prefix-hash affinity with load shedding:

    1. affinity_key(payload)   the stable start of the conversation (system
                               prompt, tool names, first user message), or
                               the client's own cache key when it sent one
    2. rendezvous hashing      key x replica -> the "home" replica; adding
                               or losing a replica moves only the sessions
                               that lived on it
    3. load shedding           when home's own /metrics say it is saturated
                               (requests waiting, or the KV cache nearly
                               full), go to the least-loaded replica that is
                               KNOWN to be in better shape

"Known" carries the weight. A replica whose metrics could not be read is
not assumed idle: it is never chosen as a spill target, and an unreadable
home is never shed from. Unknown is not zero.

parse_prometheus_load reads the three gauges out of a /metrics page for
vLLM, SGLang and llama.cpp. No I/O here; gateway_router fetches the text.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

# ---------------------------------------------------------------------------
# /metrics -> load
# ---------------------------------------------------------------------------

# Metric name -> which gauge it feeds. Several engines, several spellings
# across versions; the first one found on a page is used.
_RUNNING = ("vllm:num_requests_running", "sglang:num_running_reqs",
            "llamacpp:requests_processing")
_WAITING = ("vllm:num_requests_waiting", "sglang:num_queue_reqs",
            "llamacpp:requests_deferred")
# All three are FRACTIONS in 0..1 ("perc" in vLLM's name notwithstanding).
_KV_USAGE = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc",
             "sglang:token_usage", "llamacpp:kv_cache_usage_ratio")


@dataclass(frozen=True)
class ReplicaLoad:
    """One replica's own account of how busy it is. Every field is what
    its /metrics page said, or None when the page did not say."""
    running: float | None = None
    waiting: float | None = None
    kv_usage: float | None = None       # fraction of the KV cache in use

    @property
    def known(self) -> bool:
        """Enough to compare replicas by: at least one shedding signal."""
        return self.waiting is not None or self.kv_usage is not None

    def to_dict(self) -> dict:
        return {"running": self.running, "waiting": self.waiting,
                "kv_usage": self.kv_usage}


def _samples(text: str) -> dict[str, list[float]]:
    """Prometheus text exposition -> {metric name: [values]} (one value
    per label set). Comments, blank lines and unparseable lines are
    skipped; NaN and infinities are not measurements."""
    out: dict[str, list[float]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        brace = line.find("{")
        if brace >= 0:
            close = line.rfind("}")
            if close < brace:
                continue
            name, rest = line[:brace], line[close + 1:]
        else:
            name, _, rest = line.partition(" ")
        fields = rest.split()
        if not name or not fields:
            continue
        try:
            value = float(fields[0])
        except ValueError:
            continue
        if math.isnan(value) or math.isinf(value):
            continue
        out.setdefault(name.strip(), []).append(value)
    return out


def _first(samples: Mapping[str, list[float]], names: Sequence[str],
           combine) -> float | None:
    for name in names:
        values = samples.get(name)
        if values:
            return combine(values)
    return None


def parse_prometheus_load(text: str) -> ReplicaLoad:
    """The three gauges the balancer reads, from one /metrics page.

    A server with several engines or models behind one port reports one
    sample per label set: request counts are summed (they all queue on
    this server), KV usage takes the fullest (that is the one that evicts
    a cached prefix). A usage value outside 0..1 is not a fraction this
    code understands and is dropped rather than rescaled by guesswork.
    """
    samples = _samples(text or "")
    kv = _first(samples, _KV_USAGE, max)
    if kv is not None and not 0.0 <= kv <= 1.0:
        kv = None
    return ReplicaLoad(
        running=_first(samples, _RUNNING, sum),
        waiting=_first(samples, _WAITING, sum),
        kv_usage=kv,
    )


# ---------------------------------------------------------------------------
# affinity
# ---------------------------------------------------------------------------

AFFINITY_TEXT_CHARS = 4096      # of the system prompt / first user message


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict)
                         and isinstance(p.get("text"), str))
    return ""


def affinity_key(payload: dict, *, explicit: str | None = None) -> str:
    """A stable key for "the same conversation".

    explicit: a cache/session key the CLIENT supplied (the Responses API's
    prompt_cache_key, Anthropic's metadata.user_id). When present it is
    the key, because the client knows its sessions better than a hash of
    their text does.

    Otherwise: the system prompt, the tool names and the first user
    message. Those are identical on every turn of one session and differ
    between sessions, so a session sticks to one replica (its growing
    history stays cached there) while different sessions spread out.
    """
    if explicit:
        basis = ["explicit", explicit]
    else:
        messages = [m for m in payload.get("messages") or []
                    if isinstance(m, dict)]
        system = next((_text(m.get("content")) for m in messages
                       if m.get("role") == "system"), "")
        first_user = next((_text(m.get("content")) for m in messages
                           if m.get("role") == "user"), "")
        tools = []
        for tool in payload.get("tools") or []:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                tools.append(fn["name"])
        basis = ["prefix", system[:AFFINITY_TEXT_CHARS], tools,
                 first_user[:AFFINITY_TEXT_CHARS]]
    # ASCII-escaped on purpose: request text can hold a lone surrogate (a
    # string cut mid-character), which cannot be encoded as UTF-8.
    return hashlib.sha256(json.dumps(
        basis, separators=(",", ":")).encode()).hexdigest()


def _rank(key: str, replica: str) -> str:
    return hashlib.sha256(
        f"{key}|{replica}".encode("utf-8", "backslashreplace")).hexdigest()


def home_replica(key: str, replicas: Sequence[str]) -> str:
    """Rendezvous (highest-random-weight) hashing: every replica scores
    the key, the highest score wins. Removing a replica re-homes only the
    keys it owned; adding one takes an even share from the others."""
    return max(replicas, key=lambda r: (_rank(key, r), r))


# ---------------------------------------------------------------------------
# the decision
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Balance:
    order: tuple[str, ...]      # replicas to try, the chosen one first
    home: str                   # where affinity alone would have sent it
    spilled: bool
    reason: str                 # for the log and /gateway/metrics


def saturated(load: ReplicaLoad | None, *, shed_waiting: float,
              shed_kv_usage: float) -> str | None:
    """Why this replica should shed load, or None. A replica with no
    readable metrics is never called saturated: nothing says it is."""
    if load is None:
        return None
    if load.waiting is not None and load.waiting >= shed_waiting:
        return f"{load.waiting:g} requests waiting (limit {shed_waiting:g})"
    if load.kv_usage is not None and load.kv_usage >= shed_kv_usage:
        return (f"KV cache {load.kv_usage:.0%} full "
                f"(limit {shed_kv_usage:.0%})")
    return None


def _load_score(load: ReplicaLoad) -> tuple[float, float, float]:
    """Least-loaded first. A gauge the page did not carry sorts last
    within its position: known-idle beats not-known."""
    inf = float("inf")
    return (load.waiting if load.waiting is not None else inf,
            load.kv_usage if load.kv_usage is not None else inf,
            load.running if load.running is not None else inf)


def choose_replica(replicas: Sequence[str], key: str,
                   loads: Mapping[str, ReplicaLoad | None], *,
                   shed_waiting: float = 2.0,
                   shed_kv_usage: float = 0.90) -> Balance:
    """Which replica serves this request, and in what order to fall back.

    replicas: stable identities of the HEALTHY replicas (at least one).
    loads: what each one's /metrics said; missing or None = not readable.
    """
    if not replicas:
        raise ValueError("choose_replica needs at least one replica")
    ordered = sorted(replicas, key=lambda r: (_rank(key, r), r),
                     reverse=True)
    home = ordered[0]
    if len(ordered) == 1:
        return Balance((home,), home, False, "only replica")
    why = saturated(loads.get(home), shed_waiting=shed_waiting,
                    shed_kv_usage=shed_kv_usage)
    if why is None:
        return Balance(tuple(ordered), home, False, "prefix affinity")
    # A candidate must be KNOWN to be better on the very gauge home was
    # shed for. One that reports a queue length but no KV usage says
    # nothing about whether its cache is any emptier than home's.
    home_load = loads[home]
    gauge = ("waiting" if home_load.waiting is not None
             and home_load.waiting >= shed_waiting else "kv_usage")
    candidates = [
        r for r in ordered[1:]
        if loads.get(r) is not None
        and getattr(loads[r], gauge) is not None
        and saturated(loads[r], shed_waiting=shed_waiting,
                      shed_kv_usage=shed_kv_usage) is None]
    if not candidates:
        return Balance(
            tuple(ordered), home, False,
            f"prefix affinity (home has {why}; no other replica is known "
            f"to be in better shape)")
    # Stable: ties keep rendezvous order, so a spilled session also sticks.
    target = min(candidates, key=lambda r: _load_score(loads[r]))
    rest = [r for r in ordered if r != target]
    return Balance((target, *rest), home, True,
                   f"spilled from home: {why}")
