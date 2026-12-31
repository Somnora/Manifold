"""Scale-from-zero model aliases (Phase 117): a model name that launches
its own GPU when somebody asks for it.

An autowake alias is a name an operator configures with everything a
launch needs PINNED: the model, the cloud, the instance type, the region,
how long the machine may live and how long it may sit idle. While nothing
serves the model the alias is `sleeping`, which costs nothing unless a
machine from its last wake is still up (it then keeps that machine's
launch_id and refuses to wake; see decide()). A chat request
for the name wakes it: the pinned machine is launched, the model server is
queued on it, and the client is told to come back (HTTP 503, Retry-After).
When the machine has been idle for its timeout, Manifold's ordinary idle
reaper terminates it (rescue first, like any other box) and the alias is
`sleeping` again.

That is spend caused by an API request, so the whole module is built
around five rules. Each one is enforced in exactly one place:

    1. OFF BY DEFAULT.      config.yaml gateway.autowake_enabled must be a
                            literal true. Checked in route() and again in
                            _launch(), right before anything is launched.
    2. NOTHING IS GUESSED.  validate_alias() refuses an alias that does not
                            pin every field; a wake reads the row and adds
                            nothing to it.
    3. EVERY GUARD APPLIES. A wake is `deploy(alias, wake_id)`, which
                            main.py wires to the same code as POST
                            /models/deploy with auto_launch: the planner,
                            then orchestrator.request_launch (policy.yaml,
                            the spend limit, the concurrency limit). This
                            module has no launch call of its own.
    4. A HUMAN CAN GATE IT. When launches need approval (Settings, or
                            require_approval on the alias), the wake stops
                            at an approval card and launches nothing until
                            somebody approves it. Unanswered = denied.
    5. ONE WAKE, ONE BOX.   sleeping -> waking is a guarded UPDATE on the
                            alias's database row (db.claim_autowake_wake),
                            so however many requests arrive together, one
                            of them wakes it and the rest watch. Because
                            the state is in the database, a backend
                            restart mid-wake finds the launch it already
                            made instead of making another.

A refused wake is remembered on the row and answered from there for a
cooldown, so a client that retries every second asks the launch guards one
question per cooldown, not one per request.

A wake that paid for a machine on which the model did not work is counted
(Phase 273). After GIVE_UP_AFTER of them in a row requests wake the alias no
more until a person saves it again. Every other guard looks at one launch,
and each of these is a proper one: a model that crashes at every start would
have had a machine around the clock for as long as some client kept asking.

Layout: the pure decisions come first (validate_alias, wake_stage, decide,
the error builders), then Autowake, the small service that does the I/O
through the database and the callables it is given. It imports nothing
from FastAPI and never talks to a cloud.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Awaitable, Callable, Mapping, Sequence

from .db import LIVE_LAUNCH_STATUSES
from .hub_links import not_a_name
from .providers.base import cloud_name
from .gateway_router import (
    ALIAS_NAME_RE,
    Endpoint,
    Resolution,
    RouteError,
    Target,
    resolve_served,
)

logger = logging.getLogger("manifold.autowake")

STATES = ("sleeping", "waking", "awake")
STAGES = ("awaiting_approval", "provisioning", "loading_model")

# What a client waiting on a wake is told to do: come back in this long.
RETRY_AFTER_SECONDS = 30
# How long the request that STARTS a wake waits for the launch guards'
# answer, so a refusal reaches the caller that caused it. The guards
# normally answer in a second or two; past this the caller is told
# "waking" and the answer is read from the alias on its next request.
DECISION_WAIT_SECONDS = 15.0
# While a request is held open (gateway.autowake_wait_seconds), how often
# the model server is asked whether it is ready.
HOLD_POLL_SECONDS = 1.0

# One more try, because a single machine can be a bad one. Twice the same is
# no accident.
GIVE_UP_AFTER = 2

REQUIRED_FIELDS = ("name", "model_id", "provider", "instance_type", "region",
                   "max_active_seconds", "idle_timeout_seconds")
OPTIONAL_FIELDS = ("filesystem", "max_lifetime_seconds", "require_approval",
                   "options")
# The serving choices POST /models/deploy takes, minus allow_remote_code:
# running a model repo's own Python is not something an unattended wake
# may opt into.
OPTION_FIELDS = ("workload", "target_context", "engine_preference",
                 "quant_preference", "prefix_caching", "max_num_seqs",
                 "enable_lora")
_REF_PREFIXES = ("local:", "api:", "cli:", "instance:")
MAX_AUTOWAKE_ALIASES = 32

# A task in one of these states still is, or may become, the model server.
_LIVE_TASK_STATUSES = ("queued", "running")
# Refusals that can clear up on their own (a slot frees, a cloud comes
# back). Only these carry a Retry-After: telling a client to retry a
# policy denial would be inviting a loop that can never succeed.
_TRANSIENT_REFUSALS = frozenset({
    "concurrency", "budget", "principal_budget", "provider",
    "launch_failed", "error"})


class AutowakeConfigError(ValueError):
    """The alias configuration is not acceptable; the message says why."""


class AliasBusy(Exception):
    """The alias is waking, awake or still attached to a machine, so its
    configuration cannot be replaced right now."""


class WakeRefused(Exception):
    """The wake did not launch anything. `reason` is the sentence for the
    caller; `code` says which check refused (the launch guard's own
    reason_code where there is one)."""

    def __init__(self, reason: str, code: str = "refused"):
        super().__init__(reason)
        self.reason = reason
        self.code = code


# ---------------------------------------------------------------------------
# configuration (pure)
# ---------------------------------------------------------------------------


def _number(raw: Mapping, key: str, low: float, high: float) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AutowakeConfigError(f"'{key}' is required: a number of seconds")
    if not low <= value <= high:
        raise AutowakeConfigError(
            f"'{key}' must be between {low:.0f} and {high:.0f} seconds, "
            f"got {value}")
    return float(value)


def validate_alias(raw, *, providers: Sequence[str],
                   idle_bounds: tuple[float, float],
                   active_bounds: tuple[float, float],
                   lifetime_bounds: tuple[float, float] | None = None,
                   taken_names: Sequence[str] = ()) -> dict:
    """One autowake alias, checked and normalised. Raises
    AutowakeConfigError.

        {"name": "manifold/coder", "model_id": "Qwen/Qwen3-8B",
         "provider": "lambda", "instance_type": "gpu_1x_a10",
         "region": "us-west-1", "max_active_seconds": 14400,
         "idle_timeout_seconds": 900}

    Every field in REQUIRED_FIELDS must be present: nothing a launch
    needs is filled in later. The numbers are REJECTED when out of range,
    not clamped, so the number stored is the number that will apply.
    `provider` must be one registered cloud ("all" is a planning word,
    not a place to launch). `filesystem` is optional and "" means scratch
    only. `max_lifetime_seconds` is optional (the wall-clock ceiling
    from launch; needed where policy.yaml requires one) and null means
    none is set. `require_approval: true` gates this alias's wakes even when
    Settings does not gate launches; it cannot remove a gate.
    """
    if not isinstance(raw, dict):
        raise AutowakeConfigError("expected an object describing one alias")
    unknown = set(raw) - set(REQUIRED_FIELDS) - set(OPTIONAL_FIELDS)
    if unknown:
        raise AutowakeConfigError(
            f"unknown field(s): {', '.join(sorted(unknown))}")
    missing = [f for f in REQUIRED_FIELDS if raw.get(f) in (None, "")]
    if missing:
        raise AutowakeConfigError(
            f"missing required field(s): {', '.join(missing)}. An autowake "
            f"alias pins everything its launch needs; nothing is filled in "
            f"when it wakes.")
    name = raw["name"]
    if not isinstance(name, str) or not ALIAS_NAME_RE.match(name):
        raise AutowakeConfigError(
            f"alias name {name!r}: use 1-128 characters from letters, "
            f"digits and . _ : / @ -, starting with a letter or digit")
    if name.startswith(_REF_PREFIXES):
        raise AutowakeConfigError(
            f"alias name {name!r} may not start with "
            f"{', '.join(_REF_PREFIXES)}")
    if name in taken_names:
        raise AutowakeConfigError(
            f"'{name}' is already a model alias (PUT /gateway/aliases). "
            f"One name cannot be both.")
    out: dict = {"name": name}
    for key, limit in (("model_id", 300), ("provider", 64),
                       ("instance_type", 128), ("region", 128)):
        value = raw[key]
        if not isinstance(value, str) or not value.strip() \
                or len(value) > limit:
            raise AutowakeConfigError(
                f"'{key}' must be a non-empty string of at most {limit} "
                f"characters")
        out[key] = value.strip()
    if link := not_a_name(out["model_id"]):
        raise AutowakeConfigError(f"'model_id' {link}")
    if out["model_id"] == name:
        raise AutowakeConfigError(
            "the alias name and model_id are the same; an alias must be a "
            "different name from the model it wakes")
    if out["provider"] not in providers:
        raise AutowakeConfigError(
            f"unknown provider '{out['provider']}'. An alias launches on "
            f"one cloud: {', '.join(sorted(providers))}")
    filesystem = raw.get("filesystem", "")
    if not isinstance(filesystem, str) or len(filesystem) > 128:
        raise AutowakeConfigError(
            "'filesystem' must be a string (\"\" for scratch only)")
    out["filesystem"] = filesystem.strip()
    if out["model_id"].startswith("/") and not out["filesystem"]:
        raise AutowakeConfigError(
            f"{out['model_id']} is on a filesystem, and a machine has only the one "
            f"that it is launched with: say which one with 'filesystem'")
    out["max_active_seconds"] = _number(raw, "max_active_seconds",
                                        *active_bounds)
    out["idle_timeout_seconds"] = _number(raw, "idle_timeout_seconds",
                                          *idle_bounds)
    if out["idle_timeout_seconds"] > out["max_active_seconds"]:
        raise AutowakeConfigError(
            "idle_timeout_seconds is longer than max_active_seconds, so "
            "the idle timeout could never fire")
    out["max_lifetime_seconds"] = None
    if raw.get("max_lifetime_seconds") is not None:
        low, high = lifetime_bounds or active_bounds
        out["max_lifetime_seconds"] = _number(
            raw, "max_lifetime_seconds", low, high)
    require_approval = raw.get("require_approval", False)
    if not isinstance(require_approval, bool):
        raise AutowakeConfigError(
            "'require_approval' must be true or false")
    out["require_approval"] = require_approval
    options = raw.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise AutowakeConfigError("'options' must be an object")
    extra = set(options) - set(OPTION_FIELDS)
    if extra:
        raise AutowakeConfigError(
            f"unknown option(s): {', '.join(sorted(extra))}. Allowed: "
            f"{', '.join(OPTION_FIELDS)}")
    out["options"] = {k: v for k, v in options.items() if v is not None}
    return out


# ---------------------------------------------------------------------------
# state (pure)
# ---------------------------------------------------------------------------


def wake_tag(wake_id: str) -> str:
    """The marker a wake writes into its launch's purpose, and looks for
    after a restart."""
    return f"[wake {wake_id}]"


def wake_purpose(alias: Mapping, wake_id: str) -> str:
    return f"autowake alias {alias['name']} {wake_tag(wake_id)}"[:200]


def wake_stage(row: Mapping, launch: Mapping | None) -> str:
    """Where a waking alias is. `provisioning` covers everything from the
    launch guards being asked to the instance passing its health checks;
    `loading_model` is an active instance whose model server is not
    answering yet."""
    if row.get("approval_id"):
        return "awaiting_approval"
    if launch is not None and launch.get("status") == "active":
        return "loading_model"
    return "provisioning"


def eta_note(stage: str, *, approval_timeout_seconds: float = 0) -> str:
    """What can honestly be said about how long is left. Manifold measures
    none of these waits in advance, so the note says what the wait depends
    on and never names a number it does not have."""
    if stage == "awaiting_approval":
        return (f"Waiting for a person to approve the launch in Manifold. "
                f"Nothing is launched until they do, and the request is "
                f"denied if nobody answers within "
                f"{approval_timeout_seconds / 60:.0f} minutes.")
    if stage == "loading_model":
        return ("The instance is up and the model server is starting. How "
                "long that takes depends on the model's size and on "
                "whether its weights are already cached; Manifold has no "
                "estimate.")
    return ("The GPU instance is being launched and booted. Boot time "
            "depends on the cloud and the machine (minutes for a single "
            "GPU, longer for large multi-GPU types); Manifold has no "
            "estimate for this one.")


def _parse(iso: str | None) -> datetime | None:
    if not iso:
        return None
    try:
        moment = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def seconds_since(iso: str | None, now: datetime) -> float | None:
    """Seconds from `iso` to `now`, or None when `iso` is not a time."""
    moment = _parse(iso)
    return None if moment is None else (now - moment).total_seconds()


def cooldown_left(row: Mapping, now: datetime, cooldown: float) -> float:
    """Seconds until a refused alias may try to wake again; 0 when it may.
    An unreadable timestamp counts as a refusal made just now, because
    the alternative is retrying the guards on every request."""
    if not row.get("last_refusal"):
        return 0.0
    age = seconds_since(row.get("last_refusal_at"), now)
    if age is None:
        return cooldown
    return max(0.0, cooldown - age)


def failed_wakes_now(row: Mapping, now: datetime) -> int:
    """How many wakes in a row paid for a machine in vain, with the one that
    just failed. One whose model answered for as long as the machine may stand
    idle was worth its money, and the count starts again."""
    served = seconds_since(row.get("awake_at"), now)
    if served is not None and served >= row["idle_timeout_seconds"]:
        return 0
    return (row.get("failed_wakes") or 0) + 1


def gave_up(row: Mapping) -> bool:
    return (row.get("failed_wakes") or 0) >= GIVE_UP_AFTER


def create_unconfirmed(launch: Mapping | None) -> bool:
    """Did this launch fail on a create call whose outcome is unknown,
    with nobody having settled it since?

    A create that timed out, or that the cloud failed in the middle of,
    may have started a machine whose id nobody ever learned (the
    orchestrator records create_unconfirmed_at, and no instance id). The
    reconcile sweep settles it: it binds the machine to the launch when
    one appears (then the launch has an instance id, and the rule below
    takes over), or stamps resolved_at when none has appeared after a
    grace period.
    """
    return (launch is not None and launch.get("status") == "failed"
            and not launch.get("lambda_instance_id")
            and bool(launch.get("create_unconfirmed_at"))
            and not launch.get("resolved_at"))


def machine_may_be_up(launch: Mapping | None) -> bool:
    """Did this launch end 'failed' with a machine that may still be
    running, which nobody has seen stop since?

    A boot timeout, a provisioning timeout, an 'unhealthy' boot or a cloud
    that reports an error all mark the launch failed WITHOUT terminating
    the box (the orchestrator says "it may still be running and cost money").
    Such a launch is over, but its machine may not be. It stops counting
    only once the reconcile sweep records the machine gone: terminated_at
    when a stop was observed, resolved_at when it found the box missing.

    So does a launch whose create call has an unknown outcome
    (create_unconfirmed): it has no instance id, and that is NOT evidence
    that no machine was started (review, round two).
    """
    if create_unconfirmed(launch):
        return True
    return (launch is not None and launch.get("status") == "failed"
            and bool(launch.get("lambda_instance_id"))
            and not launch.get("terminated_at")
            and not launch.get("resolved_at"))


@dataclass(frozen=True)
class Decision:
    """What the reconciler should do with one alias row. `fields` are the
    state columns to write; `action` names any step beyond that."""
    action: str = "none"      # none | update | launch | expire | recover
    fields: dict = field(default_factory=dict)
    audit: tuple[str, str] | None = None        # (action, detail)


def _asleep(now_iso: str, *, refusal: tuple[str, str] | None = None,
            keep_launch: bool = False) -> dict:
    """The columns of an alias going (back) to sleep."""
    fields = {"state": "sleeping", "approval_id": None, "task_id": None,
              "awake_at": None, "last_slept_at": now_iso}
    if not keep_launch:
        fields["launch_id"] = None
        fields["instance_id"] = None
    if refusal is not None:
        fields["last_refusal"], fields["last_refusal_code"] = refusal
        fields["last_refusal_at"] = now_iso
    return fields


def decide(row: Mapping, *, launch: Mapping | None, task: Mapping | None,
           ready: bool | None, approval: Mapping | None, in_flight: bool,
           enabled: bool, now: datetime,
           approval_timeout_seconds: float) -> Decision:
    """Bring one alias row back in line with the launch, task and approval
    it points at. Pure: it reads only its arguments.

    launch / task / approval are the rows the alias names (None when the
    id is unset or the row is gone). ready is whether the task's model
    server is answering (None = not asked this time, which never counts
    as ready). in_flight is whether this process is, right now, between
    claiming the wake and recording its launch.
    """
    name = row["name"]
    state = row["state"]
    now_iso = now.isoformat(timespec="seconds")
    launch_live = launch is not None \
        and launch.get("status") in LIVE_LAUNCH_STATUSES
    task_live = task is not None and task.get("status") in _LIVE_TASK_STATUSES
    instance_id = (launch or {}).get("lambda_instance_id")

    def launch_ended() -> str:
        if launch is None:
            return f"its launch {row.get('launch_id')} no longer exists"
        return (f"its launch {launch['id']} ended as '{launch['status']}'"
                + (f": {launch['error']}" if launch.get("error") else ""))

    def in_vain(what: str, reason: str, code: str, action: str,
                *, keep_launch: bool) -> Decision:
        # A machine was paid for and the model did not work on it.
        count = failed_wakes_now(row, now)
        if count >= GIVE_UP_AFTER:
            code = "gave_up"
            reason = (f"the last {count} wakes each started a machine on which "
                      f"the model did not work, so requests no longer wake "
                      f"this alias. The last time {what.rstrip('.')}. When the "
                      f"cause is mended, save the alias again (Settings, "
                      f"Names for models).")
        fields = _asleep(now_iso, refusal=(reason, code),
                         keep_launch=keep_launch)
        fields["failed_wakes"] = count
        if keep_launch:
            # Named outright: the row may not have learned the id yet.
            fields["instance_id"] = instance_id
        return Decision("update", fields, (action, f"{name}: {reason}"))

    def stranded() -> Decision:
        # The machine is up but nothing on it is (or will become) the
        # model server. The alias sleeps, and KEEPS its launch id: while
        # that launch is live the row cannot be claimed, so a server that
        # keeps failing cannot stack up one machine per retry.
        what = ("no model server was queued on it" if task is None else
                f"its model server task {task['id']} ended as "
                f"'{task['status']}'"
                + (f": {task['error']}" if task.get("error") else ""))
        reason = (f"its machine {f'({instance_id}) ' if instance_id else ''}"
                  f"runs, but {what}. Nothing new is launched "
                  f"while it does: it ends when its idle timeout passes, or "
                  f"when you end it.")
        return in_vain(what, reason, "server_failed", "autowake_stranded",
                       keep_launch=True)

    def failed_but_up() -> Decision:
        # The launch failed, but its machine may still be running and
        # billing (see machine_may_be_up). Same rule as stranded(): keep
        # the launch id, so the row cannot be claimed and the next request
        # cannot launch a second box on top of this one. Clearing it used
        # to let each cooldown add a machine, up to the concurrency limit.
        if create_unconfirmed(launch):
            # No instance id to name: the create's answer was lost.
            reason = (f"{launch_ended().rstrip('.')}. Nothing new is "
                      f"launched until Manifold has found that machine or "
                      f"seen that none was started, which it learns from "
                      f"the cloud's own listing within minutes.")
            # Not counted: nobody knows whether there was a machine.
            fields = _asleep(now_iso, keep_launch=True,
                             refusal=(reason, "launch_outcome_unknown"))
            fields["instance_id"] = instance_id
            return Decision("update", fields,
                            ("autowake_refused", f"{name}: {reason}"))
        reason = (f"{launch_ended().rstrip('.')}. That machine may still be "
                  f"running and cost money, so nothing new is launched until "
                  f"Manifold sees that it is gone.")
        return in_vain(launch_ended(), reason, "launch_failed_instance_up",
                       "autowake_refused", keep_launch=True)

    if state == "sleeping":
        if row.get("launch_id") and not launch_live \
                and not machine_may_be_up(launch):
            return Decision("update",
                            {"launch_id": None, "instance_id": None},
                            ("autowake_sleep",
                             f"{name}: {launch_ended()}"
                             + ("" if gave_up(row)
                                else "; the alias can wake again")))
        if row.get("launch_id") and machine_may_be_up(launch) \
                and instance_id and instance_id != row.get("instance_id"):
            # The machine holding the alias has been named since it went
            # to sleep: an unconfirmed create the reconcile sweep found.
            return Decision("update", {"instance_id": instance_id})
        if row.get("last_refusal_code") == "launch_outcome_unknown" \
                and launch_live and instance_id:
            # The same, and its launch goes on (Phase 298), with the model
            # server that was queued for it. route() finds that one.
            reason = (f"its machine {instance_id} was found after all and is "
                      f"starting. Requests are answered as soon as the model "
                      f"runs there")
            return Decision("update", {
                "instance_id": instance_id, "last_refusal": reason,
                "last_refusal_code": "launch_found_late"},
                ("autowake_found_late", f"{name}: {reason}"))
        return Decision()

    if state == "awake":
        if machine_may_be_up(launch):
            return failed_but_up()
        if not launch_live:
            return Decision("update", {**_asleep(now_iso), "failed_wakes": 0}, (
                "autowake_sleep", f"{name}: {launch_ended()}; sleeping"))
        if not task_live:
            return stranded()
        return Decision()

    # -- waking ---------------------------------------------------------------
    if in_flight:
        return Decision()
    if row.get("approval_id"):
        status = (approval or {}).get("status")
        if not enabled:
            return Decision("expire", _asleep(now_iso, refusal=(
                "autowake was switched off while this wake waited for "
                "approval", "disabled")),
                ("autowake_refused", f"{name}: autowake is disabled"))
        if status == "approved":
            return Decision("launch")
        if status == "pending":
            age = seconds_since(approval.get("created_at"), now)
            if age is not None and age < approval_timeout_seconds:
                return Decision()
            reason = (f"nobody approved the launch within "
                      f"{approval_timeout_seconds / 60:.0f} minutes, so it "
                      f"was denied")
            return Decision("expire", _asleep(
                now_iso, refusal=(reason, "approval_expired")),
                ("autowake_refused", f"{name}: {reason}"))
        if status == "denied":
            reason = "the launch was denied by a person in Manifold"
            code = "approval_denied"
        elif status == "expired":
            reason = "the launch approval expired with no decision"
            code = "approval_expired"
        else:
            reason = "the approval this wake was waiting on no longer exists"
            code = "approval_expired"
        return Decision("update", _asleep(now_iso, refusal=(reason, code)),
                        ("autowake_refused", f"{name}: {reason}"))
    if not row.get("launch_id"):
        # Waking, not waiting on anyone, no launch recorded, and nothing
        # in flight: the backend stopped mid-wake. The service looks for
        # the launch by its wake tag before concluding there is none.
        return Decision("recover")
    if machine_may_be_up(launch):
        return failed_but_up()
    if not launch_live:
        reason = launch_ended()
        if instance_id:         # there was a machine, and it is gone
            return in_vain(reason, reason, "launch_failed",
                           "autowake_refused", keep_launch=False)
        return Decision("update", _asleep(
            now_iso, refusal=(reason, "launch_failed")),
            ("autowake_refused", f"{name}: {reason}"))
    if launch.get("status") != "active":
        if instance_id and instance_id != row.get("instance_id"):
            return Decision("update", {"instance_id": instance_id})
        return Decision()
    if not task_live:
        return stranded()
    if ready:
        return Decision("update", {
            "state": "awake", "awake_at": now_iso,
            "instance_id": instance_id}, (
            "autowake_awake",
            f"{name}: {row['model_id']} is answering on {instance_id}"))
    if instance_id and instance_id != row.get("instance_id"):
        return Decision("update", {"instance_id": instance_id})
    return Decision()


# ---------------------------------------------------------------------------
# what a client is told (pure)
# ---------------------------------------------------------------------------


def waking_error(row: Mapping, launch: Mapping | None, *,
                 approval_timeout_seconds: float) -> RouteError:
    """The 503 for an alias that is on its way up. Truthful in every
    field: instance_id is null until the cloud has named the instance."""
    stage = wake_stage(row, launch)
    instance_id = row.get("instance_id") \
        or (launch or {}).get("lambda_instance_id")
    note = eta_note(stage, approval_timeout_seconds=approval_timeout_seconds)
    return RouteError(
        503, f"Model alias '{row['name']}' is waking ({stage}). {note} "
             f"Retry in {RETRY_AFTER_SECONDS} seconds.",
        "model_waking", "api_error", retry_after=RETRY_AFTER_SECONDS,
        extra={"autowake": {"alias": row["name"], "state": "waking",
                            "stage": stage, "instance_id": instance_id,
                            "eta_note": note}})


def refused_error(row: Mapping, *, retry_in: float) -> RouteError:
    """The 503 for an alias whose last wake was refused. The reason is the
    guard's own sentence. Retry-After is sent only when retrying could
    help."""
    code = row.get("last_refusal_code") or "refused"
    transient = code in _TRANSIENT_REFUSALS and retry_in > 0
    return RouteError(
        503, f"Model alias '{row['name']}' was not woken: "
             f"{row.get('last_refusal')}",
        "autowake_refused", "api_error",
        retry_after=max(1, int(retry_in)) if transient else None,
        extra={"autowake": {"alias": row["name"], "state": row["state"],
                            "refusal": row.get("last_refusal"),
                            "refusal_code": code,
                            "refused_at": row.get("last_refusal_at"),
                            "instance_id": row.get("instance_id")}})


def disabled_error(row: Mapping) -> RouteError:
    return RouteError(
        503, f"Model alias '{row['name']}' is asleep and autowake is "
             f"disabled, so nothing was launched. Set gateway."
             f"autowake_enabled: true in config.yaml and restart Manifold "
             f"to let requests wake it, or deploy {row['model_id']} "
             f"yourself.",
        "autowake_disabled", "api_error",
        extra={"autowake": {"alias": row["name"], "state": row["state"],
                            "enabled": False}})


def sleeping_error(row: Mapping) -> RouteError:
    return RouteError(
        503, f"Model alias '{row['name']}' is asleep. A chat request "
             f"(/v1/chat/completions, /v1/messages or /v1/responses) wakes "
             f"it; this endpoint does not.",
        "model_sleeping", "api_error",
        extra={"autowake": {"alias": row["name"], "state": "sleeping"}})


def describe(row: Mapping, launch: Mapping | None) -> dict:
    """An alias as GET /gateway/autowake-aliases shows it: the pinned
    configuration, then the state. `stage` is present only while waking,
    and `last_refusal` only when one is on record."""
    out = {key: row[key] for key in (
        "name", "model_id", "provider", "instance_type", "region",
        "filesystem", "max_active_seconds", "idle_timeout_seconds",
        "max_lifetime_seconds", "require_approval", "options", "created_by",
        "created_at",
        "updated_at", "state", "launch_id", "task_id", "instance_id",
        "wake_started_at", "woken_by", "awake_at", "last_slept_at")}
    if row["state"] == "waking":
        out["stage"] = wake_stage(row, launch)
        out["approval_id"] = row.get("approval_id")
    if row.get("last_refusal"):
        out["last_refusal"] = {"reason": row["last_refusal"],
                               "code": row.get("last_refusal_code"),
                               "at": row.get("last_refusal_at")}
    out["gave_up"] = gave_up(row)
    return out


# ---------------------------------------------------------------------------
# the service
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Autowake:
    """The alias table, the wake, and the reconciler.

    Everything that touches the outside world arrives as an argument:

    deploy(alias, wake_id) -> {"launch": row, "task": row}
        Plans and launches the alias through the guarded path, or raises
        WakeRefused. main.py wires it to the POST /models/deploy code.
    endpoints() -> the gateway's current list[Endpoint] (async).
    gated() -> whether Settings currently gates launches behind approval.
    notify(kind, title, body, ref) -> the NotificationCenter, or None.
    check(alias) -> what the launch would cost per hour, for the approval card
        (async), or raises WakeRefused for one that would be refused now.
    """

    def __init__(self, *, db, deploy: Callable[[dict, str], Awaitable[dict]],
                 endpoints: Callable[[], Awaitable[Sequence[Endpoint]]],
                 enabled: bool, providers: Callable[[], Sequence[str]],
                 idle_bounds: tuple[float, float],
                 active_bounds: tuple[float, float],
                 lifetime_bounds: tuple[float, float] | None = None,
                 gated: Callable[[], bool] = lambda: True,
                 approval_timeout_seconds: float = 600.0,
                 wait_seconds: float = 0.0,
                 cooldown_seconds: float = 300.0,
                 poll_seconds: float = 5.0,
                 notify: Callable | None = None,
                 check: Callable[[dict], Awaitable[float]] | None = None,
                 now: Callable[[], datetime] = _utc_now,
                 sleep: Callable[[float], Awaitable] = asyncio.sleep):
        self._db = db
        self._deploy = deploy
        self._endpoints = endpoints
        self.enabled = enabled
        self._providers = providers
        self._idle_bounds = idle_bounds
        self._active_bounds = active_bounds
        self._lifetime_bounds = lifetime_bounds
        self._gated = gated
        self._approval_timeout = approval_timeout_seconds
        self._wait_seconds = wait_seconds
        self._cooldown = cooldown_seconds
        self._poll_seconds = poll_seconds
        self._notify = notify or (lambda *args, **kwargs: None)
        self._check = check
        self._now = now
        self._sleep = sleep
        # Wakes this process is launching right now: alias name -> task.
        # In memory on purpose. It answers one question the database
        # cannot ("is somebody still working on this row, or did they
        # die?"), and after a restart the honest answer is "nobody".
        self._flights: dict[str, asyncio.Task] = {}
        self._loop: asyncio.Task | None = None

    # -- configuration -----------------------------------------------------------

    def has(self, name: str) -> bool:
        return bool(name) and self._db.get_autowake_alias(name) is not None

    def names(self) -> list[str]:
        return [row["name"] for row in self._db.list_autowake_aliases()]

    def list(self) -> list[dict]:
        return [describe(row, self._launch_of(row))
                for row in self._db.list_autowake_aliases()]

    def validate(self, raw, *, taken_names: Sequence[str] = ()) -> dict:
        return validate_alias(
            raw, providers=self._providers(), idle_bounds=self._idle_bounds,
            active_bounds=self._active_bounds,
            lifetime_bounds=self._lifetime_bounds, taken_names=taken_names)

    def save(self, alias: dict, *, created_by: str) -> dict:
        """Store a validated alias (see validate). Raises AliasBusy when
        the alias exists and is not at rest."""
        existing = self._db.get_autowake_alias(alias["name"])
        if existing is None and \
                len(self._db.list_autowake_aliases()) >= MAX_AUTOWAKE_ALIASES:
            raise AutowakeConfigError(
                f"at most {MAX_AUTOWAKE_ALIASES} autowake aliases")
        if not self._db.save_autowake_alias(
                {**alias, "created_by": created_by}):
            raise AliasBusy(
                f"alias '{alias['name']}' is {existing['state']}"
                + (f" (launch {existing['launch_id']})"
                   if existing.get("launch_id") else "")
                + ". Its configuration can be replaced once it is asleep "
                  "and its instance is gone.")
        row = self._db.get_autowake_alias(alias["name"])
        return describe(row, None)

    def delete(self, name: str) -> dict | None:
        """Remove the alias. None when there is no such alias. A machine
        it woke is NOT terminated by this: it becomes an ordinary
        instance, still bounded by the idle timeout and max_active it
        was launched with. A pending approval is withdrawn."""
        row = self._db.get_autowake_alias(name)
        if row is None or not self._db.delete_autowake_alias(name):
            return None
        if row.get("approval_id"):
            self._db.decide_approval(row["approval_id"], "expired")
        return describe(row, self._launch_of(row))

    # -- reading the rows an alias points at ---------------------------------------

    def _launch_of(self, row: Mapping) -> dict | None:
        launch_id = row.get("launch_id")
        return self._db.get_launch(launch_id) if launch_id else None

    def _task_of(self, row: Mapping) -> dict | None:
        task_id = row.get("task_id")
        return self._db.get_task(task_id) if task_id else None

    @staticmethod
    def _ready(row: Mapping,
               endpoints: Sequence[Endpoint] | None) -> bool | None:
        if endpoints is None or not row.get("task_id"):
            return None
        return any(ep.task_id == row["task_id"] and ep.ready
                   for ep in endpoints)

    # -- the reconciler ------------------------------------------------------------

    def reconcile(self, name: str,
                  endpoints: Sequence[Endpoint] | None = None) -> dict | None:
        """Bring one alias in line with its launch, task and approval, and
        return the row as it now stands (None when the alias is gone).
        Safe to call from anywhere, any number of times: every write is
        guarded by the wake id the decision was made on."""
        row = self._db.get_autowake_alias(name)
        if row is None:
            return None
        approval = (self._db.get_approval(row["approval_id"])
                    if row.get("approval_id") else None)
        decision = decide(
            row, launch=self._launch_of(row), task=self._task_of(row),
            ready=self._ready(row, endpoints), approval=approval,
            in_flight=name in self._flights, enabled=self.enabled,
            now=self._now(),
            approval_timeout_seconds=self._approval_timeout)
        if decision.action == "none":
            return row
        if decision.action == "launch":
            # Approved. Whoever clears the approval id launches; a second
            # reconciler arriving at the same moment finds it cleared.
            if self._db.take_autowake_approval(name, row["approval_id"]):
                self._start_flight(name, row["wake_id"])
            return self._db.get_autowake_alias(name)
        if decision.action == "recover":
            return self._recover(row)
        if decision.action == "expire":
            self._db.decide_approval(row["approval_id"], "expired")
        if self._db.update_autowake_alias(name, row["wake_id"],
                                          **decision.fields):
            if decision.audit is not None:
                self._db.record_audit("backend", *decision.audit)
            if decision.fields.get("last_refusal_code") == "gave_up":
                self._say_gave_up(name)
        return self._db.get_autowake_alias(name)

    def _say_gave_up(self, name: str) -> None:
        """Nobody may be looking at the client that gets the refusals."""
        row = self._db.get_autowake_alias(name)
        reason = row["last_refusal"]
        self._notify(
            "setup_incomplete", f"Model alias {name} no longer wakes",
            reason[:1].upper() + reason[1:]
            + (f" Its last machine {self._db.machine_name(row['instance_id'])} may "
               f"still run: its idle timeout ends it, or end it yourself."
               if row.get("launch_id") and row.get("instance_id") else ""),
            ref=name)

    def _recover(self, row: dict) -> dict | None:
        """A waking row with no launch on record and nobody working on it.
        Either the backend stopped after the launch was admitted (find it
        by the wake's tag and carry on) or before (nothing was launched;
        the alias simply goes back to sleep)."""
        name, wake_id = row["name"], row["wake_id"]
        launch = self._db.find_launch_by_purpose_tag(wake_tag(wake_id))
        if launch is not None:
            task = self._db.task_for_launch(launch["id"])
            self._db.update_autowake_alias(
                name, wake_id, launch_id=launch["id"],
                task_id=(task or {}).get("id"),
                instance_id=launch.get("lambda_instance_id"))
            self._db.record_audit(
                "backend", "autowake_recovered",
                f"{name}: found launch {launch['id']} from the wake a "
                f"restart interrupted; no second launch was made")
            # Judge the recovered row straight away (it may already have
            # failed, or be up with no server).
            return self.reconcile(name)
        fields = _asleep(self._now().isoformat(timespec="seconds"))
        if self._db.update_autowake_alias(name, wake_id, **fields):
            self._db.record_audit(
                "backend", "autowake_sleep",
                f"{name}: the wake was interrupted before anything was "
                f"launched; sleeping")
        return self._db.get_autowake_alias(name)

    async def reconcile_all(self) -> None:
        rows = self._db.list_autowake_aliases()
        if not rows:
            return
        endpoints = None
        if any(r["state"] == "waking" and r.get("task_id") for r in rows):
            # Only a waking alias needs to know whether its server is
            # answering yet; do not probe every model for nothing.
            endpoints = await self._endpoints()
        for row in rows:
            try:
                self.reconcile(row["name"], endpoints)
            except Exception:   # noqa: BLE001 - one bad row, not all of them
                logger.exception("autowake reconcile failed for %s",
                                 row["name"])

    def start(self) -> None:
        """Start the background reconciler. Its first pass is what picks
        a wake back up after a restart."""
        if self._loop is None:
            self._loop = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            try:
                await self.reconcile_all()
            except asyncio.CancelledError:
                raise
            except Exception:   # noqa: BLE001 - the loop must survive
                logger.exception("autowake reconcile pass failed")
            await self._sleep(self._poll_seconds)

    async def stop(self) -> None:
        tasks = [t for t in (self._loop, *self._flights.values())
                 if t is not None]
        self._loop = None
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    # -- the wake ------------------------------------------------------------------

    def _refuse(self, name: str, wake_id: str | None, reason: str,
                code: str) -> None:
        fields = _asleep(self._now().isoformat(timespec="seconds"),
                         refusal=(reason, code))
        if self._db.update_autowake_alias(name, wake_id, **fields):
            self._db.record_audit("backend", "autowake_refused",
                                  f"{name}: [{code}] {reason}"[:500])

    def _creator_problem(self, row: Mapping) -> str | None:
        """A wake is judged under the limits of whoever configured the
        alias. If that key has since been revoked, its alias does not go
        on spending in its name."""
        principal = self._db.principal_by_name(row["created_by"])
        if principal is not None and principal.get("revoked_at"):
            return (f"the key that configured this alias "
                    f"('{row['created_by']}') has been revoked. An "
                    f"operator must save the alias again to take it over.")
        return None

    def _start_flight(self, name: str, wake_id: str) -> asyncio.Task:
        task = self._flights.get(name)
        if task is None:
            task = asyncio.create_task(self._launch(name, wake_id))
            self._flights[name] = task
            task.add_done_callback(
                lambda done, key=name: self._flight_done(key, done))
        return task

    def _flight_done(self, name: str, task: asyncio.Task) -> None:
        if self._flights.get(name) is task:
            del self._flights[name]

    async def _launch(self, name: str, wake_id: str) -> None:
        """The one place a wake turns into a launch. Runs as its own task,
        never inside a request: a client hanging up must not be able to
        cancel it between "launch admitted" and "launch recorded"."""
        row = self._db.get_autowake_alias(name)
        if row is None or row["wake_id"] != wake_id \
                or row["state"] != "waking" or row.get("launch_id") \
                or row.get("approval_id"):
            return
        if not self.enabled:
            self._refuse(name, wake_id, "autowake is disabled", "disabled")
            return
        # Asked again here, not only when the wake began: an approval can
        # wait for minutes, and the key that saved the alias may be revoked
        # meanwhile. A wake never launches in a revoked principal's name.
        problem = self._creator_problem(row)
        if problem is not None:
            self._refuse(name, wake_id, problem, "creator_revoked")
            return
        try:
            result = await self._deploy(row, wake_id)
        except WakeRefused as exc:
            self._refuse(name, wake_id, exc.reason, exc.code)
            return
        except asyncio.CancelledError:
            # Shutting down mid-wake. The row stays `waking`; the next
            # start looks for the launch by its tag (see _recover).
            raise
        except Exception as exc:   # noqa: BLE001 - recorded, never raised
            logger.exception("autowake wake of %s failed", name)
            self._refuse(
                name, wake_id,
                f"the wake failed unexpectedly ({type(exc).__name__}); "
                f"see the backend log", "error")
            return
        launch, task = result["launch"], result["task"]
        recorded = self._db.update_autowake_alias(
            name, wake_id, launch_id=launch["id"], task_id=task["id"],
            instance_id=launch.get("lambda_instance_id"),
            last_refusal=None, last_refusal_code=None, last_refusal_at=None)
        if recorded:
            self._db.record_audit(
                "backend", "autowake_launch",
                f"{name}: launch {launch['id']} "
                f"({row['instance_type']} in {row['region']}, "
                f"{row['provider']}) and task {task['id']} for "
                f"{row['model_id']}; wake {wake_id}")
        else:
            # Deleted while its launch was being admitted. Nothing is
            # hidden: the launch is an ordinary one now, with the idle
            # timeout and max_active it was given.
            self._db.record_audit(
                "backend", "autowake_orphaned_launch",
                f"{name}: the alias was removed during its wake; launch "
                f"{launch['id']} continues as an ordinary instance")

    async def _begin_wake(self, row: dict, principal: str) -> None:
        """sleeping -> waking, for the one request that wins the claim."""
        name = row["name"]
        problem = self._creator_problem(row)
        if problem is not None:
            self._refuse(name, row["wake_id"], problem, "creator_revoked")
            return
        asks = row["require_approval"] or self._gated()
        rate = None
        if asks and self._check:
            # Before the claim: from there to the card nothing may wait. And
            # nobody is asked for what the budget would refuse (Phase 329).
            try:
                rate = await self._check(row)
            except WakeRefused as exc:
                self._refuse(name, row["wake_id"], exc.reason, exc.code)
                return
        wake_id = uuid.uuid4().hex[:12]
        if not self._db.claim_autowake_wake(name, wake_id, principal):
            return      # another request claimed it first; just report
        self._db.record_audit(
            "backend", "autowake_wake",
            f"{name}: woken by a request from {principal}; wake {wake_id}")
        if asks:
            args = {"alias": name, "model_id": row["model_id"],
                    "provider": row["provider"],
                    "instance_type": row["instance_type"],
                    "region": row["region"],
                    **({"hourly_rate_usd": rate} if rate is not None else {}),
                    "max_active_seconds": row["max_active_seconds"],
                    "idle_timeout_seconds": row["idle_timeout_seconds"],
                    "max_lifetime_seconds": row["max_lifetime_seconds"],
                    "requested_by": principal}
            approval_id = self._db.create_approval(
                f"autowake:{name}", 0, "launch_gpu", args)
            self._db.update_autowake_alias(name, wake_id,
                                           approval_id=approval_id)
            self._db.record_audit(
                "backend", "approval_requested",
                f"autowake alias {name}: launch {row['instance_type']} in "
                f"{row['region']} for {row['model_id']} (id {approval_id})")
            self._notify(
                "approval_requested",
                f"Model alias {name} wants to launch a GPU",
                f"{self._db.gpu_words(row['provider'], row['instance_type'])} in "
                f"{row['region']} ({cloud_name(row['provider'])}"
                + (f", ${rate:.2f} per hour" if rate is not None else "")
                + f") to serve {row['model_id']}. Nothing "
                f"is launched until you decide; it is denied after "
                f"{self._approval_timeout / 60:.0f} minutes.",
                ref=approval_id)
            return
        self._start_flight(name, wake_id)

    # -- the gateway hook ----------------------------------------------------------

    def _awake_resolution(self, row: Mapping,
                          endpoints: Sequence[Endpoint]) -> Resolution:
        targets = tuple(Target(ep, ep.base_name) for ep in endpoints
                        if ep.task_id == row["task_id"])
        if not targets:
            raise RouteError(
                503, f"Model alias '{row['name']}' is awake on "
                     f"{row.get('instance_id')}, but its model server "
                     f"cannot be reached right now. Try again shortly.",
                "connection_lost", "api_error", retry_after=5)
        return Resolution("instance", row["name"], "autowake", targets,
                          alias=row["name"])

    def _waking_error(self, row: Mapping) -> RouteError:
        return waking_error(row, self._launch_of(row),
                            approval_timeout_seconds=self._approval_timeout)

    async def _hold(self, row: dict) -> Resolution | None:
        """Hold a request open while the alias's model finishes loading
        (gateway.autowake_wait_seconds, never more than 45). Returns the
        route once the server answers, or None when the time is up.

        The limit is wall-clock time, not the sum of the pauses: each
        look at the model servers can itself take seconds (a readiness
        probe that is not answering waits up to
        gateway.readiness_wait_seconds), and counting only the pauses let
        a 45-second hold run past two minutes, beyond the 60 seconds most
        HTTP clients wait (review). The pauses are still counted too, so a
        test with an instant sleep ends at the same limit."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._wait_seconds
        waited = 0.0
        name = row["name"]
        while waited < self._wait_seconds:
            step = min(HOLD_POLL_SECONDS, self._wait_seconds - waited,
                       max(0.0, deadline - loop.time()))
            await self._sleep(step)
            waited += step
            left = deadline - loop.time()
            if left <= 0:
                return None
            try:
                # asyncio.timeout, not wait_for: this hold is on a harness
                # run's path when its alias is waking, and on Python 3.11
                # wait_for can swallow a cancel that arrives just after the
                # call finished (review rounds 25 and 26).
                async with asyncio.timeout(left):
                    endpoints = await self._endpoints()
            except asyncio.TimeoutError:
                return None
            row = self.reconcile(name, endpoints)
            if row is None or row["state"] == "sleeping":
                return None
            if row["state"] == "awake":
                return self._awake_resolution(row, endpoints)
        return None

    async def route(self, name: str, endpoints: Sequence[Endpoint], *,
                    principal: str, allow_wake: bool) -> Resolution:
        """Where a request for autowake alias `name` goes. Returns the
        route when the model is being served; otherwise raises the
        RouteError that tells the client the truth (waking, refused,
        disabled, asleep), starting a wake first when one is allowed.

        allow_wake is True only for the chat routes: counting tokens or
        asking for embeddings never starts a machine.
        """
        row = self.reconcile(name, endpoints)
        if row is None:
            raise RouteError(404, f"Model '{name}' is not being served.",
                             "model_not_found")
        if row["state"] == "awake":
            return self._awake_resolution(row, endpoints)

        if row["state"] == "sleeping":
            # Something else already serves the pinned model (a deploy
            # made by hand, say). Use it: launching a second copy for
            # the sake of the alias would be spend with no purpose.
            elsewhere = resolve_served(row["model_id"], endpoints)
            if elsewhere is not None:
                return Resolution("instance", name, "autowake_served",
                                  elsewhere.targets, alias=name)
            if not self.enabled:
                raise disabled_error(row)
            if not allow_wake:
                raise sleeping_error(row)
            if gave_up(row):
                raise refused_error(row, retry_in=0)
            left = cooldown_left(row, self._now(), self._cooldown)
            if row.get("launch_id") or left > 0:
                # A machine from the last wake is still up, or the last
                # refusal is recent: answer from the row, ask no guard.
                raise refused_error(row, retry_in=left)
            await self._begin_wake(row, principal)
            row = self._db.get_autowake_alias(name)
            if row is None:         # deleted while this request was here
                raise RouteError(404, f"Model '{name}' is not being "
                                      f"served.", "model_not_found")

        # Waking (just now, or already). Wait briefly for the launch
        # guards' answer so a refusal reaches the caller that caused it;
        # requests that arrive meanwhile wait on the same launch.
        flight = self._flights.get(name)
        if flight is not None:
            await asyncio.wait({flight}, timeout=DECISION_WAIT_SECONDS)
            row = self._db.get_autowake_alias(name) or row
        if row["state"] == "sleeping":
            raise refused_error(row, retry_in=cooldown_left(
                row, self._now(), self._cooldown))
        if row["state"] == "waking" and self._wait_seconds > 0 \
                and wake_stage(row, self._launch_of(row)) == "loading_model":
            held = await self._hold(row)
            if held is not None:
                return held
            row = self._db.get_autowake_alias(name) or row
            if row["state"] == "sleeping":
                raise refused_error(row, retry_in=cooldown_left(
                    row, self._now(), self._cooldown))
        if row["state"] == "awake":
            return self._awake_resolution(row, await self._endpoints())
        raise self._waking_error(row)
