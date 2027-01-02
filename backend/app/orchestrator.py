"""Launch orchestration: validation -> guards -> retry -> persistence -> connection.

This module is the single path to a running instance. Every client — the
dashboard, the MCP server (Phase 6), anything else — goes through
Orchestrator.request_launch, so the guards here cannot be bypassed.

Control flow for a launch:

1. VALIDATE   connection mode is available; instance type exists; the
              filesystem exists and its region matches the requested region
              (filesystems are region-locked and attach only at launch).
2. GUARDS     max concurrent instances, then max hourly spend, both computed
              against LIVE instances from the Lambda API. Violations reject
              the request with 409 — nothing is ever queued silently.
3. PERSIST    a launches row is created; every later transition (retrying,
              booting, active, failed) updates it, so the dashboard can
              always show what is happening. The API returns 202 here.
4. RETRY      in the background: one "attempt" tries the requested type and
              then each budget-safe fallback type once. Capacity errors move
              to the next candidate; any other error fails the launch
              immediately. Between attempts: exponential backoff, capped.
5. BOOT       poll the instance until it is "active" with an IP (or time out).
6. CONNECT    ask the launch's ConnectionManager for the dial target (the
              only mode-specific step) and start a ManagedConnection, which
              keeps itself alive with reconnect+backoff from then on.
7. PROVISION  the launch stays "booting" until the box says its own setup
              finished (cloud-init: driver, Docker, runtime). Only
              then does it become "active". SSH answering is not the same
              fact as the machine being usable - see sweep_provisioning.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import math
import os
import random
import uuid
import re
import sqlite3
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable, Collection

import httpx

from . import cluster_firewall
from . import cluster_mesh
from . import engine_options
from .auth import current_principal
from .awake import Awake
from .cloud_listing import ANSWER_SECONDS, CloudListing
from .machine_names import gpu_of, short_gpu
from . import mesh_stage
from . import templates as templates_mod
from .cloud_init import (BOOT_TIMES_PROBE, DEFAULT_LOGIN_USER, SETUP_STEP_PROBE,
                         build_user_data, describe_boot, describe_step)
from .config import CLUSTER_MESH_MODES, Settings
from .counted import counted
from .data_safety import (
    FRESH_SECONDS,
    GIB,
    HOME_FILES_NAMED,
    as_root,
    backup_destination,
    copy_command,
    describe_home,
    describe_others,
    describe_size,
    describe_unsaved,
    in_scope,
    local_path,
    look_for_files_command,
    look_in_home_command,
    measure_copies_command,
    not_read,
    plan_local_transfer,
    readable,
    real_name,
    read_copies_size,
    read_use,
    remote_path,
    saved_as,
    split_declared_cache,
    summarize,
    version,
    what_was_found,
)
from .connections import (
    CONNECTION_MODES,
    CommandTimeout,
    ConnectionManager,
    ConnectionState,
    DirectSSHConnectionManager,
    HostKeyStore,
    ManagedConnection,
    NoConnection,
    TailscaleConnectionManager,
    backoff_delay,
)
from .db import LIVE_LAUNCH_STATUSES, Database, node_status_from_launch, utcnow
from .disk import disk_is_full, hash_file, keep_room
from .estimates import free_instead, is_arm
from .lambda_api import (
    FILESYSTEM_NAME,
    KNOWN_REGIONS,
    FilesystemInfo,
    InstanceInfo,
    InstanceTypeInfo,
    LambdaAPIError,
    LambdaClient,
)
from .model_client import ModelClient, RealModelClient
from .model_compiler import gpu_arch
from . import volumes as vol
from .sidecar_client import RealSidecarClient, SidecarClient, SidecarError
from .uploads import UploadRefused, sha256_there
from .ide_attach import remove_ssh_config_block
from .providers import ProviderRegistry
from .providers.base import (ProviderAuthRefused, ProviderCapacityError,
                             ProviderCreateUnconfirmed, ProviderError,
                             ProviderTurnedAway, ProviderUnavailable,
                             ProviderUnreachable, cloud_name)
from .providers.gcp_catalog import zone_to_region

logger = logging.getLogger("manifold.orchestrator")

# The end of a file's name while it is being saved to this computer.
ARRIVING = ".manifold-part"


def forget_arriving(folder: Path) -> None:
    """Delete what arrived of files that are not all here."""
    for left in folder.rglob("*" + ARRIVING):
        left.unlink()


def _pin_name(conn) -> str:
    """The name a connection's host key is pinned under: "[host]:port" for
    a non-default SSH port, the bare host otherwise (Phase 117). A
    connection object that predates the port (a test double) pins under
    its host, which is what the default port gives anyway."""
    return getattr(conn, "host_key_name", None) or conn.host

# Statuses that end a boot: keep waiting for one of these is pointless, the
# launch has failed.
BOOT_ABORT_STATUSES = ("terminated", "terminating", "preempted", "unhealthy")

# ...and the subset of those that mean the box has actually STOPPED, so the
# pipeline may record an observed stop time (see _wait_until_active).
# 'unhealthy' is deliberately absent: an unhealthy instance is still running
# and still billing, and calling that a stop would under-report the cost.
OBSERVED_STOP_STATUSES = ("terminated", "terminating", "preempted")

# Phase 103: how many filesystems may be attached BEYOND the primary one.
# Lambda does not publish its own attach limit, so this is Manifold's cap,
# not theirs - a number we can state in a refusal instead of letting a
# launch fail minutes later at the API with something opaque.
MAX_EXTRA_FILESYSTEMS = 4

# GPU sampling without the sidecar's program (gpu_metrics_via_ssh): one CSV line per GPU.
NVIDIA_SMI_METRICS = (
    "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu "
    "--format=csv,noheader,nounits"
)

# How long after a create call with an unknown outcome a machine from it
# may still be missing from its cloud's listing before the sweep concludes
# none was started (Phase 117 review). A create the cloud did accept shows
# up in its listing within seconds on Lambda, GCP and Shadeform alike;
# this is several times that, because concluding "nothing" too early is
# what lets an autowake alias launch a second machine.
UNCONFIRMED_CREATE_GRACE_SECONDS = 300.0

# Written with a create's known outcome: the call answered (an instance id,
# or a refusal that means nothing was started), so the stamp made before
# the call (see _launch_with_retry) no longer stands for anything.
_NO_CREATE_PENDING = {"create_unconfirmed_at": None,
                      "create_unconfirmed_name": None}
# Begins what a launch's error says about a create that got no answer. It is
# replaced once Manifold has looked for the machine.
_NOT_KNOWN = ". Whether a machine was started"

# Lambda takes one launch in 12 seconds, at most five a minute. A cluster asks
# for all its nodes at once, so a launch that was turned away waits for its turn:
# this long, or up to twice as long, and so many times.
LAUNCH_TURN_SECONDS = 12.0
LAUNCH_TURNS = 30
# So often is a cloud asked again that could not be reached: about three minutes.
# After a sleep this computer has no network for the first seconds.
UNREACHED_TURNS = 10

# Launch statuses in which a create call may be in flight right now.
CREATE_IN_FLIGHT_STATUSES = ("launching", "retrying")

# How long stop_launch waits for a cloud that is answering a create. Below the
# 30 seconds after which the dashboard stops waiting for its own backend.
STOP_LAUNCH_SECONDS = 20.0

# -- the provisioning gate's three questions (Phase 110) -----------------------
#
# "The provider says RUNNING" is not "the machine is ready". On Lambda the two
# nearly coincide; on a stock-Ubuntu GCE image sshd answers minutes before
# cloud-init has finished building the NVIDIA driver and installing Docker.
# These are the cheapest questions that tell the
# difference, asked over the managed connection.

# 1. Did OUR cloud-init run to completion? The script sets -e, so the marker
#    exists only if every line before it succeeded. Durable path on purpose
#    (see cloud_init.py): /var/run is tmpfs and a reboot would erase it.
INIT_MARKER_PROBE = "test -f /var/lib/manifold/init-done"

# 2. If not: has cloud-init itself given up the boot? Weaker evidence - a
#    reboot rewrites boot-finished at the end of the NEXT boot while the
#    per-instance user-data script stays incomplete - so it is only ever the
#    fallback that stops us waiting forever on a billing box.
CLOUD_INIT_DONE_PROBE = "test -f /var/lib/cloud/instance/boot-finished"

# 3. Can THIS SSH session use the docker socket? Supplementary groups are
#    fixed when a session is established, so a connection opened before
#    cloud-init ran `usermod -aG docker ubuntu` is locked out of Docker for
#    its whole life - which is exactly how a live GCE box ended up unable to
#    run any template job. `test -w` honours the POSIX ACL cloud-init sets,
#    so a box the ACL already repaired answers yes and is not redialled. A
#    box with no socket at all answers yes too: there is nothing a redial
#    could fix there (same fail-open rule as the dispatcher's GPU probe).
DOCKER_ACCESS_PROBE = (
    "test ! -e /var/run/docker.sock || test -w /var/run/docker.sock"
)

# For the walk over an instance's disk that answers "what would be lost".
LOOK_FOR_FILES_SECONDS = 120.0

# How often a rescue saves what was made while it saved the rest, and how long
# its last round may take when something is new even then.
RESCUE_ROUNDS = 4
SHORT_ROUND_SECONDS = 30.0

# How long a machine that is still booting may be missing from its cloud's
# answers before its launch is given up (Phase 174). A cloud can need a while
# to list a machine that it has just made.
BOOTING_NOT_LISTED_SECONDS = 300.0

# rsync ends with this when files were gone by the time it came to them: a job
# that still runs deletes its temporary files. Everything else was copied.
RSYNC_FILES_GONE = 24
RSYNC_NOT_EVERYTHING = 23       # some files could not be read or written

# How long a machine is gone before the bell says that it ended without us. One
# answer of a cloud can lack a machine that runs, and a restart takes a moment.
SAY_IT_ENDED_SECONDS = 60.0
# After that a machine that its cloud still lists was not ended by a request
# that got no answer.
UNHEARD_ENDING_SECONDS = 600.0
# How long a termination that a restart cut short waits for the machine, to save
# its files first.
ENDING_WAITS_SECONDS = 600.0
ENDING_LOOKS_EVERY_SECONDS = 2.0
# How long a machine does not answer before it can be restarted from here.
RESTART_AFTER_SECONDS = 120.0

# To add up what the saved copies take. A GPU bills meanwhile, so not for long.
MEASURE_COPIES_SECONDS = 20.0
# How long a launch waits for the SSH session that it asked to be opened again.
REDIAL_SECONDS = 30


ADD_THIS_KEY = ("The launch form on the Machines page can add this computer's key to your "
                "Lambda account.")


class LaunchRejected(Exception):
    """A launch request refused before any Lambda API launch call.

    reason_code labels WHICH check refused. Values: "validation" | "mode" |
    "concurrency" | "budget" | "provider". "provider" covers a cloud that is
    unknown, not set up, or could not be read at all - none of which a retry
    loop can fix, and all of which carry the sentence that does.

    room_later: other machines are in the way, and the same launch passes
    this check once they are ended. A queued job waits then, and fails
    otherwise. The guard that refuses says it, so nobody has to do its
    arithmetic again (Phase 304).
    """

    def __init__(self, status_code: int, detail: str,
                 reason_code: str = "validation", *, room_later: bool = False):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.reason_code = reason_code
        self.room_later = room_later


class TerminationBlocked(Exception):
    """Termination refused: files on the instance could not be saved.

    Raised AFTER the rescue has run and done everything the data-safety
    policy allows (see data_safety.py). `files` is therefore not "files that
    exist" but "files still at risk" — the ones a rescue could not save. The
    report carries what WAS saved, so a client can show both halves.
    """

    def __init__(self, instance_id: str, files: list[dict],
                 report: dict | None = None):
        self.instance_id = instance_id
        self.files = files
        self.report = report or {}
        super().__init__(
            f"{describe_unsaved(files)} on {instance_id} could not be saved; "
            + ("" if self.report.get("local_dir") else
               "save_here=true copies them to the computer that Manifold runs on, ")
            + "force=true terminates anyway and loses them")


class HomeFilesAtRisk(TerminationBlocked):
    """Termination refused: files in the home folder would be deleted, and the
    one who asked has not said that they may be.

    Nothing was done yet, the scratch disk included. `files` names the biggest
    ones, `home` counts them all. Like TerminationRefused it has a key of its
    own, lose_home_files: with force=true the files on the scratch disk would
    not be saved either.
    """

    def __init__(self, instance_id: str, home: dict, kind: str = "Instance"):
        Exception.__init__(
            self,
            f"nothing was terminated: {describe_home(home)} of {instance_id}, "
            f"would be deleted with it, and Manifold does not save that folder. "
            f"Move what you want to keep to /workspace/ephemeral, which is saved "
            f"first, or ask again with lose_home_files=true")
        self.instance_id = instance_id
        self.files = home["files"]
        self.report: dict = {}
        self.home = home
        self.kind = kind


class TurnedOff(TerminationBlocked):
    """Termination refused: the machine is turned off, so nobody can look at
    its files or save them (Phase 262). They are all still on its disk."""

    def __init__(self, instance_id: str, state: str = "turned off"):
        Exception.__init__(
            self,
            f"nothing was deleted: {instance_id} is {state}, so its files "
            f"cannot be saved first, and they would go with it. Start it in the "
            f"cloud's own console and Manifold connects to it again, or pass "
            f"force=true to delete it with its files")
        self.instance_id = instance_id
        self.files: list[dict] = []
        self.report: dict = {}


class TerminationRefused(Exception):
    """Termination refused: this instance belongs to another principal.

    Deliberately NOT folded into force=true. force means "burn it, I accept
    the data loss" and skips the rescue entirely — so if it also waived
    ownership, the one call for taking someone else's box would be the one
    call that destroys their unsaved files without looking. These are two
    different admissions and they get two different keys.

    The override is confirm_owner: the caller must name the principal they
    are overriding, which they can only learn by reading the instance. That
    is the same shape as delete_filesystem's confirm_name, and for the same
    reason — a guard you can clear without looking is a guard that gets
    cleared without looking.
    """

    def __init__(self, instance_id: str, owner: str, purpose: str | None,
                 caller: str, *, kind: str = "Instance"):
        # kind="Cluster" (Phase 118): terminate_cluster checks the owner of
        # the whole cluster once, and says that is what it checked.
        # kind="Job" (Phase 252): the dispatcher's cancel_task.
        # kind="Restart" (Phase 264): restart().
        # kind="Launch" (Phase 247): cancel_launch(), before there is a machine.
        did, end, why = {
            "Job": ("started", "cancelled", ""),
            "Launch": ("requested", "cancelled", ": it may be waited for"),
            "Restart": ("launched", "restarted", ": it stops what runs there"),
        }.get(kind, ("launched", "terminated",
                     ": a box that looks idle may be loading a model"))
        noun = "Instance" if kind == "Restart" else kind
        detail = f" It is described as: {purpose}." if purpose else ""
        whose = (f"{noun} {instance_id} was {did} by {owner!r}, not by "
                 f"{caller!r}.{detail}")
        super().__init__(
            f"{whose} If you are certain it should be "
            f"{end}, pass confirm_owner={owner!r}. Prefer asking its "
            f"owner first{why}."
        )
        # For Autopilot and agent sessions, which cannot pass confirm_owner.
        self.for_a_model = (f"{whose} Nothing was done. Only {owner!r} can end it, or "
                            f"the user on the page: ask them, and do not try again.")
        self.instance_id = instance_id
        self.kind = kind
        self.owner = owner
        self.purpose = purpose
        self.caller = caller


class MachinesLeftRunning(Exception):
    """Machines of ours run where the new key or project does not look (Phase
    446). leave_running=true is the answer that leaves them."""


class RestartRefused(Exception):
    """Why a machine is not restarted (Phase 264), said for a person."""


@dataclass
class LaunchPlan:
    """Everything _run_launch needs, resolved and validated up front."""
    launch_id: str
    region: str
    filesystem: str
    connection_mode: str
    ssh_key_name: str
    types_to_try: list[str]          # requested type first, then fallbacks
    prices: dict[str, int]           # cents/hour per candidate type
    name: str
    provider: str = "lambda"
    # Phase 103: filesystems mounted BESIDE `filesystem`, already validated
    # (they exist, they are in `region`, no duplicates). Only the provider
    # call reads them; every other step still means the primary.
    extra_filesystems: list[str] = field(default_factory=list)
    # The GPU of each candidate in words, for the machine's name.
    gpus: dict[str, str] = field(default_factory=dict)
    fixed_type: bool = False         # config.yaml's fallback types do not count
    # Phase 118: set only for a node of a cluster with MORE than one node.
    # The boot script then puts the host firewall in first (admitting sshd
    # and this UDP port from the public network), and a tailscale mesh
    # carries the auth key whatever the connection mode: the mesh is its
    # own axis, and connection modes still differ only in the dial target.
    mesh_mode: str | None = None
    mesh_port: int | None = None


@dataclass
class LaunchAdmission:
    """A launch that passed every check, not yet written (Phase 118).

    The output of Orchestrator._admit_launch and the input of the commit
    that follows it. `added_count` instances of `instance_type` were judged
    by the capacity guard TOGETHER: one for request_launch, node_count for
    a cluster. The commit must follow without an await, or another
    admission could read the same pending rows this one was judged against.
    """
    instance_type: str
    region: str
    filesystem: str
    connection_mode: str
    provider: str
    ssh_key_name: str
    ssh_key_file: str | None         # the private half here (Phase 431)
    price_cents: int
    candidates: list[str]            # requested type first, then fallbacks
    prices: dict[str, int]
    idle_timeout_seconds: float | None
    max_lifetime_seconds: float | None
    max_active_seconds: float | None
    created_by: str | None
    purpose: str
    extra_filesystems: list[str]
    bootstrap: str
    added_count: int
    capacity_warnings: list[str]
    gpus: dict[str, str] = field(default_factory=dict)      # of each candidate
    fixed_type: bool = False         # config.yaml's fallback types do not count


@dataclass
class _MeshRuntime:
    """What the mesh stage holds about one cluster, IN MEMORY ONLY.

    The WireGuard keys live here and nowhere else: never SQLite, a log,
    an audit row, a response or an exception. A backend restart loses them
    on purpose: the next run makes new keys and rewrites every node, which
    converges every node on the new keys whatever state each was left in.
    The whole runtime is dropped once the mesh is ready, and when the
    cluster is torn down, so no private key outlives its use.
    """
    keys: "cluster_mesh.ClusterMeshKeys | None" = None
    mesh_cidr: str | None = None
    configured: bool = False
    configured_ranks: set = field(default_factory=set)
    next_attempt: float = 0.0


@dataclass
class _MeshOutcome:
    """One mesh check's result, before it is written. No secrets."""
    ready: bool
    reasons: list[str]
    nodes: dict[int, dict] = field(default_factory=dict)
    pairs: list[dict] | None = None
    notes: list[str] = field(default_factory=list)
    cloud_firewall: dict | None = None


# A launch a poller can stop watching: nothing further will change on its own.
SETTLED_LAUNCH_STATUSES = frozenset({"active", "failed", "terminated"})
# The cloud has said neither yes nor no yet. It mostly does within two seconds,
# and whoever launches for somebody waits this long to hear it (Phase 594).
UNANSWERED_LAUNCH_STATUSES = frozenset({"launching", "retrying"})
FIRST_ANSWER_SECONDS = 10.0

# Coarse, stable phase label + one-line human summary for each launch status,
# so a client shows a real step (and, while booting, a countdown) instead of
# an empty error string.
_LAUNCH_PHASES = {
    "launching": ("requesting_capacity",
                  "Asking the cloud for a machine"),
    "retrying":  ("retrying_capacity",
                  "None is free at the moment; Manifold asks again"),
    "booting":   ("waiting_for_active",
                  "The machine is there and starts"),
    # Not "SSH is up" any more: SSH being up is the milestone BEFORE this
    # one, and saying so here was how a launch announced itself ready six
    # minutes early on GCE (Phase 110).
    "active":    ("ready", "Set up and ready to use"),
    "failed":    ("failed", "The launch failed"),
    "terminated": ("terminated", "The machine has ended"),
}


def launch_progress(launch: dict, boot_timeout_seconds: float,
                    now_iso: str,
                    provisioning_timeout_seconds: float | None = None) -> dict:
    """Return `launch` enriched with structured progress fields.

    Pure (the caller supplies `now_iso`): `phase` is a stable machine label,
    `phase_detail` a one-line human summary, and `settled` tells a poller it
    can stop. While the instance is still coming up on the provider we add
    `boot_elapsed_seconds` / `boot_timeout_seconds` / `boot_remaining_seconds`
    so a client renders a countdown rather than a blank.

    'booting' spans TWO windows (Phase 110), and the countdown belongs to the
    first one only. Once connected_at is set the boot wait is over and the
    box is provisioning itself; leaving the boot countdown on screen would
    keep ticking down a deadline that no longer decides anything, so the
    fields are dropped and phase_detail says what is actually happening. The
    phase label does not change: a client that branches on it keeps working,
    and a launch that is not usable yet keeps saying so.
    """
    status = launch.get("status", "")
    phase, detail = _LAUNCH_PHASES.get(status, (status or "unknown", ""))
    enriched = dict(launch)
    enriched["phase"] = phase
    enriched["settled"] = status in SETTLED_LAUNCH_STATUSES
    if status == "booting" and launch.get("connected_at"):
        elapsed = _interval_seconds(launch["connected_at"], now_iso)
        detail = "It answers. Its setup runs (the GPU driver and Docker)"
        if elapsed is not None:
            detail += f": {_span(round(max(0.0, elapsed)))}"
            if provisioning_timeout_seconds is not None:
                detail += f" of at most {_span(provisioning_timeout_seconds)}"
    elif status == "booting" and launch.get("launched_at"):
        try:
            elapsed = (datetime.fromisoformat(now_iso)
                       - datetime.fromisoformat(launch["launched_at"])
                       ).total_seconds()
        except ValueError:
            elapsed = None
        if elapsed is not None:
            elapsed = max(0.0, elapsed)
            remaining = max(0.0, boot_timeout_seconds - elapsed)
            enriched["boot_elapsed_seconds"] = round(elapsed)
            enriched["boot_timeout_seconds"] = round(boot_timeout_seconds)
            enriched["boot_remaining_seconds"] = round(remaining)
            detail = (f"The machine starts: {_span(round(elapsed))} of at most "
                      f"{_span(boot_timeout_seconds)}")
    elif status == "active" and launch.get("error"):
        # It runs, and "ready to use" is what nobody knows (Phase 267).
        enriched["phase"] = "setup_incomplete"
        detail = f"It runs, but its setup did not finish: {launch['error']}"
    elif status == "terminated" and not (launch.get("lambda_instance_id")
                                         or launch.get("create_unconfirmed_at")):
        detail = "Cancelled before a machine was started"
    if found_no_gpu(launch):
        enriched["found_no_gpu"] = True
    enriched["phase_detail"] = detail
    return enriched


def _interval_seconds(start_iso, end_iso) -> float | None:
    """Seconds between two ISO stamps, or None when either is missing or
    unreadable - an unknowable duration is omitted, never zeroed."""
    if not start_iso or not end_iso:
        return None
    try:
        start = datetime.fromisoformat(str(start_iso))
        end = datetime.fromisoformat(str(end_iso))
    except (TypeError, ValueError):
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return (end - start).total_seconds()


def _seen_ended_by(launch: dict, when_iso) -> bool:
    """Was this launch's machine seen stopped or gone at or before
    `when_iso`?

    True only on a recorded observation: the row is over ('terminated' or
    'failed') and carries terminated_at (a stop that was seen) or
    resolved_at (a sweep found the machine gone or already stopped), no
    later than `when_iso`. A 'failed' row with neither stamp is a boot
    that gave up on a machine which may still be running, so it has not
    ended; a time that cannot be read is not an observation either.
    """
    if launch.get("status") not in ("terminated", "failed"):
        return False
    ended = launch.get("terminated_at") or launch.get("resolved_at")
    gap = _interval_seconds(ended, when_iso)
    return gap is not None and gap >= 0


def max_lifetime_bounds(settings) -> tuple[float, float]:
    """The (minimum, maximum) a max_lifetime_seconds may take.

    ONE definition, used by every write path (the launch request and the
    per-instance route), because a bound that two call sites compute
    separately is a bound with a hole in it.

    The minimum defaults to the boot budget plus one idle timeout rather than
    reusing idle.timeout_min_seconds. `launched_at` — the ceiling's anchor —
    is stamped when the provider ACCEPTS the launch, before the box boots,
    and a big multi-GPU instance takes 15-40 minutes to come up. A 30-minute
    ceiling would therefore destroy an 8xH100 the moment it first connected,
    after the user had already paid for the entire boot.
    """
    configured = settings.idle.max_lifetime_min_seconds
    if configured is None:
        configured = (settings.launch.boot_timeout_seconds
                      + settings.idle.timeout_seconds)
    return float(configured), float(settings.idle.max_lifetime_max_seconds)


def _require_finite(name: str, value) -> None:
    """Refuse a bound that is not a finite number, BEFORE any range check.

    NaN compares False with everything, so `value < minimum` and
    `value > maximum` both let it through, and SQLite then stores it as
    NULL, which every reader takes for "no ceiling": a caller who asked
    for a ceiling silently got none (review round 5). Infinity fails the
    maximum check anyway; it is refused here with the same sentence so
    the caller is told what is wrong rather than what the maximum is.
    bool is refused too: True is the number 1 only by accident."""
    try:
        finite = (isinstance(value, (int, float))
                  and not isinstance(value, bool) and math.isfinite(value))
    except OverflowError:          # an integer too large to be a float
        finite = False
    if not finite:
        raise LaunchRejected(
            400, f"{name} must be a finite number of seconds.")


def _whole_cents(usd: float) -> int | None:
    """A dollar amount as whole cents, or None when it cannot be counted
    that way: NaN, Infinity, or a finite number so large that times 100
    it is float infinity. round() of NaN or Infinity raises, which is how
    a bad limit used to take the budget guard down with it."""
    cents = usd * 100
    return round(cents) if math.isfinite(cents) else None


def idle_timeout_within_bounds(settings, value: float | None) -> float | None:
    """A requested idle timeout, clamped into the configured range (None =
    use the default). The one definition: the launch path and the
    per-instance route both call it.

    Clamping is this setting's long-standing contract (unlike the two
    ceilings below, which reject), but a number that is not finite is
    refused: max(minimum, min(NaN, maximum)) quietly returns the minimum,
    and "requested nans clamped to 300s" is not something anyone asked."""
    if value is None:
        return None
    _require_finite("idle_timeout_seconds", value)
    return max(settings.idle.timeout_min_seconds,
               min(value, settings.idle.timeout_max_seconds))


def _seconds_since(stamp: str | None) -> float | None:
    """None when it is not known: no guess on what ends a machine."""
    try:
        at = datetime.fromisoformat(str(stamp))
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - at).total_seconds()


def validate_max_lifetime(settings, value: float | None) -> float | None:
    """Check a requested ceiling, or raise LaunchRejected explaining why not.

    REJECTS rather than clamps. Silently doubling a number the user typed
    into a control that destroys instances is its own kind of lie: they would
    believe the box dies at 30 minutes and find it alive at 70. The message
    names the boot budget, because that is the part nobody expects.
    """
    if value is None:
        return None
    _require_finite("max_lifetime_seconds", value)
    minimum, maximum = max_lifetime_bounds(settings)
    if value < minimum:
        raise LaunchRejected(
            400,
            f"max_lifetime_seconds must be at least {minimum:.0f}s "
            f"({minimum / 3600:.1f}h). The clock starts when the provider "
            f"ACCEPTS the launch, before the instance boots, and boot alone "
            f"is budgeted at {settings.launch.boot_timeout_seconds:.0f}s "
            f"(15-40 minutes on a multi-GPU box). A shorter ceiling would "
            f"terminate the instance about as soon as it became usable.",
        )
    if value > maximum:
        raise LaunchRejected(
            400,
            f"max_lifetime_seconds must be at most {maximum:.0f}s "
            f"({maximum / 86400:.0f} days).",
        )
    return float(value)


def validate_max_active(settings, value: float | None) -> float | None:
    """Check a requested ACTIVE ceiling, or raise LaunchRejected.

    Anchored at active_at (health-check pass), so unlike max_lifetime it
    needs no boot budget in its floor: the clock has not started while the
    box boots. The floor is the idle-timeout floor - a bound shorter than
    the shortest idle window would terminate a box faster than the idle
    sweep is even allowed to. Rejects rather than clamps, same reasoning as
    validate_max_lifetime: silently rewriting a number that destroys
    instances is its own kind of lie.
    """
    if value is None:
        return None
    _require_finite("max_active_seconds", value)
    minimum = float(settings.idle.timeout_min_seconds)
    maximum = float(settings.idle.max_lifetime_max_seconds)
    if value < minimum:
        raise LaunchRejected(
            400,
            f"max_active_seconds must be at least {minimum:.0f}s. It is "
            f"anchored at the moment the instance becomes ACTIVE (boot "
            f"excluded), so there is no boot budget to add - but a bound "
            f"below the minimum idle window would destroy the box faster "
            f"than the idle sweep itself is permitted to.")
    if value > maximum:
        raise LaunchRejected(
            400,
            f"max_active_seconds must be at most {maximum:.0f}s "
            f"({maximum / 86400:.0f} days).")
    return float(value)


# -- clusters: pure helpers (Phase 118) ------------------------------------------

# Outcomes of terminate_cluster's per-node report that mean "this node no
# longer runs a machine". Anything else keeps the cluster open.
CLUSTER_NODE_GONE_OUTCOMES = frozenset(
    {"terminated", "already_terminated", "not_running"})


def _empty_or_loopback(value) -> bool:
    """Empty, or a loopback address ("localhost" included)."""
    text = str(value or "").strip()
    if not text:
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return text == "localhost"


def _one_machine_address(value, default) -> bool:
    """Whether a mesh address parameter holds its ONE-machine value (Phase
    118): the kind its template declares as the default, which is what
    the template's own script accepts there. An empty default means empty
    (vllm-, sglang- and ray-cluster refuse any address on one machine); a
    loopback default means loopback (deepspeed-cluster's master_addr is
    127.0.0.1, and its script refuses an empty one). Accepting either for
    every template let a task in that its script then refused on the box,
    after the image pull (review nit, round two)."""
    text = str(value or "").strip()
    if str(default or "").strip() and _empty_or_loopback(default):
        return bool(text) and _empty_or_loopback(text)
    return not text


def _one_machine_hint(default) -> str:
    """What _one_machine_address accepts, said in a refusal. The default
    is named only when it is itself accepted: a custom template may give
    an address a default no single machine takes (0.0.0.0, a LAN address),
    and the refusal used to name that refused value as the one required
    (Phase 118 review, round three)."""
    if _one_machine_address(default, default):
        return repr(default) if str(default or "").strip() else "empty"
    return f"empty; its default {default!r} is not a one-machine value"


def cluster_hostname(cluster_id: str, rank: int) -> str:
    """The deterministic name of a cluster node: manifold-c-<id>-n<rank>.

    Lower-case letters, digits and hyphens only, at most 63 characters (a
    DNS label, so it is valid as a GCE instance name, a Tailscale/MagicDNS
    host name and a Linux hostname alike). The cluster's whole 12-character
    id rather than a prefix of it: the name is also what the reconcile
    sweep matches a create with a lost answer by, so two clusters must
    never share one.
    """
    short = re.sub(r"[^a-z0-9]", "", str(cluster_id).lower()) or "x"
    return f"manifold-c-{short}-n{int(rank)}"[:63]


@contextlib.contextmanager
def going_on(what: str):
    """For notes about something that has been done on a cloud already. When
    this computer's disk is full they cannot be written; raising then would
    stop the rest, or report a machine that has ended as one that has not."""
    try:
        yield
    except (OSError, sqlite3.OperationalError, UnicodeError) as exc:
        logger.warning("could not %s: %s", what, exc)


def answer_lost(exc: BaseException) -> bool:
    """True when a cloud call got NO usable answer: the request may have
    been carried out, and only the reply was lost (review finding conf4).

    - ProviderUnreachable: a timeout, a transport error, a 5xx, a body that
      could not be read. Except its subclass ProviderAuthRefused: a 401/403
      is the cloud refusing the key, so nothing was done.
    - ProviderCreateUnconfirmed: a create whose outcome nobody could tell.
    - LambdaAPIError with a 5xx status, except Manifold's own placeholder
      for an install with no Lambda key ("manifold/not-configured", 503),
      which never sends anything.
    Every other cloud error is an answer that refused: a 4xx, a quota."""
    if isinstance(exc, ProviderAuthRefused):
        return False
    if isinstance(exc, (ProviderUnreachable, ProviderCreateUnconfirmed)):
        return True
    if isinstance(exc, LambdaAPIError):
        return exc.status >= 500 and not exc.code.startswith("manifold/")
    return False


def found_no_gpu(launch: dict) -> bool:
    """Did this launch end because no such machine was free (Phase 459)? Then
    one can wait for it with a capacity watch."""
    return (launch.get("status") == "failed"
            and not launch.get("lambda_instance_id")
            and not launch.get("create_unconfirmed_at")
            and (launch.get("error") or "").startswith("No capacity"))


# How the reason of a failed launch ends when its machine was started.
_MAY_RUN = " may still be running and cost money: terminate it if you do not want it."


def why_not_ready(error: str) -> str:
    """The reason alone, for whoever says or does something about the machine."""
    return re.split(r"[;.] (?:it|its machine) may still be running", error, flags=re.IGNORECASE)[0].rstrip(".")


def _span(seconds: float) -> str:
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:g} s"


def nothing_came_of(launch: dict) -> str | None:
    """Why a failed launch got no machine though nothing is wrong with it, for
    who may ask again without a person: a queued job, a capacity watch (Phase
    275). None: there may be a machine, or asking again would end the same."""
    if launch.get("status") != "failed" or launch.get("lambda_instance_id"):
        return None
    if launch.get("create_unconfirmed_at"):
        return ("the cloud did not say whether it started one, and has none"
                if launch.get("resolved_at") else None)
    error = launch.get("error") or ""
    if found_no_gpu(launch):
        return "somebody else was faster"
    if re.search("restarted before a machine was created|interrupted by a backend restart",
                 error):
        return "Manifold was restarted during the launch"
    if "nothing was sent" in error:
        return "the cloud could not be reached"
    if "is already attached to another " in error:      # gcp_provider.py; test_volumes.py
        return "another machine took its volume first"
    return None


def launch_gone(launch: dict | None) -> bool:
    """Is the machine behind this launch row known not to be running?

    True for a terminated launch; for a failed one whose machine was seen
    to stop or concluded gone (terminated_at / resolved_at); and for a
    failed one that never got a machine, unless its create's outcome is
    still unknown (an unconfirmed create the reconcile sweep has not
    settled: a machine may exist). False for everything else, including
    no row at all: "cannot tell" is never "gone".
    """
    if not launch:
        return False
    status = launch.get("status")
    if status == "terminated":
        return True
    if status != "failed":
        return False
    if launch.get("lambda_instance_id"):
        return bool(launch.get("terminated_at") or launch.get("resolved_at"))
    unsettled = (launch.get("create_unconfirmed_at")
                 and not launch.get("resolved_at"))
    return not unsettled


def nodes_are_separate_machines(cluster: dict) -> bool:
    """A cluster of more than one node with no mesh mode recorded. Pure.

    Only a cluster launched before Phase 118 has this shape. Until Phase
    113b (2026-12-10) launch_cluster made one ordinary launch per node with
    nothing between them, and the dashboard's form asked for two nodes by
    default. Every multi-node cluster launched since records a mesh mode
    (launch_cluster refuses one without), and a one-node cluster has none
    because it needs none.

    Such nodes cannot reach each other privately, so nothing can run
    across them (cluster_group_plan refuses), and main ran each one as an
    ordinary box. They still are: the dispatcher's pick and the serving
    planner may choose them, the idle sweep judges each on its own, and
    the cluster is never described as waiting for a mesh that nothing will
    build (Phase 118 review, round four).

    `cluster` is a clusters row (db.get_cluster) or a live_cluster_members
    row; both carry node_count and mesh_mode."""
    return (cluster.get("node_count") or 0) > 1 \
        and not cluster.get("mesh_mode")


def derive_cluster_state(cluster: dict,
                         launches: dict[str, dict | None]) -> dict:
    """A cluster's status, from its nodes' launch rows. Pure.

    `cluster` is db.get_cluster's dict (nodes included); `launches` maps
    each node's launch id to its launch row (None when there is none).
    Returns {"cluster": {status, status_detail, head_ip},
             "nodes": {launch_id: {status, status_detail}}}.

    Cluster status, first match wins:
    - no node recorded at all (only a pre-Phase-118 workspace whose launch
      was refused): terminated once a teardown is asked for, failed
      otherwise; never provisioning, which would claim machines;
    - teardown requested and every node gone: terminated;
    - every node gone with no teardown asked for: terminated when every
      node was terminated (one at a time), failed otherwise;
    - any node failed, or terminated outside a teardown: degraded, with
      one reason per such node (a boot or provisioning timeout says so
      itself: those timeouts fail the launch row);
    - any node still booting or provisioning: provisioning;
    - every node active: active for one node. For more than one node the
      cluster is usable only over its mesh: active when mesh_state is
      ready, degraded when the mesh stage said degraded, otherwise
      provisioning (waiting for the mesh). A cluster from before Phase 118
      whose nodes are separate machines (nodes_are_separate_machines) has
      no mesh to wait for: active, and status_detail says what it is.

    Never destroys anything and never invents a reason: a node with no
    launch row is described as such and keeps the status it had.
    """
    node_out: dict[str, dict] = {}
    reasons: list[str] = []
    gone, booting, active, unknown = [], [], [], []
    torn = bool(cluster.get("teardown_requested_at"))
    for node in cluster.get("nodes", []):
        launch_id = node.get("instance_id")
        rank = node.get("node_index")
        launch = launches.get(launch_id)
        if launch is None:
            unknown.append(rank)
            detail = "no launch row is recorded for this node"
            node_out[launch_id] = {"status_detail": detail}
            reasons.append(f"n{rank}: {detail}")
            continue
        status = node_status_from_launch(launch.get("status"),
                                         launch.get("connected_at"))
        detail = None
        if launch.get("status") == "failed":
            detail = launch.get("error") or "the launch failed"
        elif launch.get("status") == "terminated" and not torn:
            detail = "terminated outside a cluster teardown"
        want = {"status_detail": detail}
        if status is not None:
            want["status"] = status
        node_out[launch_id] = want
        if launch_gone(launch):
            gone.append(rank)
            if detail and not torn:
                reasons.append(f"n{rank}: {detail}")
        elif launch.get("status") == "failed":
            # Failed, but a machine may still exist (an unknown create, or
            # a boot timeout on a box that may be up): not well, not gone.
            reasons.append(f"n{rank}: {detail}")
            unknown.append(rank)
        elif status == "active":
            active.append(rank)
        else:
            booting.append(rank)

    total = len(cluster.get("nodes", []))
    head = next((n for n in cluster.get("nodes", [])
                 if n.get("node_index") == 0), None)
    out = {"head_ip": (head or {}).get("ip") or cluster.get("head_ip")}
    if not total:
        # No node row at all: only a workspace from before Phase 118 whose
        # launch was refused after its row was written (that launch path
        # wrote the cluster first and its nodes later; this one writes them
        # together). Such a cluster holds no machine Manifold knows of.
        # Calling it provisioning would claim machines are coming up, and a
        # teardown could then never finish.
        if torn:
            out.update(status="terminated",
                       status_detail="no node was ever recorded for this "
                                     "cluster, so there was nothing to take "
                                     "down")
        else:
            out.update(status="failed",
                       status_detail="no node is recorded for this cluster; "
                                     "its launch never recorded one")
        return {"cluster": out, "nodes": node_out}
    if torn:
        if total and len(gone) == total:
            out.update(status="terminated", status_detail=None)
        else:
            left = sorted(n.get("node_index") for n in cluster.get("nodes", [])
                          if n.get("node_index") not in gone)
            out["status_detail"] = (
                f"teardown requested by "
                f"{cluster.get('teardown_requested_by') or 'backend'} at "
                f"{cluster.get('teardown_requested_at')} and not finished: "
                + ", ".join(f"n{r}" for r in left)
                + " not known to be down; run the teardown again")
            # Part of it gone, or a node not well: not whole, and saying
            # anything better would be a claim about machines that are not
            # there. Otherwise it is still exactly what it was.
            out["status"] = ("degraded" if gone or reasons else
                             _live_cluster_status(cluster, total, booting,
                                                  active)[0])
        return {"cluster": out, "nodes": node_out}
    if total and len(gone) == total:
        if all((launches.get(n.get("instance_id")) or {}).get("status")
               == "terminated" for n in cluster.get("nodes", [])):
            # Every node was terminated, one at a time and outside a
            # cluster teardown: the cluster is gone, and calling that a
            # failure would be a claim nobody made.
            out.update(status="terminated",
                       status_detail="every node was terminated outside a "
                                     "cluster teardown")
        else:
            out.update(status="failed",
                       status_detail="; ".join(reasons)
                       or "no node is running")
    elif reasons:
        out.update(status="degraded", status_detail="; ".join(reasons))
    else:
        status, detail = _live_cluster_status(cluster, total, booting, active)
        out.update(status=status, status_detail=detail)
    return {"cluster": out, "nodes": node_out}


def _live_cluster_status(cluster: dict, total: int, booting: list,
                         active: list) -> tuple[str, str | None]:
    """Status of a cluster none of whose nodes failed (see above)."""
    if booting or len(active) < total or not total:
        waiting = ", ".join(f"n{r}" for r in sorted(booting))
        return "provisioning", (f"waiting for {waiting} to come up"
                                if waiting else None)
    if total == 1:
        return "active", None
    if nodes_are_separate_machines(cluster):
        # Launched before Phase 118: no mesh was ever asked for, and none
        # will be built (_mesh_applies needs a mesh mode). Saying it waits
        # for one would be a promise nothing keeps.
        return "active", (f"launched before Phase 118 as {total} separate "
                          f"machines with no mesh between them: each node "
                          f"works on its own, and nothing runs across them")
    mesh = cluster.get("mesh_state")
    if mesh == "ready":
        return "active", None
    if mesh == "degraded":
        return "degraded", (f"the mesh between the nodes is degraded: "
                            f"{cluster.get('mesh_error') or 'no reason given'}")
    detail = (f"all {total} nodes are up; waiting for the "
              f"{cluster.get('mesh_mode')} mesh "
              + (f"(mesh_state {mesh})" if mesh
                 else "(no mesh_state recorded)"))
    if mesh == "configuring" and cluster.get("mesh_error"):
        detail += f"; last check: {cluster['mesh_error']}"
    return "provisioning", detail


def mesh_status_payload(cluster: dict, report: dict | None) -> dict:
    """GET /clusters/{id}/mesh, from the cluster row and the last check.

    Pure. No key material can appear: none is ever stored. A field that no
    check has established is null, never a reassuring default: before the
    first check `pairs` is null (not an empty list), and `firewall_ok` is
    null unless every node's firewall was actually read, or one that was
    read is wrong (false: that much is known even beside an unread node).
    """
    mode = cluster.get("mesh_mode")
    nodes_report = (report or {}).get("nodes") or {}
    nodes = []
    for node in cluster.get("nodes", []):
        entry = nodes_report.get(str(node.get("node_index"))) or {}
        iface = node.get("nccl_interface")
        nodes.append({
            "node_rank": node.get("node_index"),
            "role": node.get("role"),
            "hostname": node.get("hostname"),
            "launch_id": node.get("instance_id"),
            "instance_id": node.get("lambda_instance_id"),
            "public_ip": node.get("ip"),
            "status": node.get("status"),
            "mesh_ip": node.get("mesh_ip"),
            "mesh_state": node.get("mesh_state"),
            "mesh_error": node.get("mesh_error"),
            "nccl_interface": iface,
            # What a template sets on this node: NCCL's '=' is an exact
            # interface match, Gloo takes the bare name.
            "nccl_socket_ifname": f"={iface}" if iface else None,
            "gloo_socket_ifname": iface or None,
            "rdma_state": entry.get("rdma_state"),
            "nccl_would_use_rdma": entry.get("nccl_would_use_rdma"),
            "firewall": entry.get("firewall"),
            "listeners": entry.get("listeners"),
            "fabric": entry.get("fabric"),
        })

    def every(key: str, good: str):
        states = [((n.get(key) or {}).get("state")) for n in nodes]
        if not nodes or any(s is None for s in states):
            return None if not any(s not in (None, good) for s in states) \
                else False
        return all(s == good for s in states)

    def firewall_ok():
        # True: every node's firewall was read and judged right. False: at
        # least one was read and judged WRONG ('failed'), which is a fact
        # whatever the other nodes say. Anything else (a node whose
        # firewall could not be read, 'unknown', or that no check reached)
        # is "cannot tell": null, never false.
        states = [((n.get("firewall") or {}).get("state")) for n in nodes]
        if not nodes:
            return None
        if any(s == "failed" for s in states):
            return False
        if all(s == "ok" for s in states):
            return True
        return None

    payload = {
        "cluster_id": cluster.get("id"),
        "status": cluster.get("status"),
        "node_count": cluster.get("node_count"),
        "mesh_mode": mode,
        "mesh_interface": (cluster_mesh.interface_for_mode(mode)
                           if mode in cluster_mesh.MESH_MODES else None),
        "mesh_cidr": cluster.get("mesh_cidr"),
        "mesh_port": cluster.get("mesh_port"),
        "mesh_state": cluster.get("mesh_state"),
        "mesh_error": cluster.get("mesh_error"),
        "mesh_started_at": cluster.get("mesh_started_at"),
        "checked_at": cluster.get("mesh_checked_at"),
        # Set when a pre-start re-check that failed replaced the firewall
        # readings (recheck_mesh); firewall_ok and each node's firewall
        # are then that re-check's, not the check at checked_at.
        "firewall_rechecked_at": (report.get("firewall_rechecked_at")
                                  if report else None),
        "nodes": nodes,
        "pairs": report.get("pairs") if report else None,
        "firewall_ok": firewall_ok() if report else None,
        "listeners_read": every("listeners", "ok") if report else None,
        "notes": report.get("notes") if report else None,
        "cloud_firewall": report.get("cloud_firewall") if report else None,
    }
    if not mode:
        payload["detail"] = ("a one-node cluster has no mesh"
                             if cluster.get("node_count") == 1
                             else "this cluster records no mesh")
    return payload


def launch_options(
    instance_types: dict[str, InstanceTypeInfo],
    filesystems: list[FilesystemInfo],
    provider: str = "lambda",
) -> dict:
    """Cross-reference the live catalog with the user's filesystems into a
    ranked list of launchable targets. Pure — no I/O.

    `provider` names the cloud these targets belong to and is stamped on
    every row. A target is only launchable on the cloud it came from, and
    the account's default provider can be switched (Phase 102), so a row
    that did not say which cloud it described was one toggle away from
    being copied straight into a guaranteed rejection.

    A launch must name a (type, region, filesystem) that all line up: the type
    needs current capacity in that region, and Lambda filesystems are
    region-locked, so a persistent launch can only use a filesystem that lives
    in the launch's region. Guessing a region blind is how a launch hits
    "no capacity" or a region-mismatch rejection. Each returned target is a
    combination Lambda can actually satisfy right now, so a caller can pick the
    top one instead of guessing.

    Ranking puts the targets the user most likely wants first:
      1. co-located with EXISTING data (a filesystem with bytes_used > 0 in
         that region) — keeps a job next to the files it reads/writes;
      2. co-located with an empty filesystem in that region;
      3. scratch-only (capacity, but no filesystem there — everything is
         ephemeral);
    and within each band, cheaper first. A machine without a GPU, which Lambda
    also sells, comes after all of them and says `gpus: 0`: on price alone it
    was the best target. `unavailable` lists types with zero regions reporting
    capacity right now.
    """
    fs_by_region: dict[str, list[FilesystemInfo]] = {}
    for fs in filesystems:
        fs_by_region.setdefault(fs.region, []).append(fs)

    targets: list[dict] = []
    unavailable: list[str] = []
    for name, t in instance_types.items():
        if not t.regions_with_capacity:
            unavailable.append(name)
            continue
        no_gpu = {"gpus": 0} if t.specs.get("gpus") == 0 else {}
        for region in t.regions_with_capacity:
            price = t.price_in(region) / 100
            here = fs_by_region.get(region, [])
            if here:
                # Most-populated filesystem first, so "where my data is" wins.
                for fs in sorted(here, key=lambda f: -(f.bytes_used or 0)):
                    targets.append({
                        "provider": provider,
                        "instance_type": name,
                        "gpu": t.gpu_description,
                        "price_usd_per_hour": price,
                        "region": region,
                        "filesystem": fs.name,
                        "filesystem_bytes_used": fs.bytes_used,
                        "colocated": True,
                        **no_gpu,
                    })
            else:
                targets.append({
                    "provider": provider,
                    "instance_type": name,
                    "gpu": t.gpu_description,
                    "price_usd_per_hour": price,
                    "region": region,
                    "filesystem": None,
                    "filesystem_bytes_used": 0,
                    "colocated": False,
                    **no_gpu,
                })

    def rank(o: dict) -> tuple:
        return (
            o.get("gpus") == 0,                 # a GPU is what is wanted
            not o["colocated"],                 # co-located first
            o["filesystem_bytes_used"] == 0,    # existing data before empty
            o["price_usd_per_hour"],            # then cheaper
            o["instance_type"],
            o["region"],
        )

    targets.sort(key=rank)
    return {"targets": targets, "unavailable": sorted(unavailable)}


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        providers: 'ProviderRegistry',
        db: Database,
        *,
        connect_fn: Callable[[str], Callable[[], Awaitable]] | None = None,
        sidecar_factory: Callable[[ManagedConnection], SidecarClient] | None = None,
        model_client_factory: Callable[[ManagedConnection], "ModelClient"] | None = None,
        prefs=None,          # PreferenceStore: the data-safety policy
        notifier=None,       # NotificationCenter: pings on rescue/blocked
        policy=None,         # policy.Policy: the reviewable launch policy
        local_keys=None,     # () -> LocalKeys: this computer's SSH keys
    ):
        from .policy import PERMISSIVE
        self.policy = policy or PERMISSIVE
        self.local_keys = local_keys
        self.settings = settings
        if not isinstance(providers, ProviderRegistry):
            from .providers import CloudProvider, LambdaProvider
            if isinstance(providers, CloudProvider):
                reg = ProviderRegistry()
                reg.register('lambda', providers)
                providers = reg
            else:
                reg = ProviderRegistry()
                reg.register('lambda', LambdaProvider(providers))
                providers = reg
        self.providers = providers
        self.clouds = CloudListing(providers)
        # Instances whose cloud has been told to end them and has not
        # answered yet.
        self._ending: set[str] = set()
        # Booting machines that their cloud does not list, since when.
        self._not_listed_since: dict[str, float] = {}
        # When its cloud first gave the address of a machine that boots, and when
        # it called it active; for the line about its boot time.
        self._cloud_said: dict[str, dict[str, str]] = {}
        # The rescue and the ending that run now, by instance, so that there
        # is one of each (_once); and what ending an instance answered last.
        self._rescues: dict[str, asyncio.Task] = {}
        self._ends: dict[str, asyncio.Task] = {}
        self._ended: dict[str, dict] = {}
        # How launches ended that could not be written down, by launch id
        # (a full disk). fleet() and the idle loop write it as soon as that
        # works again (write_what_is_left).
        self._unwritten: dict[str, dict] = {}
        lambda_prov = providers.get_provider('lambda')
        self.client = getattr(lambda_prov, 'client', None)
        self.db = db
        # Both optional so a bare Orchestrator (tests, scripts) keeps working:
        # no prefs means the built-in defaults, no notifier means no pings.
        self.prefs = prefs
        self.notifier = notifier
        # Injected post-construction by create_app (the Worklog is built
        # later there); None = no instance-lifetime entries, never an error.
        self.worklog = None
        # The same way: stored_files.StoredFiles, which Autopilot and the agent
        # sessions ask what is on a filesystem. None = they cannot look.
        self.stored_files = None
        # declared_cache_dirs(instance_id) -> scratch directories a template
        # declared a re-downloadable cache. Set by the Dispatcher, which
        # knows what each task mounted where. None (a bare Orchestrator)
        # means no directory is ever treated as a cache: the rescue then
        # protects every flagged file, as it always did.
        self.declared_cache_dirs: Callable[[str], list[str]] | None = None
        # connect_fn(host) returns the coroutine factory a ManagedConnection
        # uses to dial; tests and mock mode inject one, real mode uses asyncssh.
        self._connect_fn = connect_fn
        # sidecar_factory(conn) builds the sidecar client for an instance;
        # mock mode injects MockSidecarClient.
        self._sidecar_factory = sidecar_factory or RealSidecarClient
        # model_client_factory(conn) reaches a model served on the instance
        # (vllm-serve etc.) over the same managed connection.
        self.model_client_factory = model_client_factory or RealModelClient
        self.managers: dict[str, ConnectionManager] = {
            m.mode: m
            for m in (DirectSSHConnectionManager(), TailscaleConnectionManager())
        }
        self.connections: dict[str, ManagedConnection] = {}   # lambda instance id -> conn
        self._launch_tasks: dict[str, asyncio.Task] = {}
        # Instances a provisioning sweep is currently asking about. TWO
        # callers drive that gate - the launch tail's fast-path loop and the
        # telemetry tick - and it awaits several SSH probes, so without this
        # they interleave: both can read the row as still 'booting', both
        # find the session cannot reach docker, and the second redial drops
        # the session the first one just rebuilt.
        self._provisioning_sweeps: set[str] = set()
        self.awake = Awake()        # when this computer slept, for every limit
        self.restarted: set[str] = set()    # for the bell (dispatcher.py)
        # Clusters a reconcile sweep is working on right now (Phase 118),
        # same skip-not-queue rule as _provisioning_sweeps.
        self._cluster_sweeps: set[str] = set()
        # The mesh stage (Phase 118, stage 2a): per cluster, its in-memory
        # runtime (the WireGuard keys included, see _MeshRuntime) and the
        # one check that may be running for it.
        self._mesh_runtime: dict[str, _MeshRuntime] = {}
        self._mesh_tasks: dict[str, asyncio.Task] = {}
        # Staged WireGuard configs whose removal from a node has not been
        # confirmed (the link dropped mid-removal), by cloud instance id.
        # Retried by the reconcile sweep once the node is reachable again.
        self._mesh_staged: dict[str, set[str]] = {}
        # Unconfirmed creates the sweep found a machine for and would not
        # choose (more than one machine, or more than one launch it could
        # belong to), with the reason. Logged once each (the sweep runs
        # every few seconds), and quoted in the audit row if the launch
        # is later closed with nothing bound. In memory only.
        self._ambiguous_creates: dict[str, str] = {}
        # Evidence from the last instances_with_state() sweep: which ids the
        # cloud listed as running, and which providers actually answered.
        # Kept so read-only consumers (the polled spend routes) can classify
        # launch rows against the same evidence without firing a cloud call
        # of their own. None until the first sweep — "no snapshot", which the
        # cost model reads as "trust the row" rather than "it all stopped".
        self._live_ids: set[str] | None = None
        self._unlinked: dict[str, NoConnection] = {}    # see without_a_connection
        self._listed_providers: set[str] | None = None
        # Providers that could not be read AT ALL in that sweep (see
        # _may_conclude for why they are not the same as "did not answer").
        self._unavailable_providers: set[str] = set()
        # Blocked-termination notification dedupe (Phase 76b, F7).
        # instance id -> the unsaved file set we last pinged about. A blocked
        # termination is RETRIED forever by two loops (the idle loop every
        # ~15s, the auto-manage loop faster), and each retry re-entered
        # _notify_blocked: ~4 desktop pings a minute, indefinitely, saying the
        # same thing. One ping per instance until the unsaved set CHANGES —
        # a changed set is genuinely new information ("you saved 3 of 5").
        self._blocked_notified: dict[str, frozenset[str]] = {}
        # The files the last look at an instance could not save (Phase 149).
        self._not_saved: dict[str, list[dict]] = {}
        # Whose files are copied to this computer whatever the settings say,
        # because somebody who ends them said so (Phase 438).
        self._save_here: set[str] = set()
        # What the clouds list as turned off and not deleted, by id, and our
        # own machines that ended without us and since when (Phase 262).
        self._turned_off: dict = {}
        self._going_down: set[str] = set()
        self._ended_elsewhere: dict[str, tuple[dict, float, dict | None]] = {}
        # Manifold stops: a termination that is cancelled now goes on at the
        # next start. And those that the last stop left (Phase 581).
        self.closing = False
        self._left_endings: dict[str, asyncio.Task] = {}
        # TOFU host-key pins live next to the database (both are local state).
        self.host_keys = HostKeyStore(
            str(Path(settings.db_path).with_name("host_keys.json"))
        )

    # -- public API ------------------------------------------------------------

    def resolve_provider(self, provider: str | None,
                         machine_type: str | None = None) -> str:
        """Which cloud a launch lands on. None = the account's default.

        The Phase 102 toggle lives here rather than in any client, for the
        usual reason: a client that resolved it would be a second place
        where "which cloud" is decided, and the two would drift. Reading
        the preference at launch time (not at startup) is what lets one
        flip on the Settings page reach every agent already running.

        An explicit name always wins and is never overridden. A name that
        no registered provider answers to is REFUSED here, with the list of
        names that would work - including when it came from the stored
        default, because a provider can be de-registered (or a config file
        hand-edited) after the choice was made, and falling through would
        surface as a 500 from deep inside the registry.

        machine_type (Phase 571): what is to be launched, if anything. A type
        that only other clouds have is refused with their name, when nobody
        named one: the default is not what somebody meant who asks for it.
        """
        from_default = provider is None
        if from_default:
            stored = self.prefs.get().providers if self.prefs else None
            provider = (stored.default_provider if stored else "") or "lambda"
        registered = sorted(name for name, _ in self.providers.items())
        if provider not in registered:
            known = ", ".join(registered) or "(none)"
            if from_default:
                raise LaunchRejected(
                    400,
                    f"The default cloud is '{provider}', which this Manifold "
                    f"does not know. It knows: {known}. Pick one under "
                    f"Settings, Default cloud, or name a provider on the "
                    f"launch itself.",
                    reason_code="provider")
            raise LaunchRejected(
                400,
                f"Unknown provider '{provider}'. Registered providers: "
                f"{known}.",
                reason_code="provider")
        if from_default and machine_type:
            having = [name for name in self.db.clouds_with(machine_type)
                      if name in registered]
            if having and provider not in having:
                raise LaunchRejected(
                    400,
                    f"{machine_type} is a machine type of "
                    f"{' and '.join(map(cloud_name, having))}. No cloud was "
                    f"named, so this would go to {cloud_name(provider)}, the "
                    f"default cloud. Name the one you mean: provider "
                    f"{' or '.join(repr(name) for name in having)}.",
                    reason_code="provider")
        return provider

    def other_clouds(self, provider: str) -> str:
        """Behind the reason why the default cloud cannot be used, for whoever
        named none: which others are set up (Phase 573). "" when none is."""
        able = [name for name, cloud in self.providers.items()
                if name != provider and not cloud.unconfigured_reason()]
        if not able:
            return ""
        return (f" No cloud was named, so this went to {cloud_name(provider)}, the "
                f"default. Also set up: {', '.join(map(cloud_name, able))} "
                f"(provider {' or '.join(repr(name) for name in able)}).")

    async def machine_types(self, provider: str, *, named: bool) -> list:
        """What that cloud rents. LaunchRejected with the reason when it cannot
        be read or is not set up (its list is empty then, which says nothing).
        `named`: whoever asked chose this cloud, so the others are not offered."""
        cloud = self.providers.get_provider(provider)
        others = "" if named else self.other_clouds(provider)
        reason = cloud.unconfigured_reason()
        if reason:
            raise LaunchRejected(400, reason + others, reason_code="provider")
        try:
            specs = await self._catalog_of(cloud)
        except LaunchRejected as exc:
            raise LaunchRejected(exc.status_code, exc.detail + others,
                                 reason_code=exc.reason_code) from exc
        self.db.note_machine_types(provider, {t.name: t.description for t in specs})
        return specs

    async def request_launch(
        self,
        *,
        instance_type: str,
        region: str,
        filesystem: str,
        connection_mode: str | None = None,
        ssh_key_name: str | None = None,
        name: str = "",
        idle_timeout_seconds: float | None = None,
        max_lifetime_seconds: float | None = None,
        max_active_seconds: float | None = None,
        provider: str | None = None,
        created_by: str | None = None,
        purpose: str = "",
        extra_filesystems: list[str] | None = None,
        bootstrap: str = "",
        allow_fallback_types: bool = True,
        suits: Callable[..., bool] | None = None,
    ) -> dict:
        """Validate and admit a launch; returns the persisted launch row.

        Raises LaunchRejected (with an HTTP status) on any validation or
        guardrail failure. On success the retry/boot/connect pipeline runs
        as a background task; poll GET /launches/{id} for progress.

        created_by (Phase 79) is the principal this launch is attributed
        to. Passed EXPLICITLY rather than read from the request context
        here, because half this function's callers are background loops
        (auto-manage, capacity watches, autopilot) that never saw a
        request and attribute through a chain: the job's creator, the
        watch's creator, the run's creator.

        provider (Phase 102) is None for "whatever cloud this account
        defaults to", which is what a client that never heard of the
        toggle sends. Callers that must not move clouds under a toggle
        name theirs; see resolve_provider. The RESOLVED name is what lands
        on the launch row - a row saying null would leave every later
        reader (boot poll, reconcile sweep, spend attribution) guessing.

        extra_filesystems (Phase 103) are MOUNTED alongside `filesystem`,
        nothing more: the box gets /lambda/nfs/<name> for each, reachable
        from run_command, detached commands, the file routes and a shell.
        `filesystem` remains THE primary - template mounts ({persistent}),
        sync_outputs and relative file paths all resolve against it - so an
        extra is a place to read from and write to by absolute path, not a
        second persistent home.
        bootstrap (Phase 104) is a setup script stored on the launch row
        and started once on the instance by the dispatcher's reconciling
        sweep, NOT here: at every point this pipeline could call it the
        connection is still coming up. See bootstrap.py. Nothing about the
        launch depends on it, and a launch with one is admitted exactly as
        a launch without one.

        allow_fallback_types (Phase 117) is False for a caller that PINNED
        its instance type: an autowake alias names one machine, and its
        operator approved that machine's price, so the launch tries that
        type only and never config.yaml's launch.fallback_instance_types.
        `suits` is asked about each of those types (with its catalog entry)
        when the machine is for one job that cannot run on every GPU: a type
        that it says no to is not tried (Phase 605).
        Every guard is unchanged either way.

        Two steps since Phase 118, with nothing awaited between them: the
        async ADMIT (every validation, policy.yaml, the capacity guard,
        the fallback types) and the synchronous COMMIT (the row, the plan,
        the background task). launch_cluster runs the same admit once for
        all of its nodes and commits them together; see LaunchAdmission.
        """
        admission = await self._admit_launch(
            instance_type=instance_type, region=region,
            filesystem=filesystem, connection_mode=connection_mode,
            ssh_key_name=ssh_key_name,
            idle_timeout_seconds=idle_timeout_seconds,
            max_lifetime_seconds=max_lifetime_seconds,
            max_active_seconds=max_active_seconds, provider=provider,
            created_by=created_by, purpose=purpose,
            extra_filesystems=extra_filesystems, bootstrap=bootstrap,
            allow_fallback_types=allow_fallback_types, suits=suits, added_count=1)
        return self._commit_launch(admission, name=name)

    async def check_launch(self, **launch) -> "LaunchAdmission":
        """Raise what request_launch would raise now, and launch nothing. For
        whoever asks a person first (Phase 328). request_launch asks all of it
        again."""
        return await self._admit_launch(**launch)

    async def check_later_launch(self, **launch) -> None:
        """The same for a launch that comes later, on its own: what may be
        over by then (no free slot, no room beside other machines, a cloud that
        does not answer) is not raised."""
        try:
            await self.check_launch(**launch)
        except LaunchRejected as exc:
            may_pass = (exc.status_code == 503 or exc.room_later
                        or exc.reason_code == "concurrency")
            if not may_pass:
                raise

    async def _admit_launch(
        self,
        *,
        instance_type: str,
        region: str,
        filesystem: str,
        connection_mode: str | None = None,
        ssh_key_name: str | None = None,
        idle_timeout_seconds: float | None = None,
        max_lifetime_seconds: float | None = None,
        max_active_seconds: float | None = None,
        provider: str | None = None,
        created_by: str | None = None,
        purpose: str = "",
        extra_filesystems: list[str] | None = None,
        bootstrap: str = "",
        allow_fallback_types: bool = True,
        suits: Callable[..., bool] | None = None,
        added_count: int = 1,
        policy_label: str = "launch",
    ) -> "LaunchAdmission":
        """Everything that may refuse a launch, for `added_count` identical
        instances at once. Writes nothing but audit rows; the caller must
        commit synchronously (no await) once this returns, because the
        capacity guard's reading of the pending rows is only true until
        the event loop runs something else.

        `policy_label` names the thing in a policy refusal and its audit
        row ("launch", or "2-node cluster").
        """
        extra_filesystems = list(extra_filesystems or [])
        mode = connection_mode or self.settings.default_connection_mode
        self._validate_mode(mode)

        # Resolved before anything else reads it: every check below, and the
        # row itself, must be about the cloud this launch will really use.
        named, provider = provider, self.resolve_provider(provider, instance_type)

        # THE PERSISTENT-STORAGE FORK (Phase 112). `filesystem` has never
        # meant "a Lambda filesystem" - it means the name under /lambda/nfs/
        # where this launch's persistent home is mounted, which a mounted GCP
        # data volume satisfies identically. That is why every consumer
        # downstream (dispatch, task readoption, the rescue, the relative
        # file routes, resume-after-restart) needed no change at all: they
        # were already reading the right fact. So GCP no longer refuses a
        # primary name; it validates it as a volume instead.
        #
        # Checked before the catalog call, where a refusal costs nothing and
        # needs no API: the name's SHAPE here, the disk itself further down
        # once the provider is known to be configured. Enforcing here rather
        # than in a client means every caller - dashboard, MCP, autopilot -
        # hits one wall.
        if (filesystem or extra_filesystems) and provider not in (
                'lambda', 'gcp'):
            raise LaunchRejected(
                400,
                f"A {cloud_name(provider)} machine cannot have a filesystem: "
                f"Manifold attaches storage only at Lambda and Google Cloud. "
                f"Launch without one (extra_filesystems included); its files "
                f"are then on the machine's own disk and go with the machine.")
        if extra_filesystems and provider == 'gcp':
            raise LaunchRejected(
                400,
                f"A GCP launch mounts exactly one data volume, and this one "
                f"asks for {len(extra_filesystems)} more "
                f"({', '.join(extra_filesystems)}). A Persistent Disk "
                f"attaches to one instance at a time, and Manifold mounts "
                f"one per box; pass the volume this run needs as "
                f"`filesystem`.")
        if filesystem and provider == 'gcp':
            problem = vol.validate_name(filesystem)
            if problem:
                raise LaunchRejected(422, problem)

        # Extras attach ALONGSIDE a primary; they never stand in for one.
        # Admitting extras onto a scratch-only box would produce an instance
        # whose {persistent} mounts, sync and relative paths still have
        # nowhere to go while /lambda/nfs held real data - an incoherent
        # state nobody asked for. Refuse and say which name to promote.
        if extra_filesystems and not filesystem:
            raise LaunchRejected(
                422,
                f"extra_filesystems needs a primary filesystem: this launch "
                f"asks for {', '.join(extra_filesystems)} with none chosen. "
                f"Jobs, sync and relative paths all resolve against the "
                f"primary, so pass one of them as `filesystem` and keep the "
                f"rest as extras.")

        if len(extra_filesystems) > MAX_EXTRA_FILESYSTEMS:
            raise LaunchRejected(
                422,
                f"Too many extra filesystems: {len(extra_filesystems)} asked "
                f"for, and Manifold attaches at most "
                f"{MAX_EXTRA_FILESYSTEMS} beyond the primary one. Attach the "
                f"ones this run reads and writes; the rest stay unmounted.")

        seen = [filesystem] if filesystem else []
        for extra in extra_filesystems:
            if not extra.strip():
                raise LaunchRejected(
                    422,
                    "extra_filesystems contains an empty name. Drop the "
                    "entry rather than sending a blank one - a blank is not "
                    "'no filesystem', it is a name we cannot look up.")
            if extra in seen:
                raise LaunchRejected(
                    422,
                    f"Filesystem '{extra}' is listed twice. Lambda mounts "
                    f"each filesystem once at /lambda/nfs/{extra}; name it "
                    f"once (as the primary or as an extra, not both).")
            seen.append(extra)

        cloud_provider = self.providers.get_provider(provider)
        types = {t.name: t for t in await self.machine_types(provider, named=bool(named))}
        if instance_type not in types:
            raise LaunchRejected(
                400,
                f"Unknown instance type '{instance_type}' at {cloud_name(provider)}. "
                f"Valid types: {', '.join(sorted(types))}",
            )

        if idle_timeout_seconds is not None:
            clamped = idle_timeout_within_bounds(
                self.settings, idle_timeout_seconds)
            if clamped != idle_timeout_seconds:
                self.db.record_audit(
                    "backend", "idle_timeout_clamp",
                    f"requested {idle_timeout_seconds}s clamped to {clamped}s"
                )
                idle_timeout_seconds = clamped

        # The ceiling REJECTS out-of-range values instead of clamping them:
        # see validate_max_lifetime. Checked before anything is created, so a
        # bad number costs nothing.
        max_lifetime_seconds = validate_max_lifetime(
            self.settings, max_lifetime_seconds)
        # Here with its sibling, not where the launch row is written: a bad
        # number is refused before the guards run and anything is created.
        max_active_seconds = validate_max_active(
            self.settings, max_active_seconds)

        # Filesystem is OPTIONAL (Phase 39): "" launches a scratch-only
        # instance in any region, including ones where the user has no
        # filesystem. Everything on it is ephemeral - jobs that mount
        # {persistent} refuse to run, sync has nowhere to go, and the
        # termination rescue can only save files by downloading them here.
        # The launch form says all of this before the user clicks.
        if filesystem and provider == 'lambda' and self.client:
            filesystems = {fs.name: fs
                           for fs in await self.client.list_filesystems()}
            if filesystem not in filesystems:
                raise LaunchRejected(
                    400,
                    f"Unknown filesystem '{filesystem}'. "
                    f"Available: {', '.join(sorted(filesystems)) or '(none)'}"
                    f" - or launch without one, on the machine's own disk only.",
                )
            fs = filesystems[filesystem]
            if fs.region != region:
                raise LaunchRejected(
                    400,
                    f"Region mismatch: filesystem '{filesystem}' lives in "
                    f"{fs.region} but the launch requests {region}. Lambda "
                    f"filesystems are region-locked and can only be attached "
                    f"at launch. Launch in {fs.region} instead, or launch "
                    f"without a filesystem, on the machine's own disk only.",
                )
            # Every extra passes the SAME two checks as the primary, one
            # name at a time, and the refusal names WHICH one failed: with
            # several filesystems in the request, "region mismatch" without
            # the offender is a puzzle rather than a fix.
            for extra in extra_filesystems:
                if extra not in filesystems:
                    raise LaunchRejected(
                        400,
                        f"Unknown filesystem '{extra}' in extra_filesystems. "
                        f"Available: "
                        f"{', '.join(sorted(filesystems)) or '(none)'}"
                        f" - or drop it and launch with '{filesystem}' "
                        f"alone.",
                    )
                extra_fs = filesystems[extra]
                if extra_fs.region != region:
                    raise LaunchRejected(
                        400,
                        f"Region mismatch: extra filesystem '{extra}' lives "
                        f"in {extra_fs.region} but the launch requests "
                        f"{region}. Lambda filesystems are region-locked and "
                        f"can only be attached at launch, so a filesystem "
                        f"from another region cannot be mounted here at all. "
                        f"Drop '{extra}', or launch in {extra_fs.region} if "
                        f"that is where the data lives.",
                    )

        # The GCP half of the same question. Down here rather than at the
        # fork above because it costs a round trip to Google, and asking
        # Google anything before unconfigured_reason has had its say turns
        # "run `gcloud auth application-default login`" into a disk error.
        if filesystem and provider == 'gcp':
            await self._admit_gcp_volume(
                filesystem, zone=region, cloud_provider=cloud_provider)

        # SSH key: per-launch choice wins, config.yaml is the fallback. The
        # name must be registered with Lambda or the launch call would fail
        # minutes later — catch typos now.
        # And its private half must be on this computer, or the machine that
        # boots is one that Manifold cannot log in to.
        resolved_key, key_file = await self._key_for_launch(
            provider, ssh_key_name, mode)

        price = types[instance_type].price_in(region)
        # Phase 82: the reviewable policy, checked before any money-side
        # guard (a denial costs nothing and names its rule). Binds every
        # principal INCLUDING the owner: the way around policy.yaml is a
        # commit to policy.yaml, not a credential.
        role = self._role_of(created_by)
        denial = self.policy.allows_launch(
            instance_type=instance_type, region=region,
            hourly_rate_usd=price / 100.0,
            max_lifetime_seconds=max_lifetime_seconds, role=role)
        if denial is not None:
            self.db.record_audit(
                created_by or "api", "policy_denied",
                f"{policy_label} {instance_type} in {region}: {denial}")
            raise LaunchRejected(
                403, f"{policy_label[:1].upper()}{policy_label[1:]} denied "
                     f"by policy: {denial}. The policy file "
                     f"is {self.policy.source}; changing it is a reviewed "
                     f"edit, not a setting.",
                reason_code="policy")
        # After the policy, whose file may name regions, and before anything is
        # counted or written: the row says where the machine really is.
        try:
            region = cloud_provider.place_for(region, types[instance_type])
        except ProviderError as exc:
            raise LaunchRejected(400, str(exc)) from exc
        # The LAST await of the admission (Phase 118). Everything after it
        # up to the caller's commit is synchronous, so the pending rows
        # this guard counted are still the only ones when the commit
        # writes its own.
        current_spend, budget_cents, capacity_warnings = \
            await self._guard_capacity(
                cloud_provider=cloud_provider,
                instance_type=instance_type,
                unit_price_cents=price,
                added_count=added_count,
                created_by=created_by,
            )

        # Fallback types must exist, suit what the machine is for,
        # independently fit the budget, AND pass the same policy the
        # requested type passed; ones that don't are skipped rather than
        # failing the launch.
        candidates = [instance_type]
        fallbacks = (self.settings.launch.fallback_instance_types
                     if allow_fallback_types else ())
        for fb in fallbacks:
            if fb == instance_type or fb in candidates or fb not in types:
                continue
            if suits is not None and not suits(types[fb]):
                continue
            if current_spend + types[fb].price_in(region) > budget_cents:
                continue
            if self.policy.allows_launch(
                    instance_type=fb, region=region,
                    hourly_rate_usd=types[fb].price_in(region) / 100.0,
                    max_lifetime_seconds=max_lifetime_seconds,
                    role=role) is not None:
                continue
            candidates.append(fb)

        return LaunchAdmission(
            instance_type=instance_type,
            region=region,
            filesystem=filesystem,
            connection_mode=mode,
            provider=provider,
            ssh_key_name=resolved_key,
            ssh_key_file=key_file,
            price_cents=price,
            candidates=candidates,
            fixed_type=not allow_fallback_types,
            prices={t: types[t].price_in(region) for t in candidates},
            idle_timeout_seconds=idle_timeout_seconds,
            max_lifetime_seconds=max_lifetime_seconds,
            # Validated here, after the guard, exactly where request_launch
            # always validated it (as an argument to create_launch), so a
            # bad value and a full account are refused in the same order.
            max_active_seconds=validate_max_active(
                self.settings, max_active_seconds),
            created_by=created_by,
            purpose=purpose,
            extra_filesystems=extra_filesystems,
            bootstrap=bootstrap,
            added_count=added_count,
            capacity_warnings=capacity_warnings,
            gpus={t: gpu_of(types[t]) for t in candidates},
        )

    @staticmethod
    def _launch_row(admission: "LaunchAdmission",
                    launch_id: str | None = None) -> dict:
        """The keyword arguments of the launch row an admission writes.
        No launch_id = the database picks a fresh one."""
        return dict(
            launch_id=launch_id,
            requested_type=admission.instance_type,
            region=admission.region,
            filesystem=admission.filesystem,
            connection_mode=admission.connection_mode,
            hourly_rate_cents=admission.price_cents,
            idle_timeout_seconds=admission.idle_timeout_seconds,
            max_lifetime_seconds=admission.max_lifetime_seconds,
            max_active_seconds=admission.max_active_seconds,
            provider=admission.provider,
            created_by=admission.created_by,
            purpose=admission.purpose,
            extra_filesystems=admission.extra_filesystems,
            bootstrap=admission.bootstrap,
            ssh_key_file=admission.ssh_key_file,
        )

    async def _key_for_launch(self, provider: str, asked: str | None,
                              mode: str) -> tuple[str, str | None]:
        """(the key's name for the cloud, the file here that opens the machine)."""
        local = await asyncio.to_thread(self.local_keys) if self.local_keys else None
        if provider != "lambda":
            # These take the key itself, and get this computer's.
            own = local.own() if local else None
            return (asked or self.settings.ssh.key_name or "manifold",
                    str(own.path) if own and not own.locked else None)
        registered = await self.client.list_ssh_keys()
        names = ", ".join(k.name for k in registered)
        name = asked or self.default_key(registered, local)
        if not name:
            unusable = local and registered and not any(
                local.opens(k.public_key) is None for k in registered)
            raise LaunchRejected(400, (
                f"None of the SSH keys in your Lambda account ({names}) has its private "
                f"half on this computer, so Manifold could not log in to the machine. "
                f"{ADD_THIS_KEY}" if unusable else
                f"No SSH key selected. Pick one of your Lambda SSH keys "
                f"({names or 'none registered yet'}). {ADD_THIS_KEY}"))
        key = next((k for k in registered if k.name == name), None)
        if key is None:
            raise LaunchRejected(400, (
                f"SSH key '{name}' is not registered with Lambda. "
                f"Registered keys: {names or '(none)'}. {ADD_THIS_KEY}"))
        if local is None:
            return name, None
        # Over Tailscale the tailnet lets us in, not the key.
        if mode == "direct-ssh" and local.opens(key.public_key) is False:
            locked = local.locked_file(key.public_key)
            fits = [k.name for k in registered if local.opens(k.public_key)]
            raise LaunchRejected(400, (
                f"Manifold could not log in to a machine with the SSH key '{name}': "
                + (f"{locked} wants a passphrase, which Manifold cannot type. Put the key "
                   f"into your ssh-agent (ssh-add {locked}). " if locked else
                   "its private half is not in ~/.ssh on this computer. ")
                + (f"This computer has the one for: {', '.join(fits)}." if fits
                   else ADD_THIS_KEY)))
        return name, local.file_for(key.public_key)

    def default_key(self, registered: list, local) -> str:
        """The name for a launch that names none: the one of config.yaml, or
        the first that this computer has the private half of."""
        configured = self.settings.ssh.key_name
        if local is None:
            return configured
        opens = {k.name: local.opens(k.public_key) for k in registered}
        if opens.get(configured):
            return configured
        return next((name for name, fits in opens.items() if fits), configured)

    @staticmethod
    def _plan_for(admission: "LaunchAdmission", launch_id: str,
                  name: str) -> LaunchPlan:
        return LaunchPlan(
            launch_id=launch_id,
            region=admission.region,
            filesystem=admission.filesystem,
            connection_mode=admission.connection_mode,
            ssh_key_name=admission.ssh_key_name,
            types_to_try=list(admission.candidates),
            prices=dict(admission.prices),
            name=name,
            provider=admission.provider,
            extra_filesystems=list(admission.extra_filesystems),
            gpus=dict(admission.gpus),
            fixed_type=admission.fixed_type,
        )

    def _commit_launch(self, admission: "LaunchAdmission", *,
                       name: str = "") -> dict:
        """Write one admitted launch and start its pipeline. Synchronous on
        purpose: see _admit_launch."""
        launch_id = self.db.create_launch(**self._launch_row(admission), name=name)
        plan = self._plan_for(admission, launch_id,
                              name or f"manifold-{launch_id}")
        self._launch_tasks[launch_id] = asyncio.create_task(self._run_launch(plan))
        self.db.note(
            admission.created_by or "api", "launch_requested",
            f"{launch_id}: {admission.instance_type} in {admission.region} on "
            f"{admission.provider} at ${admission.price_cents / 100:.2f}/hr"
            + (f", for: {admission.purpose}" if admission.purpose else ""))
        launch = self.db.get_launch(launch_id)
        self._note_capacity_warnings(admission.capacity_warnings,
                                     admission.created_by,
                                     f"launch {launch_id}")
        if admission.capacity_warnings and launch is not None:
            # On the response, so the caller (dashboard, MCP agent) sees
            # that the guard's count of the OTHER clouds was a floor, not
            # a reading. Never a field that implies "verified": absent
            # means every cloud answered.
            launch["cross_provider_warning"] = "; ".join(
                admission.capacity_warnings)
        return launch

    def _note_capacity_warnings(self, warnings: list[str],
                                created_by: str | None, what: str) -> None:
        """One audit row per admitted launch whose cross-cloud count was a
        floor rather than a live reading (see _other_provider_load)."""
        if warnings:
            self.db.record_audit(
                created_by or "api", "capacity_cross_provider_unverified",
                f"{what}: " + "; ".join(warnings))

    async def _catalog_of(self, cloud_provider: CloudProvider) -> list:
        """The provider's instance types, with its own failures translated.

        A provider that cannot be READ raises rather than returning an
        empty catalog, and an exception loose on the launch path used to
        leave POST /instances with a bare 500 - hiding a message like "run
        `gcloud auth application-default login`" that would have fixed it
        in one command. Re-raised as LaunchRejected so every caller (route,
        auto-manage loop, capacity watch, autopilot) handles it the way it
        already handles a refusal, and the provider's own sentence reaches
        the human intact. Same status split as GET /gcp/quota: 503 for
        "could not read it", 502 for "it answered with a problem".
        """
        try:
            return await cloud_provider.list_instance_types()
        except ProviderUnavailable as exc:
            raise LaunchRejected(503, str(exc), reason_code="provider") from exc
        except ProviderError as exc:
            raise LaunchRejected(502, str(exc), reason_code="provider") from exc

    def _role_of(self, created_by: str | None) -> str | None:
        """The role a launch is policied under. Owner is admin by
        definition; minted principals carry their row's role; legacy
        actors and open mode have none and are bound by the global
        policy block alone."""
        if not created_by:
            return None
        if created_by == "owner":
            return "admin"
        row = self.db.principal_by_name(created_by)
        return (row.get("role") or "operator") if row else None

    def change_time_limit(self, instance_id: str, limit: str,
                          seconds: float | None, *, actor: str) -> float | None:
        """Set or clear a limit of a machine that runs: `max_lifetime`, from
        its launch, or `max_active`, from when it was ready (Phase 516).

        One that is over already is refused, as one that is too short for the
        start is at a launch: whoever chose "2 hours" for a machine that has
        run for five would see it end within the minute."""
        launch = self.db.find_launch_by_instance(instance_id)
        if not launch:
            raise LaunchRejected(404, f"No launch found for instance {instance_id}")
        if limit == "max_lifetime":
            seconds = validate_max_lifetime(self.settings, seconds)
            began, since = launch.get("launched_at"), "from its launch"
            denial = (None if seconds is not None
                      else self.policy.allows_no_lifetime(self._role_of(actor)))
            if denial is not None:
                self.db.record_audit(actor, "policy_denied",
                                     f"{instance_id} without a max lifetime: {denial}")
                raise LaunchRejected(403, f"Not changed: {denial}.")
        else:
            seconds = validate_max_active(self.settings, seconds)
            began, since = launch.get("active_at"), "from when it was ready"
        age = _seconds_since(began)
        if seconds is not None and age is not None and age >= seconds:
            raise LaunchRejected(
                409, f"Not changed: this machine has run for {_span(age)}, so a "
                     f"limit of {_span(seconds)} {since} would end it at once. "
                     f"Terminate it if that is what you want.")
        self.db.update_launch(launch["id"], **{f"{limit}_seconds": seconds})
        self.db.record_audit(
            actor, f"{limit}_update",
            f"{instance_id} {limit.replace('_', ' ')} "
            + (f"set to {seconds:.0f}s ({since})" if seconds is not None
               else "removed; no ceiling"))
        return seconds

    def wrong_processor(self, template, *, instance_id: str = "",
                        instance_type: str | None = None,
                        provider: str | None = None) -> str | None:
        """Why a template's image cannot run on a machine: it is for x86, and
        the machine has an ARM processor, or it has no code for its GPU (Phase
        604). None when it can, and when nobody knows the machine's type (one
        that Manifold did not launch) or its GPU."""
        if instance_id:
            launch = self.db.find_launch_by_instance(instance_id) or {}
            instance_type, provider = launch.get("launched_type"), launch.get("provider")
        if not template or not instance_type:
            return None
        machine = self.db.machine_name(instance_id) if instance_id else instance_type
        if template.x86_only and is_arm(instance_type):
            return (f"{machine} has an ARM processor, and the "
                    f"image of {template.name} is only for x86")
        generation = gpu_arch(self.db.gpu_words(provider, instance_type), instance_type)
        # A file that is wrong is only warned about: not_for can be anything.
        not_for = template.gpu.get("not_for")
        if isinstance(not_for, list) and generation in not_for:
            return (f"{machine} has a GPU of the {generation.capitalize()} generation, "
                    f"and the image of {template.name} has no code for it")
        return None

    def gpus_of(self, instance_id: str) -> int | None:
        """How many GPUs a machine has: Lambda says it in the name of the type,
        and nvidia-smi on the machine. None while nobody has said it."""
        launch = self.db.find_launch_by_instance(instance_id) or {}
        named = re.match(r"gpu_(\d+)x_", launch.get("launched_type") or "")
        return (int(named[1]) if named
                else self.db.telemetry_summary(instance_id)["gpu_count"])

    def too_few_gpus(self, template, parameters: dict, instance_id: str = "",
                     spec=None) -> str | None:
        """Why a job would end at its start on this machine: it is to use more
        GPUs than there are (Phase 312, across a cluster since 609). `spec`: a
        type, for a machine that is not there yet."""
        if template is None:
            return None
        needed = engine_options.gpus(
            template.original, templates_mod.effective_parameters(template, parameters))
        if needed == 1:
            return None
        has = spec.gpus if spec else self.gpus_of(instance_id)
        if has is None or has >= needed:
            return None
        machine = spec.name if spec else self.db.machine_name(instance_id)
        return (f"{machine} has {has} GPU{'s' * (has != 1)}, "
                f"and {template.name} is to use {needed} "
                f"({engine_options.GPUS_COME_FROM[template.original]})")

    def no_place_for_files(self, template, instance_id: str) -> str | None:
        """Why a job cannot keep its files on this machine: it was launched
        without a filesystem, and none can be attached later (Phase 432).
        None also when nobody knows."""
        if (template is None or self.db.filesystem_of(instance_id) != ""
                or templates_mod.runs_without_filesystem(template)):
            return None
        return f"{self.db.machine_name(instance_id)} {templates_mod.NO_FILESYSTEM}"

    def never_there(self, template, parameters: dict, instance_id: str) -> str | None:
        """Why this machine can never run a job, however long it waits."""
        return (self.wrong_processor(template, instance_id=instance_id)
                or self.too_few_gpus(template, parameters, instance_id)
                or self.no_place_for_files(template, instance_id))

    def guard_job_target(self, instance_id: str, template=None,
                         parameters: dict | None = None) -> None:
        """Refuse a job for one instance that can never run there: it waited
        in the queue for ever. One that is still booting, or whose connection
        is down just now, is fine: the job waits for it."""
        launch = self.db.find_launch_by_instance(instance_id)
        why = self.never_there(template, parameters or {}, instance_id)
        if why:
            raise LaunchRejected(409, why)
        if instance_id in self.db.auto_managed_instance_ids():
            raise LaunchRejected(
                409, f"{self.db.machine_name(instance_id)} is there for one job only "
                     f"and ends after it")
        if instance_id in self.connections:
            return
        if launch_gone(launch):
            raise LaunchRejected(
                409, f"{self.db.machine_name(instance_id)} is not running any more")
        if launch is None:
            raise LaunchRejected(
                404, f"Manifold knows no instance {instance_id}: it did not "
                     f"launch it and has no connection to it. GET /instances "
                     f"lists them")

    def guard_remote_code(self, *, template_name: str, parameters: dict,
                          created_by: str | None,
                          task_id: str | None = None,
                          stage: str = "enqueue") -> bool:
        """Refuse --trust-remote-code unless policy.yaml permits it (Phase 115).

        Remote code is the model repo's own Python, run on the GPU box with
        HF_TOKEN and the persistent filesystem in reach. It is asked for
        through ONE parameter name, allow_remote_code, which any template
        may declare; extra_args allowlists never carry the flag. Checked at
        enqueue (early refusal, nothing spent) and again at dispatch (the
        policy may have changed, and a task can reach the queue by a path
        that never asked). Audited either way.

        Returns True when remote code was requested and allowed, False when
        it was not requested; raises LaunchRejected(403) when refused."""
        # Conservative on purpose: a custom template may declare the
        # parameter as a string, so anything not plainly "off" asks.
        if parameters.get("allow_remote_code") in (
                None, False, 0, "", "false", "False", "0", "no"):
            return False
        model = parameters.get("model_id") or parameters.get("model") or "?"
        where = f"{template_name} model={model}" + (
            f" task={task_id}" if task_id else "") + f" ({stage})"
        denial = self.policy.allows_remote_code(self._role_of(created_by))
        actor = created_by or "backend"
        if denial:
            self.db.record_audit(actor, "remote_code_refused",
                                 f"{where}: {denial}")
            raise LaunchRejected(403, denial, reason_code="policy")
        self.db.record_audit(actor, "remote_code_allowed",
                             f"{where}: permitted by {self.policy.source}")
        return True

    async def _guard_capacity(
        self,
        *,
        cloud_provider: CloudProvider,
        instance_type: str,
        unit_price_cents: int,
        added_count: int,
        created_by: str | None = None,
    ) -> tuple[int, int]:
        """The concurrency and budget guards for newly admitted instances.

        ``added_count`` remains explicit so any future caller reserving more
        than one instance must have the entire request judged atomically.

        Guards run against LIVE state, not our database, so instances
        launched outside Manifold still count toward the limits. fresh=True
        bypasses the list cache: a spend guard must never pass on a stale
        snapshot (two quick launches both seeing "0 running"). On top of the
        live list, BOTH guards fold in launches already ADMITTED but not yet
        visible on the cloud (pending rows) — each launch runs in a detached
        task, so without this, siblings admitted in the same window would all
        see the same baseline: the concurrency guard adds their COUNT, the
        budget guard adds their hourly SPEND.

        Returns (current_spend_cents, budget_cents) so request_launch can
        filter fallback types against the same numbers this guard used.
        Raises LaunchRejected on violation.

        EVERY CLOUD COUNTS (Phase 114; reverses the Phase 102 asymmetry).
        The concurrency and budget limits are the account's, not one
        cloud's: a running Lambda box holds a slot against a GCP launch,
        and its $/hr counts toward the same budget. The launching provider
        is listed live (fresh) and must answer - a guard that cannot see
        where it is about to spend refuses. Every OTHER registered provider
        is listed live too, but one that cannot be read does not veto the
        launch (the Phase 102 worry) and is never read as "nothing running"
        either: its floor is the launches Manifold itself started there and
        still tracks as running (db.tracked_live_launches), and the gap is
        reported as a cross_provider_warning on the result. The pending
        half (rows admitted but not yet visible) stays account-wide.

        Returns (current_spend_cents, budget_cents, warnings).
        """
        try:
            listed = await cloud_provider.list_instances(fresh=True)
        except ProviderUnavailable as exc:
            # A guard that cannot see what is running must not guess zero:
            # that is the one wrong answer that spends money. Refused with
            # the provider's own fix, same translation as _catalog_of.
            raise LaunchRejected(
                503,
                f"Cannot check what is already running before launching: "
                f"{exc}", reason_code="provider") from exc
        except ProviderError as exc:
            raise LaunchRejected(
                502,
                f"Cannot check what is already running before launching: "
                f"{exc}", reason_code="provider") from exc
        running = [i for i in listed if i.is_running]
        other_live, floor_rows, warnings = await self._other_provider_load(
            cloud_provider)
        pending = self.db.pending_launch_count()
        in_flight = len(running) + len(other_live) + len(floor_rows) + pending
        # The NUMBERS come from Settings when the user set them there
        # (preferences.guardrails; 0 = unset), falling back to config.yaml.
        # The guards themselves never move out of this function.
        prefs_guard = self.prefs.get().guardrails if self.prefs else None
        limit = (prefs_guard.max_concurrent_instances
                 if prefs_guard and prefs_guard.max_concurrent_instances > 0
                 else self.settings.guardrails.max_concurrent_instances)
        if in_flight + added_count > limit:
            where = self._load_breakdown(running, other_live, floor_rows,
                                         pending)
            if added_count == 1:
                detail = (
                    f"Concurrency guard: {counted(in_flight, 'instance')} running or "
                    f"launching across all clouds ({where}), limit is "
                    f"{limit}. Terminate one first or raise the limit under "
                    f"Settings -> Spending guardrails."
                )
            else:
                detail = (
                    f"Concurrency guard: launching {added_count} nodes with "
                    f"{counted(in_flight, 'instance')} running or launching would "
                    f"exceed the limit of {limit}. Terminate instances first "
                    f"or raise the limit under Settings -> Spending guardrails."
                )
            raise LaunchRejected(409, detail, reason_code="concurrency",
                                 room_later=True)

        # Cloud-visible spend PLUS the spend already committed by pending
        # launches — the budget parallel of the pending count above.
        current_spend = (sum(i.hourly_rate_cents for i in running)
                         + sum(i.hourly_rate_cents for i in other_live)
                         + sum(r.get("hourly_rate_cents") or 0
                               for r in floor_rows)
                         + self.db.pending_launch_spend_cents())
        budget_cents = self.hourly_budget_cents()
        added_cents = added_count * unit_price_cents
        if current_spend + added_cents > budget_cents:
            if added_count == 1:
                detail = (
                    f"Budget guard: launching {instance_type} "
                    f"(${added_cents / 100:.2f}/hr) would bring hourly spend to "
                    f"${(current_spend + added_cents) / 100:.2f}, over the "
                    f"${budget_cents / 100:.2f} limit "
                    f"(Settings -> Spending guardrails)."
                )
            else:
                detail = (
                    f"Budget guard: launching {added_count}x {instance_type} "
                    f"(${added_cents / 100:.2f}/hr total) would bring hourly "
                    f"spend to ${(current_spend + added_cents) / 100:.2f}, "
                    f"over the ${budget_cents / 100:.2f} limit "
                    f"(Settings -> Spending guardrails)."
                )
            raise LaunchRejected(409, detail, reason_code="budget",
                                 room_later=added_cents <= budget_cents)

        # Phase 81: the per-principal ceiling, judged against the same live
        # baseline as the global guards (and the same pending-launch
        # double-admit protection, filtered to this principal). Attribution
        # is the chain's origin, so an auto-managed job's launch counts
        # against whoever enqueued the job. "owner" and legacy actors have
        # no row and no ceiling; a row without a ceiling is unlimited.
        if created_by:
            row = self.db.principal_by_name(created_by)
            ceiling_usd = (row or {}).get("max_hourly_spend_usd")
            if ceiling_usd:
                ceiling_cents = self._ceiling_cents(created_by, ceiling_usd)
                principal_spend = self.db.principal_pending_spend_cents(
                    created_by)
                for inst in [*running, *other_live]:
                    launch = self.db.find_launch_by_instance(inst.id)
                    if launch and launch.get("created_by") == created_by:
                        principal_spend += inst.hourly_rate_cents
                principal_spend += sum(
                    r.get("hourly_rate_cents") or 0 for r in floor_rows
                    if r.get("created_by") == created_by)
                added_cents = added_count * unit_price_cents
                if principal_spend + added_cents > ceiling_cents:
                    raise LaunchRejected(
                        409,
                        f"Principal budget guard: '{created_by}' is burning "
                        f"${principal_spend / 100:.2f}/hr and its ceiling is "
                        f"${ceiling_cents / 100:.2f}/hr; this launch "
                        f"(${added_cents / 100:.2f}/hr) would exceed it. "
                        f"Terminate one of its instances, or have an admin "
                        f"raise the ceiling (Settings -> API access).",
                        reason_code="principal_budget",
                        room_later=added_cents <= ceiling_cents)
        return current_spend, budget_cents, warnings

    def hourly_budget_cents(self) -> int:
        """The account's hourly spend limit, in cents: the Settings value
        when the user set one (0 = unset), else config.yaml's
        max_hourly_spend_usd. One definition, read by the budget guard and
        by the planning advice below."""
        prefs_guard = self.prefs.get().guardrails if self.prefs else None
        budget_usd = (prefs_guard.max_hourly_spend_usd
                      if prefs_guard and prefs_guard.max_hourly_spend_usd > 0
                      else self.settings.guardrails.max_hourly_spend_usd)
        budget_cents = _whole_cents(budget_usd)
        if budget_cents is None:
            # NaN, Infinity (only config.yaml can say those: the Settings
            # value is refused when it is saved), or a finite amount so
            # large that it cannot be counted in cents (1e308). A limit
            # like that cannot be compared with, so nothing is admitted
            # against it: refused, not a crash in round() and not "no
            # limit".
            raise LaunchRejected(
                409,
                "Budget guard: the hourly spend limit is not a usable "
                "dollar amount, so no launch can be checked against it. "
                "Set a real one under Settings -> Spending guardrails (or "
                "guardrails.max_hourly_spend_usd in config.yaml).",
                reason_code="budget")
        return budget_cents

    @staticmethod
    def _ceiling_cents(principal: str, ceiling_usd: float) -> int:
        """A principal's hourly ceiling in cents, or a refusal when the
        stored number is not a usable dollar amount. POST /principals
        refuses NaN and Infinity, so those are rows an older build wrote
        (it accepted 1e400, which reads as Infinity); 1e308 is finite and
        still cannot be counted in cents. Treating such a row as "no
        ceiling" would loosen a guard on the strength of a bad number, so
        the launch is refused and the sentence says how to repair it."""
        cents = _whole_cents(ceiling_usd)
        if cents is None:
            raise LaunchRejected(
                409,
                f"Principal budget guard: the hourly ceiling stored for "
                f"'{principal}' is not a usable dollar amount, so this "
                f"launch cannot be checked against it. Have an admin "
                f"revoke '{principal}' and create a new principal with a "
                f"real ceiling (Settings -> API access).",
                reason_code="principal_budget")
        return cents

    def price_over_budget(self, price_cents: int,
                          created_by: str | None = None) -> str | None:
        """ADVICE for planning routes, not a guard: the reason a machine at
        this hourly price can never pass the budget guard, or None.

        It compares the price with the limits ALONE and reads nothing
        live, so planning stays free of provider calls and side effects.
        That makes it one-sided on purpose: a reason here is certain (the
        launch would be refused even with nothing else running), while
        None only means "not refused by its price alone". What is already
        running is counted by _guard_capacity when a launch is actually
        requested, and that is the only place a launch is admitted."""
        try:
            budget_cents = self.hourly_budget_cents()
        except LaunchRejected as exc:
            # The limit itself is unusable (see hourly_budget_cents). The
            # guard refuses every launch for that reason, so that is the
            # advice; a planning route must not fail over it.
            return exc.detail
        if price_cents > budget_cents:
            return (f"over the hourly spend limit on its own: "
                    f"${price_cents / 100:.2f}/hr against a limit of "
                    f"${budget_cents / 100:.2f} "
                    f"(Settings -> Spending guardrails)")
        if created_by:
            row = self.db.principal_by_name(created_by)
            ceiling_usd = (row or {}).get("max_hourly_spend_usd")
            ceiling_cents = _whole_cents(ceiling_usd) if ceiling_usd else None
            if ceiling_usd and ceiling_cents is None:
                # The guard refuses every launch against such a row (see
                # _ceiling_cents), so the advice says so.
                return (f"the hourly spend ceiling stored for the key "
                        f"'{created_by}' is not a usable dollar amount, "
                        f"so no launch by it can be admitted")
            if ceiling_usd and price_cents > ceiling_cents:
                return (f"over the hourly spend ceiling of the key "
                        f"'{created_by}' on its own: "
                        f"${price_cents / 100:.2f}/hr against "
                        f"${ceiling_usd:.2f}")
        return None

    async def _other_provider_load(self, target: CloudProvider):
        """(live instances, tracked floor rows, warnings) for every
        registered provider other than `target`. See _guard_capacity.

        A provider that answers contributes its live running list. One that
        cannot be read - unavailable, erroring, or not configured -
        contributes the launch rows Manifold started there and still tracks
        as running (db.tracked_live_launches), never zero by assumption. A
        warning is produced whenever those rows stand in for a provider that
        IS configured, or that has tracked rows nobody can verify.
        """
        live: list = []
        floor_rows: list[dict] = []
        warnings: list[str] = []
        for name, provider in self.providers.items():
            if provider is target:
                continue
            unconfigured = provider.unconfigured_reason() is not None
            failure = None
            if not unconfigured:
                try:
                    async with asyncio.timeout(ANSWER_SECONDS):
                        listed = await provider.list_instances(fresh=True)
                    live.extend(i for i in listed if i.is_running)
                    continue
                except TimeoutError:
                    failure = f"no answer within {ANSWER_SECONDS:g} seconds"
                except Exception as exc:   # noqa: BLE001 - see docstring
                    # The Lambda client without a key raises its own
                    # "not configured" error rather than exposing a
                    # predicate; it means the same thing as the GCP one.
                    if getattr(exc, "code", "") == "manifold/not-configured":
                        unconfigured = True
                    else:
                        failure = f"{type(exc).__name__}: {exc}"
            rows = self.db.tracked_live_launches(name)
            floor_rows.extend(rows)
            if failure is not None:
                warnings.append(
                    f"{name} could not be listed ({failure}); counted the "
                    f"{counted(len(rows), 'instance')} that Manifold launched there and "
                    f"still tracks as running, which may under-count it: "
                    f"instances started outside Manifold are not seen")
            elif rows:
                warnings.append(
                    f"{name} is not configured, so it cannot be listed; "
                    f"counted the {counted(len(rows), 'instance')} that Manifold launched "
                    f"there and still tracks as running")
        return live, floor_rows, warnings

    def _load_breakdown(self, running, other_live, floor_rows,
                        pending: int) -> str:
        """'lambda: 1 running, gcp: 1 tracked, 1 pending' for a refusal."""
        counts: dict[str, list[str]] = {}
        for inst in [*running, *other_live]:
            counts.setdefault(inst.provider, []).append("running")
        for row in floor_rows:
            counts.setdefault(row.get("provider") or "?", []).append("tracked")
        parts = []
        for name in sorted(counts):
            kinds = counts[name]
            parts.append(", ".join(
                f"{name}: {kinds.count(k)} {k}"
                for k in ("running", "tracked") if kinds.count(k)))
        if pending:
            parts.append(f"{pending} pending")
        return "; ".join(parts) or "nothing running"

    async def lambda_regions(self) -> list[str]:
        """The regions we know, from east to west, and any other that Lambda
        names now. Without its answer, those we know."""
        codes = list(KNOWN_REGIONS)
        try:
            async with asyncio.timeout(5):
                types = await self.client.list_instance_types()
        except (LambdaAPIError, ProviderUnreachable, TimeoutError):
            return codes
        return list(dict.fromkeys(
            codes + [r for t in types.values() for r in t.regions_with_capacity]))

    async def create_filesystem(self, name: str, region: str) -> dict:
        """Create a persistent filesystem through the guarded gateway.

        Creation is free (storage bills by GB-month used), so no spend
        guard applies; validation here exists to fail fast with a clear
        message instead of a raw API 400, and to audit the action.
        """
        name = (name or "").strip()
        if len(name) > 60 or not re.fullmatch(FILESYSTEM_NAME, name):
            raise LaunchRejected(
                422,
                "Lambda takes filesystem names of 1-60 characters: letters, "
                "digits and dashes, starting with a letter.",
            )
        if region not in await self.lambda_regions():
            raise LaunchRejected(
                422,
                f"Unknown region '{region}'. Pick one from the region list.",
            )
        fs = await self.client.create_filesystem(name=name, region=region)
        self.db.record_audit(
            current_principal(), "filesystem_created", f"{fs.name} in {fs.region}",
        )
        return {
            "id": fs.id, "name": fs.name, "mount_point": fs.mount_point,
            "region": fs.region, "is_in_use": fs.is_in_use,
            "bytes_used": fs.bytes_used,
        }

    # -- GCP data volumes (Phase 112) ---------------------------------------

    def _gcp_volumes(self, cloud_provider=None):
        """The GCP provider, if it can do volumes at all. None otherwise.

        Asked by capability rather than by class, the way GET /gcp/quota
        already asks: a provider stub registered under 'gcp' by a test or a
        future implementation must be able to say "not me" instead of
        raising an AttributeError from inside a launch.
        """
        if cloud_provider is None:
            try:
                cloud_provider = self.providers.get_provider('gcp')
            except ValueError:
                return None
        return (cloud_provider
                if hasattr(cloud_provider, "find_volume") else None)

    async def gcp_volume(self, name: str) -> dict | None:
        """What Google says about this data volume. None when it has none of
        that name or cannot be asked: the launch asks again and says which."""
        provider = self._gcp_volumes()
        try:
            return await provider.find_volume(name) if provider else None
        except ProviderError:
            return None

    async def _admit_gcp_volume(self, name: str, *, zone: str,
                                cloud_provider) -> None:
        """Admit (or refuse) one data volume for a launch, ASKING GOOGLE.

        Three questions, all answered by GCE and none by SQLite: does the
        disk exist, is it in the zone this launch is going to, and is
        anything holding it. SQLite is never the authority here - the whole
        history of the provisioning work is rows drifting from boxes, and a
        stale local "attached to X" would refuse a launch that is fine the
        moment X is gone. A disk Google reports with an empty `users` is
        free, whatever any row says.

        The remaining race - two launches both reading users=[] - cannot be
        closed from here, and is not pretended away: GCE answers the second
        insert with RESOURCE_IN_USE_BY_ANOTHER_RESOURCE, which the provider
        maps to its own named refusal.
        """
        provider = self._gcp_volumes(cloud_provider)
        if provider is None:
            raise LaunchRejected(
                400,
                f"This Google Cloud provider cannot read data volumes, so "
                f"Manifold cannot attach '{name}'. Launch without a volume, "
                f"on the machine's own disk only.",
                reason_code="provider")
        disk = await self._ask_for_volume(provider, name)
        if disk is None:
            known = ", ".join(sorted(v["name"] for v in self.db.list_volumes()))
            raise LaunchRejected(
                400,
                f"No data volume named '{name}' in this Google Cloud "
                f"project. Volumes Manifold has created: {known or '(none)'}"
                f" - or launch without one, on the machine's own disk only.")
        if self.db.get_volume(name) is None:
            # Said by the machine's own check as well (volumes.plan_prepare),
            # but by then it had started and cost money for nothing.
            raise LaunchRejected(
                409,
                f"Manifold has no record of volume '{name}', so it would "
                f"neither format nor mount it: it could be somebody's data. "
                f"No machine was started. Choose a volume that was created "
                f"through this Manifold, or launch without one, on the "
                f"machine's own disk only.")
        if disk["zone"] != zone:
            raise LaunchRejected(
                400,
                f"Zone mismatch: volume '{name}' lives in {disk['zone']} but "
                f"the launch requests {zone}. A Persistent Disk is ZONAL and "
                f"can only attach to an instance in its own zone. Launch in "
                f"{disk['zone']} instead, or launch without a volume, on the "
                f"machine's own disk only.")
        users = disk.get("users") or []
        if users:
            raise LaunchRejected(
                409, await self._volume_holder_detail(name, users[0],
                                                      cloud_provider),
                room_later=True)

    async def _ask_for_volume(self, provider, name: str) -> dict | None:
        """What Google says about one data volume. None: it has none."""
        try:
            disk = await provider.find_volume(name)
        except ProviderUnavailable as exc:
            raise LaunchRejected(503, str(exc), reason_code="provider") from exc
        except ProviderError as exc:
            raise LaunchRejected(502, str(exc), reason_code="provider") from exc
        self._know_asked_volumes([disk] if disk else [])
        return disk

    def _know_asked_volumes(self, disks: list[dict]) -> None:
        """Give the disks their record that Manifold asked for without getting
        to see them (Phase 458): Google's answer was lost, or Manifold was
        closed. Without one a disk costs money and is never used. The name was
        free when it was asked for (create_volume), and what is on a disk is
        looked at again before it is formatted."""
        asked = self.db.asked_volumes()
        for disk in disks:
            wish = asked.get(disk["name"])
            if wish is None or (wish["zone"], wish["size_gb"]) != (
                    disk["zone"], int(disk["size_gb"])):
                continue
            if self.db.get_volume(disk["name"]) is None:
                self.db.create_volume(name=disk["name"], zone=disk["zone"],
                                      size_gb=int(disk["size_gb"]))
                self.db.record_audit(
                    "backend", "volume_created",
                    f"{disk['name']}: {disk['size_gb']} GiB in {disk['zone']}, "
                    f"asked for at {wish['asked_at']} without seeing it made")
            self.db.forget_asked_volume(disk["name"])

    def _holder_called(self, holder: str) -> str:
        """The machine that has a volume, as its card calls it. One that
        Manifold did not launch has only the name that Google gives it, which
        is what finds it in Google's console (Phase 545)."""
        return (self.db.machine_name(holder)
                if self.db.find_launch_by_instance(holder) else holder)

    async def _volume_holder_detail(self, name: str, holder: str,
                                    cloud_provider) -> str:
        """Why an attached volume is refused, decorated with WHO holds it.

        The launch row behind the holder (purpose, creator) is what turns
        "in use" into a decision the reader can make. A STOPPED instance
        gets its own sentence: GCE's TERMINATED means stopped, not deleted,
        and a stopped instance keeps its disks attached - so the box the
        user cannot see on the dashboard is exactly the one holding their
        volume, and "terminate the holder" would read as nonsense without
        saying so.
        """
        detail = (f"Volume '{name}' is attached to {self._holder_called(holder)}. "
                  f"A Persistent Disk attaches to one instance at a time.")
        launch = self.db.find_launch_by_instance(holder)
        if launch:
            purpose = (launch.get("purpose") or "").strip()
            owner = (launch.get("created_by") or "").strip()
            if purpose:
                detail += f" That box is for: {purpose}."
            if owner:
                detail += f" It was launched by {owner}."
        # THREE outcomes, not two. "We could not check" is not "it is
        # running": the advice for a running holder (terminate it) is the
        # wrong move for a stopped one, so an unread state gets its own
        # sentence rather than borrowing the running one. None covers both
        # ways of not knowing - the call failed, or Google does not show us
        # that instance at all (it may not be one Manifold launched).
        holder_state: str | None = None
        try:
            info = await cloud_provider.get_instance(holder)
            if info is not None:
                holder_state = ("stopped" if info.status == "terminated"
                                else "running")
        except Exception:   # noqa: BLE001 - a decoration, never a blocker.
            # We already know the answer (refuse); failing to enrich it must
            # not turn a clean 409 into a 500.
            holder_state = None
        if holder_state == "stopped":
            detail += (" Google reports that instance as stopped rather than "
                       "running - a stopped instance keeps its disks, so it "
                       "will not release this one by itself. Delete it, or "
                       "detach the disk in the Google Cloud console.")
        elif holder_state == "running":
            detail += (" Terminate that instance (Manifold saves its files "
                       "first, and the volume survives), then launch again.")
        else:
            detail += (" Manifold could not read that instance's state, so "
                       "it cannot say which move frees the volume: a RUNNING "
                       "holder releases it when terminated (Manifold saves "
                       "its files first, and the volume survives), while a "
                       "STOPPED one keeps its disks and has to be deleted, "
                       "or the disk detached, in the Google Cloud console.")
        return detail

    def _configured_gcp_volumes(self, doing: str):
        """The GCP provider, or a refusal that names what is missing.

        THE ONE PLACE the volume CRUD asks "is Google set up here at all".
        A provider with no project id answers every read with an empty list
        and every lookup with None - so without this, GET /volumes returns
        `{"volumes": []}` and DELETE returns "no such volume in this Google
        Cloud project" about a project nobody ever contacted. Both are the
        forbidden move: an empty answer standing in for an unasked question,
        on a resource that bills whether anyone could list it or not.
        """
        provider = self._gcp_volumes()
        if provider is None:
            raise LaunchRejected(
                400, f"Google Cloud is not set up here, so Manifold cannot "
                     f"{doing}.", reason_code="provider")
        # By capability, like _gcp_volumes itself: a stub registered under
        # 'gcp' says "not me" instead of raising an AttributeError.
        unconfigured = getattr(provider, "unconfigured_reason",
                               lambda: None)()
        if unconfigured:
            raise LaunchRejected(400, unconfigured, reason_code="provider")
        return provider

    async def create_volume(self, name: str, zone: str, size_gb: int, *,
                            caller: str = "dashboard") -> dict:
        """Create a GCP data volume through the guarded gateway.

        The name is validated against GCE's own charset BEFORE it touches
        anything, because from here on it is interpolated into shell
        commands (the rescue's rsync destination, the dispatcher's log
        paths) and into a /dev/disk/by-id link. Lambda's filesystem names
        arrived from Lambda's registry already; these arrive from this
        route, so this route is where the charset is proven.

        The disk is created at Google FIRST and the row written second: a
        row for a disk that does not exist would let a launch be admitted
        against nothing, while a disk with no row simply refuses to be
        formatted (which is the safe direction, and is what
        volumes.plan_prepare says). That Google is asked is written down
        before: see _know_asked_volumes.
        """
        name = (name or "").strip()
        problem = vol.validate_name(name) or vol.validate_size_gb(size_gb)
        if problem:
            raise LaunchRejected(422, problem)
        if not zone or zone.count("-") < 2:
            raise LaunchRejected(
                422,
                f"'{zone}' is not a GCE zone. A volume is ZONAL and must be "
                f"created in the zone you will launch in, e.g. "
                f"us-central1-a.")
        provider = self._configured_gcp_volumes("create a data volume")
        if self.db.get_volume(name) is not None:
            raise LaunchRejected(
                409,
                f"Manifold already has a volume named '{name}'. Pick another "
                f"name, or delete that one first.")
        there = await self._ask_for_volume(provider, name)
        if there is not None:
            row = self.db.get_volume(name)
            if row and (row["zone"], row["size_gb"]) == (zone, size_gb):
                return self._volume_payload(there, row)     # asked for before
            raise LaunchRejected(
                409,
                f"A disk named '{name}' already exists in this Google Cloud "
                f"project ({there['size_gb']} GiB in {there['zone']}). Pick "
                f"another name.")
        self.db.ask_for_volume(name=name, zone=zone, size_gb=size_gb)
        try:
            disk = await provider.create_volume(
                name=name, zone=zone, size_gb=size_gb)
        except ProviderUnavailable as exc:      # it may have been made
            raise LaunchRejected(503, str(exc), reason_code="provider") from exc
        except ProviderError as exc:
            self.db.forget_asked_volume(name)
            raise LaunchRejected(502, str(exc), reason_code="provider") from exc
        row = self.db.create_volume(name=name, zone=disk["zone"],
                                    size_gb=int(disk["size_gb"]))
        self.db.forget_asked_volume(name)
        self.db.record_audit(
            caller, "volume_created",
            f"{name}: {disk['size_gb']} GiB in {disk['zone']}")
        return self._volume_payload(disk, row)

    async def list_volumes(self) -> dict:
        """Every Manifold data volume, SOURCED FROM GOOGLE.

        Not from SQLite, and the reason is money: a disk bills for its
        provisioned size whether it is attached to anything or not, so a
        list built from the local database would let a disk bill invisibly
        forever the first time that database was lost or replaced. SQLite is
        the overlay - created_at, formatted_at, the fstype - and a disk with
        no row still appears, marked as one Manifold has no record of.

        An unconfigured project REFUSES rather than answering `[]`. The
        provider would hand back an empty list without contacting Google,
        and "you have no volumes" about a project nobody asked is the exact
        reading that lets a disk bill invisibly - which is the same money
        argument that put this list on GCE rather than on SQLite.
        """
        provider = self._configured_gcp_volumes("list data volumes")
        try:
            disks = await provider.list_volumes()
        except ProviderUnavailable as exc:
            raise LaunchRejected(503, str(exc), reason_code="provider") from exc
        except ProviderError as exc:
            raise LaunchRejected(502, str(exc), reason_code="provider") from exc
        self._know_asked_volumes(disks)
        rows = {r["name"]: r for r in self.db.list_volumes()}
        return {
            "volumes": [self._volume_payload(d, rows.get(d["name"]))
                        for d in disks],
            "price_basis": vol.PRICE_BASIS,
            "list_price_usd_per_gb_month": vol.PRICE_USD_PER_GB_MONTH,
        }

    async def storage_for_launch(self, provider: str) -> dict:
        """What a launch at this cloud can name as its filesystem, and where it
        is, for a model that chooses a machine (Phase 320). {} for a cloud that
        has no storage which outlives a machine; when it cannot be read, why."""
        try:
            if provider == "lambda" and self.client:
                return {"filesystems": [
                    {"name": fs.name, "region": fs.region}
                    for fs in await self.client.list_filesystems()]}
            if provider == "gcp" and self._gcp_volumes():
                return {"filesystems": [
                    {"name": v["name"], "region": v["zone"], "size_gb": v["size_gb"],
                     **({"in_use_by": v["attached_to"][0]} if v["attached_to"] else {})}
                    for v in (await self.list_volumes())["volumes"]
                    if v["known_to_manifold"]]}     # no other is ever mounted
        except Exception as exc:    # noqa: BLE001 - the machines are worth telling
            return {"filesystems_unknown": str(exc)}
        return {}

    def note_volume_use(self, instance_id: str, disks: list[dict]) -> None:
        """Keep how full a data volume is while a machine has it. Afterwards
        nobody can look (Phase 445)."""
        launch = self.db.find_launch_by_instance(instance_id) or {}
        name = launch.get("filesystem")
        if launch.get("provider") != "gcp" or not name:
            return
        for disk in disks:
            if (disk["path"] == vol.mount_path(name)
                    and disk.get("used_bytes") is not None):
                self.db.record_volume_use(name, disk["used_bytes"])

    def _what_is_on(self, name: str, row: dict | None) -> str | None:
        """What Manifold itself knows about the files on a data volume, for
        whoever is about to delete it. None: nothing."""
        if row is None:
            return None
        said = []
        if row["used_at"]:
            said.append(f"{describe_size(row['used_bytes'])} were in use "
                        f"when a machine last looked ({row['used_at'][:10]}).")
        elif last := self.db.last_machine_with_volume(name):
            # One that ran for two minutes may never have been asked.
            said.append(f"A machine had it ({last[:10]}), and nobody looked "
                        f"how much is on it.")
        said.append(self._copies_on(name))
        # Not "so it is empty": somebody may have formatted and mounted it by
        # hand, and then our jobs wrote to it.
        if not any(said) and row["formatted_at"] is None:
            return "Manifold never formatted it, and no machine was seen using it."
        return " ".join(filter(None, said)) or None

    def _copies_on(self, name: str) -> str:
        copies = self.db.saved_copies().get(name)
        if not copies or not copies["size_bytes"]:
            return ""
        return (f"Files saved from machines that have ended are on it: "
                f"{describe_size(copies['size_bytes'])} "
                f"(measured {copies['measured_at'][:10]}).")

    def _volume_payload(self, disk: dict, row: dict | None) -> dict:
        """One volume as a client sees it: Google's facts plus our overlay.

        No bytes_used and no "is it empty": a Persistent Disk cannot report
        either from outside the instance, and a 0 there would assert
        "empty" about a disk that may be full. The absent field is the
        honest answer. What IS knowable is the provisioned size, which is
        also what bills, so the estimate is exact given the labelled rate.
        """
        size_gb = int(disk["size_gb"])
        payload = {
            "name": disk["name"],
            "zone": disk["zone"],
            "size_gb": size_gb,
            "status": disk.get("status"),
            "attached_to": list(disk.get("users") or []),
            # The same machines by the names on their cards.
            "used_by": [self._holder_called(u) for u in disk.get("users") or []],
            "mount_point": vol.mount_path(disk["name"]),
            "list_price_usd_per_month": round(
                size_gb * vol.PRICE_USD_PER_GB_MONTH, 2),
            # Absent, never false: "Manifold has no row for this disk" and
            # "this disk was never formatted" are different facts, and the
            # first one is what makes a volume unusable rather than fresh.
            "known_to_manifold": row is not None,
            "last_known_contents": self._what_is_on(disk["name"], row),
        }
        if row is not None:
            payload["created_at"] = row["created_at"]
            payload["formatted_at"] = row["formatted_at"]
            payload["fstype"] = row["fstype"]
        return payload

    async def delete_volume(self, name: str, *, confirm_name: str = "",
                            caller: str = "dashboard") -> dict:
        """Permanently delete a data volume, with the data-safety dance.

        The same philosophy as delete_filesystem, for the same reason:
        deleting destroys every byte and there is no rescue path for a whole
        volume, so the only honest options are "type the name" or "keep it".
        No force flag.

        Whether it is in use is asked of GOOGLE, not of a launch row - a row
        can say attached about an instance that no longer exists, and a
        disk GCE reports free is free.
        """
        provider = self._configured_gcp_volumes("delete a data volume")
        disk = await self._ask_for_volume(provider, name)
        if disk is None:
            # The list is SQLite's, so the sentence says so. It said "Have:"
            # under a sentence about the Google project, and then listed the
            # very name it had just called absent - Manifold's row for a disk
            # deleted in the console. Same wording the launch path uses.
            known = ", ".join(sorted(v["name"] for v in self.db.list_volumes()))
            raise LaunchRejected(
                404,
                f"No data volume named '{name}' in this Google Cloud "
                f"project. Volumes Manifold has created: {known or '(none)'}"
                f" - that is Manifold's own record, and a disk it lists may "
                f"already be gone from Google.")
        users = disk.get("users") or []
        if users:
            raise LaunchRejected(
                409,
                f"Volume '{name}' is attached to {self._holder_called(users[0])}. "
                f"Google will not delete an attached disk; terminate that instance "
                f"first (Manifold saves its files before it does).")
        if confirm_name != name:
            known = self._what_is_on(name, self.db.get_volume(name))
            raise LaunchRejected(
                428,
                f"Deleting '{name}' permanently destroys the whole "
                f"{disk['size_gb']} GiB disk in {disk['zone']}. There is no "
                f"undo and no rescue, and Manifold cannot read a detached "
                f"disk. {known or 'What is on it is not known.'} To proceed, "
                f"repeat the exact volume name in confirm_name.")
        try:
            await provider.delete_volume(name, zone=disk["zone"])
        except ProviderUnavailable as exc:
            raise LaunchRejected(503, str(exc), reason_code="provider") from exc
        except ProviderError as exc:
            # The disk is still there and still billing; an unhandled 500
            # would have said nothing about which.
            raise LaunchRejected(502, str(exc), reason_code="provider") from exc
        self.db.delete_volume(name)
        self.db.forget_saved_copies(name)
        self.db.record_audit(
            caller, "volume_deleted",
            f"{name}: {disk['size_gb']} GiB in {disk['zone']} destroyed")
        return {"deleted": name, "zone": disk["zone"],
                "size_gb": int(disk["size_gb"])}

    # -- clusters (Phase 118) -------------------------------------------------------

    def _cluster_mesh_mode(self, node_count: int,
                           mesh_mode: str | None) -> str | None:
        """The SHAPE checks of a cluster request, before any I/O; returns
        the mesh mode the cluster will record (None for one node).

        Pure: no provider, no catalog, no row. A request that cannot be a
        cluster costs nothing to refuse. Multi-node refusals carry the
        reason code multi_node_unsupported, as the one-machine refusal
        before Phase 118 did, so a client that branched on it still knows
        what it is looking at.
        """
        if (isinstance(node_count, bool) or not isinstance(node_count, int)
                or node_count < 1):
            raise LaunchRejected(
                400,
                f"node_count must be a whole number of at least 1, not "
                f"{node_count!r}.")
        max_nodes = self.settings.clusters.max_nodes
        if node_count > max_nodes:
            if max_nodes == 1:
                detail = (
                    f"Multi-node GPU clusters are switched off: requested "
                    f"node_count={node_count}, and clusters.max_nodes in "
                    f"config.yaml is 1. Launch one machine (node_count=1), "
                    f"or raise clusters.max_nodes.")
            else:
                detail = (
                    f"A cluster may have at most {max_nodes} nodes "
                    f"(clusters.max_nodes in config.yaml); requested "
                    f"node_count={node_count}.")
            raise LaunchRejected(400, detail,
                                 reason_code="multi_node_unsupported")
        if mesh_mode and mesh_mode not in CLUSTER_MESH_MODES:
            raise LaunchRejected(
                400,
                f"Unknown mesh_mode {mesh_mode!r}. A multi-node cluster's "
                f"nodes reach each other over one of: "
                f"{', '.join(CLUSTER_MESH_MODES)}.",
                reason_code="multi_node_unsupported")
        if node_count == 1:
            # One machine has no mesh, so it records none, whichever valid
            # mode was asked (an unknown one was refused just above, on any
            # node count): a mesh_mode on it would describe a network that
            # does not exist.
            return None
        configured = self.settings.clusters.mesh_mode
        if not mesh_mode and configured and \
                configured not in CLUSTER_MESH_MODES:
            raise LaunchRejected(
                400,
                f"clusters.mesh_mode in config.yaml is {configured!r}, "
                f"which is not one of {', '.join(CLUSTER_MESH_MODES)}. "
                f"Fix it, or name a mesh_mode on the request.",
                reason_code="multi_node_unsupported")
        mode = mesh_mode or configured or (
            "tailscale" if self.settings.tailscale_authkey else "wireguard")
        if mode == "tailscale" and not self.settings.tailscale_authkey:
            raise LaunchRejected(
                400,
                "mesh_mode 'tailscale' needs TAILSCALE_AUTHKEY in .env, and "
                "it is not set. Add one, or use mesh_mode 'wireguard'.",
                reason_code="multi_node_unsupported")
        if mode == "wireguard":
            # The port goes into every node's boot firewall and the range
            # into every node's routes: a bad value is refused now, naming
            # its key, not found out after N machines are billing.
            try:
                cluster_firewall.validate_port(
                    self.settings.clusters.wireguard_port)
            except ValueError:
                raise LaunchRejected(
                    400,
                    f"clusters.wireguard_port in config.yaml is "
                    f"{self.settings.clusters.wireguard_port!r}; it must be "
                    f"a UDP port from 1 to 65535 other than 22.",
                    reason_code="multi_node_unsupported") from None
            try:
                cluster_mesh.validate_mesh_supernet(
                    self.settings.clusters.wireguard_supernet)
            except cluster_mesh.MeshError as exc:
                raise LaunchRejected(
                    400, f"clusters.wireguard_supernet in config.yaml: "
                         f"{exc}.",
                    reason_code="multi_node_unsupported") from None
        return mode

    def _mesh_port(self, mesh_mode: str | None) -> int | None:
        """The UDP port a cluster's mesh needs from the public network,
        recorded on the cluster at launch: the boot firewall admits exactly
        this port, so a later config edit never splits the two."""
        if not mesh_mode:
            return None
        return cluster_firewall.mesh_port_for(
            mesh_mode, self.settings.clusters.wireguard_port)

    async def launch_cluster(
        self,
        *,
        instance_type: str,
        region: str,
        filesystem: str,
        node_count: int,
        connection_mode: str | None = None,
        ssh_key_name: str | None = None,
        name: str = "",
        provider: str | None = None,
        created_by: str | None = None,
        mesh_mode: str | None = None,
    ) -> dict:
        """Launch a cluster of `node_count` identical GPU machines.

        Every node is the same instance type on the same provider in the
        same region (no fallback types: a fallback would change both the
        GPU count the cluster was planned around and the price the guard
        approved). The whole cluster is ADMITTED ONCE: one capacity guard
        for node_count machines, the policy for the instance type, every
        validation request_launch does. Then, with no await in between,
        the cluster row, every node's launch row and every node row are
        written in one transaction and the node launches start. So a guard
        refusal leaves no row, and a launch running concurrently can never
        be admitted between node 0 and node 1: there is no such moment.

        What this does NOT do (Phase 118 foundations): connect the nodes.
        A cluster of more than one node records the mesh it will get
        (mesh_mode) and waits in mesh_state 'pending'; the mesh stage
        configures it. The reconcile sweep (sweep_cluster) derives the
        cluster's status from its nodes from here on.
        """
        mesh = self._cluster_mesh_mode(node_count, mesh_mode)
        # Resolved before the volume rule below, which depends on it; the
        # admission resolves it again (a resolved name resolves to itself).
        provider = self.resolve_provider(provider, instance_type)
        if node_count > 1 and provider == "gcp" and filesystem:
            raise LaunchRejected(
                400,
                f"A GCP data volume cannot be shared by a {node_count}-node "
                f"cluster: a Persistent Disk attaches read-write to one "
                f"instance at a time. Launch the cluster without a "
                f"filesystem, or launch one node with "
                f"'{filesystem}'.",
                reason_code="multi_node_unsupported")
        if mesh == "wireguard" and provider == "shadeform":
            # Shadeform documents no networking between its instances, and
            # some clouds behind it reach a box only through port forwards,
            # so inbound UDP between nodes cannot be assumed or opened.
            raise LaunchRejected(
                400,
                "A WireGuard mesh is not offered on Shadeform: it documents "
                "no networking between instances, so the nodes' UDP port "
                "cannot be assumed reachable. Use mesh_mode 'tailscale' "
                "(needs TAILSCALE_AUTHKEY), or another provider.",
                reason_code="multi_node_unsupported")
        label = ("cluster" if node_count == 1
                 else f"{node_count}-node cluster")
        admission = await self._admit_launch(
            instance_type=instance_type, region=region,
            filesystem=filesystem, connection_mode=connection_mode,
            ssh_key_name=ssh_key_name, provider=provider,
            created_by=created_by, allow_fallback_types=False,
            added_count=node_count, policy_label=label)
        # NO await from here to the return: see the docstring.
        return self._commit_cluster(admission, node_count=node_count,
                                    name=name, mesh_mode=mesh)

    def _commit_cluster(self, admission: LaunchAdmission, *,
                        node_count: int, name: str,
                        mesh_mode: str | None) -> dict:
        """Write an admitted cluster in one transaction and start its node
        launches. Synchronous on purpose, like _commit_launch."""
        cluster_id = uuid.uuid4().hex[:12]
        cluster_name = name or (f"workspace-{cluster_id}" if node_count == 1
                                else f"cluster-{cluster_id}")
        mesh_state = "pending" if mesh_mode else None
        mesh_port = self._mesh_port(mesh_mode)
        nodes, plans = [], []
        for rank in range(node_count):
            launch_id = uuid.uuid4().hex[:12]
            hostname = cluster_hostname(cluster_id, rank)
            nodes.append({
                "launch": {**self._launch_row(admission, launch_id),
                           "name": name if node_count == 1 else
                           f"{cluster_name} ({rank + 1} of {node_count})"},
                "role": "head" if rank == 0 else "worker",
                "node_index": rank,
                "hostname": hostname,
                "mesh_state": mesh_state,
            })
            # Built BEFORE the transaction, so the only thing left after
            # the rows exist is starting the tasks, which cannot fail. The
            # machine is created under the node's hostname: unique per
            # node, which is also what lets the reconcile sweep bind a
            # create whose answer was lost to the right node.
            plan = self._plan_for(admission, launch_id, hostname)
            plan.mesh_mode, plan.mesh_port = mesh_mode, mesh_port
            plans.append(plan)
        self.db.create_cluster_with_nodes(
            cluster={
                "id": cluster_id, "name": cluster_name,
                "gpu_type": admission.instance_type,
                "region": admission.region,
                "filesystem": admission.filesystem,
                "node_count": node_count,
                "head_instance_id": nodes[0]["launch"]["launch_id"],
                "provider": admission.provider,
                "created_by": admission.created_by,
                "connection_mode": admission.connection_mode,
                "mesh_mode": mesh_mode, "mesh_state": mesh_state,
                "mesh_port": mesh_port,
            },
            nodes=nodes)
        for plan in plans:
            self._launch_tasks[plan.launch_id] = asyncio.create_task(
                self._run_launch(plan))
        self._note_capacity_warnings(
            admission.capacity_warnings, admission.created_by,
            f"cluster {cluster_id}")
        self.db.record_audit(
            admission.created_by or "backend", "cluster_launch",
            f"Launched {node_count}-node cluster {cluster_id} "
            f"({node_count}x {admission.instance_type} in "
            f"{admission.region} on {admission.provider}"
            + (f", mesh {mesh_mode}" if mesh_mode else "") + ")")
        cluster = self.db.get_cluster(cluster_id) or {}
        if admission.capacity_warnings and cluster:
            cluster["cross_provider_warning"] = "; ".join(
                admission.capacity_warnings)
        return cluster

    def _cluster_owner(self, cluster: dict) -> str:
        """Who launched a cluster: its own column, or (a cluster from
        before Phase 118) the launch rows of its nodes, when they agree.
        "" when nobody is recorded, which the ownership guard reads as
        unattributed, exactly as terminate() does."""
        if cluster.get("created_by"):
            return cluster["created_by"]
        owners = {(self.db.get_launch(n["instance_id"]) or {}).get(
                      "created_by") or "" for n in cluster.get("nodes", [])}
        owners.discard("")
        return owners.pop() if len(owners) == 1 else ""

    async def terminate_cluster(self, cluster_id: str, *,
                                force: bool = False,
                                caller: str | None = None,
                                confirm_owner: str = "",
                                lose_home_files: bool | None = None,
                                reason: str = "",
                                withdraw_if_all_blocked: bool = False) -> dict:
        """Take a whole cluster down, saving before destroying, node by
        node and all nodes at once.

        Every node goes through terminate(force=force): with force=False
        its scratch is rescued first and a node whose files cannot be
        saved is left running and reported as blocked, with those files.
        The other nodes still go down. The cluster is terminated only when
        every node is, so a blocked node is never lost track of: run this
        again after saving its files (or with force=true) and the nodes
        already gone are reported as such and not touched again.

        `caller` opts into the ownership guard, like terminate(): the
        cluster's owner is checked ONCE, before any node is touched, so a
        refusal cancels nothing. The idle sweep passes no caller.

        `lose_home_files` is terminate()'s. With False, files in the home
        folder of any node refuse the whole request the same way: asked once,
        before the mesh is stopped or a node is touched.

        A node whose create call is in flight has its launch task
        cancelled. If its create had not been sent, the launch is closed
        as terminated. If it had, whether a machine was started is
        unknown, so it is recorded as an unconfirmed create (Phase 117):
        the reconcile sweep looks for a machine under the node's name and
        binds it to the launch if one appears, and the cluster stays open
        until that is settled.

        `withdraw_if_all_blocked` is for the backend's own idle and
        ceiling teardowns. When every node was left running to protect its
        files (all blocked: this call destroyed nothing) and this call is
        the one that asked for the teardown, the request is taken back, as
        a single box's blocked idle termination leaves nothing behind but
        its audit row and notification. Otherwise a one-node workspace
        would say "teardown requested and not finished; run the teardown
        again" for good while its user works on it, inviting an agent to
        finish a teardown nobody wants (review round seven). The sweep
        retries on its own backoff once the box is idle again. A teardown
        a person or agent asked for is never withdrawn.

        Returns {cluster_id, terminated, status, reports}: one report per
        node with its rank, launch id, instance id (None before its create
        answered) and an outcome: terminated | already_terminated |
        not_running | blocked | refused | create_unconfirmed | error.
        `terminated` and `error` keep the keys clients read before.
        """
        cluster = self.db.get_cluster(cluster_id)
        if not cluster:
            raise LaunchRejected(404, f"GPU workspace {cluster_id} not found")
        actor = caller or "backend"
        if caller is not None:
            owner = self._cluster_owner(cluster)
            if owner and owner != caller and confirm_owner != owner:
                self.db.record_audit(
                    caller, "terminate_refused",
                    f"cluster {cluster_id}: launched by {owner}, not "
                    f"{caller}; refused (pass confirm_owner to override)")
                raise TerminationRefused(cluster_id, owner, None, caller,
                                         kind="Cluster")
        if lose_home_files is False and not force:
            home = await self._look_in_cluster_homes(cluster)
            if home["count"]:
                self.db.record_audit(
                    actor, "terminate_home_files",
                    f"cluster {cluster_id}: not terminated, {describe_home(home)}")
                raise HomeFilesAtRisk(cluster_id, home, kind="Cluster")
            lose_home_files = True      # that was the question, for every node
        asked_before = cluster.get("teardown_requested_at")
        self.db.request_cluster_teardown(cluster_id, actor)
        # The mesh stage stops first and forgets the cluster's keys; it
        # never runs again for a cluster whose teardown was asked for.
        await self._stop_mesh(cluster_id)
        nodes = cluster.get("nodes", [])
        reports = list(await asyncio.gather(*(
            self._terminate_cluster_node(
                cluster_id, node, force=force, caller=caller,
                confirm_owner=confirm_owner, lose_home_files=lose_home_files,
                reason=reason)
            for node in nodes)))
        if (withdraw_if_all_blocked and not asked_before and reports
                and all(r["outcome"] == "blocked" for r in reports)):
            stamp = (self.db.get_cluster(cluster_id) or {}).get(
                "teardown_requested_at")
            if stamp and self.db.withdraw_cluster_teardown(cluster_id, stamp):
                self.db.record_audit(
                    actor, "terminate_cluster_withdrawn",
                    f"cluster {cluster_id}: every node was left running to "
                    f"protect its files and nothing was destroyed, so this "
                    f"teardown request is withdrawn ({reason or 'no reason'})")
        status = self.sweep_cluster_now(cluster_id)
        done = status == "terminated"
        if done:
            self.db.record_audit(
                actor, "terminate_cluster",
                f"cluster {cluster_id}: all {counted(len(nodes), 'node')} terminated")
        else:
            left = [f"n{r['node_rank']} {r['outcome']}" for r in reports
                    if r["outcome"] not in CLUSTER_NODE_GONE_OUTCOMES]
            self.db.record_audit(
                actor, "terminate_cluster_incomplete",
                f"cluster {cluster_id}: not every node is down ("
                + ", ".join(left) + "); the cluster stays open and its "
                "remaining nodes stay tracked")
        return {"cluster_id": cluster_id, "terminated": done,
                "status": status, "reports": reports}

    async def _terminate_cluster_node(self, cluster_id: str, node: dict, *,
                                      force: bool, caller: str | None,
                                      confirm_owner: str,
                                      lose_home_files: bool | None,
                                      reason: str) -> dict:
        """Take one node down; never raises (the report says what
        happened). See terminate_cluster for the outcomes."""
        launch_id = node.get("instance_id")
        rank = node.get("node_index")
        report: dict = {"node_rank": rank, "role": node.get("role"),
                        "launch_id": launch_id,
                        "hostname": node.get("hostname")}

        def done(outcome: str, terminated: bool, instance_id=None,
                 **extra) -> dict:
            return {**report, "instance_id": instance_id,
                    "outcome": outcome, "terminated": terminated, **extra}

        launch: dict | None = None
        try:
            launch = self.db.get_launch(launch_id) if launch_id else None
            if launch is None:
                return done("error", False,
                            error="no launch row is recorded for this node, "
                                  "so Manifold cannot tell which machine it "
                                  "is; check the provider's console")
            if launch["status"] == "terminated":
                return done("already_terminated", True,
                            launch.get("lambda_instance_id"))
            task = self._launch_tasks.get(launch_id)
            if task is not None and not task.done():
                # Stop the node's launch pipeline FIRST. Before its create
                # answered, the task would otherwise go on to create a
                # billed machine whose row already says terminated; after,
                # it is only waiting for the box to boot or provision, and
                # left running it would write 'failed' over the
                # 'terminated' this teardown is about to record.
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            # The task may have won the race and created the machine just
            # before the cancel landed: re-read.
            launch = self.db.get_launch(launch_id) or launch
            instance_id = launch.get("lambda_instance_id")
            if not instance_id:
                return self._close_uncreated_node(launch, done)
            if launch["status"] == "failed" and (
                    launch.get("terminated_at") or launch.get("resolved_at")):
                # Seen to stop, or concluded gone by the reconcile sweep.
                return done("not_running", True, instance_id,
                            detail=launch.get("error") or "")
            node_reason = reason or (f"cluster {cluster_id} teardown "
                                     f"requested by {caller or 'backend'}")
            try:
                res = await self.terminate(
                    instance_id, force=force, caller=caller,
                    confirm_owner=confirm_owner,
                    lose_home_files=lose_home_files, reason=node_reason)
            except TerminationBlocked as exc:
                return done("blocked", False, instance_id,
                            error=str(exc), unpersisted_files=exc.files,
                            rescue=exc.report)
            except TerminationRefused as exc:
                return done("refused", False, instance_id, error=str(exc),
                            owner=exc.owner)
            return done("terminated", True, instance_id,
                        rescue=res.get("rescue"), home_files=res.get("home_files"))
        except Exception as exc:   # noqa: BLE001 - one node's failure is
            # that node's report, never the end of the others' teardown.
            logger.exception("cluster %s: terminating node %s failed",
                             cluster_id, rank)
            return done("error", False,
                        (launch or {}).get("lambda_instance_id"),
                        error=f"{type(exc).__name__}: {exc}")

    def _close_uncreated_node(self, launch: dict, done) -> dict:
        """A node with no instance id after its launch task was stopped."""
        launch_id = launch["id"]
        status = launch["status"]
        stamp = launch.get("create_unconfirmed_at")
        if status in CREATE_IN_FLIGHT_STATUSES:
            if stamp:
                # The task was cancelled with a create call in flight: the
                # cloud may have started a machine. Not "terminated" (that
                # row is never settled, and the machine would be adopted as
                # launched outside Manifold, keep-alive on): an unconfirmed
                # create, which the reconcile sweep settles.
                self._record_unconfirmed_create(
                    launch_id, launch.get("provider") or "lambda",
                    launch.get("create_unconfirmed_name") or "",
                    "The cluster was torn down while this node's create "
                    "call was in flight", sent_at=stamp)
                return done(
                    "create_unconfirmed", False,
                    error=("its create call was in flight when the teardown "
                           "cancelled it, so whether a machine was started "
                           "is unknown; Manifold looks for one named "
                           f"'{launch.get('create_unconfirmed_name')}' and "
                           "takes it on as this node's if it appears. Run "
                           "the teardown again once it is settled."))
            # Cancelled between attempts: no create was in flight, so
            # nothing was started and nothing will be.
            self.db.update_launch(launch_id, status="terminated",
                                  terminated_at=utcnow())
            return done("terminated", True,
                        detail="cancelled before any machine was created")
        if status == "failed" and stamp and not launch.get("resolved_at"):
            return done(
                "create_unconfirmed", False,
                error=(launch.get("error") or "a create whose outcome is "
                       "unknown")
                + " Run the teardown again once the reconcile sweep has "
                  "settled it.")
        # Failed with no machine (refused, out of capacity, or an
        # unconfirmed create the sweep settled as nothing started).
        return done("not_running", True,
                    detail=launch.get("error") or "no machine was created")

    async def stop_launch(self, launch_id: str, *, actor: str = "backend") -> str | None:
        """Ask for no machine any more for this launch. Returns the id of the
        one it has already, which the caller ends with terminate(); None when
        there is none.

        A request that the cloud is answering right now is waited for and not
        cut off: then nobody would know whether a machine was started (see
        _record_unconfirmed_create). No await between reading the row and
        closing it, so no request can go out in between."""
        for _ in range(int(STOP_LAUNCH_SECONDS / 0.1)):
            launch = self.db.get_launch(launch_id) or {}
            if launch.get("lambda_instance_id"):
                return launch["lambda_instance_id"]
            if launch.get("status") not in CREATE_IN_FLIGHT_STATUSES:
                return None             # it failed, or was stopped before
            if not launch.get("create_unconfirmed_at"):
                self.db.update_launch(launch_id, status="terminated",
                                      terminated_at=utcnow())
                task = self._launch_tasks.get(launch_id)
                if task is not None:
                    task.cancel()
                self.db.record_audit(
                    actor, "launch_stopped",
                    f"launch {launch_id}: stopped before a machine was started")
                return None
            await asyncio.sleep(0.1)
        raise LaunchRejected(
            409, "the cloud has not answered yet whether it started the machine, "
                 "so nothing was cancelled. Cancel again in a minute.")

    async def cancel_launch(self, launch_id: str, *, caller: str | None = None,
                            confirm_owner: str = "") -> dict:
        """Give up a launch that has no machine yet (Phase 247). One that has
        its machine is refused: terminate() ends that, and saves its files."""
        launch = self.db.get_launch(launch_id)
        if launch is None:
            raise LaunchRejected(404, f"launch {launch_id} not found")
        node = self.db.cluster_node_for_launch(launch_id)
        if node is not None:
            raise LaunchRejected(
                409, f"launch {launch_id} is a node of GPU workspace "
                     f"{node['cluster_id']}; terminate the workspace instead")
        owner = launch.get("created_by") or ""
        if caller is not None and owner and owner != caller and confirm_owner != owner:
            self.db.record_audit(
                caller, "terminate_refused",
                f"launch {launch_id}: launched by {owner}, not {caller}; "
                f"refused (pass confirm_owner to override)")
            raise TerminationRefused(launch_id, owner, launch.get("purpose"),
                                     caller, kind="Launch")
        if launch["status"] in CREATE_IN_FLIGHT_STATUSES:
            await self.stop_launch(launch_id, actor=caller or "backend")
            launch = self.db.get_launch(launch_id) or launch
            if launch["status"] == "terminated":
                return {"cancelled": launch_id}
        if launch["status"] in ("booting", "active"):
            raise LaunchRejected(
                409, f"the machine {launch['lambda_instance_id']} was started "
                     f"already; terminate that instead")
        raise LaunchRejected(409, f"the launch is over already ({launch['status']})")

    def sweep_cluster_now(self, cluster_id: str) -> str | None:
        """Derive and write a cluster's status from its nodes, right now.

        Synchronous and DB-only: reads the cluster, its nodes and their
        launch rows, writes what derive_cluster_state concludes, returns
        the cluster status (None when the cluster is gone). The reconcile
        sweep calls it on every telemetry tick; terminate_cluster calls it
        once at the end, so its answer and the cluster row agree.
        """
        cluster = self.db.get_cluster(cluster_id)
        if cluster is None:
            return None
        launches = {n["instance_id"]: self.db.get_launch(n["instance_id"])
                    for n in cluster.get("nodes", [])}
        state = derive_cluster_state(cluster, launches)
        for node in cluster.get("nodes", []):
            want = state["nodes"].get(node["instance_id"])
            if not want:
                continue
            changes = {k: v for k, v in want.items()
                       if node.get(k) != v}
            if changes:
                self.db.update_cluster_node(cluster_id, node["instance_id"],
                                            **changes)
        changes = {k: v for k, v in state["cluster"].items()
                   if cluster.get(k) != v}
        if changes.get("status") == "terminated":
            changes["terminated_at"] = utcnow()
        elif "status" in changes and cluster.get("terminated_at"):
            changes["terminated_at"] = None     # its machines are back
        if changes:
            self.db.update_cluster(cluster_id, **changes)
            if "status" in changes:
                self.db.record_audit(
                    "backend", "cluster_status",
                    f"cluster {cluster_id}: {cluster.get('status')} -> "
                    f"{changes['status']}"
                    + (f" ({state['cluster'].get('status_detail')})"
                       if state["cluster"].get("status_detail") else ""))
        return state["cluster"]["status"]

    async def sweep_cluster(self, cluster_id: str) -> None:
        """One sweep per cluster at a time: the status, then the mesh.

        Serialized like sweep_provisioning: a second caller for the same
        cluster skips rather than queues, because whatever the first one
        decides is written to the rows and the next tick asks again.

        After the status, the mesh stage (Phase 118, stage 2a): once every
        node of a multi-node cluster is up and connected, its mesh_state
        goes to 'configuring' HERE, synchronously, before anything is
        awaited, and the bring-up and check run as their own task (one per
        cluster) so a slow node never holds up the telemetry tick. Last,
        a staged WireGuard config whose removal could not be confirmed
        (the link dropped) is removed now that the node answers again.
        """
        if cluster_id in self._cluster_sweeps:
            return
        self._cluster_sweeps.add(cluster_id)
        try:
            self.sweep_cluster_now(cluster_id)
            self._mesh_tick(cluster_id)
            await self._clean_staged(cluster_id)
        finally:
            self._cluster_sweeps.discard(cluster_id)

    # -- the mesh stage (Phase 118, stage 2a) ------------------------------------
    #
    # What it does, per cluster of more than one node, once every node's
    # launch is active and its managed connection is up:
    #
    # wireguard  read each node's routes; take a /24 that no other cluster
    #            holds and that meets nothing on any node; make the keys IN
    #            MEMORY; render each node's config; on each node: fill the
    #            host firewall's member set, deliver the config (0600 O_EXCL
    #            under /tmp, `sudo install` root-only into /etc/wireguard,
    #            staged copy removed in a finally a cancel cannot skip), and
    #            start wg-quick@wg-manifold through systemd.
    # tailscale  read each node's `tailscale ip -4` (never an assumed DNS
    #            name), refuse anything outside 100.64.0.0/10, fill the
    #            member set with those addresses.
    #
    # Then the check: every ordered pair proven over the mesh, each node's
    # firewall read back and judged, its listeners and fabric read, its
    # NCCL interface recorded. Ready only when all of that holds. Until
    # then 'configuring' with the latest reasons; after
    # clusters.mesh_timeout_seconds, 'degraded'. A degraded mesh keeps
    # being checked (an owner who opens the UDP port later gets 'ready').
    # The mesh stage never terminates anything.

    def mesh_task(self, cluster_id: str) -> asyncio.Task | None:
        """The mesh check running (or last run) for a cluster, if any."""
        return self._mesh_tasks.get(cluster_id)

    @staticmethod
    def _mesh_applies(cluster: dict | None) -> bool:
        return bool(cluster and cluster.get("mesh_mode")
                    and (cluster.get("node_count") or 0) > 1
                    and not cluster.get("teardown_requested_at")
                    and cluster.get("status") not in ("terminated", "failed"))

    def _mesh_timed_out(self, cluster: dict) -> bool:
        started = cluster.get("mesh_started_at")
        if not started:
            return False
        elapsed = _interval_seconds(started, utcnow())
        return (elapsed is not None
                and elapsed >= self.settings.clusters.mesh_timeout_seconds)

    def _mesh_members(self, cluster: dict) -> list[dict]:
        """Each node, rank order, with what the mesh stage needs: its
        launch, cloud instance id, public address and live connection."""
        out = []
        for node in sorted(cluster.get("nodes", []),
                           key=lambda n: n.get("node_index") or 0):
            iid = node.get("lambda_instance_id")
            out.append({
                "rank": node.get("node_index"),
                "launch_id": node.get("instance_id"),
                "instance_id": iid,
                "public_ip": node.get("ip"),
                "launch_status": node.get("launch_status"),
                "conn": self.connections.get(iid) if iid else None,
            })
        return out

    @staticmethod
    def _connected(conn) -> bool:
        return conn is not None and \
            getattr(conn, "state", None) == ConnectionState.CONNECTED

    def _mesh_tick(self, cluster_id: str) -> None:
        """Decide, without awaiting, whether a mesh check starts now."""
        cluster = self.db.get_cluster(cluster_id)
        if not self._mesh_applies(cluster):
            if cluster is not None and (
                    cluster.get("teardown_requested_at")
                    or cluster.get("status") in ("terminated", "failed")):
                self._mesh_runtime.pop(cluster_id, None)
            return
        state = cluster.get("mesh_state")
        if state == "ready":
            return
        task = self._mesh_tasks.get(cluster_id)
        if task is not None and not task.done():
            return
        members = self._mesh_members(cluster)
        if not members or any(m["launch_status"] != "active"
                              for m in members):
            # Still booting or provisioning, or a node failed: the status
            # derivation already says which and why.
            return
        unconnected = [m["rank"] for m in members
                       if not self._connected(m["conn"])]
        if state in (None, "pending"):
            if unconnected:
                return
            self.db.update_cluster(cluster_id, mesh_state="configuring",
                                   mesh_started_at=utcnow(), mesh_error=None)
            for m in members:
                self.db.update_cluster_node(cluster_id, m["launch_id"],
                                            mesh_state="configuring",
                                            mesh_error=None)
            self.db.record_audit(
                "backend", "cluster_mesh",
                f"cluster {cluster_id}: every node is up; bringing up the "
                f"{cluster['mesh_mode']} mesh")
            self.sweep_cluster_now(cluster_id)
        elif unconnected:
            if state == "configuring" and self._mesh_timed_out(cluster):
                self._set_mesh_state(
                    cluster, "degraded",
                    "the mesh could not be checked: "
                    + ", ".join(f"rank {r}" for r in unconnected)
                    + " not connected over SSH")
            return
        runtime = self._mesh_runtime.get(cluster_id)
        if runtime is not None and \
                asyncio.get_running_loop().time() < runtime.next_attempt:
            return
        self._mesh_tasks[cluster_id] = asyncio.create_task(
            self._run_mesh(cluster_id))

    def _set_mesh_state(self, cluster: dict, state: str,
                        error: str | None) -> None:
        cluster_id = cluster["id"]
        prev = cluster.get("mesh_state")
        self.db.update_cluster(cluster_id, mesh_state=state, mesh_error=error)
        for node in cluster.get("nodes", []):
            if node.get("mesh_state") != "ready":
                self.db.update_cluster_node(cluster_id, node["instance_id"],
                                            mesh_state=state)
        if prev != state:
            self.db.record_audit(
                "backend", "cluster_mesh",
                f"cluster {cluster_id}: mesh {prev or 'pending'} -> {state}"
                + (f" ({error[:300]})" if error else ""))
        self.sweep_cluster_now(cluster_id)

    async def _stop_mesh(self, cluster_id: str) -> None:
        """Stop a cluster's mesh check (a teardown) and forget its keys.
        The check's staged-file cleanup still runs: it is shielded."""
        task = self._mesh_tasks.pop(cluster_id, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._mesh_runtime.pop(cluster_id, None)

    def _staged_set(self, instance_id: str | None) -> set[str]:
        return self._mesh_staged.setdefault(instance_id or "", set())

    async def _clean_staged(self, cluster_id: str) -> None:
        """Remove staged configs a dropped link left behind, now that the
        node answers (never while a check for the cluster is running: that
        check owns its staged file)."""
        task = self._mesh_tasks.get(cluster_id)
        if task is not None and not task.done():
            return
        cluster = self.db.get_cluster(cluster_id)
        for m in self._mesh_members(cluster or {}):
            pending = self._mesh_staged.get(m["instance_id"] or "")
            if not pending or not self._connected(m["conn"]):
                continue
            for path in sorted(pending):
                await mesh_stage.remove_staged(m["conn"], path, pending)

    async def _run_mesh(self, cluster_id: str) -> None:
        """One bring-up-and-check pass for a cluster (its own task)."""
        loop = asyncio.get_running_loop()
        retry = self.settings.clusters.mesh_retry_seconds
        runtime = self._mesh_runtime.setdefault(cluster_id, _MeshRuntime())
        runtime.next_attempt = loop.time() + retry
        outcome: _MeshOutcome | None = None
        try:
            cluster = self.db.get_cluster(cluster_id)
            if not self._mesh_applies(cluster):
                return
            members = self._mesh_members(cluster)
            if cluster["mesh_mode"] == "wireguard":
                outcome = await self._mesh_wireguard(cluster, members,
                                                     runtime)
            else:
                outcome = await self._mesh_tailscale(cluster, members,
                                                     runtime)
        except asyncio.CancelledError:
            raise
        except Exception as exc:   # noqa: BLE001 - recorded, never fatal
            # The type only: nothing in this stage puts a key in an
            # exception, and nothing here quotes one either.
            logger.exception("mesh stage failed for cluster %s", cluster_id)
            outcome = _MeshOutcome(False, [
                f"the mesh stage hit an internal error "
                f"({type(exc).__name__}); it will try again"])
        finally:
            # The interval counts from the end of this pass.
            runtime.next_attempt = loop.time() + retry
        if outcome is not None:
            self._record_mesh(cluster_id, outcome)

    @staticmethod
    def _unchecked_nodes(members: list[dict], reasons_by_rank: dict,
                         mesh_ips: dict | None = None) -> dict[int, dict]:
        """Node entries for a pass that stopped before the check."""
        out = {}
        for m in members:
            rank = m["rank"]
            out[rank] = {
                "rank": rank, "ok": False,
                "mesh_ip": (mesh_ips or {}).get(rank),
                "reasons": reasons_by_rank.get(rank) or [
                    "not checked: the mesh is not up on every node yet"],
                "nccl_interface": None, "nccl_socket_ifname": None,
                "gloo_socket_ifname": None, "rdma_state": None,
                "nccl_would_use_rdma": None, "fabric": None,
                "firewall": None, "listeners": None,
            }
        return out

    def _choose_mesh_cidr(self, cluster: dict,
                          reads: dict[int, tuple]) -> tuple[str | None,
                                                            list[str]]:
        """A /24 no other live cluster holds and nothing on any node uses.

        The cluster's recorded block is kept when it is still clear (a
        re-run after a restart), so nodes are rewritten in place. Each
        candidate is checked against every node's own `ip -j route` and
        `ip -j addr`; whatever meets it is avoided and the next one tried.
        A node whose routes cannot be read stops the choice: an unread
        route might be exactly the one the mesh would hijack.
        """
        supernet = self.settings.clusters.wireguard_supernet
        in_use = self.db.mesh_cidrs_in_use(exclude_cluster_id=cluster["id"])
        avoid: list[str] = []
        found_on: list[str] = []
        preferred = cluster.get("mesh_cidr")
        if preferred:
            try:
                block = cluster_mesh.validate_mesh_cidr(preferred,
                                                        supernet=supernet)
                if any(block.overlaps(ipaddress.ip_network(u, strict=False))
                       for u in in_use):
                    preferred = None
            except (cluster_mesh.MeshError, ValueError):
                preferred = None
        for _ in range(512):
            if preferred:
                candidate, preferred = preferred, None
            else:
                try:
                    candidate = cluster_mesh.allocate_mesh_cidr(
                        in_use, supernet=supernet, avoid=avoid)
                except cluster_mesh.MeshError as exc:
                    detail = (f" ({'; '.join(found_on[:6])})"
                              if found_on else "")
                    return None, [f"no mesh range could be allocated: "
                                  f"{exc}{detail}"]
            overlaps: list[str] = []
            for rank in sorted(reads):
                routes, addrs = reads[rank]
                report = cluster_mesh.check_mesh_overlap(
                    candidate, ip_route_json=routes, ip_addr_json=addrs)
                if report.state == "unknown":
                    return None, [f"rank {rank}: {report.reason}"]
                for item in report.overlaps:
                    overlaps.append(item.network)
                    found_on.append(
                        f"rank {rank} already uses {item.network}"
                        + (f" on {item.device}" if item.device else ""))
            if not overlaps:
                return candidate, []
            avoid.extend(overlaps + [candidate])
        return None, ["no mesh range could be allocated: every candidate "
                      "met a network already on a node"]

    async def _configure_wireguard(self, cluster: dict, members: list[dict],
                                   runtime: _MeshRuntime,
                                   port: int) -> dict[int, list[str]]:
        """Bring the WireGuard mesh up on every node. Returns reasons by
        rank (-1 for the cluster as a whole); empty when every node is
        configured."""
        cluster_id = cluster["id"]
        reasons: dict[int, list[str]] = {}
        endpoints: dict[int, str] = {}
        for m in members:
            try:
                ip = ipaddress.ip_address(m["public_ip"] or "")
            except ValueError:
                reasons.setdefault(m["rank"], []).append(
                    f"rank {m['rank']}: no public address is recorded for "
                    f"this node, so its peers have nothing to dial")
                continue
            endpoints[m["rank"]] = str(ip)
        if reasons:
            return reasons
        reads = dict(zip(
            [m["rank"] for m in members],
            await asyncio.gather(*(mesh_stage.read_routes(m["conn"])
                                   for m in members))))
        cidr, why = self._choose_mesh_cidr(cluster, reads)
        if cidr is None:
            return {-1: why}
        if cidr != cluster.get("mesh_cidr"):
            self.db.update_cluster(cluster_id, mesh_cidr=cidr)
        if runtime.mesh_cidr != cidr:
            runtime.configured_ranks = set()
        runtime.mesh_cidr = cidr
        ranks = [m["rank"] for m in members]
        if runtime.keys is None or list(runtime.keys.ranks) != sorted(ranks):
            runtime.keys = cluster_mesh.ClusterMeshKeys.generate(ranks)
            runtime.configured_ranks = set()
        mesh_ips = {r: cluster_mesh.mesh_address(cidr, r) for r in ranks}
        try:
            configs = cluster_mesh.render_cluster_configs(
                [cluster_mesh.MeshMember(
                    rank=r, mesh_ip=mesh_ips[r],
                    public_key=runtime.keys.public_key(r),
                    endpoint_host=endpoints[r], listen_port=port)
                 for r in ranks],
                runtime.keys, mesh_cidr=cidr)
        except cluster_mesh.MeshError as exc:
            # cluster_mesh never quotes a key in an error.
            return {-1: [f"the WireGuard configs could not be rendered: "
                         f"{exc}"]}
        node_tasks = [
            asyncio.create_task(
                mesh_stage.configure_wireguard_node(
                    m["conn"],
                    staged=mesh_stage.staged_path(cluster_id, m["rank"]),
                    config=configs[m["rank"]],
                    member_ips=list(mesh_ips.values()),
                    pending=self._staged_set(m["instance_id"]),
                )
            )
            for m in members
        ]
        try:
            results = await asyncio.gather(*node_tasks)
        except BaseException:
            for t in node_tasks:
                t.cancel()
            # Keep waiting (shielded) until every node finishes its staged-key
            # removal even if shutdown cancels this outer task repeatedly
            # (Python 3.14's gather aborts out of the wait on repeat cancels).
            pending_cleanup = [t for t in node_tasks if not t.done()]
            while pending_cleanup:
                try:
                    await asyncio.shield(
                        asyncio.gather(*pending_cleanup, return_exceptions=True)
                    )
                except asyncio.CancelledError:
                    pass
                pending_cleanup = [t for t in node_tasks if not t.done()]
            raise
        del configs
        for m, why in zip(members, results):
            if why:
                reasons.setdefault(m["rank"], []).append(
                    f"rank {m['rank']}: {why}")
            else:
                runtime.configured_ranks.add(m["rank"])
        runtime.configured = not reasons
        if runtime.configured:
            self.db.record_audit(
                "backend", "cluster_mesh",
                f"cluster {cluster_id}: WireGuard configured on "
                f"{counted(len(members), 'node')} (range {cidr}, UDP {port}); keys "
                f"made by the backend and held in memory only")
        return reasons

    async def _mesh_wireguard(self, cluster: dict, members: list[dict],
                              runtime: _MeshRuntime) -> _MeshOutcome:
        port = cluster.get("mesh_port") or \
            self.settings.clusters.wireguard_port
        await asyncio.gather(*(mesh_stage.remove_stale_staged(m["conn"])
                               for m in members))
        if not runtime.configured:
            reasons = await self._configure_wireguard(cluster, members,
                                                      runtime, port)
            if reasons:
                flat = [r for rank in sorted(reasons) for r in reasons[rank]]
                mesh_ips = ({r: cluster_mesh.mesh_address(runtime.mesh_cidr,
                                                          r)
                             for r in runtime.configured_ranks}
                            if runtime.mesh_cidr else {})
                return _MeshOutcome(False, flat, nodes=self._unchecked_nodes(
                    members, reasons, mesh_ips))
        ranks = [m["rank"] for m in members]
        mesh_ips = {r: cluster_mesh.mesh_address(runtime.mesh_cidr, r)
                    for r in ranks}
        observations = dict(zip(ranks, await asyncio.gather(*(
            mesh_stage.probe_node(
                m["conn"], mode="wireguard", rank=m["rank"],
                peer_ips=mesh_ips, own_mesh_ip=mesh_ips[m["rank"]],
                mesh_port=port, member_ips=list(mesh_ips.values()))
            for m in members))))
        verdict = cluster_mesh.verify_mesh_connectivity(
            mode="wireguard", expected_mesh_ips=mesh_ips,
            probes={r: o.probe for r, o in observations.items()},
            mesh_cidr=runtime.mesh_cidr,
            public_keys=runtime.keys.public_keys())
        return self._mesh_outcome(cluster, members, "wireguard", port,
                                  mesh_ips, observations, verdict)

    async def _mesh_tailscale(self, cluster: dict, members: list[dict],
                              runtime: _MeshRuntime) -> _MeshOutcome:
        port = cluster.get("mesh_port") or \
            cluster_firewall.TAILSCALE_UDP_PORT
        reports = await asyncio.gather(*(
            mesh_stage.read_tailnet_ip(m["conn"]) for m in members))
        reasons: dict[int, list[str]] = {}
        ips: dict[int, str] = {}
        for m, report in zip(members, reports):
            rank = m["rank"]
            if report.state != "known":
                reasons.setdefault(rank, []).append(
                    f"rank {rank}: its tailnet address could not be read "
                    f"(tailscale ip -4: {report.reason})")
                continue
            try:
                ips[rank] = cluster_mesh.require_mesh_ip(
                    report.ip, mode="tailscale",
                    reported_tailnet_ip=report.ip)
            except cluster_mesh.MeshAddressRefused as exc:
                reasons.setdefault(rank, []).append(f"rank {rank}: {exc}")
        if len(set(ips.values())) != len(ips):
            reasons.setdefault(-1, []).append(
                "two nodes reported the same tailnet address")
        if not reasons:
            fills = await asyncio.gather(*(
                mesh_stage.fill_member_set(m["conn"], list(ips.values()))
                for m in members))
            for m, why in zip(members, fills):
                if why:
                    reasons.setdefault(m["rank"], []).append(
                        f"rank {m['rank']}: {why}")
        if reasons:
            flat = [r for rank in sorted(reasons) for r in reasons[rank]]
            return _MeshOutcome(False, flat, nodes=self._unchecked_nodes(
                members, reasons, ips))
        runtime.configured = True
        observations = dict(zip(
            [m["rank"] for m in members], await asyncio.gather(*(
                mesh_stage.probe_node(
                    m["conn"], mode="tailscale", rank=m["rank"],
                    peer_ips=ips, own_mesh_ip=ips[m["rank"]],
                    mesh_port=port, member_ips=list(ips.values()),
                    tailnet_ip=report)
                for m, report in zip(members, reports)))))
        verdict = cluster_mesh.verify_mesh_connectivity(
            mode="tailscale", expected_mesh_ips=ips,
            probes={r: o.probe for r, o in observations.items()})
        return self._mesh_outcome(cluster, members, "tailscale", port, ips,
                                  observations, verdict)

    _CLOUD_FIREWALL_WHERE = {
        "lambda": ("Lambda's firewall admits only TCP 22 and ICMP by "
                   "default: add an inbound rule for UDP {port} from each "
                   "of these addresses (the Firewall page, or a firewall "
                   "ruleset)"),
        "gcp": ("GCP's default network drops inbound UDP from external "
                "addresses: add a VPC firewall rule admitting UDP {port} "
                "from these addresses to these instances"),
    }

    def _mesh_fix(self, mode: str, port: int, direction,
                  public: dict[int, str | None]) -> str | None:
        """What would let one direction through, when it is the cloud's
        firewall that the evidence points at. Manifold never edits it."""
        src, dst = direction.source_rank, direction.target_rank
        where = (f"to rank {dst} ({public.get(dst) or 'address unknown'}) "
                 f"from rank {src} ({public.get(src) or 'address unknown'})")
        if mode == "wireguard":
            # Only when the dump SAYS the handshake did not complete
            # (never, or stale). A recent handshake proves UDP already
            # crosses the cloud firewall both ways, so an unanswered ping
            # there has another cause (the host member set, a route), and
            # an unreadable dump proves nothing either way: neither is
            # blamed on the cloud firewall.
            no_tunnel = direction.state in ("unreachable", "unknown") and \
                any("no recent handshake" in r for r in direction.reasons)
            if no_tunnel:
                return (f"allow inbound UDP {port} {where} in the cloud "
                        f"provider's firewall; Manifold never edits cloud "
                        f"firewalls")
        elif direction.state == "relayed":
            return (f"for a direct path, allow inbound UDP {port} {where} in "
                    f"the cloud provider's firewall; Manifold never edits "
                    f"cloud firewalls")
        return None

    def _mesh_outcome(self, cluster: dict, members: list[dict], mode: str,
                      port: int, mesh_ips: dict[int, str],
                      observations: dict, verdict) -> _MeshOutcome:
        """The verdict, the firewall checks and the listener audits as one
        result: ready only when all three say so."""
        public = {m["rank"]: m["public_ip"] for m in members}
        pairs, fixes = [], []
        for d in verdict.directions:
            entry = {"source_rank": d.source_rank,
                     "target_rank": d.target_rank,
                     "target_ip": d.target_ip, "state": d.state,
                     "path": d.path, "reasons": list(d.reasons)}
            fix = self._mesh_fix(mode, port, d, public)
            if fix:
                entry["fix"] = fix
                fixes.append((d.source_rank, d.target_rank))
            pairs.append(entry)

        reasons: list[str] = []
        cloud_firewall = None
        if fixes:
            ranks = sorted({r for pair in fixes for r in pair})
            addresses = [public.get(r) or f"rank {r}: unknown" for r in ranks]
            provider = cluster.get("provider") or "lambda"
            where = self._CLOUD_FIREWALL_WHERE.get(
                provider, "open inbound UDP {port} between these addresses "
                          "in the provider's firewall").format(port=port)
            what = ("WireGuard handshakes did not complete" if mode ==
                    "wireguard" else "the tailnet path is relayed, not direct")
            instruction = (f"{what} between "
                           + ", ".join(f"rank {a}<->rank {b}"
                                       for a, b in fixes[:8])
                           + f". {where}: {', '.join(addresses)}. Manifold "
                             f"never edits cloud firewalls; the next check "
                             f"picks the change up.")
            cloud_firewall = {"udp_port": port, "provider": provider,
                              "node_public_ips": {str(r): public.get(r)
                                                  for r in ranks},
                              "pairs": [list(p) for p in fixes],
                              "instruction": instruction}
            reasons.append(instruction)
        reasons.extend(verdict.reasons)

        nodes: dict[int, dict] = {}
        all_firewalls_ok = all_listeners_read = True
        for nv in verdict.nodes:
            obs = observations.get(nv.rank)
            node_reasons = list(nv.reasons)
            firewall = obs.firewall if obs else None
            listeners = obs.listeners if obs else None
            if firewall is None or not firewall.ok:
                all_firewalls_ok = False
                for why in (firewall.reasons if firewall
                            else ("not checked",)):
                    node_reasons.append(f"rank {nv.rank}: host firewall: "
                                        f"{why}")
            if listeners is None or listeners.state != "ok":
                all_listeners_read = False
                node_reasons.append(
                    f"rank {nv.rank}: the listener audit could not be read"
                    f" ({listeners.reason if listeners else 'not run'})")
            reasons.extend(r for r in node_reasons if r not in nv.reasons)
            pair_reasons = [
                f"rank {d.source_rank} -> rank {d.target_rank}: {d.state}"
                for d in verdict.directions
                if d.state != "reachable"
                and nv.rank in (d.source_rank, d.target_rank)]
            fabric = obs.probe.fabric if obs else None
            nodes[nv.rank] = {
                "rank": nv.rank,
                "ok": not node_reasons and not pair_reasons,
                "mesh_ip": mesh_ips.get(nv.rank),
                "reasons": node_reasons + pair_reasons,
                # The bare interface name, only when it is up; the env
                # forms are what a template will set (NCCL's '=' is an
                # exact match, Gloo takes the plain name).
                "nccl_interface": nv.gloo_socket_ifname,
                "nccl_socket_ifname": nv.nccl_socket_ifname,
                "gloo_socket_ifname": nv.gloo_socket_ifname,
                "rdma_state": nv.rdma_state,
                "nccl_would_use_rdma": nv.nccl_would_use_rdma,
                "fabric": None if fabric is None else {
                    "mesh_interface": fabric.mesh_interface,
                    "mesh_interface_state": fabric.mesh_interface_state,
                    "rdma_state": fabric.rdma_state,
                    "fabric_ports": [
                        {"device": p.device, "port": p.port,
                         "link_layer": p.link_layer}
                        for p in fabric.fabric_ports],
                    "nccl_would_use_rdma": fabric.nccl_would_use_rdma,
                    "notes": list(fabric.notes)},
                "firewall": firewall.to_dict() if firewall else None,
                "listeners": cluster_firewall.listener_summary(
                    listeners, mesh_port=port),
            }
        ready = verdict.ready and all_firewalls_ok and all_listeners_read
        return _MeshOutcome(ready, [] if ready else reasons, nodes=nodes,
                            pairs=pairs, notes=list(verdict.notes),
                            cloud_firewall=cloud_firewall)

    @staticmethod
    def _mesh_summary(reasons: list[str], limit: int = 1500) -> str:
        text, shown = "", 0
        for reason in reasons:
            piece = reason if not text else f"; {reason}"
            if len(text) + len(piece) > limit:
                break
            text += piece
            shown += 1
        if shown < len(reasons):
            text += f" (and {len(reasons) - shown} more: see the mesh report)"
        return text or "the mesh is not proven"

    def _record_mesh(self, cluster_id: str, outcome: _MeshOutcome) -> None:
        """Write one check's result: the cluster's mesh state, each node's,
        and the report GET /clusters/{id}/mesh serves. No key material:
        nothing in an outcome carries any."""
        cluster = self.db.get_cluster(cluster_id)
        if not self._mesh_applies(cluster):
            return          # torn down while the check ran: say nothing
        prev = cluster.get("mesh_state")
        if outcome.ready:
            state = "ready"
        elif prev == "degraded" or self._mesh_timed_out(cluster):
            state = "degraded"
        else:
            state = "configuring"
        now = utcnow()
        error = None if outcome.ready else self._mesh_summary(outcome.reasons)
        report = {
            "checked_at": now, "mode": cluster.get("mesh_mode"),
            "state": state, "ready": outcome.ready,
            "reasons": outcome.reasons,
            "nodes": {str(rank): entry
                      for rank, entry in sorted(outcome.nodes.items())},
            "pairs": outcome.pairs, "notes": outcome.notes,
            "cloud_firewall": outcome.cloud_firewall,
        }
        self.db.update_cluster(cluster_id, mesh_state=state,
                               mesh_error=error, mesh_checked_at=now,
                               mesh_report=json.dumps(report))
        for node in cluster.get("nodes", []):
            entry = outcome.nodes.get(node.get("node_index"))
            if entry is None:
                self.db.update_cluster_node(cluster_id, node["instance_id"],
                                            mesh_state=state)
                continue
            self.db.update_cluster_node(
                cluster_id, node["instance_id"],
                mesh_state="ready" if entry["ok"] else state,
                mesh_error=(None if entry["ok"] else
                            self._mesh_summary(entry["reasons"], 1000)),
                mesh_ip=entry["mesh_ip"],
                nccl_interface=entry["nccl_interface"])
        if prev != state:
            self.db.record_audit(
                "backend", "cluster_mesh",
                f"cluster {cluster_id}: mesh {prev or 'pending'} -> {state}"
                + (f" ({error[:300]})" if error else ""))
        if outcome.ready:
            # Proven: the keys have done their job and are dropped. A later
            # re-run (none today) would make new ones, like a restart.
            self._mesh_runtime.pop(cluster_id, None)
        self.sweep_cluster_now(cluster_id)

    def cluster_mesh_status(self, cluster_id: str) -> dict | None:
        """GET /clusters/{id}/mesh: None when the cluster does not exist."""
        cluster = self.db.get_cluster(cluster_id)
        if cluster is None:
            return None
        return mesh_status_payload(
            cluster, self.db.get_cluster_mesh_report(cluster_id))

    # -- cluster groups (Phase 118, stage 2b) --------------------------------------
    #
    # A cluster group is one distributed run: one task per node of a
    # multi-node cluster, created together and dispatched together, on the
    # nodes of a cluster whose mesh is proven. The guards for it live here,
    # like every guard: which nodes a group may use (cluster_group_plan),
    # what each member's mesh parameters must be (guard_mesh_task, at
    # enqueue and again at dispatch), and whether a ready mesh is still
    # ready when a group is about to start (recheck_mesh).

    def cluster_group_plan(self, cluster_id: str, *,
                           new_group: bool = True) -> dict:
        """The nodes a cluster group runs on, or LaunchRejected saying why
        it cannot run there now.

        Only a cluster whose mesh is proven: more than one node, status
        active, mesh_state ready, every node's launch active with its
        machine connected and its mesh address recorded. new_group also
        refuses a cluster with anything Manifold tracks on one of its nodes
        (_cluster_occupants): a cluster runs one distributed workload at a
        time, because two would claim the same GPUs and the same
        rendezvous ports.

        Returns {cluster, mode, interface, mesh_cidr, mesh_port,
        head_mesh_ip, members: [{rank, role, launch_id, instance_id,
        mesh_ip, public_ip}]} in rank order. Pure reads; no I/O."""
        cluster = self.db.get_cluster(cluster_id)
        if cluster is None:
            raise LaunchRejected(404, f"cluster {cluster_id} not found")
        node_count = cluster.get("node_count") or 0
        mode = cluster.get("mesh_mode")
        if nodes_are_separate_machines(cluster):
            raise LaunchRejected(
                409, f"cluster {cluster_id} was launched before Phase 118 as "
                     f"{node_count} separate machines with no mesh between "
                     f"them, so nothing runs across its nodes: run the job "
                     f"on one node like any single machine (POST /tasks "
                     f"with target_instance_id), or launch a new cluster",
                reason_code="mesh")
        if node_count < 2 or not mode:
            raise LaunchRejected(
                409, f"cluster {cluster_id} has one node and no mesh: run "
                     f"the job on that node like any single machine (POST "
                     f"/tasks with target_instance_id)", reason_code="mesh")
        if cluster.get("teardown_requested_at") or cluster.get("status") \
                in ("terminated", "failed"):
            raise LaunchRejected(
                409, f"cluster {cluster_id} is "
                     + ("being torn down" if cluster.get("status")
                        not in ("terminated", "failed")
                        else cluster["status"]),
                reason_code="mesh")
        state = cluster.get("mesh_state") or "pending"
        if state != "ready" or cluster.get("status") != "active":
            why = cluster.get("mesh_error") or cluster.get("status_detail")
            raise LaunchRejected(
                409, f"cluster {cluster_id}'s mesh is {state} (the cluster "
                     f"is {cluster.get('status')}): nothing runs across its "
                     f"nodes until GET /clusters/{cluster_id}/mesh reports "
                     f"mesh_state ready"
                     + (f". Last finding: {why[:500]}" if why else ""),
                reason_code="mesh")
        nodes = sorted(cluster.get("nodes") or [],
                       key=lambda n: n.get("node_index") or 0)
        if len(nodes) != node_count:
            raise LaunchRejected(
                409, f"cluster {cluster_id} records {len(nodes)} nodes, not "
                     f"{node_count}", reason_code="mesh")
        members, problems = [], []
        for node in nodes:
            rank = node.get("node_index")
            iid = node.get("lambda_instance_id")
            conn = self.connections.get(iid) if iid else None
            if node.get("launch_status") != "active" or not iid:
                problems.append(f"rank {rank}: its launch is "
                                f"{node.get('launch_status') or 'missing'}")
            elif not self._connected(conn):
                problems.append(f"rank {rank} ({iid}) is not connected "
                                f"over SSH")
            elif not node.get("mesh_ip"):
                problems.append(f"rank {rank} has no mesh address recorded")
            members.append({
                "rank": rank, "role": "head" if rank == 0 else "worker",
                "launch_id": node.get("instance_id"), "instance_id": iid,
                "mesh_ip": node.get("mesh_ip"),
                "public_ip": node.get("ip")})
        if problems:
            raise LaunchRejected(
                409, f"cluster {cluster_id} cannot run a cluster group now: "
                     + "; ".join(problems), reason_code="mesh")
        if new_group:
            busy = self._cluster_occupants(members)
            if busy:
                raise LaunchRejected(
                    409, f"cluster {cluster_id} already has work on its "
                         f"nodes ({'; '.join(busy[:4])}): a cluster runs one "
                         f"distributed workload at a time. End it first "
                         f"(cancel the task, deregister the endpoint, or "
                         f"let the detached run finish)",
                    reason_code="busy")
        if mode == "wireguard":
            port = cluster.get("mesh_port") or \
                self.settings.clusters.wireguard_port
        else:
            port = cluster.get("mesh_port") or \
                cluster_firewall.TAILSCALE_UDP_PORT
        return {"cluster": cluster, "mode": mode,
                "interface": cluster_mesh.interface_for_mode(mode),
                "mesh_cidr": cluster.get("mesh_cidr"), "mesh_port": port,
                "head_mesh_ip": members[0]["mesh_ip"], "members": members}

    def _cluster_occupants(self, members: list[dict]) -> list[str]:
        """Everything Manifold tracks on any of these nodes: tasks running
        on or queued for one, a registered endpoint (a server someone
        started by hand and adopted), and a detached run that has not
        settled. Each holds GPUs a cluster group would claim, so any one of
        them means the cluster is not free (the planner's notion of a busy
        box, see _existing_options in main.py). GPU memory that telemetry
        shows held but nothing tracked accounts for is judged by POST
        /clusters/{id}/serve itself, where the plan is made."""
        iids = {m["instance_id"] for m in members}
        launches = {m["launch_id"] for m in members}
        out = []
        for task in self.db.running_tasks():
            if task.get("instance_id") in iids:
                out.append(f"task {task['id']} ({task['template']}) runs "
                           f"on {task['instance_id']}")
        for task in self.db.queued_tasks():
            if task.get("target_instance_id") in iids or \
                    task.get("target_launch_id") in launches:
                out.append(f"task {task['id']} ({task['template']}) is "
                           f"queued for one of its nodes")
        for iid in sorted(i for i in iids if i):
            for row in self.db.list_registered_endpoints(iid):
                out.append(f"registered endpoint {row['model_id']!r} "
                           f"(port {row['port']}) on {iid}")
            for row in self.db.open_detached(iid):
                out.append(f"detached run {row['handle']} on {iid}")
        return out

    def guard_mesh_task(self, *, template, parameters: dict,
                        target_instance_id: str | None,
                        group: dict | None, stage: str = "enqueue",
                        created_by: str | None = None,
                        task_id: str | None = None) -> None:
        """Refuse a task of a network: mesh template whose mesh parameters
        are not exactly what this cluster's proven mesh says (Phase 118).

        Checked at enqueue (every path into the queue) and again at
        dispatch, like guard_remote_code: a mesh can stop being ready in
        between, and a task can reach the queue by a path that never asked.

        group None (a task on its own): the template runs on ONE machine,
        bridged, so every cluster fact must hold its single-machine value:
        rank 0, one node, role head, no mesh address (the template's own
        one-machine value: empty, or loopback where that is its default,
        see _one_machine_address) and no mesh interface. Across nodes it
        runs only as a group.

        group {group_id, cluster_id, rank} (a member): the cluster must be
        mesh-ready (cluster_group_plan), the target must be that rank's
        machine, and rank, node count, role and mesh interface must match.
        Every mesh address parameter must pass
        cluster_mesh.require_mesh_ip (inside this cluster's WireGuard
        block at that rank's own address, or the tailnet address that node
        itself reported, never a public address) AND equal the address the
        mesh stage recorded for that rank. Raises LaunchRejected (409 for
        the cluster's state, 422 for a wrong value), audited."""
        if not getattr(template, "is_mesh", False):
            if group is not None:
                raise LaunchRejected(
                    422, f"{template.name} does not declare network: mesh, "
                         f"so it cannot run as a cluster group member",
                    reason_code="mesh")
            return
        spec = template.cluster

        def value(fact: str):
            name = spec.parameter(fact)
            return name, (parameters.get(name) if name else None)

        problems: list[str] = []
        if group is None:
            for fact, single in templates_mod.SINGLE_NODE_VALUES.items():
                name, v = value(fact)
                if name and v != single:
                    problems.append(f"'{name}' is {v!r} (one machine: "
                                    f"{single!r})")
            defaults = {p.name: p.default for p in template.parameters}
            for fact in ("mesh_ip", "head_mesh_ip"):
                name, v = value(fact)
                default = defaults.get(name)
                if name and not _one_machine_address(v, default):
                    problems.append(f"'{name}' is {v!r} (one machine: "
                                    f"{_one_machine_hint(default)})")
            name, v = value("mesh_interface")
            if name and str(v or "").strip():
                problems.append(f"'{name}' is {v!r} (one machine: empty)")
            if problems:
                self._refuse_mesh_task(
                    422, f"{template.name} runs across several machines only "
                         f"as a cluster group (POST /clusters/<id>/serve or "
                         f"POST /clusters/<id>/jobs), where Manifold fills "
                         f"these in for each node from the proven mesh. On "
                         f"one machine leave them at their defaults: "
                         + "; ".join(problems),
                    template.name, stage, created_by, task_id)
            return

        try:
            plan = self.cluster_group_plan(group["cluster_id"],
                                           new_group=False)
        except LaunchRejected as exc:
            self._refuse_mesh_task(exc.status_code, exc.detail,
                                   template.name, stage, created_by, task_id)
        rank = group.get("rank")
        member = next((m for m in plan["members"] if m["rank"] == rank),
                      None)
        if member is None:
            self._refuse_mesh_task(
                409, f"cluster {group['cluster_id']} has no rank {rank}",
                template.name, stage, created_by, task_id)
        if target_instance_id != member["instance_id"]:
            self._refuse_mesh_task(
                409, f"rank {rank} of cluster {group['cluster_id']} runs on "
                     f"{member['instance_id']}, not {target_instance_id}",
                template.name, stage, created_by, task_id)
        expected = {"rank": rank, "node_count": len(plan["members"]),
                    "role": member["role"],
                    "mesh_interface": plan["interface"]}
        for fact, want in expected.items():
            name, v = value(fact)
            if name and v != want:
                problems.append(f"'{name}' is {v!r}, expected {want!r}")
        mode = plan["mode"]
        head = plan["members"][0]
        for fact, owner in (("mesh_ip", member), ("head_mesh_ip", head)):
            name, v = value(fact)
            if not name:
                continue
            try:
                checked = cluster_mesh.require_mesh_ip(
                    v, mode=mode, mesh_cidr=plan["mesh_cidr"],
                    reported_tailnet_ip=owner["mesh_ip"],
                    rank=owner["rank"] if mode == "wireguard" else None)
            except cluster_mesh.MeshAddressRefused as exc:
                problems.append(f"'{name}' {v!r} is refused: {exc}")
                continue
            if checked != owner["mesh_ip"]:
                problems.append(
                    f"'{name}' is {checked}, but rank {owner['rank']}'s "
                    f"mesh address is {owner['mesh_ip']}")
        if problems:
            self._refuse_mesh_task(
                422, f"cluster group member rank {rank} of "
                     f"{group['cluster_id']}: " + "; ".join(problems),
                template.name, stage, created_by, task_id)

    def _refuse_mesh_task(self, status: int, detail: str, template_name: str,
                          stage: str, created_by: str | None,
                          task_id: str | None):
        where = template_name + (f" task={task_id}" if task_id else "")
        self.db.record_audit(created_by or "backend", "mesh_task_refused",
                             f"{where} ({stage}): {detail[:600]}")
        raise LaunchRejected(status, detail, reason_code="mesh")

    def mesh_member(self, cluster_id: str, rank: int) -> dict:
        """What the dispatcher renders a member's container with: this
        rank's mesh address, the mesh interface and mode. LaunchRejected
        when the cluster cannot run a group now."""
        plan = self.cluster_group_plan(cluster_id, new_group=False)
        member = next((m for m in plan["members"] if m["rank"] == rank),
                      None)
        if member is None:
            raise LaunchRejected(409, f"cluster {cluster_id} has no rank "
                                      f"{rank}", reason_code="mesh")
        return {"mesh_ip": member["mesh_ip"], "interface": plan["interface"],
                "mode": plan["mode"], "instance_id": member["instance_id"]}

    async def recheck_mesh(self, cluster_id: str) -> list[str]:
        """Re-check a ready mesh before a cluster group starts on it.

        Each node's host firewall is read back and judged, and each node
        pings every other node's mesh address (mesh_stage.recheck_node).
        Returns the reasons it is no longer ready; empty means it held.
        On any reason the mesh is marked degraded, with the reason on the
        cluster and on each node that gave one: the group stays queued, and
        the mesh stage, which keeps checking a degraded mesh, brings it
        back up and proves it again (for WireGuard that means new keys and
        every node rewritten, which is safe here: no group is running on a
        cluster that is about to start one). Never terminates anything.

        Raises LaunchRejected, having probed and marked nothing, when the
        cluster cannot run a group at all right now (cluster_group_plan:
        being torn down, a node gone or not connected, its mesh not
        ready). It used to return that refusal as a reason, and the
        dispatcher's note then said the mesh was re-checked and marked
        degraded when neither had happened (Phase 118 review, round
        three)."""
        plan = self.cluster_group_plan(cluster_id, new_group=False)
        peer_ips = {m["rank"]: m["mesh_ip"] for m in plan["members"]}
        results = await asyncio.gather(*(
            mesh_stage.recheck_node(
                self.connections.get(m["instance_id"]), mode=plan["mode"],
                rank=m["rank"], peer_ips=peer_ips,
                mesh_port=plan["mesh_port"],
                member_ips=list(peer_ips.values()))
            for m in plan["members"]))
        reasons = [r for res in results for r in res.reasons]
        if not reasons:
            return []
        for m, res in zip(plan["members"], results):
            if res.reasons:
                self.db.update_cluster_node(
                    cluster_id, m["launch_id"], mesh_state="degraded",
                    mesh_error=self._mesh_summary(res.reasons, 1000))
        self._note_rechecked_firewalls(cluster_id, plan["members"], results)
        cluster = self.db.get_cluster(cluster_id)
        if cluster is not None:
            self._set_mesh_state(
                cluster, "degraded",
                "re-checked before a cluster run was started, and it no "
                "longer holds: " + self._mesh_summary(reasons))
        return reasons

    def _note_rechecked_firewalls(self, cluster_id: str, members: list[dict],
                                  results: list) -> None:
        """Put a failed re-check's own firewall readings into the stored
        mesh report. GET /clusters/{id}/mesh builds firewall_ok and each
        node's firewall from that report; left alone, it kept the last
        full check's readings, so it said firewall_ok true beside a node
        whose table the re-check had just found gone. Every node's
        firewall was read in the re-check, so every node's entry is
        replaced, and the report says when."""
        report = self.db.get_cluster_mesh_report(cluster_id)
        if report is None:
            return
        nodes = report.setdefault("nodes", {})
        for member, res in zip(members, results):
            entry = nodes.setdefault(str(member["rank"]), {})
            entry["firewall"] = res.firewall.to_dict()
        report["firewall_rechecked_at"] = utcnow()
        self.db.update_cluster(cluster_id, mesh_report=json.dumps(report))


    async def delete_filesystem(self, name: str, *,
                                confirm_name: str = "") -> dict:
        """Permanently delete a filesystem, with the data-safety dance.

        Deletion destroys every byte on the volume, so it follows the same
        philosophy as termination: the guard SHOWS what would be lost and
        refuses until the caller proves intent by typing the filesystem's
        name back (confirm_name). No force flag: unlike an instance, there
        is no rescue path for a whole filesystem - the only honest options
        are "type the name" or "keep it".
        """
        filesystems = {fs.name: fs for fs in
                       await self.client.list_filesystems()}
        fs = filesystems.get(name)
        if fs is None:
            raise LaunchRejected(
                404,
                f"No filesystem named '{name}'. "
                f"Have: {', '.join(sorted(filesystems)) or '(none)'}",
            )
        if fs.is_in_use:
            raise LaunchRejected(
                409,
                f"Filesystem '{name}' is attached to a running instance. "
                f"Terminate that instance first; Lambda cannot delete an "
                f"attached filesystem.",
            )
        if confirm_name != name:
            copies = self._copies_on(name)
            raise LaunchRejected(
                428,
                f"Deleting '{name}' permanently destroys everything on it "
                f"({self._lambda_counts(fs)}, in {fs.region}). "
                f"{copies}{' ' * bool(copies)}There is no undo and no rescue. "
                f"To proceed, repeat the exact filesystem name in confirm_name.",
            )
        await self.client.delete_filesystem(fs.id)
        self.db.forget_saved_copies(name)
        self.db.record_audit(
            current_principal(), "filesystem_deleted",
            f"{name} in {fs.region} ({self._lambda_counts(fs)})",
        )
        return {"deleted": name, "region": fs.region}

    @staticmethod
    def _lambda_counts(fs) -> str:
        """Its number can say 0 hours after a job wrote 50 GB."""
        if fs.bytes_used is None:
            return "Lambda does not say how much that is"
        return (f"{describe_size(fs.bytes_used)} by Lambda's count, "
                f"which is updated every few hours")

    def no_connection(self, instance_id: str) -> str:
        """Why nothing can be asked of an instance that `connections` has no
        open connection for, in words for whoever asked (Phase 440)."""
        launch = self.db.find_launch_by_instance(instance_id)
        name = self.db.machine_name(instance_id)
        if self._has_ended(instance_id, launch):
            return f"{name} has ended"
        if launch and launch["status"] not in SETTLED_LAUNCH_STATUSES:
            how_far = launch_progress(
                launch, self.settings.launch.boot_timeout_seconds, utcnow(),
                self.settings.launch.provisioning_timeout_seconds)
            return (f"{name} is not connected yet: "
                    f"{how_far['phase_detail'] or how_far['phase']}")
        conn = self.connections.get(instance_id)
        if conn is None:
            return f"Manifold has no connection to {name}"
        return (f"the connection to {name} is {conn.state.value}"
                + (f" ({conn.last_error[:200]})" if conn.last_error else ""))

    def _has_ended(self, instance_id: str, launch: dict | None) -> bool:
        """`launch` is the newest with this id: a name that Google lets one
        use again belongs to the machine that runs now."""
        if launch is not None:
            return launch["status"] == "terminated"
        return instance_id in self._ended

    def sidecar_for(self, instance_id: str) -> SidecarClient | None:
        conn = self.connections.get(instance_id)
        if conn is None:
            return None
        return self._sidecar_factory(conn)

    async def gpu_metrics_via_ssh(self, instance_id: str) -> dict | None:
        """GPU metrics from nvidia-smi alone, in the sidecar's shape, for
        when its program gives no answer (no Python there). Returns None
        when the connection is down or the box has no working nvidia-smi.
        """
        conn = self.connections.get(instance_id)
        if conn is None:
            return None
        try:
            code, out, _err = await conn.run(NVIDIA_SMI_METRICS, timeout=15)
        except Exception:
            return None
        if code != 0:
            return None
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4:
                continue
            try:
                gpus.append({
                    "name": parts[0],
                    "vram_used_mib": int(float(parts[1])),
                    "vram_total_mib": int(float(parts[2])),
                    "utilization_pct": int(float(parts[3])),
                })
            except ValueError:
                continue
        if not gpus:
            return None
        return {"available": True, "gpus": gpus, "source": "ssh"}

    def model_client_for(self, instance_id: str) -> ModelClient | None:
        conn = self.connections.get(instance_id)
        if conn is None:
            return None
        return self.model_client_factory(conn)

    def _data_safety(self, instance_id: str = "") -> "DataSafetyPrefs":
        """The policy, and for one instance what was said about it as well."""
        from .preferences import DataSafetyPrefs
        prefs = self.prefs.get().data_safety if self.prefs else DataSafetyPrefs()
        if instance_id in self._save_here:
            return replace(prefs, to_local=True, scope="all")
        return prefs

    async def terminate(self, instance_id: str, *, force: bool = False,
                        caller: str | None = None,
                        confirm_owner: str = "",
                        lose_home_files: bool | None = None,
                        save_here: bool = False, reason: str = "") -> dict:
        """Terminate an instance, rescuing its data first.

        `caller` is the principal asking, and passing it OPTS IN to the
        ownership guard: an instance launched by a different principal is
        refused unless confirm_owner names that principal. It is passed
        explicitly, and defaults to None (no check), for the same reason
        request_launch takes created_by explicitly — half the callers here
        are background loops. The idle sweep and the ceiling terminate on
        the system's behalf, not a principal's, and must never be told a
        box "belongs to someone else"; that is the whole point of them.

        The guard is inert on a single-principal install, because every
        launch and every caller resolve to the same name. It starts
        protecting when per-principal tokens are issued (Phase 81 team
        mode), and it cannot protect a box with no recorded owner: a NULL
        created_by (adopted, or launched before Phase 94) is unattributed,
        and refusing on an unknown owner would just teach callers to pass
        confirm_owner reflexively.

        Unless force=true:
        1. Look what valuable files sit in ephemeral scratch (the
           disk that dies with the box).
        2. RESCUE them per the data-safety policy: rsync the whole scratch
           dir to the persistent volume (cheap, datacenter-local) and/or pull
           files down to this machine over the managed connection.
        3. Anything the rescue could not save decides the outcome:
           if_unsaveable="block" refuses the termination and pings you (data
           is unrecoverable, a billing hour is not); "terminate" proceeds and
           records exactly what was lost.

        If nobody can look (still booting, connection down) we proceed — the
        hook is best-effort evidence, not a way to wedge termination — and
        say so: files_found is None, an audit row, and the bell for an
        instance that was in use (Phase 149). Files an earlier look could not
        save still count. force=true skips all of it: the explicit "burn it".

        The home folder is looked at, never saved (Phase 151). `lose_home_files`
        is the answer to "its files are deleted too, is that all right?":
        False refuses while there are any (HomeFilesAtRisk), True was asked and
        agreed. None is for the backend's own terminations, where there is
        nobody to ask: they go ahead, and the bell says what was there.

        `save_here` copies the files of this instance to this computer, also
        when the policy does not: one without a filesystem had no other way
        out than losing them (Phase 438). It counts until the instance ends.

        Asked again while it runs (the page gave up waiting, an agent tries
        again, the idle check comes by), it is the same rescue and the same
        ending, and everyone gets the same answer (Phase 163).
        """
        # Ownership first: refuse before the rescue runs. Rescue talks to the
        # instance over SSH and can take seconds; a call that was never going
        # to be allowed should not touch someone else's box at all.
        if caller is not None:
            owned = self.db.find_launch_by_instance(instance_id)
            owner = (owned or {}).get("created_by") or ""
            if owner and owner != caller and confirm_owner != owner:
                self.db.record_audit(
                    caller, "terminate_refused",
                    f"{instance_id}: launched by {owner}, not {caller}; "
                    f"refused (pass confirm_owner to override)")
                raise TerminationRefused(
                    instance_id, owner, (owned or {}).get("purpose"), caller)
            if owner and owner != caller:
                # Allowed, but deliberately loud: one principal destroying
                # another's box is exactly the event tonight's incident
                # review needed and could not find.
                self.db.record_audit(
                    caller, "terminate_across_owners",
                    f"{instance_id}: launched by {owner}, terminated by "
                    f"{caller} with confirm_owner")

        # Written down until it is over, so that it is not forgotten when
        # Manifold ends meanwhile (Phase 581).
        ending = None
        with going_on("write down that a machine is being ended"):
            ending = self.db.begin_ending(
                instance_id, asked_by=caller, force=force, save_here=save_here,
                lose_home_files=lose_home_files, reason=reason)
        cut_short = unheard = False
        try:
            return await self._save_and_end(
                instance_id, force=force, caller=caller, save_here=save_here,
                lose_home_files=lose_home_files, reason=reason)
        except asyncio.CancelledError:
            cut_short = self.closing
            raise
        except Exception as exc:
            unheard = answer_lost(exc)
            raise
        finally:
            with going_on("write down that ending a machine is over"):
                if unheard:
                    self.db.ending_unheard(instance_id)
                elif ending and not cut_short:
                    self.db.forget_ending(ending)

    async def _save_and_end(self, instance_id: str, *, force: bool, caller: str | None,
                            lose_home_files: bool | None, save_here: bool,
                            reason: str) -> dict:
        """What terminate() does once it is allowed to."""
        if save_here and not force:
            self._save_here.add(instance_id)
        report = home = None
        ended_before = self._ended.get(instance_id)
        if not force:
            self._refuse_when_off(instance_id)
            home = await self._look_in_home(instance_id)
            if home["count"] and lose_home_files is False:
                self.db.note(
                    caller or "backend", "terminate_home_files",
                    f"{instance_id}: not terminated, {describe_home(home)}")
                raise HomeFilesAtRisk(instance_id, home)
            report = await self.rescue(instance_id)
            if report["files_found"] is None:
                # Nobody could look. Is it only turned off, since a moment ago?
                self._note_turned_off(await self.clouds.ask())
                self._refuse_when_off(instance_id)
            # With force=true somebody can have ended it meanwhile. What is
            # unsaved then is no reason to say that it is still running.
            if instance_id in self._ends:
                return await asyncio.shield(self._ends[instance_id])
            if self._ended.get(instance_id) is not ended_before:
                return self._ended[instance_id]
            unsaved = report.get("unsaved", [])
            if unsaved and self._data_safety().if_unsaveable == "block":
                self._notify_blocked(instance_id, report)
                raise TerminationBlocked(instance_id, unsaved, report)
            if unsaved:
                self.db.note(
                    "backend", "terminate_data_lost",
                    f"{instance_id}: terminating with "
                    f"{counted(len(unsaved), 'unsaved file')} (data_safety.if_unsaveable=terminate)")

        return await self._once(self._ends, instance_id, lambda: self._end(
            instance_id, report, home, caller=caller, reason=reason,
            asked=lose_home_files is not None))

    async def restart(self, instance_id: str, *, caller: str,
                      confirm_owner: str = "") -> dict:
        """Have the cloud switch a machine that does not answer off and on
        (Phase 264). It is the one thing that can bring a hung machine back
        with its files; ending it deletes them.

        Only a machine that does not answer. One that does can be restarted
        from its terminal, and a slip here would stop somebody's training. For
        the same reason not in the first two minutes: a link that broke for a
        moment comes back by itself."""
        launch = self.db.find_launch_by_instance(instance_id) or {}
        owner = launch.get("created_by") or ""
        if owner and owner != caller and confirm_owner != owner:
            raise TerminationRefused(instance_id, owner, launch.get("purpose"),
                                     caller, kind="Restart")
        conn = (self.connections.get(instance_id)
                or self.without_a_connection().get(instance_id))
        if launch.get("status") == "booting":
            raise RestartRefused(
                "It is still starting. A restart would break off its setup, "
                "which does not run a second time.")
        if conn is None:
            raise RestartRefused(f"Manifold knows no running machine {instance_id}.")
        if conn.state == ConnectionState.CONNECTED:
            raise RestartRefused(
                "It answers, so Manifold does not restart it. If you want that "
                "anyway, run 'sudo reboot' on it: whatever runs there stops.")
        if not launch and not conn.was_up:
            raise RestartRefused(
                "It was started outside Manifold and never let Manifold in, so "
                "nobody can tell whether it hangs. Restart it in its cloud's "
                "own console if you are sure.")
        since = conn.no_answer_since or time.monotonic()
        quiet = time.monotonic() - since
        if (quiet < RESTART_AFTER_SECONDS
                or not self.awake.long_enough(RESTART_AFTER_SECONDS)):
            raise RestartRefused(
                "It has not answered for less than two minutes. Manifold "
                "connects again by itself. Try again in two minutes: a restart "
                "stops whatever runs there.")
        provider = (launch.get("provider") or self.clouds.cloud_of(instance_id)
                    or "lambda")
        # Before the call: until it has had its two minutes to come back, a
        # second click must not restart it again in the middle of its start.
        conn.no_answer_since = time.monotonic()
        try:
            await self.providers.get_provider(provider).restart_instance(instance_id)
        except ProviderUnreachable:
            raise                               # it may have been taken
        except Exception:
            conn.no_answer_since = since
            raise
        self.clouds.changed(provider)
        if conn.state != ConnectionState.CONNECTED:
            conn.restart_asked_at = utcnow()
        self.restarted.add(instance_id)
        self.db.note(caller, "restart_instance",
                     f"{instance_id}: no answer for {int(quiet // 60)} min "
                     f"({conn.last_error or 'no answer'}), so its cloud was "
                     f"asked to restart it")
        return {"instance_id": instance_id, "restarting": True}

    async def _once(self, running: dict[str, asyncio.Task], instance_id: str,
                    start: Callable[[], Awaitable[dict]]) -> dict:
        """`start` for this instance, or the answer of the one that runs
        already. It runs on when somebody who waits for it goes away."""
        task = running.get(instance_id)
        if task is None:
            task = running[instance_id] = asyncio.ensure_future(start())
            task.add_done_callback(lambda _done: running.pop(instance_id, None))
        return await asyncio.shield(task)

    async def _end(self, instance_id: str, report: dict | None,
                   home: dict | None, *, caller: str | None, reason: str,
                   asked: bool) -> dict:
        """End an instance whose files are dealt with, and everything here
        that belongs to it."""
        conn = self.connections.pop(instance_id, None)
        if conn is not None:
            await conn.close()
            # The IP may be recycled to a future instance with a new host
            # key; keeping the pin would wrongly reject that instance.
            with going_on("forget its host key"):
                self.host_keys.forget(_pin_name(conn))
        launch = self.db.find_launch_by_instance(instance_id)
        provider_name = (launch['provider'] if launch
                         else self.clouds.cloud_of(instance_id) or 'lambda')
        self._ending.add(instance_id)
        with going_on("write down that a cloud is told to end a machine"):
            self.db.ending_sent(instance_id)
        try:
            await self.providers.get_provider(provider_name).terminate_instance(instance_id)
            self.clouds.changed(provider_name, ended=instance_id)
        finally:
            self._ending.discard(instance_id)
        launch = self.db.find_launch_by_instance(instance_id)
        if not self._has_ended(instance_id, launch):    # asked for twice, ended once
            self.db.note(caller or "backend", "instance_terminated", "; ".join(filter(None, (
                instance_id, reason, "with force=true, nothing was saved"
                if report is None else summarize(report)))))
        if report is not None and report["files_found"] is None:
            self._say_nobody_looked(instance_id, launch, report)
        if home is not None and (home["count"] or report["files_found"] is not None):
            self._say_home_is_gone(instance_id, home, asked=asked)
        if report is not None and not asked:
            self._say_others_are_gone(instance_id, report)
        if launch:
            # No resolved_at: that marks an end the sweep concluded from a
            # list, which it takes back if the machine is listed again. The
            # cloud can list a machine for a while after it was ended here.
            # One that was turned off ended then, and is in the worklog.
            off_since = (launch["terminated_at"]
                         if instance_id in self._turned_off else None)
            self._unwritten[launch["id"]] = {
                "status": "terminated", "terminated_at": off_since or utcnow(),
                "resolved_at": None}
            self.write_what_is_left()
            # Phase 97: an instance LIFETIME is work worth a worklog entry.
            # get_work_log answered "what happened on this account" with
            # jobs and autopilot runs only, so days of raw GPU sessions -
            # launches, notes, durations, costs, terminations - left no
            # trace, and "what are these A100s?" became a whodunit. The
            # data was already held; it just never reached the log.
            if off_since is None:
                self._worklog_instance(launch, instance_id,
                                       reason or (f"requested by {caller}"
                                                  if caller else "requested"))
        # A terminated box's registered endpoints die with it: a route to a
        # gone instance that still looks like a served model is exactly the
        # kind of stale fact this codebase exists to not have.
        with going_on("forget its endpoints"):
            self.db.delete_endpoints_for_instance(instance_id)
        # So do its declared scratch caches. They described a disk that no
        # longer exists, and an instance id can come back (GCP names).
        with going_on("forget its caches"):
            self.db.forget_scratch_caches(instance_id)
        with going_on("take it out of ~/.ssh/config"):
            remove_ssh_config_block(instance_id)
        with going_on("delete what had arrived of its files"):
            self._forget_arriving(instance_id)
        # The box is gone: forget its blocked-notification state so a future
        # instance id collision (or a re-adopted box) can ping again.
        self._blocked_notified.pop(instance_id, None)
        self._not_saved.pop(instance_id, None)
        self._save_here.discard(instance_id)
        self._turned_off.pop(instance_id, None)
        self._ended[instance_id] = {
            "instance_id": instance_id, "terminated": True,
            "rescue": report, "home_files": home}
        return self._ended[instance_id]

    def write_what_is_left(self) -> None:
        """Write down the ends of launches, those included that could not be
        written before. The idle loop asks for it too, because fleet() runs
        only while somebody looks."""
        with going_on("write down how a launch ended"):
            for launch_id, fields in list(self._unwritten.items()):
                self.db.update_launch(launch_id, **fields)
                del self._unwritten[launch_id]

    def _worklog_instance(self, launch: dict, instance_id: str,
                          reason: str) -> None:
        """One worklog entry per instance lifetime, from data already held.

        Best-effort and never raises: a log entry must not be able to break
        a termination. Cost is the same figure spend.py reports - rate x
        wall clock from acceptance, an UPPER BOUND, and says so; unknowable
        pieces are omitted rather than zeroed.
        """
        if self.worklog is None:
            return
        try:
            lines = [
                f"instance {instance_id[:12]} "
                f"({launch.get('launched_type') or launch.get('requested_type')}"
                f", {launch.get('region')})",
                (f"purpose: {launch['purpose']}" if launch.get("purpose")
                 else "purpose: (none stated)"),
                (f"launched by {launch['created_by']}"
                 if launch.get("created_by") else "launcher unattributed"),
                f"ended: {reason}",
            ]
            for label, start in (("active", launch.get("active_at")),
                                 ("total", launch.get("launched_at"))):
                secs = _interval_seconds(start, utcnow())
                if secs is not None:
                    lines.append(f"{label} time: {secs / 3600:.1f}h")
            rate = launch.get("hourly_rate_cents")
            total = _interval_seconds(launch.get("launched_at"), utcnow())
            if rate and total is not None:
                lines.append(
                    f"cost upper bound: ~${rate / 100 * total / 3600:.2f} "
                    f"(rate x wall clock from acceptance; billing really "
                    f"starts at health-check pass)")
            self.worklog.record("instance session ended", lines)
        except Exception:   # noqa: BLE001
            logger.warning("instance worklog entry failed for %s",
                           instance_id, exc_info=True)

    @staticmethod
    def _unsaved_key(report: dict) -> frozenset[str]:
        """Identity of an unsaved file set, for notification dedupe.

        Paths only: sizes and error strings jitter between rescue attempts
        (a partial download, a different error) and would make an
        unchanged situation look new on every retry.
        """
        return frozenset(
            str(f.get("path", f)) for f in report.get("unsaved", []))

    def _notify_blocked(self, instance_id: str, report: dict) -> None:
        if self.notifier is None:
            return
        key = self._unsaved_key(report)
        if self._blocked_notified.get(instance_id) == key:
            return              # same files, same block: already told them
        self._blocked_notified[instance_id] = key
        unsaved = report.get("unsaved", [])
        self.notifier.notify(
            "data_transferred",
            f"{self.db.machine_name(instance_id)} left running to protect data",
            f"{describe_unsaved(unsaved)} could not be saved, so termination was "
            f"refused and the GPU is still billing. {summarize(report)}. "
            f"Save them or force-terminate from the machine's card.",
            ref=instance_id,
        )

    def _say_nobody_looked(self, instance_id: str, launch: dict | None,
                           report: dict) -> None:
        """An instance is gone and it is not known what was on it. That does
        not stop a termination (see terminate), but it is never kept quiet.
        The bell only rings for one that was in use, not for one that never
        got to the end of its boot."""
        self.db.note("backend", "terminate_unchecked",
                     f"{instance_id}: {summarize(report)}")
        if self.notifier is None or (launch and (
                launch["status"] != "active" or launch["ssh_unanswered_at"])):
            return
        self.notifier.notify(
            "data_transferred",
            f"{self.db.machine_name(instance_id)} was not checked for unsaved files",
            f"It was terminated, and Manifold could not look first: "
            f"{report['check_error']}. Anything on its scratch disk is gone.",
            ref=instance_id)

    def _say_others_are_gone(self, instance_id: str, report: dict) -> None:
        """Logs, scripts and the like stop no termination. Where the scratch
        disk could not be copied they went with the machine, and among them may
        be the code that an agent wrote there (Phase 192). The audit log has
        it already (summarize); this is the bell."""
        others = report.get("other_files")
        if (self.notifier is None or not others or not others.get("newest")
                or report["synced_to"]):
            return
        why, _, _still_there = report["sync_error"].partition(". ")
        self.notifier.notify(
            "data_transferred",
            f"Files on the scratch disk of {self.db.machine_name(instance_id)} were deleted",
            f"The machine was ended automatically, and "
            f"{describe_others(others)} went with it. They were not copied: "
            f"{why or 'saving to the persistent disk is off'}.",
            ref=instance_id)

    def _say_home_is_gone(self, instance_id: str, home: dict, *, asked: bool) -> None:
        """What was in the home folder of an instance that is gone. The bell
        rings only when nobody was asked before."""
        if home["check_error"]:
            self.db.note(
                "backend", "terminate_unchecked",
                f"{instance_id}: could NOT look "
                f"{'in' if home['count'] is None else 'everywhere in'} the home "
                f"folder: {home['check_error']}")
        if not home["count"] and not (home.get("others") or {}).get("count"):
            return
        names = ", ".join(f["path"] for f in home["files"][:5])
        more = (home["count"] or 0) - len(home["files"][:5])
        said = (f"{describe_home(home)}, went with it"
                + (f": {names}" if names else "") + (f" and {more} more" if more else ""))
        self.db.note("backend", "terminate_home_lost", f"{instance_id}: {said}")
        if self.notifier is not None and not asked:
            self.notifier.notify(
                "data_transferred",
                f"Files in the home folder of {self.db.machine_name(instance_id)} were deleted",
                f"The machine was ended automatically. {said}. Manifold "
                f"saves /workspace/ephemeral, not the home folder.",
                ref=instance_id)

    async def _ask_over_ssh(self, conn, command: str) -> tuple[dict | None, str]:
        """What one of data_safety's look commands found, and what went wrong.
        (None, why) when there is no answer; never raises, because no
        termination may hang on it. `unread` in what was found names the places
        that nobody could look into: neither the login user nor, asked then,
        root."""
        try:
            code, out, err = await conn.run(command, timeout=LOOK_FOR_FILES_SECONDS)
        except Exception as exc:   # noqa: BLE001 - see docstring
            return None, str(exc) or type(exc).__name__
        try:
            found, unread = what_was_found(out)
        except ValueError:
            return None, (err.strip()[-200:] or
                          f"the instance gave no usable answer (exit {code})")
        if unread:
            try:
                _code, out, _err = await conn.run(
                    as_root(command), timeout=LOOK_FOR_FILES_SECONDS)
                found, unread = what_was_found(out)
            except Exception as exc:   # noqa: BLE001 - what the user saw counts
                logger.info("root could not look on %s either: %s", conn.host,
                            str(exc) or type(exc).__name__)
        return {**found, "unread": unread}, (
            f"{counted(len(unread), 'place')} could not be read: {', '.join(unread[:3])}"
            + (f" and {len(unread) - 3} more" if len(unread) > 3 else "")
            if unread else "")

    async def _look_in_home(self, instance_id: str) -> dict:
        """What the home folder holds that would be missed: {"count",
        "size_bytes", "files", "others", "check_error"}. `others` are the logs,
        scripts and the like, which stop nothing. count and others are None
        when nobody could look."""
        conn = self.connections.get(instance_id)
        found, error = ((None, "there is no connection to the instance") if conn is None
                        else await self._ask_over_ssh(conn, look_in_home_command()))
        return {**{key: (found or {"files": []}).get(key)
                   for key in ("count", "size_bytes", "files", "others")},
                "check_error": error}

    async def _look_in_cluster_homes(self, cluster: dict) -> dict:
        """The home folders of all nodes as one, in _look_in_home's form. A
        path says its node: "n1:~/results/a.pt"."""
        ranks, looks = [], []
        for node in cluster.get("nodes", []):
            launch = self.db.get_launch(node["instance_id"]) if node.get("instance_id") else None
            if launch and launch["lambda_instance_id"] and launch["status"] != "terminated":
                ranks.append(node.get("node_index"))
                looks.append(self._look_in_home(launch["lambda_instance_id"]))
        homes = await asyncio.gather(*looks)
        files = [{**f, "path": f"n{rank}:{f['path']}"}
                 for rank, home in zip(ranks, homes) for f in home["files"]]
        files.sort(key=lambda f: f["size_bytes"], reverse=True)
        others = [(rank, home["others"]) for rank, home in zip(ranks, homes)
                  if home.get("others")]
        return {"count": sum(h["count"] or 0 for h in homes),
                "size_bytes": sum(h["size_bytes"] or 0 for h in homes),
                "files": files[:HOME_FILES_NAMED],
                "others": {"count": sum(o["count"] for _, o in others),
                           "size_bytes": sum(o["size_bytes"] for _, o in others),
                           "newest": [f"n{rank}:{name}" for rank, o in others
                                      for name in o["newest"][:2]][:5]},
                "check_error": "; ".join(f"n{rank}: {home['check_error']}"
                                         for rank, home in zip(ranks, homes)
                                         if home["check_error"])}

    async def _look_for_files(self, instance_id: str
                              ) -> tuple[list[dict] | None, dict | None, str]:
        """The results that would be lost with the scratch disk, how much else
        is on it ({"count", "size_bytes"}), and what went wrong while looking.
        None instead of a list when nobody could look. A place that nobody
        could look into counts as a result (Phase 190): it was only mentioned,
        and a machine was ended with a model in such a folder.

        Manifold looks itself, over the SSH connection. When that gives no
        answer, the sidecar client is asked: a mock one names files, a real
        one has no other way to look."""
        conn, sidecar = self.connections.get(instance_id), self.sidecar_for(instance_id)
        if conn is None or sidecar is None:
            return None, None, "there is no connection to the instance"
        found, error = await self._ask_over_ssh(conn, look_for_files_command())
        if found is not None:
            return (found["files"] + [not_read(place) for place in found["unread"]],
                    found["others"], error)
        try:
            return (await sidecar.unpersisted_files()).get("files", []), None, ""
        except Exception as exc:   # noqa: BLE001 - rescue() never raises
            logger.info("the sidecar on %s did not say what is unsaved either: %s",
                        instance_id, exc)
        return None, None, error

    async def rescue(self, instance_id: str) -> dict:
        """Save an instance's ephemeral files per the data-safety policy.

        Returns a report that names, precisely, what was saved and what was
        not. `unsaved` is the load-bearing field: it is what termination and
        the UI key on, and it is only empty when the data is genuinely safe.

        Never raises: a rescue failure becomes evidence in the report, which
        the caller (terminate) then weighs against the policy. Raising here
        would mean one broken machine could wedge every termination.

        One at a time for an instance. Two of them wrote to one .part file:
        the second emptied it, the first finished with a hole in it, called
        that saved, and the machine was ended (Phase 163).
        """
        return await self._once(self._rescues, instance_id,
                                lambda: self._rescue(instance_id))

    async def _rescue(self, instance_id: str) -> dict:
        report: dict = {
            "instance_id": instance_id, "attempted": False,
            # None: nobody could look, and check_error says why.
            "files_found": None, "check_error": "",
            # What else is on the scratch disk, {"count", "size_bytes"}: logs,
            # scripts, any type that is not on the list. None: not counted.
            "other_files": None,
            "synced_to": None, "sync_error": "",
            # What all saved copies on that filesystem take now, this one
            # included: {"filesystem", "size_bytes"}. None: not known.
            "saved_copies": None,
            "downloaded": [], "downloaded_bytes": 0, "skipped": [],
            "unsaved": [], "local_dir": None,
            # Flagged files left on the box on purpose: they sit in a cache
            # their template declared re-downloadable (see _look_into).
            "cache_not_saved": [],
            # Made or changed while the last of it was saved, by something
            # that still runs. The copy has an older version, or none.
            "too_late": [],
        }

        files = await self._look_into(instance_id, report)
        if files is None:
            logger.warning("could not look for unsaved files on %s: %s",
                           instance_id, report["check_error"])
            # What an earlier look could not save is still there. Without
            # this, a link that went down turned "refused, 3 files would be
            # lost" into "nothing to save", and the next try deleted them.
            report["unsaved"] = list(self._not_saved.get(instance_id, ()))
            return report
        self._not_saved.pop(instance_id, None)
        others = bool(report["other_files"] and report["other_files"]["count"])
        if not files and not others:
            if report["cache_not_saved"]:
                self.db.note("backend", "data_rescue",
                             f"{instance_id}: {summarize(report)}")
            return report
        report["attempted"] = True

        safe: dict[str, tuple] = {}         # path -> the version that is saved
        files, report["too_late"] = await self._save_until_nothing_is_new(
            instance_id, files, report, safe)
        late = {f["path"] for f in report["too_late"]}
        report["unsaved"] = [f for f in files if f["path"] not in late
                             and safe.get(f["path"]) != version(f)]
        if report["unsaved"]:
            self._not_saved[instance_id] = report["unsaved"]
        if report["synced_to"] and files:
            report["cache_not_saved"] = []      # rsync took them along

        detail = summarize(report)
        self.db.note("backend", "data_rescue", f"{instance_id}: {detail}")
        if self.notifier is not None and (report["downloaded"] or report["synced_to"]):
            self.notifier.notify(
                "data_transferred",
                f"Saved data from {self.db.machine_name(instance_id)}",
                detail + (f" -> {report['local_dir']}"
                          if report["downloaded"] else ""),
                ref=instance_id, files=report["synced_to"],
            )
        return report

    async def _look_into(self, instance_id: str, report: dict) -> list[dict] | None:
        """The files on the scratch disk that have to be saved. None when
        nobody could look; `check_error` in the report says why.

        A model cache that a serve template put on scratch (the box has
        no filesystem) is the one flagged thing that is NOT at risk: it
        is re-downloaded by starting the server again. Treating it as
        unsaveable data made every scratch serving box unreapable - there
        is no filesystem to sync to, so the idle sweep and the ceiling
        were refused forever and the GPU kept billing. Those files are
        set aside here, named in the report, and neither downloaded nor
        counted as unsaved. Everything else is rescued exactly as before:
        the split only recognizes directories a template declared a
        cache (data_safety.split_declared_cache).
        """
        found, others, report["check_error"] = await self._look_for_files(instance_id)
        if found is None:
            return None
        report["files_found"] = sum(1 for f in found if not f.get("unread"))
        report["other_files"] = others
        files, report["cache_not_saved"] = split_declared_cache(
            found, self._declared_cache_dirs(instance_id))
        return files

    async def _save_until_nothing_is_new(self, instance_id: str, files: list[dict],
                                         report: dict, safe: dict[str, tuple]
                                         ) -> tuple[list[dict], list[dict]]:
        """Save `files`, then look again: a job that still runs finished its
        next checkpoint while the last one was copied, and the machine was
        ended with it (Phase 169). What is new is saved as well, and that takes
        less time than the round before. Returns the files as they are at the
        end, and those of them that came too late.

        A file that is being written is waited for once, and not for long: a
        log that grows all the time must not keep a GPU billing. The copy that
        there is of it is not replaced by half of a new one.
        """
        written_now: set[str] = set()       # and there is a copy of it
        for rounds_left in reversed(range(RESCUE_ROUNDS)):
            began = time.monotonic()
            await self._save(instance_id, files, report, safe, leave=written_now)
            took = time.monotonic() - began
            tried = {f["path"]: version(f) for f in files if f["path"] not in written_now}
            for wait in (FRESH_SECONDS + 0.5, None):
                now = await self._look_into(instance_id, report)
                if now is None:         # the link went down; this is what is known
                    return files, [f for f in files if f["path"] in written_now]
                new = [f for f in now if tried.get(f["path"]) != version(f)]
                complete = [f for f in new if not f.get("fresh")]
                if complete or not new or wait is None:
                    break
                await asyncio.sleep(wait)
            files = now
            if not complete or not rounds_left:
                break
            written_now = {f["path"] for f in new if f.get("fresh")} & safe.keys()

        # What a short last round missed is as if the machine had been ended
        # those seconds earlier. When even the last round took long, files are
        # made faster than they can be saved, and those are not saved. Nor is
        # anything that a machine has where saving does not work or that the
        # policy does not save: "too late" is no way around a refusal.
        synced = report["synced_to"] and not report["sync_error"]
        works = (synced or tried) and all(
            safe.get(f["path"]) == version(f) for f in files if f not in new)
        scope = self._data_safety(instance_id).scope
        return files, [f for f in new if works
                       and (f.get("fresh") or took < SHORT_ROUND_SECONDS)
                       and (synced or in_scope(f, scope))]

    async def _save(self, instance_id: str, files: list[dict], report: dict,
                    safe: dict[str, tuple], *, leave: set[str]) -> None:
        """One round of a rescue: copy what the policy says, write into `safe`
        which version of a file is somewhere else now. `leave` names files that
        have a copy which stays as it is."""
        prefs = self._data_safety(instance_id)
        files = [f for f in files if f["path"] not in leave]
        # 1. The persistent volume. An rsync inside the datacenter is fast and
        #    free, and it copies the WHOLE scratch dir - not just the files on
        #    the list - so a success makes everything safe at once. For logs and
        #    scripts alone the installed packages and caches stay behind: they
        #    can take minutes, and the GPU bills meanwhile.
        if prefs.to_filesystem:
            try:
                synced = await self.sync_ephemeral(
                    instance_id, everything=bool(files or leave), leave=leave)
                report["synced_to"], report["sync_error"] = synced["synced_to"], ""
                report["saved_copies"] = await self._measure_copies(instance_id)
                safe.update({f["path"]: version(f) for f in files})
            except LaunchRejected as exc:
                # No filesystem attached, no connection, or rsync failed. Not
                # fatal: the local download below may still save the data.
                report["sync_error"] = exc.detail
                logger.warning("rescue: sync failed for %s: %s",
                               instance_id, exc.detail)

        # 2. This machine. Costs real transfer time over the SSH connection
        #    while the GPU bills, so it is budgeted and reported honestly.
        if not (prefs.to_local and files):
            return
        # min() before int(): a limit such as 1e300 GiB is float
        # infinity in bytes, and int() of that raised in the middle
        # of a rescue, so the instance could not be terminated. The
        # plan only compares totals with this number, and no total
        # reaches 2**63 bytes. NaN (only a `.nan` in config.yaml can
        # give it) fails the `>= 0` test and counts as no budget: the
        # files are then reported as not saved, the cautious answer.
        budget_bytes = prefs.max_local_gib * GIB
        plan = plan_local_transfer(
            files, scope=prefs.scope,
            max_bytes=(int(min(budget_bytes, 2.0 ** 63))
                       if budget_bytes >= 0 else 0))
        report["local_dir"] = str(
            Path(prefs.local_dir).expanduser() / instance_id)
        here = {f["path"]: f for f in report["downloaded"]}
        full = ""
        for f in plan.download:
            if f["path"] in here and version(here[f["path"]]) == version(f):
                continue            # from an earlier round
            if full:                # and this one is no smaller
                plan.skipped.append({**f, "reason": full})
                continue
            try:
                # Asked first: now nothing is there but an earlier file.
                name = saved_as(prefs.local_dir, instance_id, f["path"])
                written = await self._download_to_local(
                    instance_id, real_name(f), prefs.local_dir)
            except Exception as exc:   # noqa: BLE001 - report, never raise
                logger.warning("rescue: could not download %s from %s: %s",
                               f["path"], instance_id, exc)
                reason = f"download failed: {readable(str(exc))}"
                if disk_is_full(exc):
                    reason = full = f"no room for it: {exc.strerror}"
                plan.skipped.append({**f, "reason": reason})
                continue
            here[f["path"]] = {**f, "bytes_written": written}
            if name:
                here[f["path"]]["saved_as"] = name
            safe[f["path"]] = version(f)
        report["downloaded"] = list(here.values())
        report["downloaded_bytes"] = sum(f["bytes_written"] for f in here.values())
        report["skipped"] = plan.skipped

    async def _measure_copies(self, instance_id: str) -> dict | None:
        """How much storage the copies of all ended machines take, asked of a
        machine that has their filesystem and is about to end: afterwards
        nobody can look. None when it does not say; nothing depends on it."""
        filesystem = self.db.filesystem_of(instance_id)
        try:
            code, out, _err = await self.connections[instance_id].run(
                measure_copies_command(filesystem), timeout=MEASURE_COPIES_SECONDS)
        except (ConnectionError, KeyError):     # CommandTimeout, or the link is gone
            return None
        size = read_copies_size(out) if code == 0 else None
        if size is None:
            return None
        with going_on("keep the size of the saved copies"):
            self.db.record_saved_copies(filesystem, size)
            self.note_volume_use(instance_id, [
                {"path": vol.mount_path(filesystem), "used_bytes": read_use(out)}])
        return {"filesystem": filesystem, "size_bytes": size}

    def _declared_cache_dirs(self, instance_id: str) -> list[str]:
        """The declared cache directories for this instance, or none.

        Never raises, like the rescue it serves. If the answer cannot be
        had, nothing is treated as a cache: the safe direction, because the
        cost is a termination that stops and asks, not a deleted file.
        """
        if self.declared_cache_dirs is None:
            return []
        try:
            return list(self.declared_cache_dirs(instance_id))
        except Exception:   # noqa: BLE001 - see docstring
            logger.exception("could not read declared cache dirs for %s; "
                             "treating every flagged file as data",
                             instance_id)
            return []

    async def _download_to_local(self, instance_id: str, rel_path: str,
                                 local_dir: str) -> int:
        """Stream one ephemeral file down to this machine over SFTP.

        Written beside its place and renamed on completion, so an interrupted
        rescue can never leave a truncated file that LOOKS like a saved one.
        What has arrived stays there, and the next try goes on behind it. A
        file that is here already is not copied again: a termination that was
        refused for one file used to bring all the others again at every try
        (Phase 164). Returns the file's size.
        """
        conn = self.connections.get(instance_id)
        if conn is None:
            raise ConnectionError(self.no_connection(instance_id))
        return await self.copy_here(conn, remote_path(rel_path),
                                    local_path(local_dir, instance_id, rel_path))

    async def copy_here(self, conn, remote: str, target: Path,
                        on_chunk: Callable[[int], None] | None = None) -> int:
        """One file of a machine, as `_download_to_local` says it. `on_chunk` is
        told how much of it has arrived."""
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ARRIVING)
        # Not the size from the look, which can be old by now.
        size = await conn.sftp_size(remote, or_root=True)
        if size and await self._here_already(conn, remote, size, target) == size:
            return size
        written = await self._here_already(conn, remote, size, partial)
        keep_room(partial.parent, size - written)
        with partial.open("ab" if written else "wb") as fh:
            async for chunk in conn.sftp_read(remote, offset=written, or_root=True):
                keep_room(partial.parent)
                fh.write(chunk)
                written += len(chunk)
                if on_chunk:
                    on_chunk(written)
            if written < size:
                raise OSError(f"only {written} of {size} bytes arrived")
            # The machine is ended next, and this is the only copy then.
            fh.flush()
            await asyncio.to_thread(os.fsync, fh.fileno())
        partial.replace(target)
        return written

    async def _here_already(self, conn, remote: str, size: int, path: Path) -> int:
        """How many bytes of the instance's file `path` holds: all that is in
        it, or 0 when they are not the beginning of that file as it is now, or
        nobody can tell."""
        if not path.is_file():
            return 0
        hasher, there = await asyncio.to_thread(hash_file, path)
        if not 0 < there <= size:
            return 0
        try:
            same = await sha256_there(conn, remote, there) == hasher.hexdigest()
        except (UploadRefused, CommandTimeout) as exc:
            logger.warning("copying %s from its start: %s", readable(remote),
                           readable(str(exc)))
            return 0
        return there if same else 0

    def _forget_arriving(self, instance_id: str) -> None:
        """What had arrived of files that were not saved. Their machine is
        gone, so nothing can go on with it."""
        forget_arriving(Path(self._data_safety().local_dir).expanduser() / instance_id)

    async def sync_ephemeral(self, instance_id: str, *, everything: bool = True,
                             leave: Collection[str] = ()) -> dict:
        """rsync ephemeral scratch to the persistent filesystem, over the
        managed connection, into a folder that is this machine's alone (see
        backup_destination). everything=False leaves out installed packages
        and the cache folder. `leave` names files whose copy stays as it is.

        THE MOUNT ASSERTION IS LOAD-BEARING, and it is why this function can
        be trusted at all. `rescue` sets unsaved=[] the moment synced_to is
        set, and the termination safety hook reads unsaved to decide whether
        destroying the box is safe. So if /lambda/nfs/<name> is NOT a mount,
        a bare `mkdir -p && rsync` silently creates an ordinary directory on
        the auto-delete boot disk, the rescue reports everything saved, the
        hook waves the terminate through, and the data burns while the audit
        log says it was rescued.

        Before Phase 112 that could not happen on GCP only because this
        function raised honestly (no filesystem known). Populating the
        column for GCP volumes removes that accident, so the protection is
        now explicit - and unconditional, Lambda included, where it turns
        "the NFS quietly fell off" from a silent fake-rescue into a loud
        failure. A refusal here leaves unsaved populated, which is exactly
        what makes termination stop and ask.
        """
        conn = self.connections.get(instance_id)
        if conn is None:
            raise LaunchRejected(409, self.no_connection(instance_id))
        launch = self.db.find_launch_by_instance(instance_id)
        filesystem = self.db.filesystem_of(instance_id)
        if not filesystem:
            raise LaunchRejected(
                409, f"{instance_id} has no filesystem that Manifold knows of, so "
                     f"there is none to copy its files to")
        node = self.db.cluster_node_for_launch(launch["id"]) if launch \
            else None
        try:
            dest = (backup_destination(filesystem,
                                       cluster_id=node["cluster_id"],
                                       node_rank=node["node_index"])
                    if node else
                    # One that Manifold did not launch goes by its cloud's id.
                    backup_destination(filesystem, launch or {"id": instance_id}))
        except ValueError as exc:
            raise LaunchRejected(409, f"cannot sync {instance_id}: {exc}")
        guard = f"{vol.mount_guard(filesystem)} && mkdir -p {dest} && "
        copy = copy_command(dest, everything=everything, leave=leave)
        # rsync of scratch can legitimately move a lot of data; bound it
        # generously (10 min) rather than at the default command timeout.
        try:
            exit_status, stdout, stderr = await conn.run(guard + copy, timeout=600)
            if exit_status == RSYNC_NOT_EVERYTHING:
                # What a container wrote can be for root alone (Phase 190).
                # What is there already is not copied again.
                again = await conn.run(guard + as_root(copy), timeout=600)
                if again[0] in (0, RSYNC_FILES_GONE):
                    exit_status, stdout, stderr = again
                else:
                    stderr = (f"{stderr.strip()[:200]}; as root: "
                              f"{again[2].strip()[:200] or f'exit {again[0]}'}")
        except ConnectionError as exc:      # CommandTimeout is one
            # Not a crash of the rescue: files that are not known to be there
            # are not saved, and the caller decides what that means.
            raise LaunchRejected(504, f"the copy did not finish: {exc}") from exc
        if exit_status == vol.NOT_A_MOUNT_EXIT:
            raise LaunchRejected(
                409,
                f"{vol.mount_path(filesystem)} is not a mounted filesystem "
                f"on {instance_id}, so nothing was copied. Writing there "
                f"would have put the files on the instance's boot disk, "
                f"which is deleted with the instance - and reported them as "
                f"saved. Nothing was moved and nothing was lost; the files "
                f"are still on the instance.")
        if exit_status not in (0, RSYNC_FILES_GONE):
            raise LaunchRejected(
                502, f"sync failed (rsync exit {exit_status}): {stderr[:420]}"
            )
        self._not_saved.pop(instance_id, None)      # the whole scratch disk is there
        self.db.note("backend", "sync_ephemeral", f"{instance_id} -> {dest}")
        return {"instance_id": instance_id, "synced_to": dest,
                "rsync_stats": stdout.strip()[:500]}

    async def instances_with_state(self) -> list[dict]:
        """fleet()'s instances, for a caller that only needs those."""
        return (await self.fleet())["instances"]

    async def fleet(self) -> dict:
        """Live cloud instances joined with connection state + launch info,
        and the clouds that did not say what they are running:
        {"instances": [...], "clouds_not_answering": [...], "turned_off": [...]}.

        `turned_off` are machines that do not run and are not deleted: their
        disks still cost money, and their files are still there.

        A silent cloud's instances are the ones it listed last, each with
        the time of that in `as_of`. What Manifold started there and has
        never seen listed since it runs is `on_record` in the cloud's entry.
        Neither is evidence of anything: only `listed_providers` is.

        Also the reconcile point with the cloud's truth: instances that were
        terminated out-of-band (Lambda console, API) are dropped from the
        view, their SSH supervisors reaped, and their launch rows resolved —
        otherwise a ghost card lingers and a supervisor reconnect-loops at
        a dead host forever. See _reconcile_launches for what "resolved"
        may and may not write."""
        listed = []
        listed_providers: set[str] = set()
        unavailable_providers: set[str] = set()
        silent = []
        clouds = await self.clouds.ask()
        for cloud in clouds:
            if cloud.answered:
                listed.extend(cloud.instances)
                listed_providers.add(cloud.provider)
                continue
            if cloud.set_up:
                silent.append(cloud)
            if (isinstance(cloud.error, ProviderUnavailable)
                    and not isinstance(cloud.error, ProviderUnreachable)):
                # The provider is not set up (no key, no project), so it
                # could not be READ at all. An empty answer from
                # it is not evidence of anything, so it stays OUT of
                # listed_providers and none of its rows are judged this sweep.
                # It goes into unavailable_providers instead, because a
                # provider that cannot list also cannot be RUNNING anything
                # for us: no launch of ours ever reached it. See
                # _may_conclude for why that difference matters.
                #
                # Any other failure joins neither set: the provider is set
                # up and gave no usable answer THIS time (a timeout, a 5xx,
                # a key it now refuses). It may be running our boxes, since
                # a revoked key stops no machine, so it has to keep
                # blocking conclusions.
                unavailable_providers.add(cloud.provider)
        gone_statuses = ("terminated", "terminating")
        live = {i.id: i for i in listed if i.status not in gone_statuses}
        live_ids = set(live)
        self._live_ids, self._listed_providers = live_ids, listed_providers
        self._unavailable_providers = unavailable_providers
        self._note_unlinked(live)
        self._note_turned_off(clouds)

        # What the clouds run is shown whether or not it can be written down.
        self.write_what_is_left()
        with going_on("write down what the clouds run"):
            # Evidence first: stamp every live instance's launch row. When
            # one of them later stops unobserved, last_seen_at is the only
            # honest LOWER bound on how long it billed (see spend.py
            # "unresolved").
            self.db.mark_launches_seen(list(live_ids))

            self._reconcile_launches(
                live, listed_providers,
                {i.id: i for i in listed if i.status in gone_statuses})

        # Reap connections to instances the cloud no longer runs, so a
        # supervisor stops reconnect-looping at a dead host. Scoped the same
        # way as the row reconcile: an incomplete snapshot must not reap a
        # healthy connection just because its instance is missing from a
        # partial list. After the rows, because closing one can take a while
        # and a launch may get its instance meanwhile, which `live` lacks.
        for instance_id in list(self.connections):
            if instance_id in live_ids:
                continue
            launch = self.db.find_launch_by_instance(instance_id)
            if not self._may_conclude(launch, listed_providers,
                                      unavailable_providers,
                                      self.clouds.cloud_of(instance_id)):
                continue
            conn = self.connections.pop(instance_id, None)
            if conn is None:
                continue      # another sweep took it while this one waited
            await conn.close()
            with going_on("forget its host key"):    # IP may be recycled
                self.host_keys.forget(_pin_name(conn))
            # The box is gone, and its scratch disk with it. An ADOPTED box
            # has no launch row for the reconcile pass above to clean up
            # after, so its declared caches are forgotten here: left
            # behind, they would exempt files on a later box that came
            # back under the same id (GCP names) and declared nothing.
            with going_on("forget its caches"):
                self.db.forget_scratch_caches(instance_id)
            if launch is None:
                # An adopted instance has no launch row for the reconcile pass
                # above to close, so its disappearance would otherwise leave no
                # trace at all. Rows are audited there, exactly once.
                self.db.note(
                    "backend", "external_termination_detected",
                    f"{instance_id} is no longer running; connection reaped "
                    f"(adopted instance, so there is no launch history to "
                    f"close)",
                )

        self._say_what_ended_elsewhere()

        # User display names overlay Lambda's launch-time names (which
        # cannot be changed after launch).
        aliases = self.db.instance_names()
        # Lambda can report a gone instance for a while; that is not a card.
        result = [self._fleet_row(inst, aliases) for inst in listed
                  if inst.status not in gone_statuses]
        for cloud in silent:
            for inst in cloud.instances:
                if inst.status in gone_statuses:
                    continue
                result.append({**self._fleet_row(inst, aliases),
                               "as_of": cloud.listed_at})
        jobs = self.db.jobs_by_machine()
        for row in result:
            # There only when it has any (Phase 646).
            if row["id"] in jobs:
                row["jobs"] = jobs[row["id"]]
        shown = {row["id"] for row in result}
        return {"instances": result, "clouds_not_answering": [{
            "provider": cloud.provider,
            "name": cloud_name(cloud.provider),
            "problem": cloud.problem,
            "last_answer_at": cloud.listed_at,
            "on_record": [{
                "id": launch["lambda_instance_id"],
                "instance_type": (launch.get("launched_type")
                                  or launch["requested_type"]),
                "region": launch["region"],
                "hourly_rate_usd": (
                    None if launch["hourly_rate_cents"] is None
                    else launch["hourly_rate_cents"] / 100),
                "launch_id": launch["id"],
            } for launch in self.db.tracked_live_launches(cloud.provider)
                if launch["lambda_instance_id"] not in shown],
        } for cloud in silent],
            "turned_off": [self._turned_off_row(box, aliases)
                           for box in self._turned_off.values()]}

    def _note_turned_off(self, clouds) -> None:
        boxes = [box for cloud in clouds for box in cloud.instances
                 if box.id not in self._ending]
        self._turned_off = {box.id: box for box in boxes
                            if getattr(box, "turned_off", False)}
        self._going_down = {box.id for box in boxes
                            if getattr(box, "turned_off", False) is None}

    def _refuse_when_off(self, instance_id: str) -> None:
        if instance_id in self._turned_off:
            raise TurnedOff(instance_id)
        if instance_id in self._going_down:
            raise TurnedOff(instance_id, "shutting down")

    @staticmethod
    def _disk_cost(box) -> float | None:
        """Dollars a month for the disks of a machine that is turned off, at
        the list price that the Storage page shows too."""
        return box.disk_gb and round(box.disk_gb * vol.PRICE_USD_PER_GB_MONTH, 2)

    def _turned_off_row(self, box, aliases: dict) -> dict:
        launch = self.db.find_launch_by_instance(box.id)
        return {
            "id": box.id, "provider": box.provider,
            "name": aliases.get(box.id) or box.name,
            "instance_type": box.instance_type, "region": box.region,
            "disk_gb": box.disk_gb,
            "disk_usd_per_month": self._disk_cost(box),
            "created_by": launch.get("created_by") if launch else None,
            "purpose": launch.get("purpose") if launch else None,
        }

    def _say_what_ended_elsewhere(self) -> None:
        """Ring for a machine of ours that ended without us (Phase 262). It
        was only in the audit log, so a GPU in use was gone without a word, and
        one that was turned off went on costing its disk."""
        for launch_id, (launch, since, ended) in list(
                self._ended_elsewhere.items()):
            instance_id = launch["lambda_instance_id"]
            back = instance_id in (self._live_ids or ())
            # Ended here after all, when one answer lacked it for a moment.
            by_us = self._ended.get(instance_id) is not ended
            if not back and not by_us:
                if (time.monotonic() - since < SAY_IT_ENDED_SECONDS
                        or instance_id in self._going_down
                        or not self._may_conclude(launch, self._listed_providers)):
                    continue
                self._ring_for(launch, self._turned_off.get(instance_id))
            del self._ended_elsewhere[launch_id]

    def _ring_for(self, launch: dict, off) -> None:
        if self.notifier is None:
            return
        name = self.db.machine_name(launch["lambda_instance_id"])
        if off is None:
            self.notifier.notify(
                "instance_gone", f"{name} is gone",
                f"Manifold did not end it. Somebody did on the cloud's own "
                f"page or with its key, or the cloud did. What was only on the "
                f"machine's own disk is gone with it.", ref=launch["id"])
            return
        disk = f"its {off.disk_gb} GB disk" if off.disk_gb else "its disk"
        cost = self._disk_cost(off)
        self.notifier.notify(
            "instance_gone", f"{name} was turned off, not deleted",
            f"Manifold did not do that; `sudo shutdown` on the machine does, "
            f"for example. The GPU costs nothing now, but {disk} still does"
            f"{f', about ${cost:.0f} a month' if cost else ''}. Its files are "
            f"on it. The Machines page says how to get them, or deletes it.",
            ref=launch["id"])

    def machines_left(self, provider: str, where: str, *,
                      visible: set[str] = frozenset(),
                      leave_running: bool = False) -> list[dict]:
        """The machines that Manifold started on this cloud and would lose sight
        of with another key or project: all but `visible`. The sync would take
        them for ended while they go on costing money, so somebody has to say
        that this is meant. Changes nothing: leave_behind does, once the new
        login is saved."""
        rows = [launch for launch in self.db.live_launches_on(provider)
                if launch["lambda_instance_id"] not in visible]
        if any(row["lambda_instance_id"] is None for row in rows):
            if not visible:
                raise LaunchRejected(
                    409, f"Nothing was saved: a launch is under way in {where}. "
                         f"Wait until it has its machine, or cancel it.")
            rows = [row for row in rows if row["lambda_instance_id"]]
        if rows and not leave_running:
            named = ", ".join(self._name_and_price(row) for row in rows)
            raise MachinesLeftRunning(
                f"{named}: running in {where}, where Manifold no longer looks "
                f"after this change. It could not end what runs there, and it "
                f"goes on costing money. Nothing was saved yet. Better end it first.")
        return rows

    def _name_and_price(self, launch: dict) -> str:
        kind = launch["launched_type"] or launch["requested_type"]
        name = (self.db.instance_names().get(launch["lambda_instance_id"])
                or launch.get("name"))
        cents = launch["hourly_rate_cents"]
        about = [kind] * bool(name) + [f"${cents / 100:.2f} an hour"] * bool(cents)
        return (name or kind) + (f" ({', '.join(about)})" if about else "")

    def leave_behind(self, provider: str, where: str, launches: list[dict]) -> None:
        """Another key or project is in use, and these machines run on without
        us. Not `terminated_at`: nobody saw them end, so what they cost stays
        open (spend.py)."""
        self.clouds.forget(provider)
        for launch in launches:
            named = self._name_and_price(launch)
            self.db.update_launch(
                launch["id"], status="terminated", resolved_at=utcnow(),
                error=f"left running in {where}, where Manifold no longer looks")
            self.db.record_audit(
                current_principal(), "machine_left_running",
                f"{launch['lambda_instance_id']}: {named} in {where}")
            if self.notifier is not None:
                self.notifier.notify(
                    "instance_gone", f"{named} runs on without Manifold",
                    f"It is in {where}, where Manifold no longer looks. It costs "
                    f"money until somebody ends it on the cloud's own page.",
                    ref=launch["id"])

    def _fleet_row(self, inst, aliases: dict) -> dict:
        conn = (self.connections.get(inst.id)
                or self.without_a_connection().get(inst.id))
        launch = self.db.find_launch_by_instance(inst.id)
        return {
            "id": inst.id,
            # Which cloud runs this box. The launch row is the primary
            # source; an ADOPTED instance has no row, so the provider
            # object's own stamp is the fallback, and only then lambda
            # (the sole provider that predates the field). A mixed fleet
            # without this is ambiguous exactly when it matters - the
            # 2026-08-15 GCE gate had to infer it from the id shape.
            "provider": ((launch.get("provider") if launch else None)
                         or getattr(inst, "provider", None) or "lambda"),
            "name": (aliases.get(inst.id) or (launch or {}).get("name")
                     or inst.name),
            # What its cloud calls it, for whoever looks into its console.
            "cloud_name": inst.name,
            "status": inst.status,
            "ip": inst.ip,
            "region": inst.region,
            "instance_type": inst.instance_type,
            "gpu_description": inst.gpu_description,
            "hourly_rate_usd": inst.hourly_rate_cents / 100,
            "filesystems": inst.file_system_names,
            # What no_place_for_files goes by. None: nobody knows.
            "has_filesystem": (None if (there := self.db.filesystem_of(inst.id)) is None
                               else bool(there)),
            "connection_mode": launch["connection_mode"] if launch else None,
            "connection_state": conn.state.value if conn else "disconnected",
            "connection_error": conn.last_error if conn else "",
            "restart_asked_at": conn.restart_asked_at if conn else None,
            # How far its launch is, None once that is over (Phase 568).
            "starting": launch_progress(
                launch, self.settings.launch.boot_timeout_seconds, utcnow(),
                self.settings.launch.provisioning_timeout_seconds)["phase_detail"]
            if launch and launch["status"] not in SETTLED_LAUNCH_STATUSES else None,
            # Why jobs may fail there although it runs (Phase 267).
            "setup_problem": (launch["error"] or None) if launch
                              and launch["status"] == "active" else None,
            # A rescue runs, by itself or before the instance is ended. It
            # can take longer than whoever asked for it waits.
            "saving_files": inst.id in self._rescues,
            "launch_id": launch["id"] if launch else None,
            # WHOSE box, and WHAT FOR (Phase 94). Several agents share
            # one account, and this list was their only view of it: it
            # carried launch_id and nothing that said who was behind it,
            # so an instance another session was mid-way through using
            # read as "unexplained" and got terminated. Both fields are
            # None for an adopted box (no launch row) and for anything
            # launched before this shipped - rendered as unattributed,
            # never guessed.
            "created_by": (launch.get("created_by") if launch else None),
            "purpose": (launch.get("purpose") if launch else None),
        }

    def _note_unlinked(self, live: dict) -> None:
        """Since when each machine that runs has had no connection. One whose
        cloud does not answer now keeps its time."""
        kept = {instance_id: none for instance_id, none in self._unlinked.items()
                if not self.instance_known_gone(instance_id)}
        self._unlinked = {
            instance_id: kept.get(instance_id) or NoConnection()
            for instance_id in {**kept, **live}
            if instance_id not in self.connections}
        for instance_id in self._unlinked.keys() & live.keys():
            status = live[instance_id].status
            self._unlinked[instance_id].last_error = (
                "" if status == "active" else f"its cloud calls it {status}")

    def without_a_connection(self) -> dict[str, NoConnection]:
        """Machines of ours that run and have no connection, although their
        launch is over (Phase 271). Manifold connects to a machine that its
        cloud calls active. One that it calls unhealthy, or that still boots
        after the time limit, never gets there, and costs as much."""
        found = {}
        for instance_id, none in self._unlinked.items():
            if instance_id in self.connections or instance_id in self._ending:
                continue
            launch = self.db.find_launch_by_instance(instance_id)
            if launch and launch["status"] in ("active", "failed"):
                found[instance_id] = none
        return found

    def last_cloud_snapshot(self) -> tuple[set[str] | None, set[str] | None]:
        """What the most recent instances_with_state() sweep saw: the ids the
        cloud listed as running, and the providers that answered it.

        (None, None) before any sweep has run. Read-only consumers pass these
        straight to spend.launch_cost, which is written for exactly this
        evidence: None means "no snapshot, trust the row", and a provider
        missing from the second set means its rows are not judged at all.
        Copies, so a caller cannot edit the orchestrator's view of the cloud.
        """
        return (None if self._live_ids is None else set(self._live_ids),
                None if self._listed_providers is None
                else set(self._listed_providers))

    def instance_known_gone(self, instance_id: str) -> bool:
        """Did the last cloud sweep SEE that this instance is not running?

        True only on evidence: a sweep has run, the id was not in it, and
        the sweep was entitled to conclude that (the same _may_conclude
        rule the connection reaper uses - for an adopted box with no
        launch row, every provider must have answered or be unreadable).
        False for "no sweep yet" and for "a provider did not answer": both
        mean we cannot tell, and a caller waiting on the instance keeps
        waiting instead of writing off work that may still be running.
        """
        if self._live_ids is None or instance_id in self._live_ids:
            return False
        return self._may_conclude(
            self.db.find_launch_by_instance(instance_id),
            self._listed_providers or set(), self._unavailable_providers,
            self.clouds.cloud_of(instance_id))

    def _may_conclude(
        self, launch: dict | None, listed_providers: set[str],
        unavailable_providers: frozenset[str] | set[str] = frozenset(),
        adopted_on: str | None = None,
    ) -> bool:
        """May this sweep draw conclusions about `launch` from the live list?

        Only if the row's OWN provider answered. A single global "did anything
        fail" flag is not enough: with two providers registered, GCP answering
        while Lambda is unreachable would otherwise write off every Lambda row
        as gone.

        An ADOPTED connection has no launch row. The cloud that listed it
        (`adopted_on`) is its provider. Where even that is not known, the
        strict rule holds: nobody may still owe us an answer. Two ways to
        not owe one, and conflating them is a bug we have already shipped:

        - the provider LISTED, so its answer is in hand;
        - the provider is UNAVAILABLE (raised plain ProviderUnavailable),
          meaning it is not set up and cannot be read at all. A provider we
          cannot read is also a provider we never launched through, so it
          owns no instances by construction and it has no answer to owe.
          A provider that IS set up and refuses its key raises
          ProviderAuthRefused instead, and blocks like any outage: the key
          worked once, and the machines it launched outlive it. Treating "unavailable" as "silent" is
          what made filling in GCP_PROJECT_ID silently disable connection
          reaping for everything, leaving supervisors reconnect-looping at
          dead hosts forever.

        Any OTHER failure (a transient outage, a broken client) still blocks:
        that provider works in general, so it might be running the very
        instance we are about to write off.
        """
        if launch is not None:
            return (launch.get("provider") or "lambda") in listed_providers
        if adopted_on is not None:
            return adopted_on in listed_providers
        return all(name in listed_providers or name in unavailable_providers
                   for name, _ in self.providers.items())

    def _reconcile_launches(self, live: dict,
                            listed_providers: set[str],
                            gone: dict | None = None) -> None:
        """Bring launch rows back in line with what the cloud actually runs.

        ONE pass with an explicit state dispatch. Two passes would let a row
        be repaired by the first and then re-examined (and undone) by the
        second inside the same sweep.

        Two rules keep this honest:

        - `terminated_at` means "we SAW it stop", and only an observed stop
          may write it. A stop we merely infer goes to `resolved_at`, which
          bounds the unknown instead of inventing a fact: stamping a guessed
          stop time on a row that boot-timed-out 6 weeks ago would print a
          five-figure "final" cost that never happened.
        - a 'failed' row whose instance is ALIVE is not history, it is a box
          burning money behind a row that reads as over. Repairing it makes
          cost right from that moment on.
        """
        told = {row["instance_id"]: row for row in self.db.endings() if row["sent_at"]}
        for launch in self.db.list_launches():
            instance_id = launch.get("lambda_instance_id")
            if not instance_id:
                if (launch["status"] == "failed"
                        and launch.get("create_unconfirmed_at")
                        and not launch.get("resolved_at")
                        and self._may_conclude(launch, listed_providers)):
                    self._settle_unconfirmed_create(launch, live, gone)
                continue
            if instance_id in self._ending:
                # terminate() is at it and writes down how it ended. 11 of 19
                # "terminated outside Manifold" records were its own work,
                # seen here before the cloud had answered it.
                continue
            if not self._may_conclude(launch, listed_providers):
                continue
            status = launch["status"]
            instance = live.get(instance_id)
            if instance is not None:
                self._not_listed_since.pop(instance_id, None)
                sent = told.get(instance_id)
                if (sent and not sent["asked_by"] and
                        (_interval_seconds(sent["sent_at"], utcnow()) or 0)
                        > UNHEARD_ENDING_SECONDS):
                    self.db.forget_endings(instance_id)     # it never got there

            if (instance is None and instance_id in told
                    and status in LIVE_LAUNCH_STATUSES):
                self._write_down_our_ending(launch, told[instance_id])
            elif status == "active" and instance is None:
                # OBSERVED: it was running for us, and its own provider now
                # does not list it. terminated_at is legitimate here;
                # resolved_at is stamped alongside it so the cost model can
                # still tell an observed stop from an inferred one.
                self.db.update_launch(
                    launch["id"], status="terminated",
                    terminated_at=utcnow(), resolved_at=utcnow(),
                )
                self._ended_elsewhere[launch["id"]] = (
                    launch, time.monotonic(), self._ended.get(instance_id))
                self._worklog_instance(
                    launch, instance_id,
                    "terminated outside Manifold (vanished from the "
                    "provider's list)")
                self.db.delete_endpoints_for_instance(instance_id)
                self.db.forget_scratch_caches(instance_id)
                self.db.record_audit(
                    "backend", "external_termination_detected",
                    f"launch {launch['id']}: instance {instance_id} is no "
                    f"longer running; connection reaped and history closed",
                )
            elif status == "booting" and instance is None:
                if not self._missing_for_long(instance_id):
                    continue
                # It vanished mid-boot: terminated from the provider's
                # console, or it never came up at all. NOBODY else closes
                # this row - the boot wait and the provisioning gate both
                # work through a connection that this sweep has just reaped,
                # so the card counted up forever ("installing drivers and
                # runtime") on a box that no longer exists, and the idle
                # sweep skips 'booting' so nothing else ever said a word.
                #
                # 'failed', because the launch never became usable; and the
                # same observed-stop stamps _wait_until_active writes when it
                # catches this a few seconds earlier, because the evidence is
                # identical - the row's own provider answered, for minutes,
                # and this id was not in the answers.
                self.db.update_launch(
                    launch["id"], status="failed",
                    error="the machine disappeared from the cloud while it "
                          "was still starting; Manifold did not terminate it.",
                    terminated_at=utcnow(), resolved_at=utcnow(),
                )
                self._worklog_instance(
                    launch, instance_id,
                    "disappeared from the provider while still provisioning")
                self.db.record_audit(
                    "backend", "external_termination_detected",
                    f"launch {launch['id']}: instance {instance_id} vanished "
                    f"while still booting; the launch was closed as failed "
                    f"rather than left counting up forever",
                )
            elif ((status == "failed" or (status == "terminated"
                                          and launch.get("resolved_at")))
                    and instance is not None
                    and instance.status == "active"
                    and self._is_newest_holder(launch, instance_id)
                    and self._is_same_machine(launch)):
                # ORPHAN: the launch gave up (usually a boot timeout) but the
                # instance came up anyway and is billing. Repair the status
                # only from a genuinely ACTIVE instance — repairing a
                # booting/unhealthy one re-enters the boot pipeline with no
                # waiter behind it. Deliberately NOT stamping active_at: we
                # never saw this boot finish, and inventing the timestamp
                # would fabricate the very boot_seconds figure we publish to
                # show how much of the bill is boot.
                #
                # Only the NEWEST row with this id (review, round four). On
                # GCP the id is the instance name, and a newer launch of a
                # reused name has the same one: the machine is that
                # launch's, and repairing an older failed launch from it
                # would give one machine two active rows.
                #
                # The same for a row this sweep closed because one list did
                # not have the machine (Phase 160). An end that was written
                # down is taken back, or a running machine costs $0 from
                # then on. With it goes the error, which says that the
                # machine is gone. The error of a boot that took too long
                # stays, because that is still true.
                ended = launch.get("terminated_at")
                fields = {"status": "active", "terminated_at": None,
                          "resolved_at": None}
                if ended:
                    fields["error"] = None
                self.db.update_launch(launch["id"], **fields)
                self.db.record_audit(
                    "backend", "orphan_repaired",
                    f"launch {launch['id']}: instance {instance_id} is alive "
                    + (f"although its end was recorded at {ended}; the end "
                       f"was taken back" if ended
                       else "despite a failed launch row; status repaired to "
                            "active")
                    + " so its cost is counted",
                )
                node = self.db.cluster_node_for_launch(launch["id"])
                if node:
                    # The sweep on the timer leaves an ended cluster alone.
                    self.sweep_cluster_now(node["cluster_id"])
            elif (status == "failed" and instance is None
                    and launch.get("launched_at")
                    and not launch.get("resolved_at")):
                # It started, and it is gone, and nobody watched it stop.
                # Record WHEN WE FOUND OUT, in its own column: that freezes
                # the upper bound of the cost range instead of letting it
                # grow with the clock forever.
                self.db.update_launch(launch["id"], resolved_at=utcnow())
                self.db.record_audit(
                    "backend", "launch_cost_bounded",
                    f"launch {launch['id']}: instance {instance_id} is gone "
                    f"and its stop was never observed; cost bounded as a "
                    f"range rather than guessed",
                )

    def _took_too_long(self, seconds: float, limit: float) -> bool:
        """Is a time limit over, and did we watch long enough to say so? The
        first look after a sleep of this computer, or after a start of the
        app, found every limit over and called a healthy launch failed: its
        machine ran on, and the job it was for was given up (Phase 259)."""
        return seconds >= limit and self.awake.long_enough(limit)

    def _missing_for_long(self, instance_id: str) -> bool:
        """Has a booting machine been missing from its cloud's answers for so
        long that it is gone (Phase 174)? Asked each time one lacks it.

        One answer is no evidence: a launch was closed in the second it was
        made, because the list did not have the machine yet. It ran for 34
        minutes before anybody knew."""
        now = time.monotonic()
        since = self._not_listed_since.setdefault(instance_id, now)
        if not self._took_too_long(now - since, BOOTING_NOT_LISTED_SECONDS):
            return False
        del self._not_listed_since[instance_id]
        return True

    def _is_newest_holder(self, launch: dict, instance_id: str) -> bool:
        """Is `launch` the newest launch row that has `instance_id`?

        Always, where the cloud issues ids: no two rows share one. On GCP
        the id is the instance name, which can be used again, and the
        machine listed under it belongs to the newest row that has it
        (db.find_launch_by_instance)."""
        newest = self.db.find_launch_by_instance(instance_id)
        return newest is None or newest["id"] == launch["id"]

    def _is_same_machine(self, launch: dict) -> bool:
        """Is a machine that is listed now under this launch's id the
        launch's own?

        Yes, unless the launch was seen to end on a cloud whose ids are
        names (GCP). A name can be used again there, so what runs under it
        now may be another machine, started by somebody else."""
        cloud = dict(self.providers.items()).get(
            launch.get("provider") or "lambda")
        return not (getattr(cloud, "instance_id_is_name", False)
                    and (launch.get("terminated_at")
                         or launch.get("resolved_at")))

    def _write_down_our_ending(self, launch: dict, row: dict) -> None:
        """Its cloud was told to end this machine and lists it no more; only
        the answer was never heard, because Manifold ended or the network did.
        The log and the bell said "Manifold did not end it" (Phase 581)."""
        instance_id = launch["lambda_instance_id"]
        self.db.update_launch(launch["id"], status="terminated",
                              terminated_at=row["sent_at"], resolved_at=utcnow())
        self._worklog_instance(launch, instance_id, row["choices"]["reason"] or
                               f"requested by {row['asked_by'] or 'backend'}")
        self.db.delete_endpoints_for_instance(instance_id)
        self.db.forget_scratch_caches(instance_id)
        self.db.record_audit(
            row["asked_by"] or "backend", "instance_terminated",
            f"{instance_id}; told its cloud at {row['sent_at']}, whose answer never "
            f"arrived; it is not listed any more")
        self.db.forget_endings(instance_id)

    def _settle_unconfirmed_create(self, launch: dict, live: dict,
                                   gone: dict | None = None) -> None:
        """Find out what a create with an unknown outcome did (see
        _record_unconfirmed_create). Called only when the launch's own
        provider has just been listed in full. `live` holds the machines
        that listing shows running; `gone` the ones it shows stopped or
        stopping (Lambda lists a terminated box for a while).

        A CANDIDATE is a machine on that provider that carries the recorded
        name and belongs to no launch row. "Belongs to" is the row that
        has its instance id, with one exception (review, round four): on a
        cloud whose instance id is the instance NAME (GCP, see
        CloudProvider.instance_id_is_name) a RUNNING machine does not
        belong to a row that was seen to end before this create was sent.
        That row describes an earlier machine of the same name, and
        counting it as the holder hid the very machine this create made.

        - Another launch of this install may have made a candidate: a
          create under the same name in flight right now (its row has no
          instance id until the answer arrives), or another unsettled
          unconfirmed create (db.open_creates_named). Which launch the
          machine belongs to cannot be told from a name, so nothing is
          written and the row keeps saying a machine may exist. Review,
          round three: Lambda deploy names repeat (`serve-<model>`), and
          this used to bind the machine to whichever row the sweep reached
          first: two rows for one machine (double spend, a false "terminated
          outside Manifold" later), or the wrong principal's row, with the
          creator's row stamped "nothing was started".
        - Exactly one running candidate: the create did go through. It is
          bound to this launch (instance id, launched type, rate, and the
          time of the create call as launched_at, the earliest it can have
          started billing), so it is counted in spend, reaped when idle,
          and repaired to active by the orphan rule below once it is up.
          Left alone it would have been adopted as a box "launched outside
          Manifold", with keep-alive on and no cost.
          The launch then goes on where it stopped: it waits for the boot and
          the setup, and what was queued for it runs there (Phase 298). A node
          of a cluster does not: its cluster was given up when it failed.
        - None running and exactly one already stopped (someone terminated
          it in the cloud's console, as the launch's error invites, before
          any sweep saw it run): bound the same way, with resolved_at, so
          its cost is the bounded range of a box nobody watched stop
          instead of nothing at all.
        - None at all, and the grace period since the create call has
          passed: nothing was started, as far as any listing can show.
          resolved_at is stamped, which is what lets an autowake alias
          wake again. The audit row says what the listing showed: nothing
          of that name, or only machines that belong to other launches.
        - More than one: which one is ours cannot be told. Nothing is
          written, and the row keeps saying a machine may exist.
        """
        provider = launch.get("provider") or "lambda"
        name = launch.get("create_unconfirmed_name") or ""
        sent_at = launch["create_unconfirmed_at"]
        cloud = dict(self.providers.items()).get(provider)
        ids_are_names = bool(getattr(cloud, "instance_id_is_name", False))

        def named(machines: dict | None, *, running: bool) -> tuple[list,
                                                                    list]:
            """The listed machines that carry the recorded name, as
            (free, held): `free` belong to no launch row, `held` are
            (machine, row) pairs."""
            free, held = [], []
            for inst in (machines or {}).values():
                if ((getattr(inst, "provider", None) or "lambda") != provider
                        or not name or inst.name != name):
                    continue
                row = self.db.find_launch_by_instance(inst.id)
                if (row is not None and running and ids_are_names
                        and _seen_ended_by(row, sent_at)):
                    # The id is the NAME here, and the newest row that has
                    # it was seen to end before this create was sent. What
                    # runs under the name now is taken to have been made
                    # after that, so it is not that row's machine. Review,
                    # round four: GCE takes a name again once its instance
                    # is deleted, and an ended launch of a reused name
                    # hid the machine a lost create had made. (Since Phase
                    # 544 only a typed "manifold-..." comes twice.)
                    # The row was settled as "nothing was started" while
                    # the box ran, attributed to the old launch.
                    #
                    # Running machines only. One listed as stopping under
                    # an ended row's id may be that row's own machine on
                    # its way out, so there the id is still trusted. And
                    # only where ids are names: a cloud that issues ids
                    # never hands one out twice, so a row with the id is
                    # that machine's row whatever state either is in.
                    # (The one way this is wrong is recorded in
                    # DECISIONS.md, round four: an instance stopped, not
                    # deleted, outside Manifold and started again.)
                    row = None
                if row is None:
                    free.append(inst)
                else:
                    held.append((inst, row))
            return free, held

        matches, held_running = named(live, running=True)
        stopped, held_stopped = named(gone, running=False)
        if matches:
            stopped = []        # a stopped one matters only with none running

        def ambiguous(why: str) -> None:
            if launch["id"] not in self._ambiguous_creates:
                logger.warning("launch %s: %s; not choosing", launch["id"],
                               why)
            self._ambiguous_creates[launch["id"]] = why

        if matches or stopped:
            others = self.db.open_creates_named(provider, name,
                                                exclude_id=launch["id"])
            if others:
                ambiguous(
                    f"a machine named {name!r} on {provider} may come from "
                    f"this launch's create or from launch(es) "
                    f"{', '.join(o['id'] for o in others)}")
                return
        found = matches or stopped
        if len(found) == 1:
            inst = found[0]
            goes_on = (not stopped
                       and self.db.cluster_node_for_launch(launch["id"]) is None)
            fields: dict = {
                "lambda_instance_id": inst.id,
                "launched_type": getattr(inst, "instance_type", None)
                or launch["requested_type"],
                "launched_at": sent_at,
                "error": (f"{launch.get('error') or 'launch failed'} "
                          f"The create did go through: instance {inst.id} "
                          f"was found on {cloud_name(provider)} and belongs to this "
                          f"launch"
                          + (", already stopped." if stopped else ".")),
            }
            if goes_on:
                fields.update(status="booting", error=None)
            if getattr(inst, "hourly_rate_cents", 0):
                fields["hourly_rate_cents"] = inst.hourly_rate_cents
            if stopped:
                # Seen stopped, never seen stop: the time is not known, so
                # resolved_at bounds the cost and terminated_at stays empty.
                fields["resolved_at"] = utcnow()
            self.db.update_launch(launch["id"], **fields)
            self.db.name_machine(inst.id, short_gpu(
                getattr(inst, "gpu_description", ""), fields["launched_type"]))
            self._ambiguous_creates.pop(launch["id"], None)
            self.db.record_audit(
                "backend", "unconfirmed_create_found",
                f"launch {launch['id']}: instance {inst.id} named '{name}' "
                f"on {provider} came from its unconfirmed create; "
                + ("it was already stopped when first seen, so its cost is "
                   "bounded as a range" if stopped else
                   "bound to the launch so it is counted and idle-stopped"
                   + (", and the launch goes on" if goes_on else "")))
            if goes_on:
                self._resume(self.db.get_launch(launch["id"]))
            return
        if found:
            ambiguous(f"{len(found)} machines named {name!r} on {provider} "
                      f"have no launch row, and which one this launch's "
                      f"create made cannot be told")
            return
        waited = _interval_seconds(sent_at, utcnow())
        if waited is None or waited < UNCONFIRMED_CREATE_GRACE_SECONDS:
            return
        self.db.update_launch(
            launch["id"], resolved_at=utcnow(),
            error=(launch.get("error") or "").split(_NOT_KNOWN)[0].rstrip(".")
            + f". {cloud_name(provider)} has listed no machine for this launch since, so as "
              f"far as that shows none was started.")
        # The audit row states what THIS listing showed (review, round
        # four). It used to say no machine of that name was listed even
        # when one was and belonged to another launch (deploy names
        # repeat), and after a machine the sweep had declined to choose
        # an owner for had gone.
        held = ([(inst, row, "running") for inst, row in held_running]
                + [(inst, row, "stopped") for inst, row in held_stopped])
        earlier = self._ambiguous_creates.pop(launch["id"], None)
        after = f"{waited:.0f}s after its unconfirmed create was sent"
        nothing = ("so Manifold concludes nothing was started (a machine "
                   "removed before any listing showed it could not be seen)")
        if held:
            detail = (
                f"{after}, every machine named '{name}' that {provider} "
                f"lists carries the instance id of another launch ("
                + "; ".join(f"{inst.id}, {state}, launch {row['id']}"
                            for inst, row, state in held)
                + f") and none without a launch is listed, running or "
                  f"stopped, {nothing}")
        elif earlier:
            detail = (
                f"{after}, no machine named '{name}' is listed on "
                f"{provider}, running or stopped. One was listed at an "
                f"earlier sweep and was not bound to this launch, because "
                f"{earlier}. Manifold stops looking: the launch is closed "
                f"with no machine and no cost of its own")
        else:
            detail = (
                f"{after}, no machine named '{name}' is listed on "
                f"{provider}, running or stopped, {nothing}")
        self.db.record_audit("backend", "unconfirmed_create_resolved",
                             f"launch {launch['id']}: {detail}")

    # -- terminations that a stop cut short (Phase 581) --------------------------------

    def being_ended(self) -> set[str]:
        """The machines that somebody asked to end, and that is not over."""
        return {row["instance_id"] for row in self.db.endings() if row["asked_by"]}

    def finish_endings(self) -> None:
        """At a start: go on with what was asked of the last backend. The
        machine costs money, and whoever asked believes that it is gone."""
        newest: dict[str, dict] = {}
        for row in self.db.endings():
            if row["instance_id"] in newest:        # asked twice, ended once
                self.db.forget_ending(newest[row["instance_id"]]["id"])
            newest[row["instance_id"]] = row
        for instance_id, row in newest.items():
            if instance_id not in self._left_endings:
                self._left_endings[instance_id] = asyncio.create_task(
                    self._finish_ending(row))

    async def _finish_ending(self, row: dict) -> None:
        instance_id = row["instance_id"]
        try:
            if await self._can_go_on(row):
                await self._end_after_all(row)
        except asyncio.CancelledError:
            raise                       # stopped again: the row stays
        except Exception:   # noqa: BLE001 - it says so in the log and stays as it is
            logger.exception("could not go on ending %s", instance_id)
        with going_on("forget a termination that is over"):
            self.db.forget_ending(row["id"])

    async def _can_go_on(self, row: dict) -> bool:
        """Wait for the connection: without it nobody can save the files, and
        terminate() would go ahead all the same."""
        instance_id, waited = row["instance_id"], 0.0
        while True:
            if self._has_ended(instance_id, self.db.find_launch_by_instance(instance_id)):
                return False            # the sweep has written it down
            listed = instance_id in (self._live_ids or ())
            if not row["asked_by"]:
                if listed or waited >= ENDING_WAITS_SECONDS:
                    return False        # the backend's own: it decides again
            elif (self.connection_state(instance_id) == ConnectionState.CONNECTED
                    or row["choices"]["force"] and listed):
                return True
            elif waited >= ENDING_WAITS_SECONDS:
                launch = self.db.find_launch_by_instance(instance_id)
                if listed or not self._may_conclude(launch, self._listed_providers or set()):
                    self._say_it_still_runs(instance_id, "it has no connection to it, so it "
                                                         "cannot save its files first")
                return False
            await asyncio.sleep(ENDING_LOOKS_EVERY_SECONDS)
            waited += ENDING_LOOKS_EVERY_SECONDS

    async def _end_after_all(self, row: dict) -> None:
        instance_id, choices = row["instance_id"], row["choices"]
        name = self.db.machine_name(instance_id)
        launch = self.db.find_launch_by_instance(instance_id) or {}
        self.db.note("backend", "termination_goes_on",
                     f"{instance_id}: asked for by {row['asked_by']} at {row['asked_at']}, and "
                     f"cut short when Manifold ended")
        try:
            result = await self.terminate(
                instance_id, force=choices["force"], caller=row["asked_by"],
                confirm_owner=launch.get("created_by") or "",
                lose_home_files=choices["lose_home_files"],
                save_here=choices["save_here"], reason=choices["reason"])
        except HomeFilesAtRisk as exc:
            self._say_it_still_runs(instance_id, f"{describe_home(exc.home)}, would be "
                                                 f"deleted with it")
        except TerminationBlocked:
            pass            # the bell says which files, or that it is turned off
        except Exception as exc:   # noqa: BLE001 - whatever it is, the machine costs money
            self._say_it_still_runs(instance_id, str(exc) or type(exc).__name__)
        else:
            report = result["rescue"]
            if self.notifier is not None:
                self.notifier.notify(
                    "ran_unwatched", f"{name} is ended now",
                    f"Manifold was closed before it was done with that, so it went on at "
                    f"this start: "
                    f"{'nothing was saved, as asked' if report is None else summarize(report)}.",
                    ref=instance_id)

    def _say_it_still_runs(self, instance_id: str, why: str) -> None:
        if self.notifier is None:
            return
        rate = (self.db.find_launch_by_instance(instance_id) or {}).get("hourly_rate_cents")
        runs = "still runs" if instance_id in (self._live_ids or ()) else "may still run"
        self.notifier.notify(
            "ran_unwatched", f"{self.db.machine_name(instance_id)} {runs}",
            f"Manifold was closed while this machine was being ended, and could not go on "
            f"with that: {why}.{f' It costs ${rate / 100:.2f} an hour.' if rate else ''} End it again on "
            f"the Machines page.", ref=instance_id)

    async def shutdown(self) -> None:
        """Close background tasks and connections (instances keep running)."""
        self.closing = True
        for task in self._left_endings.values():
            task.cancel()
        await asyncio.gather(*self._left_endings.values(), return_exceptions=True)
        if self._ends:      # the cloud is being told already: a few seconds
            await asyncio.wait(self._ends.values(), timeout=10)
        saving = [*self._rescues.values(), *self._ends.values()]
        for task in (*self._launch_tasks.values(), *saving):
            task.cancel()
        if saving:          # a copy that is cut off deletes what it wrote
            await asyncio.wait(saving, timeout=5)
        # Mesh checks first, while the connections are still up: a check
        # cancelled mid-delivery still removes its staged config (the
        # removal is shielded). Their in-memory keys go with them.
        mesh = [t for t in self._mesh_tasks.values() if not t.done()]
        for task in mesh:
            task.cancel()
        if mesh:
            await asyncio.gather(*mesh, return_exceptions=True)
        self._mesh_tasks.clear()
        self._mesh_runtime.clear()
        for conn in list(self.connections.values()):
            await conn.close()
        self.connections.clear()
        await self.clouds.close()

    # -- launch pipeline ---------------------------------------------------------

    def _validate_mode(self, mode: str) -> None:
        if mode not in CONNECTION_MODES:
            raise LaunchRejected(
                400,
                f"Unknown connection mode '{mode}'. "
                f"Valid modes: {', '.join(CONNECTION_MODES)}",
                reason_code="mode",
            )
        if mode == "tailscale" and not self.settings.tailscale_authkey:
            raise LaunchRejected(
                400,
                "Connection mode 'tailscale' is unavailable: TAILSCALE_AUTHKEY "
                "is not set in .env. Add one or use direct-ssh.",
                reason_code="mode",
            )

    async def _run_launch(self, plan: LaunchPlan) -> None:
        try:
            launched = await self._launch_with_retry(plan)
            if launched is None:
                return  # already marked failed
            instance_id, launched_type = launched
            instance = await self._wait_until_active(plan, instance_id)
            if instance is None:
                return
            await self._establish_connection(plan, instance)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("launch %s crashed", plan.launch_id)
            self._launch_crashed(plan.launch_id, f"internal error: {exc}")

    def _launch_crashed(self, launch_id: str, error: str) -> None:
        """A mistake of Manifold's own ended a launch (Phase 457). Its machine
        may run all the same: that was said nowhere. One that is ready already,
        or was ended meanwhile, stays what it is."""
        launch = self.db.get_launch(launch_id)
        if launch is None or launch["status"] not in ("launching", "retrying", "booting"):
            return
        machine = launch["lambda_instance_id"]
        if machine:
            error = f"{error.rstrip('.')}; its machine{_MAY_RUN}"
        self.db.update_launch(launch_id, status="failed", error=error)
        if machine:
            self._ring_unfinished(launch_id)

    async def _launch_with_retry(self, plan: LaunchPlan) -> tuple[str, str] | None:
        """Try candidates with backoff. Returns (instance_id, type) or None.

        It stops early when the cloud's own live list agrees with its refusal
        (Phase 201). Trying again is for a list that says there is a machine,
        and for a cloud that does not say."""
        policy = self.settings.launch
        attempts = turned_away = unreached = 0
        types: dict | None = None        # what the cloud listed last
        for round_no in range(policy.max_attempts):
            waiting = list(plan.types_to_try)
            while waiting:
                candidate = waiting.pop(0)
                # Terminated while we were backing off? terminate_cluster
                # closes pending rows (and cancels tasks, but a cancel can
                # lose the race); creating an instance now would bill for a
                # box whose row already says terminated. Abort cleanly.
                launch_rec = self.db.get_launch(plan.launch_id)
                if launch_rec and launch_rec["status"] == "terminated":
                    return None
                attempts += 1
                self.db.update_launch(plan.launch_id, attempts=attempts)
                p_name = launch_rec['provider'] if launch_rec else 'lambda'
                cloud = self.providers.get_provider(p_name)
                # The name THIS create sends (review, round three). Asked
                # for before the call because it is also the boot script's
                # hostname (a tailscale box joins the tailnet under it, and
                # Manifold dials the name the cloud reports) and the name
                # stamped below. The same as plan.name except where the
                # cloud needs its own (Shadeform and Google: fitting,
                # unique per create).
                namer = getattr(cloud, "create_name", None)
                create_name = namer(plan.name) if callable(namer) \
                    else plan.name
                # Built BEFORE the create call, outside its try: a failure
                # here is Manifold's own and sent nothing, so it must never
                # be read as a create whose outcome is unknown.
                user_data = build_user_data(
                    # Only a launch that joins a tailnet carries the key:
                    # one in tailscale connection mode, or a node of a
                    # cluster whose mesh is tailscale (Phase 118: the mesh
                    # is its own axis, whatever the connection mode).
                    tailscale_authkey=(
                        self.settings.tailscale_authkey
                        if plan.connection_mode == "tailscale"
                        or plan.mesh_mode == "tailscale" else ""
                    ),
                    hostname=create_name,
                    # The account this cloud's images log in as (Phase
                    # 117). None on Lambda and GCP, whose script is
                    # unchanged.
                    login_user=(getattr(cloud, "boot_login_user", None)
                                or DEFAULT_LOGIN_USER),
                    # Phase 118: the host firewall, first, for a node of
                    # a multi-node cluster; None everywhere else, which
                    # leaves the script byte for byte as it was.
                    cluster_mesh_mode=plan.mesh_mode,
                    cluster_mesh_port=plan.mesh_port,
                )
                # Stamped BEFORE the call, cleared once the call's outcome
                # is known (review, round three). While it is set on a
                # launching/retrying row, a create may be in flight under
                # this name, so:
                # - a backend restart (or crash) that cancels the call is
                #   recorded by resume_pending_launches as a create whose
                #   outcome is unknown, not as "interrupted before an
                #   instance was created", which nobody could know;
                # - the reconcile sweep never binds a machine of this name
                #   to ANOTHER launch's unconfirmed create while this one
                #   may be the one that made it.
                sent_at = utcnow()
                self.db.update_launch(
                    plan.launch_id, create_unconfirmed_at=sent_at,
                    create_unconfirmed_name=create_name)
                try:
                    instance_id = await cloud.launch_instance(
                        instance_type=candidate,
                        region=plan.region,
                        ssh_key_names=[plan.ssh_key_name],
                        # Primary first, then the extras (Phase 103). The
                        # provider API has always taken a list; validation
                        # guarantees extras only exist with a primary, so a
                        # scratch launch still sends [].
                        filesystem_names=(
                            [plan.filesystem, *plan.extra_filesystems]
                            if plan.filesystem else []),
                        name=create_name,
                        user_data=user_data,
                    )
                except ProviderCreateUnconfirmed as err:
                    # The adapter could not find out whether its create
                    # started a machine. Before ProviderError: it IS one,
                    # but "nothing was started" is exactly what it is not.
                    self._record_unconfirmed_create(
                        plan.launch_id, p_name,
                        err.instance_name or create_name, str(err),
                        sent_at=sent_at)
                    return None
                except ProviderCapacityError as err:
                    # GCE "resource pool exhausted": same transient shape as
                    # Lambda's insufficient-capacity, same treatment.
                    logger.info(
                        "launch %s: provider capacity for %s (attempt %d)",
                        plan.launch_id, candidate, attempts)
                    self.db.update_launch(
                        plan.launch_id, status="retrying",
                        error=f"attempt {attempts}: {err}",
                        **_NO_CREATE_PENDING)
                    continue
                except ProviderTurnedAway as err:
                    if turned_away < LAUNCH_TURNS:
                        turned_away += 1
                        attempts -= 1
                        waiting.insert(0, candidate)
                        await self._ask_later(
                            plan, attempts, f"{err}; this one waits for its turn")
                        continue
                    self.db.update_launch(
                        plan.launch_id, status="failed",
                        error=f"{err}. It was asked {turned_away + 1} times, and no "
                              f"machine was started. Try again later.",
                        **_NO_CREATE_PENDING)
                    return None
                except ProviderAuthRefused as err:
                    # Before ProviderUnreachable, which it is for everybody who
                    # lists machines. It is an answer: asking again changes
                    # nothing until a person did what it says (Phase 550).
                    self.db.update_launch(
                        plan.launch_id, status="failed", error=str(err),
                        **_NO_CREATE_PENDING)
                    return None
                except (httpx.ConnectError, httpx.ConnectTimeout,
                        ProviderUnreachable) as err:
                    # It never got there, so nothing was started (Phase 294).
                    # The name of an httpx error only: its text can quote
                    # the request.
                    said = (str(err).rstrip(".") if isinstance(err, ProviderError)
                            else type(err).__name__)
                    if unreached < UNREACHED_TURNS:
                        unreached += 1
                        attempts -= 1
                        waiting.insert(0, candidate)
                        await self._ask_later(
                            plan, attempts, f"{cloud_name(p_name)} cannot be reached ({said}); "
                                            f"it is asked again")
                        continue
                    self.db.update_launch(
                        plan.launch_id, status="failed",
                        error=f"could not reach {cloud_name(p_name)} to create the "
                              f"machine ({said}); nothing was sent.",
                        **_NO_CREATE_PENDING)
                    return None
                except ProviderError as err:
                    # Not transient (quota, bad config): the message already
                    # carries the fix, so retrying would only obscure it.
                    self.db.update_launch(
                        plan.launch_id, status="failed", error=str(err),
                        **_NO_CREATE_PENDING)
                    return None
                except LambdaAPIError as err:
                    if err.is_capacity_error:
                        logger.info(
                            "launch %s: no capacity for %s (attempt %d)",
                            plan.launch_id, candidate, attempts,
                        )
                        self.db.update_launch(
                            plan.launch_id, status="retrying",
                            error=f"attempt {attempts}: no capacity for "
                                  f"{candidate} in {plan.region}",
                            **_NO_CREATE_PENDING,
                        )
                        continue
                    if err.is_turned_away and turned_away < LAUNCH_TURNS:
                        # Nothing was started, and it says nothing about what
                        # is free: the same type again, as the same attempt.
                        turned_away += 1
                        attempts -= 1
                        waiting.insert(0, candidate)
                        await self._ask_later(
                            plan, attempts,
                            "Lambda takes only a few launches a minute; "
                            "this one waits for its turn")
                        continue
                    if err.status >= 500:
                        # Lambda failed while handling the create. It may
                        # have started the machine before it failed, so
                        # this is not "nothing was started".
                        self._record_unconfirmed_create(
                            plan.launch_id, p_name, create_name,
                            f"Lambda answered the create with HTTP "
                            f"{err.status} ({err.code}: {err.message})",
                            sent_at=sent_at)
                        return None
                    # Non-capacity errors are not retryable: fail loudly.
                    self.db.update_launch(
                        plan.launch_id, status="failed",
                        error=f"Lambda refused the launch: {err.said} ({err.code})",
                        **_NO_CREATE_PENDING,
                    )
                    return None
                except Exception as err:   # noqa: BLE001 - classified here
                    # Anything the adapter did not classify: a timeout or a
                    # dropped connection on the create call, a reply that
                    # was not JSON (the Lambda client lets these through).
                    # The request may have reached the cloud and started a
                    # machine before the answer was lost. It used to fall
                    # through to _run_launch's catch-all as an "internal
                    # error" with no instance id, which every reader took
                    # for "nothing was started": an autowake alias then
                    # launched a second box on top of the first.
                    logger.warning(
                        "launch %s: create call on %s ended in %s; its "
                        "outcome is unknown", plan.launch_id, p_name,
                        type(err).__name__)
                    # The class name only: an arbitrary exception's text is
                    # not known to be free of request details.
                    self._record_unconfirmed_create(
                        plan.launch_id, p_name, create_name,
                        f"the create call ended in {type(err).__name__}",
                        sent_at=sent_at)
                    return None
                self.clouds.changed(p_name)
                self.db.update_launch(
                    plan.launch_id,
                    status="booting",
                    lambda_instance_id=instance_id,
                    launched_type=candidate,
                    hourly_rate_cents=plan.prices[candidate],
                    launched_at=utcnow(),
                    error=None,
                    # The answer arrived: nothing about this create is
                    # unknown any more. Same UPDATE as the instance id, so
                    # no reader ever sees the row with neither.
                    **_NO_CREATE_PENDING,
                )
                self.db.name_machine(instance_id, short_gpu(
                    plan.gpus.get(candidate, ""), candidate))
                return instance_id, candidate
            # A list that does not say what is in stock is read once.
            if types is None or self._in_stock(plan, types) is not None:
                types = await self._cloud_types(plan)
            if self._in_stock(plan, types) is False:
                break
            if round_no < policy.max_attempts - 1:
                delay = backoff_delay(
                    round_no, policy.backoff_base_seconds, policy.backoff_max_seconds
                )
                await asyncio.sleep(delay)
        if (self.db.get_launch(plan.launch_id) or {}).get("status") == "terminated":
            return None                  # ended while the cloud was asked
        hint = self._capacity_hint(plan, types)
        self.db.update_launch(
            plan.launch_id, status="failed",
            error=f"No capacity after {attempts} "
                  f"attempt{'' if attempts == 1 else 's'}: no "
                  f"{' or '.join(plan.types_to_try)} is free in {plan.region}. "
                  + (hint or ("Try again later or launch in another region."
                              if plan.fixed_type else
                              "Try again later, launch in another region, or "
                              "add fallback types in config.yaml.")),
        )
        return None

    async def _ask_later(self, plan: LaunchPlan, attempts: int, why: str) -> None:
        """Wait before the same type is asked for again, with nothing started."""
        self.db.update_launch(plan.launch_id, status="launching", attempts=attempts,
                              error=why, **_NO_CREATE_PENDING)
        await asyncio.sleep(LAUNCH_TURN_SECONDS * random.uniform(1, 2))

    def _record_unconfirmed_create(self, launch_id: str, provider: str,
                                   name: str, detail: str, *,
                                   sent_at: str) -> None:
        """Close a launch whose create call has an unknown outcome.

        'failed', because the launch is over: nothing is waiting for a
        machine and no task will run on one. But NOT "nothing was
        started": create_unconfirmed_at/name say a machine named `name`
        may exist. The reconcile sweep settles it (_settle_unconfirmed_
        create) and autowake will not wake around it meanwhile
        (autowake.machine_may_be_up).

        `sent_at` is when the create call was made (stamped before it),
        the earliest a machine from it can have started billing."""
        self.db.update_launch(
            launch_id, status="failed",
            create_unconfirmed_at=sent_at, create_unconfirmed_name=name,
            error=(f"{detail.rstrip('.')}{_NOT_KNOWN} "
                   f"is unknown. Manifold looks for one named '{name}' on "
                   f"{cloud_name(provider)} and takes it on as this launch's if it "
                   f"appears, so it is counted and idle-stopped like any "
                   f"other; check the {cloud_name(provider)} console meanwhile and "
                   f"terminate it there if you do not want it."))
        self.db.record_audit(
            "backend", "launch_create_unconfirmed",
            f"launch {launch_id}: the create call on {provider} for "
            f"'{name}' did not confirm; a machine may exist")

    async def _cloud_types(self, plan: "LaunchPlan") -> dict | None:
        """The cloud's machine types by name, read now. None when it did not
        answer: that says nothing about what is free."""
        try:
            async with asyncio.timeout(ANSWER_SECONDS):
                cloud = self.providers.get_provider(plan.provider)
                return {t.name: t for t in await cloud.list_instance_types()}
        except Exception:   # noqa: BLE001 - it must never hide the refusal
            return None

    @staticmethod
    def _in_stock(plan: "LaunchPlan", types: dict | None) -> bool | None:
        """What the cloud's list says about this launch: True, one of its types
        is free in its region; False, none of them is; None, it does not say."""
        said = [types[name].capacity_in(plan.region) if name in types else None
                for name in plan.types_to_try] if types else [None]
        if any(said):
            return True
        return None if None in said else False

    def _capacity_hint(self, plan: "LaunchPlan", types: dict | None) -> str:
        """Name where the requested types DO have capacity right now, so the
        failure is actionable instead of a dead end. "" when the cloud did not
        say."""
        if types is None:
            return ""
        elsewhere: list[str] = []
        reported = False
        for name in plan.types_to_try:
            info = types.get(name)
            with_capacity = info.regions_with_capacity if info else []
            if with_capacity is None:
                continue        # GCP lists where a type is sold, not what is free
            reported = True
            regions = [r for r in with_capacity if r != plan.region]
            if regions:
                elsewhere.append(f"{name} in {', '.join(sorted(regions))}")
        if not reported:
            return self._offered_elsewhere(plan, types)
        if not elsewhere:
            free = self._free_instead(plan, list(types.values()))
            return ("None is free in any other region either: try again later"
                    + (f", or take another machine that is free now and has "
                       f"at least as much GPU memory: {free}." if free else ".")
                    + (f" Only a machine in {plan.region} can attach "
                       f"'{plan.filesystem}'." if free and plan.filesystem else ""))
        # The files are in this region, and the type asked for is not.
        free = (self._free_instead(plan, list(types.values()), only_region=True)
                if plan.filesystem else "")
        return ("Available right now: " + "; ".join(elsewhere)
                + ". Launch there; a filesystem can only be attached in its "
                  "own region."
                + (f" Free in {plan.region}, with at least as much GPU memory: "
                   f"{free}." if free else ""))

    @staticmethod
    def _offered_elsewhere(plan: "LaunchPlan", types: dict) -> str:
        """For a cloud that does not say what is free: where else it offers
        these types, the zones of the same region first. One zone can be full
        while the next one is not (Phase 447)."""
        if plan.filesystem:
            return (f"Try again later. '{plan.filesystem}' can only be attached "
                    f"in {plan.region}, so another zone needs a volume of its own.")

        def far(zone: str) -> tuple:
            return zone_to_region(zone) != zone_to_region(plan.region), zone

        offers = []
        for name in plan.types_to_try:
            zones = sorted((zone for zone in types[name].regions_available
                            if zone != plan.region), key=far) if name in types else []
            if zones:
                more = f" and {len(zones) - 5} more" if len(zones) > 5 else ""
                offers.append(f"{name} in {', '.join(zones[:5])}{more}")
        return offers and (
            f"This cloud does not say what is free. It also offers "
            f"{'; '.join(offers)}: one of them can have it while this one is "
            f"full. Launch there, or try again later.") or ""

    def _free_instead(self, plan: "LaunchPlan", types: list, *,
                      only_region: bool = False) -> str:
        """What else this launch's owner could take now (estimates.free_instead).
        Advice: a new launch goes through every guard. A machine that policy or
        its price alone rules out is not named."""
        if plan.mesh_mode is not None:
            # A node of a cluster needs as many of them as the cluster has
            # nodes, and a catalog does not say how many are free.
            return ""
        launch = self.db.get_launch(plan.launch_id) or {}
        owner = launch.get("created_by")
        role = self._role_of(owner)

        def may_launch(spec, region: str) -> bool:
            return (spec.name not in plan.types_to_try
                    and self.price_over_budget(spec.price_in(region), owner) is None
                    and self.policy.allows_launch(
                        instance_type=spec.name, region=region,
                        hourly_rate_usd=spec.price_in(region) / 100.0,
                        max_lifetime_seconds=launch.get("max_lifetime_seconds"),
                        role=role) is None)

        # Without a filesystem no region is better than another.
        return free_instead(types, plan.types_to_try[0],
                            plan.region if plan.filesystem else "",
                            may_launch=may_launch, only_region=only_region)

    async def _wait_until_active(
        self, plan: LaunchPlan, instance_id: str
    ) -> InstanceInfo | None:
        policy = self.settings.launch
        loop = asyncio.get_running_loop()
        # The boot timeout is time on the clock since this wait began
        # (review, round four). It used to be a SUM: of the pauses
        # (boot_poll_seconds each) and, since round three, of the reads
        # that got no answer. A read that did answer was never counted,
        # so a cloud that takes 20 s to say "still creating" held a launch
        # in 'booting', and its concurrency slot, about three times
        # boot_timeout_seconds; and with boot_poll_seconds: 0 the sum
        # never grew, so the wait polled without a pause and without end.
        started = loop.time()

        def waited() -> float:
            return loop.time() - started

        def settled() -> bool:
            row = self.db.get_launch(plan.launch_id)
            return bool(row) and row["status"] in ("terminated", "failed")

        while True:
            launch_rec = self.db.get_launch(plan.launch_id)
            if settled():
                return None         # somebody else wrote down how it ended
            if instance_id in self._ending:
                # terminate() is at it and writes down how it ended. This
                # wait used to write "failed" over that.
                await asyncio.sleep(max(policy.boot_poll_seconds, 0.05))
                continue
            p_name = launch_rec['provider'] if launch_rec else 'lambda'
            try:
                instance = await self.providers.get_provider(
                    p_name).get_instance(instance_id)
            except Exception as exc:   # noqa: BLE001 - see below
                # Any error, not only ProviderUnreachable (Phase 159): Google's
                # library raises errors of its own for a 503 or a lost
                # connection, and each of them ended the launch.
                #
                # The read that got no answer counts toward the timeout
                # too (review, round three): it can take the client's own
                # timeout (30s on Shadeform) before it fails, and counting
                # only the pauses let a launch sit in 'booting', holding
                # its concurrency slot, about four times as long as
                # boot_timeout_seconds while reads kept timing out. Since
                # round four the clock counts it, like everything else.
                #
                # One read that got no answer (a timeout, a 5xx, a key the
                # provider refuses right now). The contract of this class
                # is "nothing was read, conclude nothing", and the machine
                # is booting and billing whatever this read says, so it is
                # NOT a failed launch: wait and ask again, inside the same
                # boot timeout. It used to fall through to _run_launch's
                # catch-all and mark the launch failed with an "internal
                # error" while the box went on booting with nobody waiting
                # for it. Shadeform raises this on every transient error
                # and boots can take an hour, so one 502 was the common
                # case there.
                # The class only, when it is not one of our own sentences.
                why = str(exc) if isinstance(exc, ProviderError) else ""
                why = why or type(exc).__name__
                logger.info("launch %s: could not read instance %s this "
                            "time: %s", plan.launch_id, instance_id, why)
                if instance_id in self._ending or settled():
                    continue
                if self._took_too_long(waited(), policy.boot_timeout_seconds):
                    self.db.update_launch(
                        plan.launch_id, status="failed",
                        error=f"the machine could not be seen to become "
                              f"active within {_span(policy.boot_timeout_seconds)}, "
                              f"and the last look failed ({why}); it{_MAY_RUN}",
                        ssh_unanswered_at=utcnow(),   # no connection was opened
                    )
                    self._ring_unfinished(plan.launch_id)
                    return None
                await asyncio.sleep(policy.boot_poll_seconds)
                continue
            if instance_id in self._ending or settled():
                # It was ended while the cloud answered (Phase 229): what
                # the answer says of it now is no failed launch, and no
                # machine to connect to.
                continue
            if instance is None and not self._missing_for_long(instance_id):
                await asyncio.sleep(policy.boot_poll_seconds)
                continue
            if instance is None:
                # OBSERVED: the provider we just launched through has not had
                # this instance for minutes. That is the best evidence in the
                # system, we were watching, so the stop is recorded as a fact rather
                # than left to the reconcile sweep to bound as a guess. The
                # LAUNCH still failed, so status and error are unchanged.
                self.db.update_launch(
                    plan.launch_id, status="failed",
                    error="the machine no longer exists at the cloud",
                    terminated_at=utcnow(), resolved_at=utcnow(),
                )
                return None
            self._not_listed_since.pop(instance_id, None)
            said = self._cloud_said.setdefault(instance_id, {})
            if instance.ip:
                said.setdefault("address", utcnow())
            if instance.status == "active":
                said.setdefault("active", utcnow())
            if instance.status == "active" and instance.ip:
                return instance
            if instance.status in BOOT_ABORT_STATUSES:
                # The cloud's own words for why, when it gave any (Shadeform
                # explains a failed creation in free text). Absent
                # otherwise: nothing is made up to fill the gap.
                detail = getattr(instance, "status_detail", None)
                fields: dict = {
                    "status": "failed",
                    "error": f"the cloud called the machine '{instance.status}' "
                             f"while it was starting"
                             + (f": {detail}" if detail else ""),
                    # It never became active, so no connection was ever
                    # opened: its SSH never answered Manifold (see the
                    # column in db.py; the cluster ceiling reads it).
                    "ssh_unanswered_at": utcnow(),
                }
                if instance.status in OBSERVED_STOP_STATUSES:
                    # Same observed stop as above: we watched it reach a
                    # status that means it is gone. An 'unhealthy' box gets
                    # no timestamps — it is still running, and still billing.
                    fields["terminated_at"] = fields["resolved_at"] = utcnow()
                self.db.update_launch(plan.launch_id, **fields)
                if "terminated_at" not in fields:
                    self._ring_unfinished(plan.launch_id)
                return None
            if self._took_too_long(waited(), policy.boot_timeout_seconds):
                self.db.update_launch(
                    plan.launch_id, status="failed",
                    error=f"the machine did not become active within "
                          f"{_span(policy.boot_timeout_seconds)}; it{_MAY_RUN}",
                    ssh_unanswered_at=utcnow(),   # no connection was opened
                )
                self._ring_unfinished(plan.launch_id)
                return None
            await asyncio.sleep(policy.boot_poll_seconds)

    async def _establish_connection(
        self, plan: LaunchPlan, instance: InstanceInfo
    ) -> None:
        """Open the managed connection, then hand the launch to the gate.

        This used to stamp active right here, one line after conn.start() -
        which is asynchronous and returns while the supervisor is still
        CONNECTING. So a launch reported "SSH is up; the instance is ready"
        before any SSH session existed, and on GCE it said that roughly six
        minutes before the box could run anything. Worse, active_at is the
        anchor of the max_active budget, whose contract explicitly excludes
        boot: ~500s of a 1800s budget was being spent booting.

        Nothing is stamped here now. The row stays 'booting' and the gate
        (sweep_provisioning) promotes it, from the row's own state, so a
        backend restart in the middle costs nothing.
        """
        self._open_connection(plan.connection_mode, instance)
        await self._await_provisioning(plan.launch_id, instance.id)

    async def _await_provisioning(self, launch_id: str,
                                  instance_id: str) -> None:
        """Drive the gate for one launch until it settles.

        The gate is a reconciler and the dispatcher calls the same function
        on its telemetry tick; this loop is only the fast path, so a launch
        does not sit in 'booting' for up to one telemetry interval after its
        box is ready. Everything it decides, it decides in sweep_provisioning
        and writes to the row - lose this task to a crash or a restart and
        the sweep picks the launch up exactly where it was.

        The one thing it owns alone: a box whose SSH NEVER answers has no
        connected_at, so the gate's budget never starts. Bounding that wait
        here (same budget, wall clock from when we opened the connection)
        keeps such a launch from hanging in 'booting' forever while it bills.

        And the loop itself is bounded by that same budget, unconditionally.
        Every other outcome is the gate's to decide and the gate writes it to
        the row, so once the budget is gone there is nothing left for this
        loop to add - it stops spinning and the telemetry tick, which is the
        reconciler, carries the row from there.
        """
        policy = self.settings.launch
        loop = asyncio.get_event_loop()
        started = loop.time()
        while True:
            launch = self.db.get_launch(launch_id)
            if launch is None or launch["status"] != "booting":
                return          # promoted, failed, or terminated by someone
            conn = self.connections.get(instance_id)
            if conn is None:
                return          # terminated: its connection was popped
            await self.sweep_provisioning(instance_id, conn)
            if self._took_too_long(loop.time() - started,
                                   policy.provisioning_timeout_seconds):
                if not (self.db.get_launch(launch_id) or {}).get("connected_at"):
                    self._fail_provisioning(
                        launch_id,
                        f"the machine did not accept an SSH connection within "
                        f"{_span(policy.provisioning_timeout_seconds)} of "
                        f"becoming active",
                        ssh_never_answered=True,
                    )
                return
            await asyncio.sleep(policy.boot_poll_seconds)

    def _provisioning_overdue(self, connected_at: str) -> bool:
        """Has this launch spent its whole provisioning budget?

        Measured from connected_at, which lives in the ROW: every branch of
        the gate that can decide to keep waiting asks this one question, and
        a backend restart resumes the same deadline instead of granting a
        fresh one (but see _took_too_long).
        """
        waited = _interval_seconds(connected_at, utcnow()) or 0.0
        return self._took_too_long(
            waited, self.settings.launch.provisioning_timeout_seconds)

    async def sweep_provisioning(self, instance_id: str, conn) -> None:
        """One asker at a time per instance; the work is in _sweep_provisioning.

        Skipping rather than queueing is right for a reconciler: the other
        caller is asking the same questions of the same box right now, and
        whatever it decides is written to the row. A skipped tick loses
        nothing - the next one asks again.
        """
        if instance_id in self._provisioning_sweeps:
            return
        self._provisioning_sweeps.add(instance_id)
        try:
            await self._sweep_provisioning(instance_id, conn)
        finally:
            self._provisioning_sweeps.discard(instance_id)

    async def _sweep_provisioning(self, instance_id: str, conn) -> None:
        """Promote one still-booting launch once its box is PROVISIONED.

        A RECONCILER, in the shape _sweep_bootstrap already uses: it asks
        questions of the row and the box on every tick and acts when they
        all hold, rather than firing at a transition. Three code paths open
        a connection (the launch pipeline, resume-after-downtime, adoption)
        and at every one of them the supervisor is still CONNECTING, so
        there is no moment at which "it is ready" could be decided.

        The launch stays in 'booting' throughout - no new status. The row IS
        the state, so a backend restart resumes the gate for free, the boot
        countdown and the dashboard's booting card keep working, and no
        client learns a new word.

        In order:
          0. no session right now -> nothing can be asked, so the only
             question left is the budget: a launch that answered SSH once
             and then dropped ages out here, because nothing else can. The
             deadline lives in the row, not in this process.
          1. stamp connected_at the first time SSH is up (the anchor for the
             provisioning budget, and the only new fact this writes early);
          2. ask for the init signal;
          3. present -> check this session can reach docker, redial if it
             cannot, then promote to active;
          4. absent but cloud-init says it finished -> promote with the
             failure recorded: waiting forever on a billing box is worse
             than an active box carrying a warning;
          5. absent and the budget is spent -> fail the row, and never
             terminate. Nobody has seen what is on that box, so destroying
             it here could destroy data to tidy up a status field.

        A launch carrying a GCP data volume (Phase 112) has one extra step
        between 3 and the promotion, and it INVERTS the trade in 4: the
        volume must be formatted-if-new and mounted, verified by
        `mountpoint -q`, before the row goes active - whatever the init
        signal says. "Promote with a warning" is right for a plain box,
        where the warning is the whole cost. An active row over an unmounted
        volume is fake persistence: jobs would write their outputs to the
        auto-delete boot disk believing them safe.
        """
        launch = self.db.find_launch_by_instance(instance_id)
        if launch is None:
            return              # adopted boxes have no row and stop here
        if launch["status"] == "active" and launch["error"]:
            await self._look_at_setup_again(launch, conn)
        if launch["status"] != "booting":
            return
        launch_id = launch["id"]
        connected_at = launch.get("connected_at")
        budget = self.settings.launch.provisioning_timeout_seconds
        if conn.state != ConnectionState.CONNECTED:
            # Normally not an error: the next tick asks again. But a
            # connection that answered ONCE and then dropped has a
            # connected_at, so `_await_provisioning`'s own bound (which fires
            # only while connected_at is NULL) no longer applies, and the
            # supervisor retries forever - the row sat in 'booting' with no
            # timeout ever written while the box billed. The budget is
            # anchored in the ROW, so it ages out here whichever tick gets
            # here first, and it survives a backend restart.
            if connected_at and self._provisioning_overdue(connected_at):
                self._fail_provisioning(
                    launch_id,
                    f"the machine answered SSH and then stopped answering: its "
                    f"connection has been {conn.state.value}, and it was not "
                    f"set up within {_span(budget)} of the first connection")
            return
        if not connected_at:
            connected_at = utcnow()
            self.db.update_launch(launch_id, connected_at=connected_at)
        signal = await self.provisioning_signal(
            conn, cloud_init_fallback=self.boot_script_via_cloud_init(launch))
        if signal in ("pending", "unknown"):
            if self._provisioning_overdue(connected_at):
                # "pending" and "unknown" both wait, and they are different
                # facts: one is the box saying "not yet", the other is
                # Manifold failing to ask it. The row that closes the launch
                # says which, because the next step differs (read the init
                # log / look at why the session died).
                detail = (
                    f"answered SSH but was not set up within "
                    f"{_span(budget)} (Manifold's setup script installs the "
                    f"driver and Docker after the first start; see "
                    f"/var/log/manifold-init.log there)"
                    + await self._setup_step(conn, ". It got as far as: ")
                    if signal == "pending" else
                    f"answered SSH, but the connection broke at each question "
                    f"for {_span(budget)}, so how far its setup came is not "
                    f"known")
                self._fail_provisioning(launch_id, f"the machine {detail}")
            return
        # The volume, BEFORE the docker check on purpose: a redial there
        # drops this session, and mkfs/mount issued into a session that is
        # being torn down would raise out of the gate. A mount is a kernel
        # fact, so it survives the redial that may follow.
        volume = self._volume_name_of(launch)
        if volume is not None:
            mounted, detail, terminal = await self._prepare_volume(
                instance_id, volume, conn, allow_format=True)
            if not mounted:
                if terminal or self._provisioning_overdue(connected_at):
                    # Same shape as every other provisioning failure: the row
                    # closes, the box is left alone. `terminal` short-circuits
                    # the budget for a state that provably cannot change by
                    # waiting (a foreign filesystem, an interrupted mkfs) -
                    # billing out twenty minutes to re-learn it would just be
                    # money. The detail names the volume's exact state,
                    # including whether mkfs was ever issued.
                    self._fail_provisioning(
                        launch_id,
                        f"the machine could not be given its data volume "
                        f"'{volume}': {detail}")
                return
        # Only on failure: a redial destroys every channel on the session,
        # and an unconditional cycle would kill a terminal somebody opened.
        if await self._docker_access_ok(conn) is False:
            conn.redial()
            self.db.record_audit(
                "backend", "connection_redialled",
                f"{instance_id}: this SSH session could not use the docker "
                f"socket (it was opened before cloud-init added the group), "
                f"so it was dropped for a fresh one")
            # "Active" is what a job, an agent and the two notes below wait
            # for, and they use the connection at once (Phase 434).
            for _ in range(REDIAL_SECONDS * 5):
                if conn.state == ConnectionState.CONNECTED:
                    break
                await asyncio.sleep(0.2)
        # Re-read before writing: a terminate that landed while we were
        # asking must not be overwritten back to active.
        current = self.db.get_launch(launch_id)
        if current is None or current["status"] != "booting":
            return
        fields: dict = {"status": "active", "active_at": utcnow()}
        if signal == "incomplete":
            fields["error"] = (
                "Manifold's setup of this machine did not complete"
                + await self._setup_step(conn, ". It stopped at: ")
                + ". The driver, Docker or the NVIDIA runtime may be missing, "
                  "so jobs may fail. Launch another one, or see "
                  "/var/log/manifold-init.log on the machine.")
            self.db.record_audit(
                "backend", "provisioning_incomplete",
                f"launch {launch_id}: instance {instance_id} promoted to "
                f"active with cloud-init finished and Manifold's init marker "
                f"absent - the box is up, its setup is not proven")
        self.db.update_launch(launch_id, **fields)
        if signal == "incomplete":
            self._ring_unfinished(launch_id)
        await self._record_boot_times(launch, instance_id, connected_at, conn)
        await self._record_silent_sidecar(instance_id, conn)

    async def _setup_step(self, conn, before: str) -> str:
        """`before` and the step where the machine's setup is or stopped, or
        nothing when the machine does not say."""
        try:
            _code, out, _err = await conn.run(SETUP_STEP_PROBE, timeout=10.0)
        except (ConnectionError, OSError):
            return ""
        step = describe_step(out)
        return before + step if step else ""

    async def _look_at_setup_again(self, launch: dict, conn) -> None:
        """A machine that went active without a finished setup, or was given
        up as too slow and still runs: once its setup has reached the end,
        somebody finished it or it was only slow, and what `error` says is
        over. One with a data volume keeps it: the end of the setup says
        nothing about that volume."""
        if (conn.state != ConnectionState.CONNECTED
                or self._volume_name_of(launch) is not None
                or await self.provisioning_signal(
                    conn, cloud_init_fallback=False) != "ready"):
            return
        self.db.update_launch(launch["id"], error=None)
        self.db.record_audit(
            "backend", "setup_finished_late",
            f"launch {launch['id']}: the setup of {launch['lambda_instance_id']} "
            f"has reached its end")

    def _ring_unfinished(self, launch_id: str) -> None:
        """A new machine costs money and cannot be used, or not fully. Nobody
        watches a launch for half an hour."""
        launch = self.db.get_launch(launch_id)
        if self.notifier is None or launch is None:
            return
        if launch["lambda_instance_id"] in self.db.auto_managed_instance_ids():
            return      # its job rings, and ends the machine (Phase 268)
        name = self.db.machine_name(launch["lambda_instance_id"])
        text = why_not_ready(launch["error"] or "")
        self.notifier.notify(
            "setup_incomplete", f"{name} is not ready to use",
            f"{text[:1].upper()}{text[1:]}. It costs money until it is ended.",
            ref=launch_id)

    async def _record_silent_sidecar(self, instance_id: str, conn) -> None:
        """If a machine that is ready does not answer, write down why (Phase
        149): on every gpu_1x_rtx6000 it was silent for a week, and nothing
        recorded that."""
        try:
            await self._sidecar_factory(conn).metrics()
            return
        except Exception as exc:   # noqa: BLE001 - the launch is active already
            why = str(exc) or type(exc).__name__
        self.db.record_audit(
            "backend", "sidecar_silent",
            f"{instance_id}: the machine is ready and does not answer Manifold's "
            f"questions, so there is no file browser: {why[:600]}")

    async def _record_boot_times(self, launch: dict, instance_id: str,
                                 connected_at: str, conn) -> None:
        """Say in the audit log where the boot time went. The launch is active
        already: whatever goes wrong here, it only means no such line."""
        said = self._cloud_said.pop(instance_id, {})
        try:
            _code, out, _err = await conn.run(BOOT_TIMES_PROBE, timeout=10.0)
        except (ConnectionError, OSError):
            return
        since = launch.get("launched_at") or ""
        until_answer = _interval_seconds(since, utcnow())
        until_connected = _interval_seconds(since, connected_at)
        if until_answer is None or until_connected is None:
            return
        text = describe_boot(
            out, until_answer=until_answer, until_connected=until_connected,
            until_address=_interval_seconds(since, said.get("address")),
            until_active=_interval_seconds(since, said.get("active")))
        if text is not None:
            self.db.record_audit("backend", "boot_times", f"{instance_id}: {text}")

    def _fail_provisioning(self, launch_id: str, detail: str, *,
                           ssh_never_answered: bool = False) -> None:
        """Close a launch that never became usable, WITHOUT touching the box.

        Same honest copy as the boot timeout: the instance is probably still
        running and still billing, and only a human can decide whether that
        is worth keeping. If it is alive, the reconcile sweep's orphan repair
        will flip this row back to active so its cost keeps being counted -
        which is exactly why the bootstrap sweep checks the init signal
        itself rather than trusting a row that says active.

        `ssh_never_answered` is passed only by the caller that knows it (the
        first connection never came up); it records ssh_unanswered_at, the
        positive evidence the cluster ceiling reads (see db.py).
        """
        launch = self.db.get_launch(launch_id)
        if launch is None or launch["status"] != "booting":
            return
        extra = {"ssh_unanswered_at": utcnow()} if ssh_never_answered else {}
        self.db.update_launch(
            launch_id, status="failed",
            error=f"{detail.rstrip('.')}; it{_MAY_RUN}",
            **extra,
        )
        self.db.record_audit(
            "backend", "provisioning_timeout",
            f"launch {launch_id}, instance {launch['lambda_instance_id']}: {detail}; "
            f"the instance was NOT terminated")
        self._ring_unfinished(launch_id)

    def boot_script_via_cloud_init(self, launch: dict | None) -> bool:
        """Is this launch's boot script run by cloud-init? Only then does
        cloud-init's "boot finished" say anything about it (see
        CloudProvider.boot_script_via_cloud_init). A row with no provider
        is Lambda's, and a provider that does not say is taken to be
        cloud-init: that is every cloud before Shadeform."""
        name = (launch or {}).get("provider") or "lambda"
        try:
            cloud = self.providers.get_provider(name)
        except ValueError:
            return True
        return getattr(cloud, "boot_script_via_cloud_init", True)

    async def provisioning_signal(self, conn, *,
                                  cloud_init_fallback: bool = True) -> str:
        """What the box says about its own setup, in one word.

        "ready"      Manifold's init marker is there: our boot script ran
                     to the last line, so everything it installs is
                     installed.
        "incomplete" cloud-init has finished but the marker is absent: the
                     script stopped somewhere. The box is as done as it will
                     ever be, and waiting longer only costs money.
        "pending"    neither: still working. Ask again next tick.
        "unknown"    the connection went away mid-question. Kept separate
                     from "pending" even though both callers wait: "we could
                     not ask" and "we asked and the box said no" are
                     different answers, and a caller that wanted to treat
                     them differently should not have to guess which it got.

        cloud_init_fallback=False (a cloud whose boot script is NOT run by
        cloud-init, i.e. Shadeform) never answers "incomplete": there,
        cloud-init finishing says nothing about our script, which may still
        be installing the driver or may have died at its first line. Only
        the marker counts, and a script that never writes it runs into the
        provisioning budget and fails the launch, which is the honest end.
        Treating boot-finished as "the script is over" there promoted every
        Shadeform box to active on the first tick SSH answered (review).
        """
        try:
            code, _out, _err = await conn.run(INIT_MARKER_PROBE, timeout=30.0)
            if code == 0:
                return "ready"
            if not cloud_init_fallback:
                return "pending"
            code, _out, _err = await conn.run(
                CLOUD_INIT_DONE_PROBE, timeout=30.0)
            return "incomplete" if code == 0 else "pending"
        except (ConnectionError, OSError):
            return "unknown"

    async def _docker_access_ok(self, conn) -> bool | None:
        """Can this SSH SESSION use the docker socket? None = could not ask.

        None is not False: a redial is a real cost (it drops every channel on
        the connection), and "we could not tell" is never grounds for paying
        it.
        """
        try:
            code, _out, _err = await conn.run(DOCKER_ACCESS_PROBE, timeout=30.0)
        except (ConnectionError, OSError):
            return None
        return code == 0

    # -- the volume transport (Phase 112) -----------------------------------

    @staticmethod
    def _volume_name_of(launch: dict) -> str | None:
        """The GCP data volume this launch carries, or None.

        A Lambda filesystem is already mounted by the provider before we
        ever see the box, so only GCP rows have anything to do here.
        """
        if (launch.get("provider") or "lambda") != "gcp":
            return None
        return (launch.get("filesystem") or "") or None

    async def assert_mounted_path(self, instance_id: str, remote_path: str, *,
                                  refusal: str) -> None:
        """Refuse to touch `remote_path` unless its volume is really mounted.

        The same guard the job wrapper and the rescue's rsync carry, for the
        two places a path under /lambda/nfs/<name> is used one command at a
        time instead of inside a wrapped shell line: the file upload (a
        write - SFTP CREATES the parent directory, so an unmounted path
        silently becomes a boot-disk directory and the audit row then asserts
        a durable location) and the persistent-file browse (a read, where an
        empty listing of the wrong directory says "this volume holds
        nothing" about a disk nobody looked at).

        Fail closed, and not only on exit 78: "we could not prove this is a
        mount" is not permission to write, which is the same rule the guard
        itself follows when `mountpoint` is missing entirely.

        `refusal` is the caller's own sentence about what did NOT happen -
        the consequences differ enough (nothing uploaded / nothing listed)
        that one generic line would be vaguer than either.

        A path with no volume under it (/workspace/ephemeral, or
        /lambda/nfs itself) has no mount to assert and returns quietly.

        On the upload path this ALSO protects the volume itself: a write
        that creates /lambda/nfs/<name> on the boot disk makes the mount
        refuse for good afterwards (mount_command will not mount over a
        non-empty unmounted directory), which fails every later launch
        carrying that volume.
        """
        name = vol.name_for_path(remote_path)
        if name is None:
            return
        path = vol.mount_path(name)
        conn = self.connections.get(instance_id)
        if conn is None:
            raise LaunchRejected(
                409, f"No managed connection to {instance_id}, so Manifold "
                     f"cannot check whether {path} is mounted. {refusal}")
        try:
            code, _out, _err = await conn.run(vol.mount_guard(name),
                                              timeout=60.0)
        except (ConnectionError, OSError) as exc:
            raise LaunchRejected(
                409,
                f"Manifold could not ask {instance_id} whether {path} is a "
                f"mounted filesystem ({exc}), so it refused rather than "
                f"assume. {refusal}") from exc
        if code == 0:
            return
        if code == vol.NOT_A_MOUNT_EXIT:
            raise LaunchRejected(
                409,
                f"{path} is not a mounted filesystem on {instance_id}. "
                f"{refusal} An unmounted path there is the instance's boot "
                f"disk, which is deleted with the instance.")
        raise LaunchRejected(
            409,
            f"Manifold could not prove {path} is a mounted filesystem on "
            f"{instance_id} (the check exited {code}), so it refused rather "
            f"than assume. {refusal}")

    async def _prepare_volume(self, instance_id: str, name: str, conn, *,
                              allow_format: bool) -> tuple[bool, str, bool]:
        """Format (at most once, ever) and mount one volume. The transport.

        `allow_format` has no default, so every caller says out loud whether
        it is one that may run mkfs. Only the provisioning gate is: the
        mount-heal sweep passes False, because mkfs on a heal path is the
        move that turns a recoverable mistake into an unrecoverable one.

        Returns (mounted, detail, terminal). Every DECISION is
        volumes.plan_prepare's - this function only asks the box the
        questions that function needs, and carries out what it says. The
        two invariants live at the seam between them:

          * mkfs runs only when the table says format, and the table says
            format only when the blkid answer read moments ago in the same
            session was blank AND the row's formatted_at was NULL;
          * the row is written BEFORE mkfs is issued, atomically (the UPDATE
            is conditional on formatted_at still being NULL), so a crash
            between the two leaves a row that says formatted over a disk
            that is blank - which the table then refuses loudly rather than
            formatting a second time.
        """
        path = vol.mount_path(name)
        try:
            code, _out, _err = await conn.run(vol.mounted_probe(name),
                                              timeout=60.0)
            if code == 0:
                return True, f"{path} is mounted", False
            code, out, _err = await conn.run(vol.probe_command(name),
                                             timeout=120.0)
        except (ConnectionError, OSError) as exc:
            # Could not ask. Never an answer: the next tick asks again, and
            # the provisioning budget bounds how long that can go on.
            return False, f"the instance could not be asked about it ({exc})", \
                False
        row = self.db.get_volume(name)
        plan = vol.plan_prepare(
            name=name,
            known=row is not None,
            link_present=code != vol.PROBE_NO_DEVICE,
            # Anything but a clean answer is "we could not look", which the
            # table is careful never to read as "it is blank".
            blkid_ok=code == 0,
            blkid_output=out if code == 0 else "",
            formatted_at=(row or {}).get("formatted_at"),
            recorded_fstype=(row or {}).get("fstype"),
        )
        if plan.action == "refuse":
            return False, plan.detail, plan.terminal

        if plan.action == "format" and not allow_format:
            return False, (
                f"the volume holds no filesystem and this box is already "
                f"active, so Manifold will not format it here - a first "
                f"format belongs to the launch that provisions the box, not "
                f"to a repair sweep. Relaunch with this volume, or delete "
                f"and recreate it"), True
        if plan.action == "format":
            # The claim, before the command. False means another sweep took
            # it between the read above and here - it must not be formatted
            # twice, and the next tick will read the disk and decide.
            if not self.db.mark_volume_formatted(name, plan.fstype):
                return False, (
                    f"another sweep claimed the one format volume '{name}' "
                    f"is allowed; nothing was written"), True
            self.db.record_audit(
                "backend", "volume_format",
                f"{name} on {instance_id}: {plan.detail}; formatted_at was "
                f"recorded BEFORE mkfs.{plan.fstype} was issued, so an "
                f"interrupted format can never be retried blindly")
            try:
                code, _out, err = await conn.run(
                    vol.format_command(name, plan.fstype), timeout=900.0)
            except (ConnectionError, OSError) as exc:
                return False, (
                    f"mkfs.{plan.fstype} was issued and the connection went "
                    f"away before it answered ({exc}); the volume is recorded "
                    f"as formatted, so Manifold will read the disk before "
                    f"doing anything else with it"), False
            if code != 0:
                return False, (
                    f"mkfs.{plan.fstype} failed (exit {code}): "
                    f"{err[:200]}. The volume is recorded as formatted and "
                    f"will not be formatted again; that record is written "
                    f"before the format, so Manifold never mounted this "
                    f"volume and nothing it ran can have written to it - if "
                    f"Manifold's records are the whole story, delete it and "
                    f"create another"), True

        try:
            code, _out, err = await conn.run(
                vol.mount_command(name, plan.fstype), timeout=180.0)
        except (ConnectionError, OSError) as exc:
            return False, f"the mount could not be run ({exc})", False
        if code == vol.PROBE_DIR_NOT_EMPTY:
            return False, (
                f"{path} already exists with files in it and nothing mounted "
                f"there. Mounting over it would hide whatever wrote them, "
                f"and those files are evidence - look at them on the "
                f"instance before mounting anything at that path"), True
        if code != 0:
            return False, (
                f"mounting {vol.device_link(name)} at {path} failed "
                f"(exit {code}): {err[:200]}"), False
        self.db.record_audit(
            "backend", "volume_mounted",
            f"{name} mounted at {path} on {instance_id} "
            f"({plan.fstype}, {plan.action})")
        return True, f"{path} is mounted", False

    async def sweep_volume_mount(self, instance_id: str, conn) -> None:
        """Re-mount an ACTIVE GCP box's volume if it is not mounted.

        A RECONCILER, in the shape _sweep_bootstrap uses, and it exists for
        one specific reason: _reconcile_launches' orphan repair flips a
        FAILED row to active whenever the instance is alive (right, for cost
        accounting), minting an active row that passed no gate - and the
        gate will not re-enter, because it exits on status != "booting". A
        reboot is the other way in: a mount is not in fstab, so it does not
        survive one.

        THE MOUNT HALF ONLY. It never formats, even when the table says a
        format is what is missing. mkfs on a heal path is exactly the move
        that turns a recoverable mistake into an unrecoverable one, and the
        box is not blocked from view meanwhile: the mount guard makes every
        job and every rescue on that box refuse loudly instead of writing to
        the boot disk.
        """
        if instance_id in self._provisioning_sweeps:
            return                  # the gate, or another heal, is asking
        launch = self.db.find_launch_by_instance(instance_id)
        if launch is None or launch.get("status") != "active":
            return
        volume = self._volume_name_of(launch)
        if volume is None:
            return
        if conn.state != ConnectionState.CONNECTED:
            return
        self._provisioning_sweeps.add(instance_id)
        try:
            try:
                code, _out, _err = await conn.run(vol.mounted_probe(volume),
                                                  timeout=60.0)
            except (ConnectionError, OSError):
                return              # could not ask; the next tick asks again
            if code == 0:
                return              # the normal case, every tick
            mounted, detail, _terminal = await self._prepare_volume(
                instance_id, volume, conn, allow_format=False)
            if mounted:
                self.db.record_audit(
                    "backend", "volume_remounted",
                    f"{volume} was not mounted on active instance "
                    f"{instance_id} and has been re-mounted")
                return
            # Not healed. Loud in the audit log and nowhere else: the row
            # stays active because the box IS alive and billing, and jobs
            # against it now refuse at the mount guard rather than writing
            # to a disk that dies with the instance.
            self.db.record_audit(
                "backend", "volume_unmounted",
                f"{volume} is NOT mounted on active instance {instance_id} "
                f"and Manifold could not mount it: {detail}. Jobs and "
                f"syncs that would write there will refuse until it is.")
        finally:
            self._provisioning_sweeps.discard(instance_id)

    def _open_connection(self, connection_mode: str, instance: InstanceInfo) -> None:
        """Build and start a ManagedConnection for a live instance. Shared by
        the launch pipeline and reconnect-on-startup."""
        attached = getattr(instance, "filesystem", None)
        if attached is not None and \
                self.db.find_launch_by_instance(instance.id) is None:
            self.db.note_adopted_filesystem(instance.id, attached)
        manager = self.managers[connection_mode]
        host = manager.dial_target(instance)   # the only mode-specific step
        # ...and who to log in as there, on which port (Phase 117). Still
        # the dial target: a cloud with its own login user or a forwarded
        # SSH port says so on the instance, and (None, None) is the
        # configured default every Lambda and GCP box gets.
        username, port = manager.dial_login(instance)
        conn = ManagedConnection(
            host,
            self.settings.ssh,
            connect_fn=self._connect_fn(host) if self._connect_fn else None,
            host_keys=self.host_keys,
            username=username,
            port=port,
            key_file=self.db.launch_key_file(instance.id),
        )
        conn.on_connect(lambda: self._note_ssh_answered(instance.id))
        conn.start()
        self.connections[instance.id] = conn
        self._note_cluster_node_ip(instance)

    def _note_ssh_answered(self, instance_id: str) -> None:
        """Called every time this instance's SSH session comes up. Two
        facts about its launch row, and nothing invented:

        - a 'booting' row with no connected_at gets it now. This IS the
          first moment SSH answered on that box (the gate used to stamp it
          on its next tick, up to one tick later);
        - a row carrying ssh_unanswered_at ("SSH never answered", written
          when Manifold closed the launch) has it cleared: it just did.

        It never writes connected_at on a row in any other status. Round
        six did, and on an active row from before Phase 110 (or one the
        orphan repair flipped) that put a restart's time into a column
        that means "the first moment SSH answered" (review round seven).

        Best effort: never stops a connect (the callback runs inside the
        connection's supervisor)."""
        try:
            launch = self.db.find_launch_by_instance(instance_id)
            if launch is None:
                return          # adopted boxes have no row
            fields = {}
            if launch.get("status") == "booting" and \
                    not launch.get("connected_at"):
                fields["connected_at"] = utcnow()
            if launch.get("ssh_unanswered_at"):
                fields["ssh_unanswered_at"] = None
            if fields:
                self.db.update_launch(launch["id"], **fields)
        except Exception:   # noqa: BLE001 - see the docstring
            logger.warning("could not record the SSH answer of %s",
                           instance_id, exc_info=True)

    def _note_cluster_node_ip(self, instance: InstanceInfo) -> None:
        """Record a cluster node's address when its connection opens
        (Phase 118). Every path that connects to a box (the launch, resume
        after a restart, adoption) comes through _open_connection, and the
        provider's answer in hand is the only place the address is known:
        the launch row does not keep it. The cluster sweep copies the
        head's into clusters.head_ip. Best effort: never stops a connect."""
        try:
            ip = getattr(instance, "ip", None)
            launch = self.db.find_launch_by_instance(instance.id)
            node = (self.db.cluster_node_for_launch(launch["id"])
                    if launch and ip else None)
            if node and node.get("ip") != ip:
                self.db.update_cluster_node(node["cluster_id"],
                                            launch["id"], ip=ip)
        except Exception:   # noqa: BLE001 - see the docstring
            logger.warning("could not record the address of %s",
                           getattr(instance, "id", "?"), exc_info=True)

    async def adopt_running_instances(self, *, startup: bool = True) -> int:
        """Establish managed connections to instances running on Lambda but
        not tracked in memory. Called at startup so a backend restart
        re-attaches to live instances, and periodically by the dispatcher's
        adoption sweep so an instance launched outside Manifold (Lambda
        console, raw API script) gets Files/chat/jobs without a restart.

        Best-effort: an unconfigured/unreachable Lambda client, or a single
        instance we can't classify, must not stop the backend from starting.
        Returns the number of instances adopted.
        """
        # A provider that is unconfigured, unreachable or broken is skipped
        # (CloudListing logs it) and never disables adoption for the others.
        # What a silent one listed last is not used: only a box that is seen
        # running now is connected to.
        clouds = await self.clouds.ask()
        self._note_turned_off(clouds)
        instances = [inst for cloud in clouds
                     if cloud.answered for inst in cloud.instances]

        adopted = 0
        foreign: list[str] = []
        for inst in instances:
            if inst.status != "active" or not inst.ip:
                continue
            if inst.id in self.connections or inst.id in self._ending:
                continue
            launch = self.db.find_launch_by_instance(inst.id)
            # Fall back to the default mode for instances launched outside
            # Manifold (or before launch history existed).
            mode = (launch or {}).get("connection_mode") \
                or self.settings.default_connection_mode
            if mode not in self.managers:
                logger.warning(
                    "cannot reconnect to %s: unknown connection mode %r",
                    inst.id, mode,
                )
                continue
            try:
                self._open_connection(mode, inst)
                adopted += 1
                if launch is None:
                    foreign.append(inst.id)
                logger.info("reconnecting to running instance %s (%s)",
                            inst.id, inst.name)
            except Exception:
                logger.exception("failed to reconnect to instance %s", inst.id)
        if adopted:
            if startup:
                self.db.note(
                    "backend", "reconnect_on_startup",
                    f"re-established connections to "
                    f"{counted(adopted, 'running instance')}",
                )
            elif foreign:
                # One of our own that the cloud calls active before its launch
                # has asked again is connected to here too (Phase 565).
                self.db.note(
                    "backend", "instance_adopted",
                    f"connected to {', '.join(foreign)}, launched outside Manifold",
                )
        return adopted

    async def resume_pending_launches(self) -> int:
        """Pick back up launches left mid-boot by a backend restart (--reload).

        A launch in 'booting' has a real instance on Lambda, but the in-memory
        boot-waiter died with the old process. Without this, the instance boots
        to 'active' and nothing dials SSH or closes out the launch: it hangs in
        'booting' forever while it bills. We re-attach - instances that adopt
        already reconnected go straight to the provisioning gate; ones still
        booting get a fresh wait-then-connect task (a fresh timeout window, so
        a restart never shortens a genuine boot). Best-effort; never blocks
        startup. Call it AFTER adopt_running_instances so already-active
        launches are settled, not re-dialed.
        """
        resumed = 0
        for launch in self.db.list_launches():
            if (launch["status"] in CREATE_IN_FLIGHT_STATUSES
                    and launch["id"] not in self._launch_tasks
                    and not launch.get("lambda_instance_id")):
                # Its launch task died with the old process before an
                # instance id was recorded. Close the row: nothing will
                # ever finish it, and the spend guard counts open pending
                # rows, so a stale one would wrongly eat a concurrency slot
                # forever.
                if launch.get("create_unconfirmed_at"):
                    # The process stopped while a create call was in flight
                    # (the stamp is made before the call and cleared when
                    # its answer arrives). The cloud may well have made the
                    # machine; nobody heard. Review, round three: this used
                    # to read "interrupted ... before an instance was
                    # created", so the machine was adopted as a box
                    # "launched outside Manifold" (keep-alive on, no cost)
                    # and an autowake alias woke a second one.
                    self._record_unconfirmed_create(
                        launch["id"], launch.get("provider") or "lambda",
                        launch.get("create_unconfirmed_name") or "",
                        "the backend stopped while the create call was in "
                        "flight",
                        sent_at=launch["create_unconfirmed_at"])
                    continue
                self.db.update_launch(
                    launch["id"], status="failed",
                    error="Manifold was restarted before a machine was created "
                          "for this launch; launch again",
                )
                continue
            if launch["status"] != "booting":
                continue
            if launch["id"] in self._launch_tasks:
                continue  # its waiter is already running in this process
            instance_id = launch.get("lambda_instance_id")
            if not instance_id:
                # 'booting' with no instance id shouldn't happen in normal
                # flow; fail it rather than leave a zombie that never settles.
                self.db.update_launch(
                    launch["id"], status="failed",
                    error="Manifold was restarted before the cloud had named a "
                          "machine for this launch",
                )
                continue
            resumed += self._resume(launch)
        if resumed:
            self.db.note(
                "backend", "resume_pending_launches",
                f"resumed {resumed} launch(es) left mid-boot by a restart",
            )
        return resumed

    def _resume(self, launch: dict) -> bool:
        """Go on with a launch in 'booting' that nothing waits for."""
        instance_id = launch["lambda_instance_id"]
        if instance_id in self.connections:
            # adopt_running_instances already reconnected this one, so the
            # boot finished during the downtime. It does NOT follow that
            # the machine is provisioned: on GCE sshd answers minutes
            # before cloud-init is done, so closing the record here used
            # to be the one path that bypassed the gate entirely. Hand it
            # to the gate instead - which, finding a box that IS ready,
            # closes the record on its first pass anyway.
            waits = self._await_provisioning(launch["id"], instance_id)
        elif plan := self._plan_from_launch(launch):
            waits = self._resume_launch(plan, instance_id)
        else:
            return False
        self._launch_tasks[launch["id"]] = asyncio.create_task(waits)
        return True

    def why_unsettled(self, launch_id: str) -> str | None:
        """Why Manifold will never know which machine came of this launch.
        None: it knows, or still looks."""
        return self._ambiguous_creates.get(launch_id)

    def _plan_from_launch(self, launch: dict) -> LaunchPlan | None:
        """Reconstruct the minimal LaunchPlan needed to resume a boot wait.

        The instance is already created, so the launch-time fields (ssh key,
        fallback candidates, prices) no longer matter; only launch_id and
        connection_mode drive the wait-then-connect tail.
        """
        mode = launch.get("connection_mode") or self.settings.default_connection_mode
        if mode not in self.managers:
            logger.warning("cannot resume launch %s: unknown connection mode %r",
                           launch["id"], mode)
            return None
        launched_type = (launch.get("launched_type")
                         or launch.get("requested_type") or "")
        return LaunchPlan(
            launch_id=launch["id"],
            region=launch.get("region") or "",
            filesystem=launch.get("filesystem") or "",
            connection_mode=mode,
            ssh_key_name="",   # already used at launch; unused by the tail
            types_to_try=[launched_type] if launched_type else [],
            prices={},
            name=launch.get("requested_type") or launch["id"],
        )

    async def _resume_launch(self, plan: LaunchPlan, instance_id: str) -> None:
        """The tail of _run_launch (wait for active, then connect), run on its
        own to finish a boot that a restart interrupted, or that of a machine
        found after its create call got no answer."""
        try:
            instance = await self._wait_until_active(plan, instance_id)
            if instance is None:
                return
            await self._establish_connection(plan, instance)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("resume of launch %s crashed", plan.launch_id)
            self._launch_crashed(plan.launch_id, f"internal error during resume: {exc}")

    # -- test/introspection helpers ----------------------------------------------

    async def wait_for_launch(self, launch_id: str, timeout: float = 10.0) -> dict:
        """Wait until a launch reaches a settled state (active/failed).

        Used by tests and available to callers that want synchronous behavior.
        """
        task = self._launch_tasks.get(launch_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout)
        return self.db.get_launch(launch_id)

    async def wait_until_settled(
        self, launch_id: str, timeout: float, poll: float = 2.0
    ) -> dict | None:
        """Block up to `timeout` seconds until a launch settles (active,
        failed, or terminated), then return its record; return the current
        record if the window elapses first, or None if the id is unknown.

        Polls the DB rather than an in-memory task, so it also serves launches
        resumed after a restart. This is the server-side long-poll behind the
        MCP wait tool: one blocking call replaces dozens of get_launch_status
        round-trips (and the tokens they burn) while a slow SXM4 instance boots.
        """
        return await self._launch_when(
            launch_id, lambda status: status in SETTLED_LAUNCH_STATUSES, timeout, poll)

    async def first_answer(self, launch_id: str,
                           timeout: float | None = None) -> dict | None:
        """The launch's record once the cloud gave it a machine or did not, or
        after `timeout` seconds. An agent that got the id alone did other things
        first and heard two minutes later that nothing had been free."""
        return await self._launch_when(
            launch_id, lambda status: status not in UNANSWERED_LAUNCH_STATUSES,
            FIRST_ANSWER_SECONDS if timeout is None else timeout, poll=0.25)

    async def _launch_when(self, launch_id: str, over: Callable[[str], bool],
                           timeout: float, poll: float) -> dict | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout)
        while True:
            launch = self.db.get_launch(launch_id)
            if launch is None:
                return None
            if over(launch["status"]):
                return launch
            remaining = deadline - loop.time()
            if remaining <= 0:
                return launch
            await asyncio.sleep(min(poll, remaining))

    def connection_state(self, instance_id: str) -> ConnectionState | None:
        conn = self.connections.get(instance_id)
        return conn.state if conn else None
