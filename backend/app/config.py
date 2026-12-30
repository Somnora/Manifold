"""Configuration loading.

Two sources, strictly separated:
- .env (gitignored) holds secrets: API keys, S3 credentials, Tailscale key.
- config.yaml holds tunables: guardrails, retry policy, SSH settings.

Nothing in this module talks to the network or the database.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field, replace
from datetime import date
from functools import partial
from pathlib import Path

import yaml
from dotenv import dotenv_values, load_dotenv
from dotenv.parser import parse_stream

from .disk import replace_file
from .env_names import without_effect
from .frontier import model_of_today
from .preferences import (Preferences, preferences_from_dict,
                          wrong_preferences)
from .strict_yaml import Asked, Section, never_asked, read_yaml

logger = logging.getLogger("manifold.config")

# Repo root is one level above backend/.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Desktop packaging splits files by role (see docs/desktop-build.md):
#
# RESOURCE_ROOT - read-only assets shipped INSIDE the app: templates/,
#   sidecar/, and the exported dashboard (ui/). In a PyInstaller bundle this
#   is the unpack dir (sys._MEIPASS); in development it is the repo root.
#
# DATA_ROOT - mutable, user-owned state: .env, config.yaml, manifold.db,
#   host_keys.json. A packaged app must never write inside its own bundle,
#   so this goes to the platform's app-data dir. In development it stays
#   the repo root, so nothing changes for `uv run uvicorn ...`.

_FROZEN = bool(getattr(sys, "frozen", False))

RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", REPO_ROOT)) if _FROZEN else REPO_ROOT

# What we were started with, before load_settings puts .env into os.environ.
STARTED_WITH = dict(os.environ)
_PROXIES = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}


# A macOS app launched from Finder inherits launchd's bare PATH
# (/usr/bin:/bin:...), which hides every user-installed CLI - the packaged
# app reported "No brains found" to a user logged into all three frontier
# CLIs. So these well-known install dirs are searched on top of PATH, and the
# programs we start have them on theirs (Phase 353). Order matters only for
# duplicates: PATH wins, then this list, then the Node of nvm.
WELL_KNOWN_BIN_DIRS = (
    "/opt/homebrew/bin",      # Homebrew (Apple Silicon)
    "/usr/local/bin",         # Homebrew (Intel), classic installs
    "~/.local/bin",           # pipx / uv / npm prefix installs
    "~/.npm-global/bin",      # npm with a user prefix
    "~/.bun/bin",             # bun global installs
    "~/bin",
    "~/google-cloud-sdk/bin",  # Google's own installer
    # Docker, when it was installed for one user or without the links in
    # /usr/local/bin. Its login helper (docker-credential-desktop) sits in
    # the same folder, and a download fails when docker cannot find that.
    "~/.docker/bin",
    "~/.orbstack/bin",
    "/Applications/Docker.app/Contents/Resources/bin",
    # Whoever keeps several versions of Node: the chosen one, and what its npm
    # installed (Phase 359).
    "~/.volta/bin",
    "~/.asdf/shims",
    "~/.local/share/mise/shims",
    "~/.local/share/fnm/aliases/default/bin",
    "~/Library/Application Support/fnm/aliases/default/bin",
)
NVM_FOLDERS = ("~/.nvm", "~/.config/nvm")


def _node_from_nvm() -> list[str]:
    """The folder of the Node that a new terminal gets from nvm. The file
    alias/default names it, often by its beginning ("22") or by another alias
    ("lts/*"). Where it does not, the newest one counts."""
    for root in map(Path, map(os.path.expanduser, NVM_FOLDERS)):
        folders = sorted(root.glob("versions/node/v*/bin"), key=lambda folder: [
            int(number) for number in re.findall(r"\d+", folder.parent.name)])
        if not folders:
            continue
        wanted = "default"
        for _ in range(4):
            try:
                wanted = (root / "alias" / wanted).read_text(encoding="utf-8").strip()
            except (OSError, ValueError):
                break
        begins = f"v{wanted.removeprefix('v')}."
        named = [f for f in folders if f"{f.parent.name}.".startswith(begins)]
        return [str((named or folders)[-1])]
    return []


def known_bin_dirs() -> list[str]:
    return [*map(os.path.expanduser, WELL_KNOWN_BIN_DIRS), *_node_from_nvm()]


def search_path(path: str) -> str:
    """`path` with those folders after it, for a program that we start. One that
    npm installed is a script for `node`, which is in one of them as well."""
    folders = [folder for folder in path.split(os.pathsep) if folder]
    return os.pathsep.join(dict.fromkeys([*folders, *known_bin_dirs()]))


def for_programs(*names: str) -> dict[str, str]:
    """The environment for a program that we start (Phase 212).

    What it would have from the person's own terminal, and not the keys in our
    .env: with ANTHROPIC_API_KEY, `claude` leaves the person's login aside and
    has the API billed. `names` are what this program does need from there. A
    proxy is always passed on, because without it nothing reaches the network."""
    return {**STARTED_WITH, **{
        name: value for name, value in os.environ.items()
        if name in names or name.upper() in _PROXIES
    }, "PATH": search_path(STARTED_WITH.get("PATH", os.defpath))}


def opens_in() -> str:
    """The folder for a shell or program on this computer that names none: ours,
    and the person's own where that is `/`, as in an app opened from Finder."""
    here = os.getcwd()
    return os.path.expanduser("~") if here == "/" else here


def _default_data_root() -> Path:
    override = os.environ.get("MANIFOLD_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if not _FROZEN:
        return REPO_ROOT
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Manifold"
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", str(Path.home()))) / "Manifold"
    return Path.home() / ".local" / "share" / "manifold"


DATA_ROOT = _default_data_root()


@dataclass(frozen=True)
class Guardrails:
    max_concurrent_instances: int = 1
    max_hourly_spend_usd: float = 4.00


@dataclass(frozen=True)
class LaunchPolicy:
    # Fewer when the cloud's own list agrees that nothing is free (Phase 201).
    max_attempts: int = 5
    backoff_base_seconds: float = 5.0
    backoff_max_seconds: float = 120.0
    fallback_instance_types: tuple[str, ...] = ()
    # SXM4/large multi-GPU instances routinely take 15-30+ minutes to reach
    # 'active' on Lambda's side. 900s (15 min) failed real launches that were
    # still booting; 2400s (40 min) is the observed ceiling with headroom.
    boot_timeout_seconds: float = 2400.0
    boot_poll_seconds: float = 10.0
    # Phase 110: the SECOND window, and deliberately not part of the one
    # above. boot_timeout_seconds covers "the provider says RUNNING"; this
    # covers "SSH answers" -> "cloud-init finished installing the driver,
    # Docker and the NVIDIA runtime", anchored at connected_at.
    # Observed on a stock-Ubuntu GCE T4: RUNNING at ~36s, sshd at ~90s,
    # cloud-init done at ~7 min. 1200s leaves room for a DKMS driver build
    # without folding that tail into the boot budget - doing that would make
    # today's successful 40-minute Lambda boots start failing.
    provisioning_timeout_seconds: float = 1200.0
    # How often the backend sweeps for active instances it has no managed
    # connection to (launched from the Lambda console or a raw API script,
    # or launched while the backend was down). 0 disables the sweep.
    adopt_poll_seconds: float = 30.0


@dataclass(frozen=True)
class SSHSettings:
    key_name: str = ""
    private_key_path: str = "~/.ssh/id_ed25519"
    username: str = "ubuntu"
    connect_timeout_seconds: float = 15.0
    reconnect_base_seconds: float = 1.0
    reconnect_max_seconds: float = 30.0
    # Detect a silently-dead TCP path fast: ping every interval, drop after
    # this many unanswered pings (~45s at 15s x 3), so the supervisor can
    # reconnect instead of the connection appearing "connected" for the
    # ~15 min it takes the OS to give up.
    keepalive_interval_seconds: float = 15.0
    keepalive_count_max: int = 3
    # Ceiling on a single remote command run over the connection. A stalled
    # NFS mount would otherwise wedge a request (archive/sync/diagnose)
    # forever. Job dispatch streams for hours and passes its own (None).
    command_timeout_seconds: float = 120.0


@dataclass(frozen=True)
class TaskSettings:
    poll_seconds: float = 1.0
    # First-job GPU preflight: on A100 SXM boxes CUDA cannot initialize
    # until nvidia-fabricmanager finishes starting - minutes after boot,
    # while nvidia-smi already looks healthy. The dispatcher probes until
    # the fabric state is settled (bounded by the timeout, then dispatches
    # anyway) instead of burning billed minutes on a doomed container.
    gpu_ready_timeout_seconds: float = 180.0
    gpu_ready_poll_seconds: float = 10.0
    # Where the results of a job go that is asked to copy them here (Phase
    # 492), and what bounds the copy: the machine costs money meanwhile.
    results_dir: str = "~/Manifold/results"
    results_max_gb: float = 5.0
    results_max_minutes: float = 15.0


@dataclass(frozen=True)
class IdleSettings:
    timeout_seconds: float = 1800.0
    timeout_max_seconds: float = 14400.0
    timeout_min_seconds: float = 300.0
    poll_seconds: float = 15.0
    # Phase 76b, the max-lifetime ceiling (opt-in, NULL = off).
    # The floor is None by default, meaning "the boot budget plus one idle
    # timeout" — see max_lifetime_bounds(). It is NOT idle.timeout_min_seconds:
    # the ceiling is anchored at launch ACCEPTANCE, before boot, and boot is
    # 15-40 minutes on a multi-GPU box, so a 5-minute floor would let someone
    # set a ceiling that destroys an 8xH100 the instant it first connects.
    max_lifetime_min_seconds: float | None = None
    max_lifetime_max_seconds: float = 2_592_000.0        # 30 days
    # How long before the ceiling the user is warned. Fixed lead, not a
    # percentage: 90% of 30 days is three days of nagging, and 90% of 70
    # minutes is seven minutes of notice.
    ceiling_warning_seconds: float = 600.0
    # Phase 94b: GPU utilization that counts as "this box is working",
    # whatever Manifold can see of the traffic driving it. An idle card
    # reports 0-2%, so 10 clears noise without needing the box to be
    # saturated. Set to 0 to switch the telemetry check off entirely and
    # go back to judging solely by Manifold-visible activity.
    busy_util_pct: int = 10
    # Phase 114: how long a REGISTERED endpoint that does not answer yet is
    # protected as "loading" by the idle sweep, measured from registration.
    # Template servers need no bound (their container's exit ends it); a
    # registration has no exit signal, so a crashed hand-started server
    # would otherwise pin its box forever. One hour covers a 70B download.
    registered_endpoint_loading_grace_seconds: float = 3600.0


@dataclass(frozen=True)
class WatchSettings:
    poll_seconds: float = 60.0
    auto_launch_enabled: bool = False


@dataclass(frozen=True)
class AutopilotSettings:
    max_steps_default: int = 20
    max_steps_cap: int = 50
    wait_cap_seconds: float = 120.0
    chat_timeout_seconds: float = 300.0     # without a sign of the model
    # How long a run waits on a human Approve/Deny before the pending
    # action auto-denies (the run then adapts; it does not die).
    approval_timeout_seconds: float = 600.0


@dataclass(frozen=True)
class LocalBrainEndpoint:
    name: str = ""
    base_url: str = ""


@dataclass(frozen=True)
class ApiBrain:
    name: str = ""
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""      # env var holding the key (.env; never stored)


# Default local-hub wiring: the two standard local model servers, and the
# three frontier APIs that expose OpenAI-compatible chat endpoints. An API
# brain only appears once its key env var is set (Settings page or .env).
DEFAULT_LOCAL_ENDPOINTS = (
    LocalBrainEndpoint("ollama", "http://127.0.0.1:11434/v1"),
    LocalBrainEndpoint("lmstudio", "http://127.0.0.1:1234/v1"),
)
DEFAULT_API_BRAINS = (
    ApiBrain("claude", "https://api.anthropic.com/v1",
             "claude-sonnet-5-6", "ANTHROPIC_API_KEY"),
    ApiBrain("openai", "https://api.openai.com/v1",
             "gpt-6-luna", "OPENAI_API_KEY"),
    ApiBrain("gemini",
             "https://generativelanguage.googleapis.com/v1beta/openai",
             "gemini-3.8-flash", "GEMINI_API_KEY"),
)


@dataclass(frozen=True)
class DiagnosticsSettings:
    """What the backend writes down about its own health.

    Exists because an intermittent freeze was reported three times and
    investigated with nothing to go on: uvicorn logs to the terminal it was
    launched in, so every freeze erased its own evidence. See
    diagnostics.py for what each of these answers.
    """
    # Mirror logs into DATA_ROOT/logs/manifold.log (rotating, bounded).
    log_to_file: bool = True
    # Log any request at or over this many seconds, with its path. The
    # dashboard gives up at 30s, so this must be well under that to catch
    # the call it gave up on.
    slow_request_seconds: float = 5.0
    # Log when the event loop oversleeps by this much: the signature of a
    # synchronous call blocking every request at once. 0 disables.
    loop_lag_seconds: float = 1.0


@dataclass(frozen=True)
class HubSettings:
    # Local model servers to probe for brains (Ollama, LM Studio, ...).
    local_endpoints: tuple[LocalBrainEndpoint, ...] = DEFAULT_LOCAL_ENDPOINTS
    # Frontier APIs usable as brains once their key is in .env.
    api_brains: tuple[ApiBrain, ...] = DEFAULT_API_BRAINS
    # Frontier CLIs usable as brains via YOUR OWN login (claude / codex /
    # gemini): each authenticates with the provider's official OAuth, and
    # Manifold just invokes the CLI - no tokens or keys ever touch Manifold.
    cli_brains: tuple[str, ...] = ("claude", "codex", "gemini")
    # The in-dashboard terminal on THIS machine. It opens only from here.
    local_terminal: bool = True
    # How long a terminal session whose browser tab went away (refresh,
    # freeze, crash) keeps its shell alive waiting for a reattach. A refresh
    # reattaches in seconds; a tab closed for good never does, and its shell
    # is reaped after this window instead of leaking.
    terminal_grace_seconds: float = 28800.0


@dataclass(frozen=True)
class StorageSettings:
    """Filesystem-billing visibility (Phase 95).

    Lambda bills filesystems per GB-month for as long as they exist, and
    none of that appears in launch-based spend - a real ~$50/month sat
    invisible in every number this product could report until a manual
    audit found it. There is NO rate in Lambda's API to read, so this is
    the honest compromise: a rate the USER writes down, used only for a
    clearly-labelled estimate that is never folded into the launch totals.
    0 disables the estimate entirely rather than estimating with a number
    nobody vouched for.
    """
    rate_usd_per_gb_month: float = 0.20


# The longest a /v1 request is ever held open for a waking alias. A cap in
# code, not a default: most HTTP clients give up at 60 seconds.
AUTOWAKE_MAX_WAIT_SECONDS = 45.0
# The shortest refusal cooldown config.yaml can ask for.
AUTOWAKE_MIN_COOLDOWN_SECONDS = 30.0


@dataclass(frozen=True)
class GatewaySettings:
    """Tunables for the /v1 gateway (Phase 116). See gateway_router.py."""
    # How long one read of a replica's /metrics page is trusted.
    metrics_ttl_seconds: float = 5.0
    # A metrics page slower than this counts as unread (unknown, not idle).
    metrics_timeout_seconds: float = 1.5
    # A replica with this many requests WAITING sheds new sessions to a
    # replica known to be in better shape.
    shed_waiting: float = 2.0
    # ... or with its KV cache this full (a fraction, 0-1).
    shed_kv_usage: float = 0.90
    # /v1/responses: how long a conversation is kept for
    # previous_response_id, and the largest one that is kept at all.
    response_ttl_hours: float = 24.0
    response_max_bytes: int = 2_000_000
    # ... and the most the whole store may hold; the oldest go first.
    response_store_max_bytes: int = 200_000_000
    # Seconds a stream may go without sending the client anything before
    # it gets a keep-alive.
    ping_seconds: float = 10.0
    # How long a request waits for a model server's readiness probe before
    # going on with what was last known about it.
    readiness_wait_seconds: float = 2.0
    # Rows kept in the proxy_requests table (newest win).
    request_log_keep: int = 20_000
    # Scale-from-zero aliases (Phase 117, autowake.py). OFF unless
    # config.yaml says `autowake_enabled: true` in so many words: with it
    # off, no request can cause a launch, whatever aliases are stored.
    autowake_enabled: bool = False
    # How long a request for an alias whose model is LOADING is held open
    # hoping it finishes, instead of answering 503 at once. 0 = never
    # hold. Never more than AUTOWAKE_MAX_WAIT_SECONDS.
    autowake_wait_seconds: float = 0.0
    # After a wake is refused (a guard, a denied approval, a failed
    # launch), how long the alias answers with that refusal before a
    # request may try again. This is what keeps a retrying client from
    # hammering the launch guards.
    autowake_refusal_cooldown_seconds: float = 300.0
    # How often the reconciler compares each alias with its launch and task.
    autowake_poll_seconds: float = 5.0


@dataclass(frozen=True)
class TelemetrySettings:
    # How often the dispatcher records a GPU telemetry sample per connected
    # instance. Backs the post-run utilization verdict; advisory only.
    sample_seconds: float = 30.0
    # Phase 98: how long samples are kept. 30 days and not shorter because
    # max_lifetime_max_seconds is 30 days - no live launch may outlive its
    # own telemetry (idle-spend accounting reads samples across a launch's
    # whole window). 0 = keep forever. audit_log is NEVER pruned: it is the
    # forensic record, and one night already depended on it.
    retain_days: float = 30.0


@dataclass(frozen=True)
class ServerSettings:
    # Phase 81 (team mode): whether requests arriving on a NON-loopback
    # interface may ride plain http. Default no: a bearer token on a
    # plaintext LAN hop is a credential broadcast. Set true only when the
    # wire is already encrypted below http - a Tailscale/WireGuard tailnet
    # is the canonical case. TLS (uvicorn --ssl-*) needs no opt-in.
    allow_plaintext_lan: bool = False


@dataclass(frozen=True)
class IdleSpendSettings:
    """Idle-spend accounting: how much of a bill ran with the GPUs unused.

    REPORT ONLY, and that is a hard rule rather than a current limitation.
    Nothing here may gate a termination, a launch, or any other destructive
    decision: low utilization is not proof that work is not happening (a
    memory-bound job and a served model between requests both read as idle),
    so this produces a number to look at, never a verdict to act on. Idle
    auto-termination keys on jobs and terminal activity and is deliberately
    unaware of these settings.
    """
    # At or below this MEAN utilization across the box's GPUs, a sample's
    # span counts as idle. The mean, never the max: on an 8-GPU box the max
    # lets one busy card hide seven idle ones, and idle spend would then be
    # under-reported - the one direction a spend-safety number must not err.
    util_pct: float = 5.0
    # Under this much wall clock we decline to judge at all. A two-minute
    # instance is boot plus noise, and an idle fraction of it means nothing.
    min_window_seconds: float = 600.0
    # The `instance_idle` notification needs BOTH of these: idle for at least
    # this long, AND this much money in idle spend. Two gates because either
    # alone misfires - 30 idle minutes on a cheap box is not worth an
    # interruption, and $1 of idle spend on an 8xH100 happens in three.
    notify_after_seconds: float = 1800.0
    notify_usd: float = 1.0


@dataclass(frozen=True)
class AutoManageSettings:
    # How often the auto-manage lifecycle loop advances a job (launch -> run
    # -> sync -> terminate). Modest by default: the only API call it makes is
    # request_launch while a job waits for a free slot; everything else is a
    # local DB read.
    poll_seconds: float = 5.0


# Phase 118: the two ways the nodes of a multi-node cluster may reach each
# other. One list, read by the shape check in the orchestrator and by the
# loader below.
CLUSTER_MESH_MODES = ("tailscale", "wireguard")
# The shipped default for clusters.max_nodes. One value: the owner may
# change it, and 1 switches multi-node off. The owner's rollout decision
# (Phase 118): multi-node ships OFF, here and in config.yaml, and is raised
# only after one real 2-node run has passed the mesh check. The code and
# its tests support up to 8; every multi-node test sets this explicitly.
DEFAULT_CLUSTER_MAX_NODES = 1

# The mesh's defaults (Phase 118, stage 2a). The WireGuard UDP port is the
# one port besides sshd's that a cluster node's host firewall admits from
# the public network in wireguard mode; the supernet is where each cluster
# takes its private /24 (see cluster_mesh.DEFAULT_MESH_SUPERNET for why
# 10.77.0.0/16 and not the brief's 10.200.x).
DEFAULT_WIREGUARD_PORT = 51820
DEFAULT_WIREGUARD_SUPERNET = "10.77.0.0/16"
DEFAULT_MESH_TIMEOUT_SECONDS = 900.0
DEFAULT_MESH_RETRY_SECONDS = 30.0


@dataclass(frozen=True)
class ClusterSettings:
    """Tunables for multi-node clusters (Phase 118)."""
    # The most nodes one cluster request may ask for. 1 = multi-node off.
    max_nodes: int = DEFAULT_CLUSTER_MAX_NODES
    # The mesh a multi-node cluster gets when its request names none.
    # "" = automatic (tailscale when TAILSCALE_AUTHKEY is set, otherwise
    # wireguard). Kept as written: an unknown value is refused at launch,
    # naming this key, rather than quietly read as automatic.
    mesh_mode: str = ""
    # WireGuard mode only: the UDP port every node listens on. Recorded on
    # the cluster at launch (the boot firewall admits exactly it), so a
    # later edit here never splits a running cluster's firewall from its
    # mesh.
    wireguard_port: int = DEFAULT_WIREGUARD_PORT
    # WireGuard mode only: the private range clusters take a /24 from.
    wireguard_supernet: str = DEFAULT_WIREGUARD_SUPERNET
    # How long the mesh stage keeps a cluster 'configuring' before calling
    # its mesh degraded (it keeps checking afterwards; it never terminates
    # anything). Counted from the moment every node was up and connected.
    mesh_timeout_seconds: float = DEFAULT_MESH_TIMEOUT_SECONDS
    # How often a mesh that is not proven yet is checked again.
    mesh_retry_seconds: float = DEFAULT_MESH_RETRY_SECONDS


@dataclass(frozen=True)
class GCPSettings:
    project_id: str = ""
    default_zone: str = "us-central1-a"
    credentials_file: str = ""


# The approval classes the agent harness (Phase 119, app/harness/) knows.
# They live HERE and not in app/harness/approvals.py (which re-exports them
# as APPROVAL_CLASSES) because config.py is imported by nearly everything:
# if config imported from app.harness, a harness module that imports config
# would form an import cycle the moment app/harness/__init__.py grows its
# exports.
HARNESS_APPROVAL_CLASSES: tuple[str, ...] = (
    "gpu_spend", "shell_mutating", "shell_destructive",
    "external_mcp_write", "file_write")
# How a LOCAL workspace runs shell commands: "auto" uses Docker when it is
# usable and otherwise the host (where every command that is not plainly
# read-only asks first), "docker" refuses local sessions without Docker,
# "host" never uses Docker.
HARNESS_LOCAL_SANDBOXES: tuple[str, ...] = ("auto", "docker", "host")
# A Docker image as a person names it: `node:22`, `ghcr.io/me/tools:1`, an
# id, a digest. It is an argument on docker's command line, so it may not
# start with a dash (it would be read as an option) or hold a space.
SANDBOX_IMAGE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]{0,254}")


@dataclass(frozen=True)
class HarnessSettings:
    """Tunables for the agent harness (Phase 119). See app/harness/.

    Everything here can be wrong in config.yaml without stopping the
    backend: harness_settings_from_dict() logs the bad value and keeps the
    default (or clamps it). The harness is one feature among many, and a
    backend that refuses to boot also stops the idle reaper that protects
    the GPU bill.
    """
    # Folders a LOCAL workspace may be opened in (and their subfolders).
    # Empty = local sessions are off. Only absolute paths (or ~/...) count:
    # a relative path would mean a different folder depending on where the
    # backend was started from.
    local_roots: tuple[str, ...] = ()
    local_sandbox: str = "auto"              # one of HARNESS_LOCAL_SANDBOXES
    # The image Docker-sandboxed commands run in. It has no network and
    # none of the host's toolchain.
    sandbox_image: str = "python:3.12-slim"
    # The per-reply output cap. Not 2048: a reasoning model spends that
    # much thinking before it writes a word.
    max_output_tokens: int = 16384
    # Used only when the model server does not report its context window.
    default_context_window: int = 32768
    # Compact older turns once the context is this full (a fraction).
    compact_threshold: float = 0.78
    keep_recent_turns: int = 8
    # A tool output over either threshold is saved to the session scratch
    # dir and replaced in context by its head, tail and a read pointer.
    spill_threshold_bytes: int = 16384
    spill_threshold_tokens: int = 4096
    spill_head_lines: int = 40
    spill_tail_lines: int = 40
    # One run stops (paused, step_limit_reached) after this many model calls.
    max_steps_per_run: int = 100
    # It also stops (paused, repeated_failure) when the model has sent the
    # same failing tool call this many times with nothing changed in
    # between (harness/loop_guard.py). 0 = never.
    max_repeated_failures: int = 6
    shell_timeout_seconds: float = 120.0
    max_shell_timeout_seconds: float = 1800.0
    # An approval nobody answers is denied after this long.
    approval_timeout_seconds: float = 600.0
    # Classes that ask a human first. Sessions may ADD classes, never remove
    # them. Two gates are floors that no setting removes: a non-read-only
    # command on the host sandbox, and an MCP tool not listed in its
    # server's auto_approve.
    gated_classes: tuple[str, ...] = (
        "gpu_spend", "shell_mutating", "shell_destructive",
        "external_mcp_write")
    # Repository instruction files copied into the system prompt at session
    # creation, up to pinned_max_bytes in total.
    pinned_files: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md")
    pinned_max_bytes: int = 24576
    # External MCP servers, in a JSON file next to the database.
    mcp_servers_file: str = "mcp_servers.json"
    mcp_call_timeout_seconds: float = 60.0
    # Untracked files bigger than this are not copied into checkpoints, so
    # writing one asks first (it could not be undone).
    checkpoint_max_file_bytes: int = 52_428_800
    # read_file shows at most this many bytes of output per call.
    read_max_bytes: int = 24576


# Every harness number has a ceiling, because a finite value can still be
# unusable (review round 26): 1e12 seconds added to "now" is past year 9999
# (OverflowError at every approval), and 1e20 does not fit the SQLite
# INTEGER column a session's limits are stored in. A key with no ceiling of
# its own gets one of these.
HARNESS_MAX_SECONDS = 30 * 86400.0          # 30 days
HARNESS_MAX_INT = 2 ** 53                   # exact as a float; fits INTEGER
# The cap mcp_servers.json already holds one server's call_timeout_seconds
# to (mcp_client.MAX_CALL_TIMEOUT_SECONDS; a test keeps the two equal).
HARNESS_MAX_MCP_CALL_SECONDS = 3600.0
# What a session request may ask for (main.py's CreateHarnessSession).
HARNESS_MAX_OUTPUT_TOKENS = 262144
HARNESS_MAX_CONTEXT_WINDOW = 10_000_000


def _sayer(section: str, wrong: list[str] | None):
    """How a section says what is wrong with it: in the caller's list, which
    load_settings shows in one place, or in the log if there is none."""
    def say(text: str, *args) -> None:
        if wrong is None:
            logger.warning("config " + section + text, *args)
        else:
            wrong.append(section + text % args)
    return say


def _harness_number(section: dict, key: str, default, *, cast, minimum=None,
                    maximum=None, say):
    """Read one numeric harness key: default when absent, default plus a
    word (`say`) when it is not a number, clamped (and named) to the range.
    With no `maximum`, the ceiling is HARNESS_MAX_INT for an integer key
    and HARNESS_MAX_SECONDS for a float one (they are all seconds).

    A bool is refused even though Python counts it as an int: `yes` in YAML
    loads as True, and "max_steps_per_run: yes" meaning 1 would be a
    surprise nobody asked for."""
    value = section.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        say(".%s: %r is not a number; using %r",
            key, value, default)
        return default
    try:
        number = cast(value)
        # .inf and .nan are floats to YAML: int(inf) raises OverflowError
        # (it stopped the boot), and a NaN passes both clamps below and
        # breaks every run that uses it (review round 25).
        finite = math.isfinite(float(value)) and math.isfinite(number)
    except (TypeError, ValueError, OverflowError):
        finite = False
    if not finite:
        say(".%s: %r is not a number; using %r",
            key, value, default)
        return default
    if maximum is None:
        maximum = HARNESS_MAX_INT if cast is int else HARNESS_MAX_SECONDS
    if minimum is not None and number < minimum:
        say(".%s: %r is below %r; using %r",
            key, number, minimum, minimum)
        number = cast(minimum)
    if maximum is not None and number > maximum:
        say(".%s: %r is above %r; using %r",
            key, number, maximum, maximum)
        number = cast(maximum)
    return number


def _harness_strings(section: dict, key: str, say) -> list[str] | None:
    """A list of strings, or None (and a word about it) when the value is
    present but not a list. Non-string entries are dropped, and named.
    None also means absent: the caller then keeps its default."""
    value = section.get(key)
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        say(".%s must be a list; got %r, "
            "ignoring it", key, value)
        return None
    out = []
    for entry in value:
        if isinstance(entry, str) and entry.strip():
            out.append(entry.strip())
        else:
            say(".%s: dropping entry %r (not a "
                "non-empty string)", key, entry)
    return out


def harness_settings_from_dict(section, wrong: list[str] | None = None) -> HarnessSettings:
    """Build HarnessSettings from the config.yaml `harness:` block.

    Every key has its own line below: a key not named here would be
    silently unreadable (see the busy_util_pct note in load_settings). No
    value here can stop the backend from starting; what is wrong with one is
    put into `wrong`."""
    say = _sayer("harness", wrong)
    if not isinstance(section, dict):
        say(": expected a mapping, got %r; "
            "using the defaults", section)
        section = {}
    d = HarnessSettings()

    # Security allowlist: when in doubt, leave a folder OUT. A non-list
    # value turns local sessions off rather than guessing what was meant.
    roots = []
    for entry in _harness_strings(section, "local_roots", say) or []:
        if os.path.isabs(os.path.expanduser(entry)):
            roots.append(entry)
        else:
            say(".local_roots: dropping %r (not an "
                "absolute path or ~/...)", entry)

    sandbox = section.get("local_sandbox", d.local_sandbox)
    if sandbox not in HARNESS_LOCAL_SANDBOXES:
        say(".local_sandbox: %r is not one of %s; "
            "using 'auto'", sandbox,
            ", ".join(HARNESS_LOCAL_SANDBOXES))
        sandbox = "auto"

    # Gates: when in doubt, keep MORE of them. A non-list value keeps the
    # default set; an unknown name is dropped (it gates nothing anyway).
    gated_raw = _harness_strings(section, "gated_classes", say)
    if gated_raw is None:
        gated = d.gated_classes
    else:
        unknown = [g for g in gated_raw if g not in HARNESS_APPROVAL_CLASSES]
        if unknown:
            say(".gated_classes: dropping unknown "
                "class(es) %s; known: %s", ", ".join(unknown),
                ", ".join(HARNESS_APPROVAL_CLASSES))
        gated = tuple(dict.fromkeys(
            g for g in gated_raw if g in HARNESS_APPROVAL_CLASSES))

    pinned_raw = _harness_strings(section, "pinned_files", say)
    pinned = d.pinned_files if pinned_raw is None else tuple(pinned_raw)

    image = section.get("sandbox_image", d.sandbox_image)
    if not isinstance(image, str) or not SANDBOX_IMAGE_NAME.fullmatch(image.strip()):
        say(".sandbox_image: %r is not an image "
            "name; using %r", image, d.sandbox_image)
        image = d.sandbox_image

    mcp_file = section.get("mcp_servers_file", d.mcp_servers_file)
    if not isinstance(mcp_file, str) or not mcp_file.strip():
        say(".mcp_servers_file: %r is not a file "
            "name; using %r", mcp_file, d.mcp_servers_file)
        mcp_file = d.mcp_servers_file

    n = partial(_harness_number, say=say)
    max_shell = n(section, "max_shell_timeout_seconds",
                  d.max_shell_timeout_seconds, cast=float, minimum=1)
    shell = n(section, "shell_timeout_seconds", d.shell_timeout_seconds,
              cast=float, minimum=1)
    if shell > max_shell:
        # The default timeout may not exceed the cap every call is held to.
        say(".shell_timeout_seconds: %r is above "
            "max_shell_timeout_seconds; using %r", shell, max_shell)
        shell = max_shell
    return HarnessSettings(
        local_roots=tuple(roots),
        local_sandbox=sandbox,
        sandbox_image=image.strip(),
        max_output_tokens=n(section, "max_output_tokens",
                            d.max_output_tokens, cast=int, minimum=1,
                            maximum=HARNESS_MAX_OUTPUT_TOKENS),
        # 1024 is the smallest window a session request may name.
        default_context_window=n(section, "default_context_window",
                                 d.default_context_window, cast=int,
                                 minimum=1024,
                                 maximum=HARNESS_MAX_CONTEXT_WINDOW),
        # Below 0.3 the harness would compact almost every turn and lose
        # the prefix cache; above 0.95 there is no room left to compact in.
        compact_threshold=n(section, "compact_threshold",
                            d.compact_threshold, cast=float,
                            minimum=0.3, maximum=0.95),
        keep_recent_turns=n(section, "keep_recent_turns",
                            d.keep_recent_turns, cast=int, minimum=1),
        spill_threshold_bytes=n(section, "spill_threshold_bytes",
                                d.spill_threshold_bytes, cast=int,
                                minimum=1),
        spill_threshold_tokens=n(section, "spill_threshold_tokens",
                                 d.spill_threshold_tokens, cast=int,
                                 minimum=1),
        spill_head_lines=n(section, "spill_head_lines", d.spill_head_lines,
                           cast=int, minimum=0),
        spill_tail_lines=n(section, "spill_tail_lines", d.spill_tail_lines,
                           cast=int, minimum=0),
        max_steps_per_run=n(section, "max_steps_per_run",
                            d.max_steps_per_run, cast=int, minimum=1),
        max_repeated_failures=n(section, "max_repeated_failures",
                                d.max_repeated_failures, cast=int, minimum=0),
        shell_timeout_seconds=shell,
        max_shell_timeout_seconds=max_shell,
        approval_timeout_seconds=n(section, "approval_timeout_seconds",
                                   d.approval_timeout_seconds, cast=float,
                                   minimum=1),
        gated_classes=gated,
        pinned_files=pinned,
        pinned_max_bytes=n(section, "pinned_max_bytes", d.pinned_max_bytes,
                           cast=int, minimum=0),
        mcp_servers_file=mcp_file.strip(),
        mcp_call_timeout_seconds=n(section, "mcp_call_timeout_seconds",
                                   d.mcp_call_timeout_seconds, cast=float,
                                   minimum=1,
                                   maximum=HARNESS_MAX_MCP_CALL_SECONDS),
        checkpoint_max_file_bytes=n(section, "checkpoint_max_file_bytes",
                                    d.checkpoint_max_file_bytes, cast=int,
                                    minimum=0),
        read_max_bytes=n(section, "read_max_bytes", d.read_max_bytes,
                         cast=int, minimum=1024),
    )


# -- Swarm settings (Phase 120: multi-agent & multi-LoRA orchestration) --------

SWARM_MAX_NESTING_CAP = 5
SWARM_MAX_CONCURRENT_CAP = 32
SWARM_WORKSPACE_MODES = ("read_only", "worktree", "inherit", "none")


@dataclass(frozen=True)
class SwarmRoleConfig:
    """Optional per-role model / LoRA / workspace routing override from
    config.yaml's `swarm.roles.<role>` block."""
    model_ref: str = ""
    lora_name: str = ""
    lora_path: str = ""
    workspace_mode: str = ""      # empty = use the built-in role default
    max_steps: int | None = None


@dataclass(frozen=True)
class SwarmSettings:
    """Tunables & anti-runaway guards for multi-agent swarms (Phase 120).

    Like HarnessSettings, malformed values in config.yaml log and fall back
    to safe defaults so a typo never blocks backend boot or the idle reaper.
    """
    enabled: bool = True
    max_nesting_depth: int = 2
    max_concurrent_subagents: int = 6
    default_max_steps: int = 15
    worktree_cleanup_on_cancel: bool = True
    roles: dict[str, SwarmRoleConfig] = field(default_factory=dict)


def swarm_settings_from_dict(section: dict | None,
                             wrong: list[str] | None = None) -> SwarmSettings:
    d = SwarmSettings()
    say = _sayer("swarm", wrong)
    if not isinstance(section, dict):
        if section is not None:
            say(": %r is not a section with settings", section)
        return d
    enabled = section.get("enabled", d.enabled)
    if not isinstance(enabled, bool):
        say(".enabled: %r is not a bool; using %r",
            enabled, d.enabled)
        enabled = d.enabled
    cleanup = section.get("worktree_cleanup_on_cancel",
                          d.worktree_cleanup_on_cancel)
    if not isinstance(cleanup, bool):
        say(".worktree_cleanup_on_cancel: %r is not a "
            "bool; using %r", cleanup, d.worktree_cleanup_on_cancel)
        cleanup = d.worktree_cleanup_on_cancel
    raw_roles = section.get("roles")
    roles: dict[str, SwarmRoleConfig] = {}
    if raw_roles is not None and not isinstance(raw_roles, dict):
        say(".roles: %r is not a section with settings", raw_roles)
    if isinstance(raw_roles, dict):
        for role_name, entry in raw_roles.items():
            if not isinstance(role_name, str) or not isinstance(entry, dict):
                if entry is not None:
                    say(".roles.%s: %r is not a section with settings", role_name, entry)
                continue
            key = role_name.strip().lower()
            if not key:
                continue
            ws_mode = str(entry.get("workspace_mode") or "").strip()
            if ws_mode and ws_mode not in SWARM_WORKSPACE_MODES:
                say(".roles.%s.workspace_mode: unknown "
                    "%r; ignoring", key, ws_mode)
                ws_mode = ""
            ms = entry.get("max_steps")
            parsed_ms: int | None = None
            if ms is not None:
                parsed_ms = _harness_number(
                    entry, "max_steps", d.default_max_steps,
                    cast=int, minimum=1, maximum=100,
                    say=_sayer(f"swarm.roles.{key}", wrong),
                )
            roles[key] = SwarmRoleConfig(
                model_ref=str(entry.get("model_ref") or "").strip(),
                lora_name=str(entry.get("lora_name") or "").strip(),
                lora_path=str(entry.get("lora_path") or "").strip(),
                workspace_mode=ws_mode,
                max_steps=parsed_ms,
            )
    return SwarmSettings(
        enabled=enabled,
        max_nesting_depth=_harness_number(
            section, "max_nesting_depth", d.max_nesting_depth,
            cast=int, minimum=1, maximum=SWARM_MAX_NESTING_CAP, say=say,
        ),
        max_concurrent_subagents=_harness_number(
            section, "max_concurrent_subagents", d.max_concurrent_subagents,
            cast=int, minimum=1, maximum=SWARM_MAX_CONCURRENT_CAP, say=say,
        ),
        default_max_steps=_harness_number(
            section, "default_max_steps", d.default_max_steps,
            cast=int, minimum=1, maximum=100, say=say,
        ),
        worktree_cleanup_on_cancel=cleanup,
        roles=roles,
    )


@dataclass(frozen=True)
class Settings:
    # Secrets (from .env). Empty string means "not configured".
    lambda_api_key: str = ""
    # NOTE: `preferences` below holds the DEFAULTS for the user-editable
    # policies (approval gates, notifications, data safety). The user's own
    # choices live in the database and override these; see preferences.py.
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""
    tailscale_authkey: str = ""
    # Optional: if set, the OpenAI-compatible /v1 proxy requires this as a
    # bearer token. Empty = open (fine for localhost-only single-user use).
    proxy_api_key: str = ""
    # The local API token: when set, every HTTP/WebSocket request must send
    # `Authorization: Bearer <this>` (see auth.py). Empty = no enforcement,
    # which is what mock mode and the test harness rely on; create_app's
    # real path generates one when missing, so production is never open.
    api_token: str = ""
    # Optional HuggingFace token: lets the model-fit preflight read exact
    # sizes for gated repos whose license this account has accepted.
    hf_token: str = ""
    # Optional Shadeform API key (Phase 117): one key reaches every cloud in
    # Shadeform's catalog, and every Shadeform key is an admin key. From
    # SHADEFORM_API_KEY in .env only: never config.yaml, never SQLite.
    # repr=False so printing or logging a Settings object cannot show it.
    shadeform_api_key: str = field(default="", repr=False)

    guardrails: Guardrails = field(default_factory=Guardrails)
    launch: LaunchPolicy = field(default_factory=LaunchPolicy)
    ssh: SSHSettings = field(default_factory=SSHSettings)
    tasks: TaskSettings = field(default_factory=TaskSettings)
    idle: IdleSettings = field(default_factory=IdleSettings)
    watches: WatchSettings = field(default_factory=WatchSettings)
    autopilot: AutopilotSettings = field(default_factory=AutopilotSettings)
    hub: HubSettings = field(default_factory=HubSettings)
    telemetry: TelemetrySettings = field(default_factory=TelemetrySettings)
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    storage: StorageSettings = field(default_factory=StorageSettings)
    diagnostics: DiagnosticsSettings = field(
        default_factory=DiagnosticsSettings)
    server: ServerSettings = field(default_factory=ServerSettings)
    idle_spend: IdleSpendSettings = field(default_factory=IdleSpendSettings)
    auto_manage: AutoManageSettings = field(default_factory=AutoManageSettings)
    clusters: ClusterSettings = field(default_factory=ClusterSettings)
    gcp: GCPSettings = field(default_factory=GCPSettings)
    harness: HarnessSettings = field(default_factory=HarnessSettings)
    swarm: SwarmSettings = field(default_factory=SwarmSettings)
    preferences: "Preferences" = field(default_factory=lambda: Preferences())
    default_connection_mode: str = "direct-ssh"
    db_path: str = str(DATA_ROOT / "manifold.db")
    # What config.yaml says and nothing reads, one sentence each.
    config_ignored: tuple[str, ...] = ()
    # The same for .env. Names and line numbers, never a value.
    env_ignored: tuple[str, ...] = ()
    # What config.yaml's gcp: names. It counts before .env, where the Settings
    # page saves the same three (Phase 524).
    gcp_in_config: tuple[str, ...] = ()


def env_line_problem(text: str) -> bool:
    """True when `text` cannot be written as part of one .env line.

    The one rule for .env values, used by the writer below and by the
    settings routes before they validate anything. Refused: every control
    character (Unicode category Cc: NUL, tab, CR, LF, form feed, NEL and the
    rest) and the line and paragraph separators U+2028 / U+2029. That is a
    superset of what str.splitlines() (this file's own reader) and dotenv
    treat as a line end, so a value can never become a second setting.
    Everything else is ordinary text and is kept exactly: a no-break space,
    a joiner inside a Persian word or an emoji, a new emoji. (Round 5 used
    str.isprintable(), which also refused those.) Being one line is not
    enough for the value to read back the same: see env_value_problem."""
    return any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in text)


def env_value_problem(key: str, value: str) -> str | None:
    """Why KEY=value cannot be saved in .env so that it reads back exactly,
    or None.

    update_env_file writes the value as it is, and every later start reads
    it with dotenv (load_dotenv, interpolation on). dotenv reads some plain
    text differently: " #" starts a comment, ${NAME} is replaced, a leading
    quote starts a quoted value, trailing spaces are dropped. Rather than a
    list of such cases (the next one would be missed), the value is read
    back with dotenv's own parser, exactly as a start would read it, and
    refused unless it comes back identical."""
    if env_line_problem(f"{key}{value}"):
        return "a line break or another control character"
    logger = logging.getLogger("dotenv.main")
    was_disabled = logger.disabled
    logger.disabled = True          # its "could not parse" warning is expected here
    try:
        read = dotenv_values(stream=io.StringIO(f"{key}={value}\n"),
                             interpolate=True).get(key)
    finally:
        logger.disabled = was_disabled
    if read != value:
        return ("text .env would read back differently (\" #\" starts a "
                "comment, ${...} is replaced, a leading quote or a trailing "
                "space changes it)")
    return None


def update_env_file(path: Path, updates: dict[str, str]) -> None:
    """Set KEY=value lines in a .env file, preserving comments and order.

    Existing keys are updated in place; missing keys are appended. Values
    are written verbatim and never logged.

    A value that would not read back exactly is refused (ValueError, see
    env_value_problem): a line break would make the rest of it another
    setting read at the next start, and " #" or ${...} would make the next
    start read another value than the one that was checked.
    """
    for key, value in updates.items():
        problem = env_value_problem(key, value)
        if problem is not None:
            raise ValueError(f"{key}: a .env value cannot hold {problem}")
    # UTF-8 by name, never the locale's encoding: every reader of .env
    # (load_dotenv at start, doctor.py, desktop.py) reads UTF-8, and on
    # Windows the locale is cp1252.
    # newline="": read the line endings as they are (CRLF stays CRLF).
    if path.exists():
        # utf-8-sig drops a leading byte-order mark, as every reader of
        # .env now does; the file is written back without it.
        with open(path, encoding="utf-8-sig", newline="") as handle:
            text = handle.read()
    else:
        text = ""
    # The file is read with dotenv's own parser, so the writer sees exactly
    # the bindings every start reads: lines split only where dotenv splits
    # them (not at a form feed or U+2028, as str.splitlines() did), every
    # spelling of a key (`export<TAB>KEY=`, a quoted 'KEY'), and a
    # multi-line quoted value kept whole. Everything else is kept byte for
    # byte: the pieces join back to the file exactly.
    written = set()
    out = []
    for binding in parse_stream(io.StringIO(text)):
        piece = binding.original.string
        if binding.key in updates:
            # EVERY copy of the key is rewritten: dotenv keeps the last one
            # it reads, so leaving an older copy kept it in force. The blank
            # lines dotenv counts as part of this binding, and its line
            # ending (CRLF in a file edited on Windows), are kept.
            leading = piece[: len(piece) - len(piece.lstrip())]
            ending = ("\r\n" if piece.endswith("\r\n")
                      else "\n" if piece.endswith("\n")
                      else "\r" if piece.endswith("\r") else "")
            piece = f"{leading}{binding.key}={updates[binding.key]}{ending}"
            written.add(binding.key)
        out.append(piece)
    new_text = "".join(out)
    missing = [f"{key}={value}\n" for key, value in updates.items() if key not in written]
    if missing and new_text and not new_text.endswith("\n"):
        new_text += "\n"
    new_text += "".join(missing)
    if not new_text.endswith("\n"):
        new_text += "\n"
    # The whole file must still read as before, with only these keys
    # changed. Each value was checked on its own line, but a file can hold
    # an unclosed quote that a new value's quote would close, swallowing
    # the lines between (the API token among them).
    if _read_values(new_text) != {**_read_values(text), **updates}:
        raise ValueError(
            f"{', '.join(updates)}: saving would change how other settings in "
            f".env are read (an unclosed quote earlier in the file?); "
            f"nothing was saved")
    replace_file(path, new_text)


def _read_values(text: str) -> dict:
    """KEY -> value as dotenv reads `text`, without ${...} expansion (the
    comparison must not depend on this process's environment)."""
    logger = logging.getLogger("dotenv.main")
    was_disabled = logger.disabled
    logger.disabled = True          # its "could not parse" warning is expected here
    try:
        return dict(dotenv_values(stream=io.StringIO(text), interpolate=False))
    finally:
        logger.disabled = was_disabled


# Migrations for SHIPPED DEFAULTS that later proved wrong in the field. The
# packaged app seeds DATA_ROOT/config.yaml ONCE and never overwrites it (it
# is user-owned), so a corrected default would otherwise never reach an
# existing install - found live when a desktop app still ran the old 900s
# boot timeout and could have cut off a slow SXM boot. Each entry rewrites a
# value ONLY while it still exactly equals the old shipped default: a value
# the user changed never matches and is never touched. Edits are line-level
# regex substitutions so the file's comments survive.
CONFIG_MIGRATIONS: list[tuple[str, str, str]] = [
    (
        r"^(\s*)boot_timeout_seconds:\s*900\s*$",
        r"\g<1>boot_timeout_seconds: 2400",
        "launch.boot_timeout_seconds 900 -> 2400 "
        "(SXM boots routinely exceed 900s)",
    ),
]


def apply_config_migrations(text: str) -> tuple[str, list[str]]:
    """Rewrite stale shipped defaults in config text. Pure.

    Returns (new_text, descriptions of what changed); an empty list means
    the text is untouched (user-changed values never match)."""
    applied: list[str] = []
    for pattern, replacement, description in CONFIG_MIGRATIONS:
        new_text, count = re.subn(pattern, replacement, text,
                                  flags=re.MULTILINE)
        if count:
            text = new_text
            applied.append(description)
    return text, applied


# What .env is read for, beside the keys of the API brains. The three of Google
# can stand in config.yaml instead, under these names in its gcp section.
ENV_NAMES = ("LAMBDA_API_KEY", "MANIFOLD_API_TOKEN", "S3_ACCESS_KEY_ID",
             "S3_SECRET_ACCESS_KEY", "TAILSCALE_AUTHKEY", "MANIFOLD_PROXY_KEY",
             "HF_TOKEN", "SHADEFORM_API_KEY")
ENV_OR_GCP = {"GCP_PROJECT_ID": "project_id", "GCP_DEFAULT_ZONE": "default_zone",
              "GOOGLE_APPLICATION_CREDENTIALS": "credentials_file"}


def _or_default(found: tuple, section: Section, key: str, default: tuple) -> tuple:
    """`key: []` offers none of them. Only a list that is missing is the default."""
    return found or (() if section.values.get(key) == [] else default)


def _still_offered(model: str, wrong: list[str]) -> str:
    """A frontier model as config.yaml names it, or its successor when its
    maker has switched it off: we wrote that name, on the first start, and
    never write the file again."""
    now = model_of_today(model, date.today())
    if now != model:
        wrong.append(f"hub.api_brains: {model} is no longer offered, so {now} counts")
    return now


def load_settings(
    config_path: Path | None = None, env_path: Path | None = None
) -> Settings:
    """Build Settings from config.yaml + .env under DATA_ROOT (the repo
    root in development, the platform app-data dir in the packaged app)."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: a .env re-saved by an editor that writes a byte-order mark
    # (Notepad's "UTF-8 with BOM", PowerShell 5.1) would otherwise hide its
    # first setting behind the mark (review round 18).
    env_file = env_path or DATA_ROOT / ".env"
    load_dotenv(env_file, encoding="utf-8-sig")

    raw, lost = Asked({}), []
    path = config_path or DATA_ROOT / "config.yaml"
    if not path.exists() and _FROZEN:
        # First run of the packaged app: seed the user's config from the
        # bundled default so tunables are discoverable and editable.
        bundled = RESOURCE_ROOT / "config.yaml"
        if bundled.exists():
            replace_file(path, bundled.read_text(encoding="utf-8"))
    if path.exists():
        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SystemExit(f"manifold: refusing to start: {path} is not saved "
                             f"as UTF-8: {exc}") from exc
        text, applied = apply_config_migrations(text)
        if applied:
            # Persist so the fix survives and the user sees the real value
            # when they open the file. Best-effort: a read-only file still
            # gets the migrated values for THIS run via `text` below.
            try:
                replace_file(path, text)
            except OSError:
                logger.warning("could not persist config migrations to %s",
                               path)
            for description in applied:
                logger.info("config migration applied to %s: %s",
                            path, description)
        try:
            said, lost = read_yaml(text)
        except (yaml.YAMLError, ValueError) as exc:     # ValueError: a 13th month
            # Not one line but the whole file, and with it what somebody
            # switched off or limited. The defaults are no stand-in for that.
            raise SystemExit(f"manifold: refusing to start: {path} cannot be "
                             f"read as YAML: {exc}") from exc
        if not isinstance(said, (dict, type(None))):
            raise SystemExit(f"manifold: refusing to start: {path} has no "
                             f"sections with settings in it")
        raw = Asked(said or {})

    wrong: list[str] = []

    def section(name: str) -> Section:
        return Section(raw, name, wrong)

    guard = section("guardrails")
    launch = section("launch")
    ssh = section("ssh")
    conn = section("connection")
    database = section("database")
    tasks = section("tasks")
    idle = section("idle")
    watches = section("watches")
    autopilot = section("autopilot")
    hub = section("hub")
    telemetry = section("telemetry")
    gateway = section("gateway")
    diagnostics = section("diagnostics")
    server = section("server")
    idle_spend = section("idle_spend")
    auto_manage = section("auto_manage")
    clusters = section("clusters")
    gcp = section("gcp")
    # Defaults for the Settings-page policies. A garbage value here can never
    # stop the backend from starting: preferences_from_dict ignores what it
    # does not understand. wrong_preferences (below) names it.
    asked_prefs = section("preferences").values
    preferences = preferences_from_dict(Preferences(), asked_prefs)

    shortest_idle = idle.number("timeout_min_seconds", 300)
    # Not replaced: a launch refuses an unknown mode and names the known ones.
    # But a machine from the cloud's own console got no connection because of
    # it, and only the log knew.
    mode = conn.text("default_mode", "direct-ssh")
    if mode not in ("direct-ssh", "tailscale"):
        wrong.append(f"connection.default_mode: {mode!r} is not direct-ssh or "
                     f"tailscale, so nothing connects that names no mode")
    db_path = database.text("path", "manifold.db")
    if not os.path.isabs(db_path):
        db_path = str(DATA_ROOT / db_path)

    settings = Settings(
        lambda_api_key=os.environ.get("LAMBDA_API_KEY", ""),
        s3_access_key_id=os.environ.get("S3_ACCESS_KEY_ID", ""),
        s3_secret_access_key=os.environ.get("S3_SECRET_ACCESS_KEY", ""),
        tailscale_authkey=os.environ.get("TAILSCALE_AUTHKEY", ""),
        proxy_api_key=os.environ.get("MANIFOLD_PROXY_KEY", ""),
        api_token=os.environ.get("MANIFOLD_API_TOKEN", ""),
        hf_token=os.environ.get("HF_TOKEN", ""),
        shadeform_api_key=os.environ.get("SHADEFORM_API_KEY", "").strip(),
        guardrails=Guardrails(
            max_concurrent_instances=guard.whole("max_concurrent_instances", 1),
            max_hourly_spend_usd=guard.number("max_hourly_spend_usd", 4.00),
        ),
        launch=LaunchPolicy(
            max_attempts=launch.whole("max_attempts", 5, least=1),
            backoff_base_seconds=launch.number("backoff_base_seconds", 5),
            backoff_max_seconds=launch.number("backoff_max_seconds", 120),
            fallback_instance_types=launch.names("fallback_instance_types"),
            # 0 would give a machine up before it is there, and it bills.
            boot_timeout_seconds=launch.number("boot_timeout_seconds", 2400, least=60),
            boot_poll_seconds=launch.number("boot_poll_seconds", 10, least=1),
            provisioning_timeout_seconds=launch.number(
                "provisioning_timeout_seconds", 1200, least=60),
            adopt_poll_seconds=launch.number("adopt_poll_seconds", 30),
        ),
        tasks=TaskSettings(
            poll_seconds=tasks.number("poll_seconds", 1.0, least=0.1),
            gpu_ready_timeout_seconds=tasks.number("gpu_ready_timeout_seconds", 180),
            gpu_ready_poll_seconds=tasks.number("gpu_ready_poll_seconds", 10, least=1),
            results_dir=tasks.text("results_dir", "~/Manifold/results"),
            results_max_gb=tasks.number("results_max_gb", 5),
            results_max_minutes=tasks.number("results_max_minutes", 15),
        ),
        idle=IdleSettings(
            # The least that one launch may ask for is the least here too: 0 is
            # "off" for other settings, and ended every machine at once here.
            timeout_seconds=idle.number("timeout_seconds", 1800, least=shortest_idle),
            timeout_max_seconds=idle.number("timeout_max_seconds", 14400),
            timeout_min_seconds=shortest_idle,
            poll_seconds=idle.number("poll_seconds", 15, least=1),
            max_lifetime_min_seconds=idle.number("max_lifetime_min_seconds", None),
            max_lifetime_max_seconds=idle.number("max_lifetime_max_seconds", 2_592_000),
            ceiling_warning_seconds=idle.number("ceiling_warning_seconds", 600),
            # This one shipped documented-but-inert: it had no line here, so
            # it kept the dataclass default no matter what the file said, and
            # "set it to 0 to switch the check off" was untrue. never_asked
            # (below) names such a key now.
            busy_util_pct=idle.whole("busy_util_pct", 10),
            registered_endpoint_loading_grace_seconds=idle.number(
                "registered_endpoint_loading_grace_seconds", 3600),
        ),
        watches=WatchSettings(
            poll_seconds=watches.number("poll_seconds", 60, least=1),
            auto_launch_enabled=watches.yes("auto_launch_enabled", False),
        ),
        autopilot=AutopilotSettings(
            max_steps_default=autopilot.whole("max_steps_default", 20, least=1),
            max_steps_cap=autopilot.whole("max_steps_cap", 50, least=1),
            wait_cap_seconds=autopilot.number("wait_cap_seconds", 120),
            chat_timeout_seconds=autopilot.number("chat_timeout_seconds", 300),
            approval_timeout_seconds=autopilot.number("approval_timeout_seconds", 600),
        ),
        hub=HubSettings(
            local_endpoints=_or_default(tuple(
                LocalBrainEndpoint(str(e.get("name", "")),
                                   str(e.get("base_url", "")))
                for e in hub.entries("local_endpoints")
            ), hub, "local_endpoints", DEFAULT_LOCAL_ENDPOINTS),
            api_brains=_or_default(tuple(
                ApiBrain(str(b.get("name", "")), str(b.get("base_url", "")),
                         _still_offered(str(b.get("model", "")), wrong),
                         str(b.get("api_key_env", "")))
                for b in hub.entries("api_brains")
            ), hub, "api_brains", DEFAULT_API_BRAINS),
            cli_brains=_or_default(hub.names("cli_brains"), hub, "cli_brains",
                                   HubSettings.cli_brains),
            local_terminal=hub.yes("local_terminal", True, unclear=False),
            terminal_grace_seconds=hub.number("terminal_grace_seconds", 28800),
        ),
        gateway=GatewaySettings(
            metrics_ttl_seconds=gateway.number("metrics_ttl_seconds", 5),
            metrics_timeout_seconds=gateway.number("metrics_timeout_seconds", 1.5),
            shed_waiting=gateway.number("shed_waiting", 2),
            shed_kv_usage=gateway.number("shed_kv_usage", 0.90),
            # 0 or less: conversations are not kept (store reads false).
            response_ttl_hours=gateway.number("response_ttl_hours", 24),
            response_max_bytes=gateway.whole("response_max_bytes", 2_000_000),
            response_store_max_bytes=gateway.whole(
                "response_store_max_bytes", 200_000_000),
            ping_seconds=gateway.number("ping_seconds", 10),
            readiness_wait_seconds=gateway.number("readiness_wait_seconds", 2),
            # At least 100: the log is how a failed request is diagnosed,
            # and "0" must not come to mean "keep everything forever".
            request_log_keep=gateway.whole("request_log_keep", 20_000, least=100),
            # `strict`: only a value YAML loads as the boolean true
            # switches autowake on. That is `true`, and also an unquoted
            # `yes` or `on` (PyYAML follows YAML 1.1). A quoted string
            # ("true", "yes") or a 1 does not, because a switch that allows
            # unattended launches must not be flipped by a typo.
            autowake_enabled=gateway.yes("autowake_enabled", False, strict=True),
            autowake_wait_seconds=min(
                AUTOWAKE_MAX_WAIT_SECONDS,
                gateway.number("autowake_wait_seconds", 0)),
            autowake_refusal_cooldown_seconds=gateway.number(
                "autowake_refusal_cooldown_seconds", 300,
                least=AUTOWAKE_MIN_COOLDOWN_SECONDS),
            autowake_poll_seconds=gateway.number("autowake_poll_seconds", 5, least=1),
        ),
        telemetry=TelemetrySettings(
            sample_seconds=telemetry.number("sample_seconds", 30, least=1),
            retain_days=telemetry.number("retain_days", 30),
        ),
        storage=StorageSettings(
            rate_usd_per_gb_month=section("storage").number(
                "rate_usd_per_gb_month", 0.20),
        ),
        diagnostics=DiagnosticsSettings(
            log_to_file=diagnostics.yes("log_to_file", True),
            slow_request_seconds=diagnostics.number("slow_request_seconds", 5.0),
            loop_lag_seconds=diagnostics.number("loop_lag_seconds", 1.0),
        ),
        server=ServerSettings(
            allow_plaintext_lan=server.yes("allow_plaintext_lan", False),
        ),
        idle_spend=IdleSpendSettings(
            util_pct=idle_spend.number("util_pct", 5),
            min_window_seconds=idle_spend.number("min_window_seconds", 600),
            notify_after_seconds=idle_spend.number("notify_after_seconds", 1800),
            notify_usd=idle_spend.number("notify_usd", 1.0),
        ),
        auto_manage=AutoManageSettings(
            poll_seconds=auto_manage.number("poll_seconds", 5, least=1),
        ),
        # At least 1: 0 or a negative number reads as "multi-node off",
        # which is what 1 already says, never as "no cluster at all".
        clusters=ClusterSettings(
            max_nodes=clusters.whole("max_nodes", DEFAULT_CLUSTER_MAX_NODES, least=1),
            mesh_mode=clusters.text("mesh_mode").strip(),
            # Read as written: a bad port or range is refused at launch,
            # naming its key, by the orchestrator's shape check.
            wireguard_port=clusters.whole("wireguard_port", DEFAULT_WIREGUARD_PORT),
            wireguard_supernet=clusters.text(
                "wireguard_supernet", DEFAULT_WIREGUARD_SUPERNET).strip(),
            mesh_timeout_seconds=clusters.number(
                "mesh_timeout_seconds", DEFAULT_MESH_TIMEOUT_SECONDS),
            mesh_retry_seconds=clusters.number(
                "mesh_retry_seconds", DEFAULT_MESH_RETRY_SECONDS, least=1),
        ),
        preferences=preferences,
        ssh=SSHSettings(
            key_name=ssh.text("key_name", ""),
            private_key_path=ssh.text("private_key_path", "~/.ssh/id_ed25519"),
            username=ssh.text("username", "ubuntu"),
            connect_timeout_seconds=ssh.number("connect_timeout_seconds", 15),
            reconnect_base_seconds=ssh.number("reconnect_base_seconds", 1, least=0.1),
            reconnect_max_seconds=ssh.number("reconnect_max_seconds", 30, least=0.1),
            keepalive_interval_seconds=ssh.number("keepalive_interval_seconds", 15),
            keepalive_count_max=ssh.whole("keepalive_count_max", 3),
            command_timeout_seconds=ssh.number("command_timeout_seconds", 120, least=1),
        ),
        gcp=GCPSettings(
            project_id=gcp.text("project_id", os.environ.get("GCP_PROJECT_ID", "")),
            default_zone=gcp.text(
                # `or`: the line is there and empty in a copy of .env.example.
                "default_zone", os.environ.get("GCP_DEFAULT_ZONE") or "us-central1-a"),
            credentials_file=gcp.text(
                "credentials_file", os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "")),
        ),
        # Null-safe on purpose: an empty `harness:` block loads as None.
        # Every key is read, one line each, in harness_settings_from_dict.
        harness=harness_settings_from_dict(raw.get("harness") or {}, wrong),
        swarm=swarm_settings_from_dict(raw.get("swarm") or {}, wrong),
        default_connection_mode=mode,
        db_path=db_path,
    )
    # Last, when every key that has a reader was asked for. A setting without
    # a line above shows up here instead of being documented and inert.
    ignored = (*wrong,
               *(f"preferences.{said}" for said in wrong_preferences(asked_prefs)),
               *(f"{name}: not a setting" for name in never_asked(raw)
                 if not name.startswith("preferences.")),
               *(f"{name}: written again further down, and only the last one counts"
                 for name in lost))
    if ignored:
        logger.warning("%s: not everything in it counts: %s", path, "; ".join(ignored))
    names = {*ENV_NAMES, *ENV_OR_GCP,
             *(brain.api_key_env for brain in settings.hub.api_brains)} - {""}
    env_ignored = tuple(without_effect(
        env_file.read_text(encoding="utf-8-sig") if env_file.is_file() else "",
        names, {name for name in names if not os.environ.get(name)
                and not gcp.values.get(ENV_OR_GCP.get(name))}))
    if env_ignored:
        logger.warning("%s: not everything in it counts: %s", env_file,
                       "; ".join(env_ignored))
    return replace(settings, config_ignored=ignored, env_ignored=env_ignored,
                   gcp_in_config=tuple(key for key in ENV_OR_GCP.values()
                                       if gcp.values.get(key) is not None))
