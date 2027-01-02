"""FastAPI application — the single guarded gateway to Lambda Cloud.

Every client (dashboard, MCP server, future tools) is a thin consumer of
these endpoints; business logic and guards live in the Orchestrator, never
in clients.

Run modes:
- Real:  `uv run uvicorn app.main:create_default_app --factory` with .env set.
- Mock:  same, with MANIFOLD_MOCK=1 — canned Lambda API, in-memory storage,
         fake SSH. Zero live spend, works offline.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import hashlib
import json
import logging
import math
import os
import posixpath
import re
import secrets
import shlex
import signal
import sqlite3
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated
from urllib.parse import quote, urlsplit

import asyncssh
from fastapi import (
    Depends,
    FastAPI,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import (http_exception_handler,
                                        request_validation_exception_handler)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.routing import APIRoute
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from .safe_json import SafeJSONResponse
from .sidecar_client import SidecarError, SidecarRefused

from .config import (DATA_ROOT, ENV_OR_GCP, STARTED_WITH, Settings, for_programs, load_settings,
                     opens_in)
from .connections import (
    CommandTimeout,
    ConnectionState,
    MockSSHConnection,
    when_there_is_room,
)
from .db import (LIVE_LAUNCH_STATUSES, SQLITE_MAX_INTEGER, SQLITE_MIN_INTEGER,
                 Database, not_finite, unstorable_json, unstorable_number, utcnow)
from .config import env_value_problem, update_env_file
from .counted import counted
from .diagnostics import ASKED_TO_WAIT
from .disk import DISK_FULL, disk_is_full, replace_file
from .lambda_api import (
    FilesystemInfo,
    InstanceTypeInfo,
    LambdaAPIError,
    LambdaClient,
    MockLambdaClient,
    RealLambdaClient,
    SwappableLambdaClient,
    UnconfiguredLambdaClient,
    capacity_error,
)
from .agent import Autopilot
from . import audit_words
from . import bootstrap as boot
from . import own_machine
from . import serving
from .request_check import nothing_is_dropped
from .auth import (
    ROLES,
    NetworkGuardMiddleware,
    NonceStore,
    PrincipalResolver,
    RoleTable,
    TokenAuthMiddleware,
    current_principal,
    current_role,
    from_this_machine,
    role_allows,
    ensure_api_token,
    hash_token,
    valid_principal_name,
)
from . import folder_download
from . import google_login
from .asked_again import AskedAgain, advice, wait_for_detached
from . import localmodels
from .job_files import JobFiles, NotComplete, earlier_name, folder_place, place
from . import model_keys
from . import model_servers
from . import uploads
from . import volumes
from .dispatcher import Dispatcher, ParameterError, coerce_parameters
from .gateway_api import KEEPALIVE_COMMENT, SSE_HEADERS, register_gateway_routes
from .gateway_middleware import (ChatStreamNormalizer, MiddlewareOptions,
                                 OpenAIStreamEncoder, StreamError, answer_only)
from .harness import EventHub, HarnessError, HarnessRuntime, HarnessStore, SwarmOrchestrator
from .harness.mcp_client import McpClientManager, load_mcp_config, mcp_config_path
from .harness.persistence import WAITING_FOR_ROLLBACK_REASON
from .harness.tools import manifold_ops as harness_manifold_ops
from .gateway_router import (
    PROTOCOLS as GATEWAY_PROTOCOLS,
    AliasConfigError,
    Attempt,
    Gateway,
    Plan,
    RouteError,
    short_answer,
)
from .model_client import MockModelClient, ModelClientError
from .notifications import NotificationCenter, os_notify
from .once import Once
from .orchestrator import (
    LaunchRejected,
    Orchestrator,
    HomeFilesAtRisk,
    MachinesLeftRunning,
    TerminationBlocked,
    RestartRefused,
    TerminationRefused,
    launch_options,
    launch_progress,
    idle_timeout_within_bounds,
    max_lifetime_bounds,
)
from .places import PLACES, region_place
from .preferences import (GATEABLE_ACTIONS, PreferenceStore,
                          wrong_preferences)
from . import spend
from .sidecar_client import MockSidecarClient
from .image_checker import MockImageChecker, RealImageChecker
from .ssh_keys import LocalKeys, make_key
from . import storage_folders, storage_transfer, stored_text
from .data_safety import BACKUP_DIR
from .storage import (LIST_LIMIT, MockStorage, S3AdapterStorage, StorageClient,
                      StorageError)
from .strict_yaml import yes_or_no
from .task_queue import SQLiteTaskQueue
from .template_copy import own_copy, with_changes
from .templates import (AUTOPILOT_AUTHOR, TemplateError, gpu_memory_needed, load_templates,
                        model_port, parse_template)
from .run_capsules import (UNSTORABLE_TEXT, as_artifacts, build_capsule_snapshot,
                           capsule_markdown, model_pin, storable)
from .hub_links import not_a_name
from .hf_lookup import empty_metadata, least_download_gb, split_model_ref
from .own_models import NoKeys, OwnModels
from .stored_files import StoredFiles
from . import placement
from . import cluster_jobs
from . import autowake as autowake_module
from .model_compiler import (SERVING_TEMPLATES, HardwareOption, PlanRequest,
                             cannot_load, compile_serving_plan, driver_refuses, gguf_fit, gpu_arch,
                             parser_advice, parsers_by_name, parsers_of)
from .ide_attach import write_ssh_config_block, get_ide_urls
from .terminal_sessions import (
    WS_NO_CONNECTION,
    WS_SHELL_GONE,
    TerminalSession,
    TerminalSessionManager,
    in_our_terminal,
)
from .providers import ProviderRegistry, LambdaProvider, GCPProvider, MockGCPProvider, RealGCPProvider
from .providers import MockShadeformProvider, RealShadeformProvider
from .providers.base import (ProviderAuthRefused, ProviderError,
                             ProviderUnavailable, ProviderUnreachable, cloud_name)
from .subagent_engine import engine, NoHealthyEndpoint, SubagentDispatchError

logger = logging.getLogger("manifold.main")


# How each local shell's teardown ended: "sighup" = the group obeyed the
# hangup (the normal case), "sigkill" = it ignored the hangup past the
# grace window and was force-killed. A rising sigkill count is the smell
# of a rogue utility or wedged CLI living inside the terminals.
TERMINAL_TEARDOWNS = {"sighup": 0, "sigkill": 0}

# Phase 117: how long one cloud may take to answer an all-clouds read
# before it is reported as unavailable and the others are returned. A
# module constant so a test can shorten it.
PLACEMENT_READ_TIMEOUT_SECONDS = 20.0

# How long Ollama may take to say which models it has.
OLLAMA_LIST_SECONDS = 10.0

# Phase 119: an agent-harness SSE stream with nothing new to send writes a
# keep-alive comment this often, so proxies and clients do not take a quiet
# session for a dead connection. A module constant so a test can shorten it.
HARNESS_SSE_KEEPALIVE_SECONDS = 15.0

# Phase 119: at shutdown, how long to wait for a manifold op a harness
# session started and was then interrupted mid-way (a termination, a
# launch admission, a sync). They are left to finish rather than cut in
# half (harness/tools/manifold_ops.py), and they need the SSH connections
# orchestrator.shutdown() closes. Long enough for a Lambda termination's
# cloud call; a GCP delete still running after this is left to the
# reconcile sweep at the next start, as any outside termination is.
HARNESS_OPS_SHUTDOWN_WAIT_SECONDS = 60.0

# Started on a full disk: how often what the previous backend left open is
# tried again.
LEFT_OPEN_SECONDS = 5.0

# Phase 119: what an MCP bridge audit row says instead of the backend's
# refusal text when the call was about a LOCAL harness session. Refusals
# there can name the folder, a file in it, or the configured local_roots,
# and the audit log is readable by viewers (DESIGN 20.6).
LOCAL_HARNESS_DETAIL_WITHHELD = "rejected (detail withheld: local session)"

# Strong references to in-flight reap tasks. asyncio.create_task keeps
# only a weak reference; without this set a pending reap could be
# garbage-collected mid-flight - and a vanished reap means zombies and
# never-fired escalations.
_REAP_TASKS: set = set()


def _replaced_shell_notice(local_cwd=None) -> str:
    """What to print when a session id was asked for and its shell is gone.

    Only printed when the CLIENT said it expected one (?resume=1). Printed
    on every new session id, this told a brand-new tab that "the previous
    shell for this session had ended" when there had never been a previous
    shell - a false report of lost work, on the one screen whose whole job
    is being honest about lost work.

    Reattaching used to hand back a fresh prompt with no explanation, which
    reads as "my work vanished" - the shell had been reaped or had exited,
    and nothing said so. Manifold restores the TERMINAL; it cannot restore a
    process it killed. What it can do is say what happened and point at the
    thing that CAN be resumed.

    Claude Code writes every conversation to
    ~/.claude/projects/<cwd-with-slashes-as-dashes>/<session>.jsonl on the
    machine it ran on, and killing a shell does not touch those files. So a
    lost session is nearly always recoverable, and the user's own report -
    "I lose my entire chat history" - was about not being told where it
    went. Only the directory LISTING is read here; no transcript is opened.
    """
    lines = [
        "\r\n[manifold] The previous shell for this session had ended, so "
        "this is a new one.",
        "[manifold] Anything that was running in it (an agent, a job) "
        "stopped when it ended; see Activity for when and why.",
    ]
    if local_cwd is not None:
        try:
            from pathlib import Path
            encoded = str(Path(local_cwd).resolve()).replace("/", "-")
            transcripts = sorted(
                (Path.home() / ".claude" / "projects" / encoded).glob("*.jsonl"))
        except OSError:
            transcripts = []
        if transcripts:
            lines.append(
                f"[manifold] Still there, from Claude Code in this directory: "
                f"{counted(len(transcripts), 'conversation')}; "
                f"run  claude --resume  to pick one up.")
    return "\r\n".join(lines) + "\r\n\r\n"


def _end_shell_group(pid: int, *, grace_seconds: float = 5.0,
                     label: str = "", on_escalation=None):
    """End a local terminal shell and everything it spawned, then reap it.

    The escalation ladder: SIGHUP to the whole group first (pty.fork made
    the child a session leader, so its pid doubles as a process-group id -
    killpg catches children the shell left running, where a bare
    kill(pid) let them linger), then a non-blocking waitpid(WNOHANG)
    verification loop for `grace_seconds`, then SIGKILL to the group if
    the hangup was ignored. The reap waitpid()s the child - without it
    EVERY exited local shell stayed a zombie until the backend itself
    exited. Each outcome bumps TERMINAL_TEARDOWNS by which rung ended the
    shell; `on_escalation` (best-effort) fires just before the SIGKILL so
    the caller can record pgid + shell context to the audit trail.

    Returns the reap task (production callers ignore it; tests await it
    for deterministic counter visibility). Safe to call on an
    already-dead shell: signalling errors are ignored and the reap still
    collects the zombie. POSIX only (the local terminal endpoint already
    refuses Windows)."""

    def signal_group(sig: int) -> None:
        """killpg, falling back to a direct kill if the group does not
        exist YET: pty.fork's child calls setsid in the child, so a
        teardown racing a just-forked shell (tab opened and instantly
        closed) can beat the setsid - killpg raises ProcessLookupError
        while the process itself is alive and un-signalled."""
        try:
            os.killpg(pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    signal_group(signal.SIGHUP)

    async def _reap() -> None:
        for _ in range(max(1, int(grace_seconds / 0.1))):
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                TERMINAL_TEARDOWNS["sighup"] += 1
                return                            # already collected
            if done:
                TERMINAL_TEARDOWNS["sighup"] += 1
                return
            await asyncio.sleep(0.1)
        TERMINAL_TEARDOWNS["sigkill"] += 1
        logger.warning(
            "terminal %s (pgid %d) ignored SIGHUP for %.1fs; escalating "
            "to SIGKILL", label or "shell", pid, grace_seconds)
        if on_escalation is not None:
            try:
                on_escalation()
            except Exception:
                pass
        signal_group(signal.SIGKILL)              # it ignored the hangup
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass

    task = asyncio.get_running_loop().create_task(_reap())
    _REAP_TASKS.add(task)
    task.add_done_callback(_REAP_TASKS.discard)
    return task


# -- what a request may carry, and how every answer is written -------------------
# One class of bug, met five review rounds in a row: a number or a piece of
# text from a request that the database or strict JSON cannot hold was
# stored or echoed, so the request answered 500 AFTER its side effect, and
# a shared GET then answered 500 for everyone. It is closed in these few
# places and nowhere per route:
#
#   intake  RequestModel      every request body model
#           ManifoldRoute     every JSON body that no model checks
#           FiniteFloat/DbInt every number in a URL
#   output  SafeJSONResponse  every JSON answer, refusals included
#
# The guards themselves (ceilings, budgets, task parameters) refuse the same
# numbers in orchestrator.py, dispatcher.py and preferences.py, because
# Autopilot, the harness tools and autowake call them without HTTP.


class RequestModel(BaseModel):
    """The base of every request body. Four rules, none of them per field:

    1. A float field refuses NaN and Infinity (allow_inf_nan=False), also
       when they arrive as the strings "nan" and "inf" (pydantic turns a
       numeric string into a float) or as 1e400 (valid JSON, read as
       Infinity). NaN matters most: it compares False with everything, so
       it walks through `value < minimum` and `value > maximum` checks.
    2. An integer field (a field whose own value is a whole number)
       must fit the 64 bits SQLite stores.
    3. Free-form JSON (a dict or list field: task parameters, preferences,
       chat messages, audit arguments) is kept as JSON text or passed on.
       Any integer fits there, but a number that is not finite and a lone
       surrogate do not, at any depth. A lone surrogate is refused in a
       plain `str` field for the same reason (pydantic itself only refuses
       one in a str field that has a max_length).
    4. A field that the request does not have is refused (Phase 191), not
       dropped: a job sent with `instance_id` instead of `target_instance_id`
       could run on any machine, and a misspelled limit was no limit.

    Rules 2 and 3 are the validator below. It runs after the fields are
    valid, so every ordinary validation error is still FastAPI's own 422.

    A new request body must derive from this class; a test walks every
    route and fails on one that does not."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    @model_validator(mode="after")
    def _can_be_kept(self):
        fields = dict(self)
        problem = unstorable_json(fields)
        for value in fields.values():
            if isinstance(value, int):          # rule 2: the field itself
                problem = problem or unstorable_number(value)
        if problem:
            # The HTTP refusal itself, not a validation error: FastAPI's
            # 422 would echo the offending input, which is exactly what
            # cannot be written back. One sentence instead, the same one
            # POST /tasks has always refused unstorable text with.
            raise HTTPException(422, f"the request contains {problem}")
        return self


# Numbers in the URL. A query value arrives as text, so "nan", "inf" and a
# 30-digit integer all parse; these types refuse them with FastAPI's own
# 422 before a handler runs. Use them for every numeric query or path
# parameter (the same test enforces it). The few integers that are
# deliberately clamped instead (an event cursor past every id means
# "nothing new") are named in that test.
FiniteFloat = Annotated[float, Query(allow_inf_nan=False)]
DbInt = Annotated[int, Query(ge=SQLITE_MIN_INTEGER, le=SQLITE_MAX_INTEGER)]
ByteCount = Annotated[int, Query(ge=0, le=SQLITE_MAX_INTEGER)]
OptionalDbInt = Annotated[int | None, Query(ge=SQLITE_MIN_INTEGER, le=SQLITE_MAX_INTEGER)]
# How many rows: SQLite takes a negative number for "all of them" (Phase 257).
RowCount = Annotated[int, Query(ge=0, le=SQLITE_MAX_INTEGER)]
OptionalRowCount = Annotated[int | None, Query(ge=0, le=SQLITE_MAX_INTEGER)]
LogPosition = Annotated[int, Query(ge=0, le=SQLITE_MAX_INTEGER)]
DbIntInPath = Annotated[int, PathParam(ge=SQLITE_MIN_INTEGER, le=SQLITE_MAX_INTEGER)]


def stream_poll_seconds(requested: float) -> float:
    """How often a task stream looks for news, whatever was asked for.

    The two task streams read the database in a loop and sleep
    `poll_interval` between reads. Zero or a negative number made that a
    loop with no pause (a whole CPU until the client went away), and a
    huge one a stream that never said anything. The pace of the server's
    own loop is the server's to bound, so it is clamped, not refused."""
    return max(0.05, min(requested, 5.0))


class SomeFilesBody(RequestModel):
    """Files of a folder, by their names in it."""
    path: str
    names: Annotated[list[str], Field(min_length=1, max_length=10_000)]


class FiniteJSONRequest(Request):
    """A request whose JSON body may not hold NaN or Infinity.

    For the routes whose body is NOT a RequestModel: the ones that read
    `await request.json()` themselves (the /v1 gateway, the alias routes)
    and the one that takes a plain dict. Python's json reads NaN, Infinity
    and 1e400 (as Infinity); no JSON writer can send them on to a model
    server or write them back, so they are refused when the body is read.
    Raising JSONDecodeError makes FastAPI answer its usual 422 for a body
    it declared, and makes a route's own `except` answer its usual 400.

    Only that: an integer of any size and any text are fine in a body
    that is passed on (a tool's JSON schema may well say
    "maximum": 18446744073709551615). What such a route stores, it checks
    itself (the gateway refuses a lone surrogate with its own error)."""

    async def json(self):
        value = await super().json()
        problem = not_finite(value)
        if problem:
            raise json.JSONDecodeError(f"The body holds {problem}.", "", 0)
        return value


class ManifoldRoute(APIRoute):
    """The route class of the whole app (set on app.router in create_app,
    before any route is declared, so gateway_api's routes get it too)."""

    def get_route_handler(self):
        handler = super().get_route_handler()
        if _body_is_a_request_model(self):
            # The model refuses the same numbers, and names the field.
            return handler

        async def finite(request: Request):
            return await handler(FiniteJSONRequest(
                request.scope, request.receive, request._send))
        return finite


def _body_is_a_request_model(route: APIRoute) -> bool:
    """True when every body parameter of the route is a RequestModel (or an
    optional one)."""
    params = route.dependant.body_params
    if not params:
        return False
    for param in params:
        annotation = param.field_info.annotation
        choices = [a for a in getattr(annotation, "__args__", (annotation,))
                   if a is not type(None)]
        if not all(isinstance(c, type) and issubclass(c, RequestModel) for c in choices):
            return False
    return True


class DispatchRequest(RequestModel):
    model: str
    prompt: str
    role: str = "coding"
    tools: list[dict] | None = None
    lora_name: str | None = None


class LaunchRequest(RequestModel):
    instance_type: str
    region: str
    filesystem: str
    # Phase 103: more filesystems to MOUNT beside the primary one, for a run
    # that reads one dataset and writes another. Attach-only: jobs still mount
    # the primary, and extras are reached by absolute /lambda/nfs/<name> path
    # from commands, the file routes and a shell. The orchestrator owns every
    # rule about them (cap, duplicates, region lock) so background callers hit
    # the same wall this one does.
    extra_filesystems: list[str] = Field(default_factory=list)
    connection_mode: str | None = None
    ssh_key_name: str | None = None    # falls back to ssh.key_name in config.yaml
    name: str = Field(default="", max_length=64)
    idle_timeout_seconds: float | None = None
    # Opt-in hard ceiling on total lifetime, measured from the moment the
    # provider ACCEPTS the launch (so it includes boot). None = no ceiling,
    # which is the default and the behaviour every existing client gets.
    max_lifetime_seconds: float | None = None
    # Ceiling on ACTIVE time, anchored at health-check pass (Phase 97):
    # boot and driver reboots never come out of this budget. The absolute
    # max_lifetime above remains the outer bound; either firing terminates
    # through the same rescue-first flow.
    max_active_seconds: float | None = None
    # None = "use the account's default provider" (Phase 102), which is what
    # a client that never heard of the toggle sends. Naming one still wins,
    # and the dashboard always names one. The default lives in preferences
    # and is resolved in the orchestrator, never here: a route that picked
    # the cloud would be a second place the answer is decided.
    provider: str | None = None
    # What this box is for, in the launcher's own words (Phase 94). Shown to
    # everyone who lists instances, so a reader who did not launch it can
    # tell work from waste. Optional: an empty purpose is reported as
    # unattributed rather than filled in with a guess.
    purpose: str = Field(default="", max_length=200)
    # A setup script the box runs once when it comes up (Phase 104): the
    # clone-install-pull dance nobody should have to come back and start by
    # hand. Empty = none, and none is the default. 16 KiB matches the
    # detached-command cap these bytes travel through anyway; over it the
    # request is refused with the number rather than truncated.
    bootstrap: str = Field(default="", max_length=16384)


class ClusterLaunchRequest(RequestModel):
    instance_type: str
    region: str
    filesystem: str
    # How many identical machines (Phase 118): 1 up to config.yaml's
    # clusters.max_nodes. Every value is judged by the orchestrator, which
    # admits the whole cluster with one guard or refuses it with no row.
    node_count: int
    connection_mode: str | None = None
    ssh_key_name: str | None = None
    name: str = ""
    # None = the account's default provider, resolved by the orchestrator
    # exactly like POST /instances (Phase 114). This used to default to
    # 'lambda', which silently sent a GCP-default account's workspace to a
    # cloud it had not chosen. An explicit name always wins.
    provider: str | None = None
    # How the nodes of a multi-node cluster reach each other: "tailscale"
    # or "wireguard". None = config.yaml's clusters.mesh_mode (automatic by
    # default). One node has no mesh, so a valid mode is not recorded for
    # it; an unknown value is still refused (400), whatever the node count.
    mesh_mode: str | None = None


class ClusterServeRequest(RequestModel):
    """POST /clusters/{cluster_id}/serve (Phase 118): serve one model across
    every node of a mesh-ready cluster. The plan comes from the serving
    compiler with the cluster as its one machine: tensor parallel within a
    node, pipeline parallel across the nodes."""
    model_id: str = Field(min_length=1, max_length=300)
    # Required, like a deploy: what the cluster's GPUs are for.
    purpose: str = Field(min_length=1, max_length=200)
    workload: Literal["agent", "chat", "swarm"] = "agent"
    target_context: int | None = Field(default=None, ge=1024, le=1_048_576)
    # llama.cpp does not run one model across machines.
    engine_preference: Literal["auto", "vllm", "sglang"] = "auto"
    quant_preference: str = Field(default="auto", max_length=32,
                                  pattern=r"^[A-Za-z0-9_.-]+$")
    prefix_caching: Literal["auto", "on", "aggressive", "off"] = "auto"
    allow_remote_code: bool = False
    max_num_seqs: int | None = Field(default=None, ge=1, le=1024)
    # The name the gateway lists it under (empty = the model id).
    served_model_name: str = Field(default="", max_length=200,
                                   pattern=r"^[A-Za-z0-9._:/-]*$")
    # The head's loopback API port (the gateway reaches it over SSH).
    port: int = Field(default=8080, ge=1024, le=65535)
    # Let NCCL use an InfiniBand/RoCE fabric if a node has one. Off by
    # default: that traffic does not cross the encrypted mesh. Recorded in
    # every member's capsule (it is a template parameter).
    allow_rdma_fabric: bool = False


class ClusterJobRequest(RequestModel):
    """POST /clusters/{cluster_id}/jobs (Phase 118): run any network: mesh
    template (ray-cluster, deepspeed-cluster, ...) as one group across a
    mesh-ready cluster's nodes. `parameters` are shared by every node; the
    per-node ones (rank, mesh addresses, ...) are filled in by Manifold."""
    template: str
    parameters: dict = Field(default_factory=dict)
    purpose: str = Field(default="", max_length=200)


class IdleTimeoutRequest(RequestModel):
    idle_timeout_seconds: float | None = None
    provider: str = 'lambda'


class MaxLifetimeRequest(RequestModel):
    max_lifetime_seconds: float | None = None


class MaxActiveRequest(RequestModel):
    max_active_seconds: float | None = None


class PrincipalRequest(RequestModel):
    # Module level, not nested in create_app: `from __future__ import
    # annotations` turns hints into strings that FastAPI resolves against
    # module globals - a closure-local model silently degrades to a query
    # parameter and every POST 422s.
    name: str
    # Phase 80: viewer observes, operator works, admin governs.
    role: str = "operator"
    # Phase 81: ENFORCED hourly ceiling on this principal's attributed
    # burn (None = unlimited). A rate guard, not the advisory wallet.
    max_hourly_spend_usd: float | None = None


class JobFile(RequestModel):
    """A file that POST /job-files keeps, and where the job wants it."""
    id: str = Field(max_length=100)
    path: str = Field(min_length=1, max_length=1000)
    # The file is a tar archive of a folder, and `path` is the folder's.
    folder: bool = False


class ShowFolderRequest(RequestModel):
    path: str = Field(min_length=1, max_length=4000)


class TaskRequest(RequestModel):
    template: str
    parameters: dict = Field(default_factory=dict)
    # Auto-manage (Phase 24): when true, Manifold owns the whole instance
    # lifecycle for this job (launch -> run -> sync -> terminate) using the
    # GPU/region/filesystem below. When false, the job runs on whatever
    # instance is already connected, exactly as before.
    auto_manage: bool = False
    gpu_type: str | None = None
    region: str | None = None
    filesystem: str | None = None
    # Auto-manage only (Phase 114): the cloud gpu_type/region/filesystem
    # belong to. None = the account default AT SUBMISSION, recorded on the
    # task so a later default flip never moves a queued job.
    provider: str | None = None
    # Pin a manual job to a specific connected instance (multi-GPU). Omit
    # to take the first free instance. Refused together with auto_manage.
    target_instance_id: str | None = None
    # Phase 77: task ids this job runs AFTER. It stays queued until every
    # one succeeds, and settles as 'skipped' if any of them cannot. Must
    # reference tasks that already exist; immutable after enqueue (which is
    # what makes cycles impossible - see DECISIONS.md).
    depends_on: list[str] = Field(default_factory=list)
    # A server on target_instance_id that leaves this job no GPU memory is
    # stopped when it is the job's turn (Phase 408).
    stop_server: bool = False
    # Optional provenance supplied by the caller. Manifold records unknowns
    # as unknown; it never fabricates source or artifact hashes after a run.
    code_revision: str | None = None
    input_artifacts: list[dict] = Field(default_factory=list)
    # Put on the job's filesystem before it starts (Phase 491).
    files: list[JobFile] = Field(default_factory=list, max_length=200)
    # What it wrote is copied to this computer when it has succeeded, before
    # its machine is ended (Phase 492).
    copy_results: bool = False


class ModelPlanRequest(RequestModel):
    """POST /models/plan (Phase 115). Everything but model_id is optional;
    the compiler fills the rest from the workload profile."""
    model_id: str = Field(min_length=1, max_length=300)
    workload: Literal["agent", "chat", "swarm"] = "agent"
    target_context: int | None = Field(default=None, ge=1024, le=1_048_576)
    engine_preference: Literal["auto", "vllm", "sglang", "llamacpp"] = "auto"
    # Restricts the LAUNCHABLE candidates to one cloud; connected instances
    # are listed whatever cloud they are on. "all" (Phase 117) is the
    # explicit cross-cloud plan: every configured cloud is read in
    # parallel, the ones that could not answer are named in
    # unavailable_providers, and each launch candidate is checked against
    # the spend limit and labelled for storage.
    provider: str | None = None
    # With provider "all" only: rank a type that can attach persistent
    # storage ahead of a scratch-only one (after fit, before price).
    persistent: bool = False
    # Plan for exactly this connected instance instead of the catalog.
    instance_id: str | None = None
    # The one that a model in /data/models is on (Phase 624): only machines that
    # can have it are listed. Left out, those that can have any of yours.
    filesystem: str | None = Field(default=None, max_length=128)
    enable_lora: bool = False
    # auto | none | fp8 (weight quantization at load) | a GGUF quant tag
    quant_preference: str = Field(default="auto", max_length=32,
                                  pattern=r"^[A-Za-z0-9_.-]+$")
    prefix_caching: Literal["auto", "on", "aggressive", "off"] = "auto"
    # Ask for --trust-remote-code. Still refused at deploy unless
    # policy.yaml permits it; planning with it changes nothing on a box.
    allow_remote_code: bool = False
    max_num_seqs: int | None = Field(default=None, ge=1, le=1024)


class ModelDeployRequest(RequestModel):
    """POST /models/deploy (Phase 115): plan (or take a plan) and serve.

    Exactly one of: target_instance_id (a connected box), auto_launch (a
    new box through the guarded launch path), or neither (the best
    connected box the plan found; nothing is ever launched implicitly)."""
    model_id: str | None = Field(default=None, max_length=300)
    plan: dict | None = None
    # Required, like a research-key handout: a GPU spent on a model should
    # say what for. Lands on the launch row and in the audit log.
    purpose: str = Field(min_length=1, max_length=200)
    workload: Literal["agent", "chat", "swarm"] = "agent"
    target_context: int | None = Field(default=None, ge=1024, le=1_048_576)
    engine_preference: Literal["auto", "vllm", "sglang", "llamacpp"] = "auto"
    enable_lora: bool = False
    quant_preference: str = Field(default="auto", max_length=32,
                                  pattern=r"^[A-Za-z0-9_.-]+$")
    prefix_caching: Literal["auto", "on", "aggressive", "off"] = "auto"
    allow_remote_code: bool = False
    max_num_seqs: int | None = Field(default=None, ge=1, le=1024)
    target_instance_id: str | None = None
    auto_launch: bool = False
    provider: str | None = None
    instance_type: str | None = None
    region: str | None = None
    filesystem: str | None = None
    # Bounds for a NEW launch only (auto_launch); refused otherwise.
    max_active_seconds: float | None = None
    max_lifetime_seconds: float | None = None
    idle_timeout_seconds: float | None = None


class CreateFilesystemRequest(RequestModel):
    name: str
    region: str


class CreateVolumeRequest(RequestModel):
    """A GCP data volume (Phase 112). `zone` and not `region`: a Persistent
    Disk is zonal and can only attach to an instance in its own zone."""
    name: str
    zone: str
    size_gb: int


class WatchRequest(RequestModel):
    instance_type: str
    region: str | None = None          # None: any region (Phase 556)
    filesystem: str | None = None      # required only for auto_launch
    auto_launch: bool = False
    # Which cloud's catalog to watch (Phase 114). None = the account default
    # at creation, recorded on the watch.
    provider: str | None = None


class AgentAuditRequest(RequestModel):
    tool: str
    args: dict = Field(default_factory=dict)
    note: str = ""                     # caller-supplied session note
    result: str = ""                   # one-line result summary


class AutopilotRequest(RequestModel):
    goal: str = Field(min_length=4, max_length=4000)
    # Either a full brain ref ("instance:<id>" | "local:<ep>/<model>" |
    # "api:<name>") or the legacy instance id field below.
    brain: str | None = None
    brain_instance_id: str | None = None
    max_steps: int | None = Field(default=None, ge=1)
    # True removes the step cap entirely (stored as max_steps=0): the run
    # ends only via done/cancel/failure. What it spends on machines stays
    # bounded by the guards and any approval gates.
    unlimited_steps: bool = False
    # The run ends ("exhausted") once its model calls used this many tokens.
    # Nothing else bounds what a paid API bills for them (Phase 453).
    token_budget: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER)
    # Which actions pause for a human Approve/Deny. None = use the saved
    # policy from Settings (launch-only by default). An explicit list is a
    # per-run override; [] means fully autonomous within the guards.
    approve_actions: list[str] | None = None
    # Legacy (pre-Phase 37) boolean: true gates ALL gateable actions. Only
    # consulted when approve_actions is absent.
    require_approval: bool | None = None


class AutopilotGoOn(RequestModel):
    # Another model than the run had, by its ref. None: the same one.
    brain: str | None = Field(default=None, min_length=1, max_length=300)
    # Added to the run's own limits. Needed when it has used one of them up.
    more_steps: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER // 4)
    more_tokens: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER // 4)


class ApprovalDecision(RequestModel):
    approve: bool
    # Phase 126, agent-harness shell cards only: approve, and let this exact
    # command run without asking again for the rest of the session. Refused
    # (422) with approve false, and for a card that does not offer it
    # (`args.session_allow`).
    allow_for_session: bool = False


class PreferencesPatch(RequestModel):
    """A partial update; every section and field is optional. The route refuses
    an unknown key (a misspelled approval gate was no gate) and a value without
    a meaning ("false" in quotes switched a gate on)."""
    approvals: dict | None = None
    notifications: dict | None = None
    data_safety: dict | None = None
    guardrails: dict | None = None
    # {"default_provider": "lambda"|"gcp"|...}: which cloud a launch that
    # names no provider lands on. Validated in the route against the
    # registered providers - preferences.py cannot see the registry, and
    # silently keeping the old value would look like a saved setting.
    providers: dict | None = None
    # {"favorites": ["vllm-serve", ...]}: template names pinned to the top
    # of every template list (Phase 107).
    templates: dict | None = None
    # Every section of Preferences must be listed here. A section that is
    # missing was dropped before the handler ever saw it, so PUT returned 200
    # with the value unchanged - a silent success on a failed write. Since
    # Phase 191 it is a 422. worklog was in exactly that state until Phase
    # 76c; test_preferences_round_trip_every_section guards it now.
    worklog: dict | None = None
    onboarding: dict | None = None


class NotificationsReadRequest(RequestModel):
    # Omit to mark everything read.
    ids: list[str] | None = None


class CustomTemplateRequest(RequestModel):
    yaml: str = Field(min_length=20, max_length=65536)


class StoredTextRequest(RequestModel):
    """PUT /storage/text. `mark` is the one that GET gave for the file that this text
    replaces; without it the file is a new one."""
    filesystem: str
    path: str
    text: str
    mark: str = ""


class TemplateCopyRequest(RequestModel):
    # By a field's name: what becomes its default. An empty one stays as it is.
    parameters: dict = Field(default_factory=dict)
    # What the copy runs is given the HuggingFace token. Only an admin may save that.
    with_token: bool = False
    # Text that stands once in the copy, and what stands there instead (Phase 672).
    changes: dict[str, str] = Field(default_factory=dict, max_length=100)


RUN_OUTPUT_CHARS = 64 * 1024


class RunCommandRequest(RequestModel):
    command: str = Field(min_length=1, max_length=8192)
    timeout: float = Field(default=120.0, gt=0, le=600)
    # At most this much of stdout, and of stderr, is returned.
    max_output_chars: int = Field(default=RUN_OUTPUT_CHARS, ge=200, le=RUN_OUTPUT_CHARS)


def own_port() -> str:
    """The port that this backend answers on, for commands that name it."""
    return os.environ.get("MANIFOLD_PORT", "8000").strip() or "8000"


def both_ends(text: str, keep: int, more: int = 0) -> str:
    """At most `keep` characters of a text: its beginning and its end, and
    between them how many are missing. A file starts at the top, and how a
    command went is said at the bottom. `more` is how much was already
    missing in the middle, in bytes."""
    if len(text) <= keep:
        return text
    half = keep // 2
    return (f"{text[:half]}\n[... {'about ' if more else ''}"
            f"{len(text) - 2 * half + more:,} characters left out ...]\n"
            f"{text[-half:]}")


class RegisterEndpointRequest(RequestModel):
    port: int = Field(ge=1, le=65535)
    model_id: str = Field(min_length=1, max_length=200)
    # Why this server exists - shown beside the endpoint, lands in the
    # audit row. Same job as a launch purpose.
    note: str = Field(default="", max_length=200)


class SetResearchKeyRequest(RequestModel):
    value: str = Field(min_length=1, max_length=4096)
    note: str = Field(default="", max_length=200)


class RevealResearchKeyRequest(RequestModel):
    # Required at the BACKEND, unlike launch purpose (which stayed
    # backend-optional for old bridges): this endpoint is born with the
    # requirement and has no legacy callers to indulge. A secret handout
    # with an unexplained purpose should not be possible to express.
    purpose: str = Field(min_length=1, max_length=200)


class RunDetachedRequest(RequestModel):
    command: str = Field(min_length=1, max_length=16384)
    # What this work is, in words. Lands in the activity verdict that keeps
    # the idle sweep off the box, so a good note is self-defence.
    note: str = Field(default="", max_length=200)


class RenameRequest(RequestModel):
    # Empty restores the Lambda launch-time name.
    name: str = Field(default="", max_length=64)


class ChatRequest(RequestModel):
    # content may be a string, or OpenAI content-parts (text + image_url)
    # for vision models — the payload is relayed verbatim either way.
    messages: list[dict] = Field(min_length=1)   # [{role, content}, ...]
    # Thoughts count too. It is cut to what fits beside the messages.
    max_tokens: int = Field(default=8192, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    # Tools mode: the backend runs a guarded action loop (browse/read the
    # instance's filesystems, queue jobs) between the user and the model.
    tools: bool = False
    # Phase 114: an instance may serve several models (one per loopback
    # port). Pick one by model id or port; omit both for the first.
    model_id: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)


class CloudLoginRequest(RequestModel):
    # Yes to a refusal with `left_running`: machines run on that Manifold no
    # longer sees with this key or project (Phase 446).
    leave_running: bool = False


class LambdaKeyRequest(CloudLoginRequest):
    api_key: str


class ShadeformKeyRequest(CloudLoginRequest):
    # repr=False: a validation error or a debug print of the request must
    # not show the key.
    api_key: str = Field(repr=False)

class GCPConfigRequest(CloudLoginRequest):
    # Only the project id is required. ADC (`gcloud auth application-default
    # login`) is the PRIMARY auth path and involves no credentials file, so
    # zone and file are optional - the original required-with-min-length
    # fields made the Settings form unusable for exactly the setup the docs
    # recommend, caught the first time a real GCP project was configured
    # (2026-08-18).
    project_id: str = Field(min_length=4)
    default_zone: str = ""
    credentials_file: str = ""


class S3KeysRequest(RequestModel):
    access_key_id: str = Field(min_length=4)
    secret_access_key: str = Field(min_length=8)


class ModelKeyRequest(RequestModel):
    name: str                   # as it is called in .env
    key: str = Field(min_length=8)


class ModelServerRequest(RequestModel):
    name: str = Field(max_length=32)
    address: str = Field(min_length=1, max_length=500)
    key: str = Field(default="", max_length=1000)


class KeepAliveRequest(RequestModel):
    enabled: bool


class ProjectBriefRequest(RequestModel):
    content: str = Field(max_length=20000)


class AgentHandshakeRequest(RequestModel):
    session_id: str
    protocol: str = "manifold-v1"
    reset: bool = False


class DistillConfigRequest(RequestModel):
    # Module level, not nested in create_app - see PrincipalRequest above for
    # why a closure-local model degrades to a query parameter and 422s.
    # What the student should learn, in plain words, e.g. "distill film-shot
    # tagging into a 3B LoRA that fits an A10".
    spec: str = Field(min_length=10, max_length=4000)
    # The curated training file's bare name under <filesystem>/synthesized
    # (llm-judge's kept-*.jsonl, or llm-synthesize's output).
    dataset: str = Field(min_length=1, max_length=128)
    # Which brain writes the config: any ref from GET /brains.
    brain: str = Field(min_length=3, max_length=200)
    # Optional: pin the student base instead of letting the brain pick one
    # off the shelf. Must still be a shelf entry; the validator checks it.
    student_model: str = Field(default="", max_length=200)


class ModelPullRequest(RequestModel):
    # Module level, not nested in create_app - see PrincipalRequest above.
    # Source 1 (SFTP): pull a .gguf from a connected GPU instance's persistent
    # filesystem (<filesystem>/models/<name>).
    instance_id: str | None = Field(default=None, min_length=1, max_length=128)
    # Source 2 (HuggingFace Hub, Phase 121): direct resumable HTTP Range pull.
    hf_repo: str | None = Field(default=None, min_length=3, max_length=200)
    hf_filename: str | None = Field(default=None, min_length=5, max_length=256)
    # The .gguf's bare filename under DATA_ROOT/models. Optional for HuggingFace (defaults to basename of hf_filename).
    name: str | None = Field(default=None, min_length=1, max_length=128)
    # Source 3 (Phase 623): the same file of a filesystem, without a machine.
    filesystem: str | None = Field(default=None, min_length=1, max_length=128)
    # Optional expected SHA-256 hex digest verified while streaming.
    expected_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    # False (default) waits for completion (HTTP 200); True runs in background
    # and returns HTTP 202 with a pull_id pollable at GET /models/pulls.
    background: bool = False


class PullCancelRequest(RequestModel):
    discard_partial: bool = False


class ModelInstallRequest(RequestModel):
    # A file already in the local library (GET /models/local).
    name: str = Field(min_length=1, max_length=128)
    # What it will answer to in Ollama, and in the brain picker.
    ollama_name: str = Field(default="", max_length=64)
    # Ollama's `create` overwrites an existing name without asking; this
    # makes that the caller's explicit decision rather than a side effect.
    overwrite: bool = False
    # Phase 121: optional Ollama Modelfile tuning (e.g. num_ctx=32768 for
    # agentic coding sessions). Omitted (None) preserves the plain `FROM` file.
    num_ctx: int | None = Field(default=None, ge=512, le=1_048_576)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)
    system_prompt: str | None = Field(default=None, max_length=16000)


class LocalRunnerStartRequest(RequestModel):
    """POST /local-runners/start (Phase 121): launch a strictly loopback-only
    managed local inference server (Apple Silicon MLX or llama-server)."""

    engine: Literal["mlx", "llamacpp"]
    model: str = Field(min_length=1, max_length=200)
    port: int | None = Field(default=None, ge=1024, le=65535)
    ctx_size: int = Field(default=32768, ge=512, le=1_048_576)
    max_tokens: int | None = Field(default=None, ge=64, le=262144)
    n_gpu_layers: int = Field(default=999, ge=0, le=9999)
    parallel: int = Field(default=1, ge=1, le=64)
    cache_type_k: str = Field(default="q8_0", max_length=16)
    cache_type_v: str = Field(default="q8_0", max_length=16)
    flash_attn: bool = True
    no_thinking: bool = False


class TierPolicyRequest(RequestModel):
    """Explicit hybrid local <-> cloud-GPU escalation policy (Phase 121)."""

    deep_model: str | None = Field(default=None, max_length=300)
    auto_escalate_after_failures: int = Field(default=2, ge=0, le=20)
    max_escalations: int = Field(default=5, ge=1, le=50)
    require_approval: bool = False
    escalate_next_turn: bool = False
    reason: str | None = Field(default=None, max_length=500)
    clear: bool = False


class SealCapsuleRequest(RequestModel):
    """POST /harness/sessions/{session_id}/seal-capsule (Phase 123)."""

    parent_capsule_id: str | None = Field(default=None, max_length=64)
    verification_command: str | None = Field(default=None, max_length=2000)
    verification_passed: bool | None = None


class EvalTaskSpec(RequestModel):

    task_id: str | None = Field(default=None, max_length=64)
    goal: str = Field(min_length=1, max_length=16000)
    verification_command: str | None = Field(default=None, max_length=2000)
    base_commit: str | None = Field(default=None, max_length=64)


class EvalCandidateSpec(RequestModel):

    label: str = Field(min_length=1, max_length=64)
    model_ref: str = Field(min_length=1, max_length=300)
    lora_name: str | None = Field(default=None, max_length=64)
    # Where the adapter is on the instance, for one the server has not loaded.
    lora_path: str | None = Field(default=None, max_length=512)
    system_prompt_override: str | None = Field(default=None, max_length=8000)


class HarnessEvalCreateRequest(RequestModel):
    """POST /harness/evals (Phase 123): automated multi-model shootout eval."""

    name: str = Field(min_length=1, max_length=120)
    source_capsule_ids: list[str] = Field(default_factory=list, max_length=50)
    tasks: list[EvalTaskSpec] = Field(default_factory=list, max_length=50)
    candidates: list[EvalCandidateSpec] = Field(min_length=2, max_length=12)
    workspace_root: str = Field(min_length=1, max_length=4096)
    max_steps_per_task: int = Field(default=12, ge=1, le=100)
    budget_usd_cap: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class ExportDatasetRequest(RequestModel):
    """POST /agent-capsules/export-dataset (Phase 123)."""

    capsule_ids: list[str] = Field(min_length=1, max_length=500)
    format: Literal["openai_messages", "sharegpt_tools", "dpo_pairs"] = "openai_messages"
    only_verified_passing: bool = True
    include_reasoning: bool = True
    destination: Literal["local", "remote"] = "local"
    dataset_name: str = Field(min_length=6, max_length=128)
    instance_id: str | None = Field(default=None, max_length=128)
    student_base_model: str = Field(default="Qwen/Qwen3-4B-Instruct-2507", max_length=200)


class LoraRequest(RequestModel):
    """Load or unload a LoRA adapter on a running model server (Phase 116).
    lora_path is a path ON THE INSTANCE, inside /data/outputs/ or
    /data/models/; unload needs only the name. port picks the server when
    the instance runs more than one."""
    lora_name: str
    lora_path: str | None = None
    port: int | None = None


class AgentContextUpdateRequest(RequestModel):
    workspace_environment: dict | None = None
    active_gpu_connections: dict | None = None
    task_graphs: dict | None = None
    expected_version: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER)
    # No session_tokens: secrets belong in .env, never in a session-keyed
    # store any caller could read back (project hard rules).


# -- agent harness (Phase 119) request bodies ------------------------------------


class HarnessSessionCreate(RequestModel):
    """POST /harness/sessions. Only `model` is required; a session with no
    workspace can still talk, use manifold_ops and MCP tools. Every refusal
    beyond these shapes (local roots, roles, models, MCP servers) is the
    runtime's, with its own status and sentence."""

    title: str | None = Field(default=None, max_length=200)
    # What gateway.plan() is asked for: a served model id, an alias, a
    # local engine's model, or an api: brain.
    model: str = Field(min_length=1, max_length=300)
    workspace_kind: Literal["local", "remote_gpu", "none"] = "none"
    workspace_root: str | None = Field(default=None, max_length=4096)
    instance_id: str | None = Field(default=None, max_length=200)
    # Phase 129, local workspaces only: where commands run. auto = what
    # config.yaml says. GET /harness/sandbox lists what can be picked here.
    # sandbox_image is the Docker image to use instead of config.yaml's.
    sandbox: Literal["auto", "docker", "host"] = "auto"
    sandbox_image: str | None = Field(default=None, max_length=255)
    # Optional first message: the run starts at once when it is given.
    message: str | None = Field(default=None, max_length=32000)
    max_output_tokens: int | None = Field(default=None, ge=1, le=262144)
    context_window: int | None = Field(default=None, ge=1024, le=10_000_000)
    temperature: float | None = Field(default=None, ge=0, le=2)
    tool_mode: Literal["auto", "native", "fallback"] = "auto"
    # Both caps are stored on the session row: the token budget must fit
    # SQLite, and the spend limit must be a real number (Infinity passed
    # ge=0 and was stored, and then no view of the session could be
    # written as JSON).
    token_budget: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER)
    spend_limit_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    # Approval classes to ADD to config.yaml's harness.gated_classes; a
    # session can never remove one.
    gated_classes: list[str] = Field(default_factory=list, max_length=16)
    mcp_servers: list[str] = Field(default_factory=list, max_length=32)
    manifold_ops: bool = True
    # Phase 120: offer coordinator swarm tools (spawn/message/wait/cancel/integrate).
    swarm: bool = False
    # Phase 121: explicit hybrid local <-> cloud-GPU escalation policy.
    model_tier_policy: TierPolicyRequest | None = None
    note: str = Field(default="", max_length=200)


class HarnessLocalFolderRequest(RequestModel):
    """POST /harness/local-folders: a folder on the backend's machine."""
    path: str = Field(min_length=1, max_length=4096)


class HarnessMessageRequest(RequestModel):
    content: str = Field(min_length=1, max_length=32000)


class HarnessInterruptRequest(RequestModel):
    # True ends the session for good (cancelled); false pauses it.
    cancel: bool = False


class HarnessResumeRequest(RequestModel):
    """Both caps may only be set here, never cleared: a None leaves the
    current value as it is."""
    # The same bounds as HarnessSessionCreate's.
    token_budget: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER)
    spend_limit_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class HarnessLimitsRequest(RequestModel):
    """What is left out stays as it is; null takes a limit away."""
    token_budget: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER)
    spend_limit_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class HarnessModelRequest(RequestModel):
    model: str = Field(min_length=1, max_length=300)
    context_window: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER)
    tool_mode: str = Field(default="auto", max_length=16)


class HarnessForkRequest(RequestModel):
    from_step: int = Field(ge=0)
    title: str | None = Field(default=None, max_length=200)
    rollback: bool = False


class HarnessRollbackRequest(RequestModel):
    # None: one step back, and each time one step further.
    checkpoint_id: str | None = Field(default=None, min_length=1, max_length=64)


class SwarmSpawnRequest(RequestModel):
    role: str = Field(min_length=1, max_length=64)
    goal: str = Field(min_length=1, max_length=32000)
    model_ref: str | None = Field(default=None, max_length=300)
    lora_name: str | None = Field(default=None, max_length=64)
    lora_path: str | None = Field(default=None, max_length=1024)
    workspace_mode: Literal["read_only", "worktree", "inherit", "none"] | None = None
    max_steps: int | None = Field(default=None, ge=1, le=100)
    token_budget: int | None = Field(default=None, ge=1, le=SQLITE_MAX_INTEGER)
    spend_limit_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    allow_nesting: bool = False


class SwarmMessageRequest(RequestModel):
    message: str = Field(min_length=1, max_length=32000)


class SwarmWaitRequest(RequestModel):
    timeout_seconds: float = Field(default=120.0, ge=0.1, le=300.0, allow_inf_nan=False)


class SwarmIntegrateRequest(RequestModel):
    strategy: Literal["apply_check", "cherry_pick"] = "apply_check"
    cleanup_after: bool = False


class SwarmCancelRequest(RequestModel):
    cleanup_worktree: bool | None = None


def _stop_when_the_terminal_closes(app: FastAPI):
    """A backend whose terminal window is closed stops as on Ctrl+C (Phase 237).

    The system sends SIGHUP then, which ends a program on the spot: a command
    that an agent was running went on alone, and nothing recorded the stop.
    Gives back what takes this away again.

    Left alone: `nohup`, which ignores the signal so that the backend lives on,
    the demo, which has its own answer, and Windows, which has no SIGHUP. Only
    the main thread may set this, and uvicorn runs us there."""
    if (not hasattr(signal, "SIGHUP")
            or threading.current_thread() is not threading.main_thread()
            or signal.getsignal(signal.SIGHUP) is not signal.SIG_DFL):
        return lambda: None

    def closed(*_) -> None:
        app.state.stop_reason = "its terminal was closed"
        signal.raise_signal(signal.SIGTERM)     # uvicorn's own way to stop

    signal.signal(signal.SIGHUP, closed)
    return lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL)


def create_app(
    settings: Settings | None = None,
    *,
    lambda_client: LambdaClient | None = None,
    storage_factory=None,          # (FilesystemInfo) -> StorageClient
    connect_fn=None,               # (host) -> coroutine factory, for tests
    sidecar_factory=None,          # (ManagedConnection) -> SidecarClient
    model_client_factory=None,     # (ManagedConnection) -> ModelClient
    image_checker=None,            # ImageChecker; mock mode injects MockImageChecker
    hf_lookup_fn=None,             # async (model_id, token) -> dict|None; model-fit exactness
    hf_inspect_fn=None,            # async (model_ref, token) -> metadata dict; the serving compiler
    lambda_client_factory=None,    # (api_key) -> LambdaClient, for key validation
    shadeform_provider_factory=None,  # (api_key) -> provider, for key validation
    notification_sender=None,      # (title, body) -> None; tests record, mock no-ops
    env_path=None,                 # where /settings writes secrets (.env)
    research_keys_path=None,       # research-key vault file (DATA_ROOT/research-keys.env)
    templates_dir=None,
    custom_templates_dir=None,     # user-authored templates (DATA_ROOT/custom-templates)
    mock: bool = False,
    mock_seed_days: int = 0,       # mock mode only: days of fabricated demo history
    policy=None,                   # policy.Policy; None = permissive (tests, mock)
    latest_release=None,           # async () -> tag; None (tests, mock) asks nobody
) -> FastAPI:
    settings = settings or load_settings()
    from .policy import PERMISSIVE
    policy = policy or PERMISSIVE
    lambda_client_factory = lambda_client_factory or RealLambdaClient
    from .config import DATA_ROOT, RESOURCE_ROOT
    env_file = env_path if env_path is not None else DATA_ROOT / ".env"
    # Phase 100: the research-key vault. Its OWN file, deliberately not
    # env_file: the handout endpoint reads only this store, so Manifold's
    # own credentials are structurally unreachable through it.
    from .research_keys import (ResearchKeyStore, VaultFileError, validate_name,
                                validate_value)
    research_keys = ResearchKeyStore(
        research_keys_path if research_keys_path is not None
        else DATA_ROOT / "research-keys.env")

    # Image preflight wiring. Mock mode gets the offline approve-everything
    # checker; production (no injected client) verifies against registries.
    # A test harness that injects a lambda_client but no checker gets the
    # preflight switched OFF (None) — tests must never hit the network.
    if image_checker is None:
        if mock:
            image_checker = MockImageChecker()
        elif lambda_client is None:
            image_checker = RealImageChecker()
    # HF exact-size lookup follows the image-checker rule: real only in
    # production (no injected client, not mock); tests never hit the network.
    if hf_lookup_fn is None and not mock and lambda_client is None:
        from .hf_lookup import lookup_weights_gb
        hf_lookup_fn = lookup_weights_gb
    # Phase 115, same rule for the full inspector: the real (cached) one in
    # production, deterministic fixtures in mock mode, none in tests unless
    # injected - a plan then says its metadata is unavailable.
    if hf_inspect_fn is None:
        if mock:
            from .hf_lookup import FixtureInspector
            hf_inspect_fn = FixtureInspector().inspect
        elif lambda_client is None:
            from .hf_lookup import inspect_model
            hf_inspect_fn = inspect_model
    # API-token generation, gated on the SAME production-wiring test as the
    # image checker above: only a real backend with no injected client mints
    # one. Tests (injected client) and mock mode never generate and never
    # write a .env - they stay open, zero-credential. Real mode is therefore
    # never open: no token means mint-and-persist now, or refuse to boot
    # (ensure_api_token raises SystemExit if .env cannot be written).
    if not mock and lambda_client is None and not settings.api_token:
        settings = replace(settings, api_token=ensure_api_token(env_file))

    # True only when every box's telemetry comes from mock mode's stock
    # sidecar. That sidecar draws a sine wave of "used" GPU memory (4 to
    # 18 GiB) so the dashboard chart moves; it measures nothing. The
    # serving planner must not read it as a sign that something is on an
    # idle box (see _existing_options).
    demo_telemetry = False
    if mock:
        shared_sidecar = None
        if sidecar_factory is None:
            shared_sidecar = MockSidecarClient()
            sidecar_factory = lambda conn: shared_sidecar  # noqa: E731
            demo_telemetry = True
        if model_client_factory is None:
            shared_model = MockModelClient()
            model_client_factory = lambda conn: shared_model  # noqa: E731
        lambda_client = lambda_client or MockLambdaClient()
        # Invented results do not belong among somebody's real ones.
        db_file = Path(settings.db_path)
        settings = replace(settings, tasks=replace(
            settings.tasks, results_dir=str(db_file.with_name(f"{db_file.stem}-results"))))
        on_filesystem = None
        if storage_factory is None:
            shared = MockStorage()
            on_filesystem = lambda path, data: shared.put(path.split("/", 4)[4], data)  # noqa: E731
            if mock_seed_days > 0:      # what the invented jobs wrote
                from .mock_seed import add_files
                add_files(shared, utcnow())
            storage_factory = lambda fs: shared  # noqa: E731
        if connect_fn is None:
            async def _mock_dial():
                conn = MockSSHConnection()
                if on_filesystem:
                    conn.on_filesystem = on_filesystem
                # Seed the demo's unpersisted files into the mock SFTP store so
                # a mock-mode rescue really transfers something and the report
                # is honest. Content is a placeholder; the SIZES the policy
                # budgets against come from the sidecar, as in real mode.
                for f in (shared_sidecar.unpersisted if shared_sidecar else []):
                    conn.sftp_files[f"/workspace/ephemeral/{f['path']}"] = (
                        f"[mock] contents of {f['path']}\n".encode()
                    )
                return conn
            connect_fn = lambda host: _mock_dial  # noqa: E731
        # Mock mode must work with ANY configuration: the mock catalog only
        # registers mock keys, so a real key name from config.yaml (e.g.
        # lambda-burst-ed25519) would fail every default-key launch - the
        # auto-manage path hit exactly this at the Phase 35 test pass.
        settings = replace(
            settings, ssh=replace(settings.ssh, key_name="mock-key")
        )
        # Mock isolation (incident 2026-07-17: a mock backend started for
        # screenshots swapped fixture state under a live agent session and
        # reconciled its real in-flight launch against the mock catalog).
        # 1. REFUSE to start while the real database records launches that
        #    may still have paying instances behind them - every client on
        #    this port would silently switch to fixture data mid-session.
        # 2. Fixture state lives in its own database file, so mock can
        #    never read or rewrite real rows even when it does run.
        from pathlib import Path as _Path
        from .db import live_launches
        real_db = _Path(settings.db_path)
        if os.environ.get("MANIFOLD_MOCK_FORCE", "") != "1":
            live = live_launches(str(real_db))
            if live:
                names = ", ".join(
                    f"{l['id']} ({l['requested_type']} in {l['region']}, "
                    f"{l['status']})" for l in live[:5])
                raise SystemExit(
                    f"manifold: refusing to start in mock mode: the real "
                    f"database ({real_db}) has {len(live)} launch(es) that "
                    f"may still be running: {names}. A mock backend here "
                    f"would serve fixture data to every connected client "
                    f"and could strand a paying instance. Terminate them "
                    f"first, or set MANIFOLD_MOCK_FORCE=1 if you are sure."
                )
        settings = replace(
            settings,
            db_path=str(real_db.with_name(
                real_db.stem + "-mock" + (real_db.suffix or ".db"))),
        )
    elif lambda_client is None:
        # Real mode: never crash on a missing key. Start with a placeholder
        # that returns a clear "configure me" error on every call; the
        # Settings page swaps in a real client once a key is validated.
        if settings.lambda_api_key:
            lambda_client = SwappableLambdaClient(
                RealLambdaClient(settings.lambda_api_key)
            )
        else:
            lambda_client = SwappableLambdaClient(UnconfiguredLambdaClient())

    if storage_factory is None:
        def storage_factory(fs: FilesystemInfo) -> StorageClient:
            return S3AdapterStorage(
                region=fs.region,
                bucket=fs.id,
                access_key_id=settings.s3_access_key_id,
                secret_access_key=settings.s3_secret_access_key,
            )

    db = Database(settings.db_path)

    # Demo history (MANIFOLD_MOCK_SEED_DAYS): fabricated launches so the
    # spend page has a past to show in mock mode. Never in real mode — this
    # writes invented dollar amounts, and there is no undo. Both of the
    # seeder's own gates still apply underneath: it refuses without an
    # explicit mock=True, and unless the connection it is handed is open on a
    # '<stem>-mock.db' file (the mock branch above derived exactly that path),
    # so this call site being wrong is not enough to touch the real ledger.
    if mock and mock_seed_days > 0:
        from .mock_seed import register_live_instances, seed_mock_history
        created = seed_mock_history(db, days=mock_seed_days, now_iso=utcnow(),
                                    mock=True, db_path=settings.db_path)
        # The fixture's still-running launch is only honest if the mock cloud
        # lists the instance behind it; it then counts toward the concurrency
        # and budget guards exactly as a real running box would.
        running = register_live_instances(db, lambda_client)
        # Name the instance, not just the count: it holds the single
        # concurrency slot, so the next launch attempt comes back 409 and the
        # rejection alone does not explain why. Name the knob too, so the way
        # to turn the fixture off is in the same line as its consequence.
        logger.info(
            "mock seed (MANIFOLD_MOCK_SEED_DAYS=%d): %d fabricated launch(es). "
            "Fixture instance(s) now RUNNING in the mock cloud: %s. They hold "
            "the concurrency slot and count against the hourly budget exactly "
            "as real boxes would, so your next launch can be refused with a "
            "409 until you terminate them; start without "
            "MANIFOLD_MOCK_SEED_DAYS for an empty demo.",
            mock_seed_days, created,
            ", ".join(running) if running else "none",
        )

    # Preferences: the policies the user edits in Settings (approval gates,
    # notification toggles, data safety). config.yaml supplies the defaults;
    # the DB holds what they changed. Every component reads through the store,
    # so a change takes effect on the next tick with no restart.
    prefs = PreferenceStore(db, settings.preferences)
    # In mock mode and under tests the OS ping is a no-op: a test suite must
    # not spray the user's Notification Center.
    notifier = NotificationCenter(
        db, prefs,
        sender=(notification_sender if notification_sender is not None
                else ((lambda title, body: None) if mock else os_notify)),
    )

    from .breadcrumb import (_version, agent_command, demo_argv, demo_command,
                             doctor_command, register_command)
    from . import show_folder
    from .demo import Demo, DemoError
    from .updates import UpdateCheck
    updates = UpdateCheck(_version(), None if mock else latest_release,
                          db, notifier, prefs)

    providers = ProviderRegistry()
    providers.register('lambda', LambdaProvider(lambda_client))
    if mock:
        mock_gcp = MockGCPProvider()
        providers.register('gcp', mock_gcp)
        # Shadeform in mock mode (Phase 117): a trimmed copy of the real
        # catalog and instances that live in memory. No key, no network.
        providers.register('shadeform', MockShadeformProvider())
        # The demo disk needs Manifold's OWN row to be usable. Without one
        # it lists as "Manifold has no record of it - unusable here" and the
        # launch form disables it, so the zero-credential demo opened on the
        # blocker the fixture exists to avoid. Mock only (this writes to the
        # '<stem>-mock.db' the branch above derived), and idempotent.
        for _name, _disk in mock_gcp.volumes.items():
            if db.get_volume(_name) is None:
                db.create_volume(name=_name, zone=_disk["zone"],
                                 size_gb=int(_disk["size_gb"]))
    else:
        def _local_public_key(_settings=settings) -> str:
            """The local SSH public key, for GCE instance metadata.

            GCE takes key MATERIAL, not a registered name like Lambda - and
            it is a key pair that ManagedConnection dials with, so a GCP box
            is reachable the moment it boots. A computer without one gets
            one: this is asked for a launch only."""
            own = LocalKeys(_settings.ssh.private_key_path).own()
            try:
                return (own or make_key()).public_key
            except OSError:
                logger.exception("no SSH key could be made in ~/.ssh")
                return ""

        providers.register('gcp', RealGCPProvider(
            settings.gcp.project_id, settings.gcp.default_zone,
            settings.gcp.credentials_file,
            public_key_fn=_local_public_key))
        # Shadeform (Phase 117). Registered whether or not a key is set:
        # without one it makes no network call at all, and says how to fix
        # that (unconfigured_reason) wherever a launch or a catalog asks.
        # The same local public key as GCP: Shadeform registers it once and
        # installs it on every instance, so the box is reachable with the
        # key pair ManagedConnection already dials with.
        providers.register('shadeform', RealShadeformProvider(
            settings.shadeform_api_key, public_key_fn=_local_public_key))
    # A mock model server answers to the model the app says is served on
    # that port, the way a real one answers to the name it was started
    # with (Phase 116: the gateway routes by the server's own listing).
    _bare_model_client_factory = model_client_factory

    def _served_on(instance_id: str, port: int) -> list[str]:
        return [ep.model_id for ep in serving.list_serving_endpoints(
                    templates, db, connections=orchestrator.connections)
                if ep.instance_id == instance_id and ep.port == port]

    if _bare_model_client_factory is not None:
        def model_client_factory(conn):   # noqa: F811
            client = _bare_model_client_factory(conn)
            if not isinstance(client, MockModelClient):
                return client

            def instance_of() -> str:
                return next((iid for iid, c
                             in orchestrator.connections.items()
                             if c is conn), "")

            # One shared mock, seen as THIS instance's server: it lists
            # what this instance serves, not everything on that port.
            return client.scoped(instance_of, _served_on)

    orchestrator = Orchestrator(
        settings, providers, db,
        connect_fn=connect_fn, sidecar_factory=sidecar_factory,
        model_client_factory=model_client_factory,
        prefs=prefs, notifier=notifier, policy=policy,
        local_keys=None if mock else lambda: LocalKeys(settings.ssh.private_key_path),
    )
    storage_cache: dict[str, StorageClient] = {}

    # Templates come from two places: the bundled set (read-only, ships with
    # the app) and the user's own custom-templates dir (created from the Jobs
    # page or by an agent via MCP). One shared dict is handed to the
    # dispatcher/autopilot/brains, so reloads mutate it IN PLACE and every
    # consumer sees new templates without a restart. User templates win name
    # collisions - overriding a bundled template is a feature, not an error.
    bundled_dir = (templates_dir if templates_dir is not None
                   else RESOURCE_ROOT / "templates")
    custom_dir = (custom_templates_dir if custom_templates_dir is not None
                  else DATA_ROOT / "custom-templates")
    templates: dict = {}
    template_errors: dict = {}
    custom_names: set[str] = set()
    bundled_names: set[str] = set()

    def reload_templates() -> None:
        loaded, errors = load_templates(bundled_dir)
        bundled_names.clear()
        bundled_names.update(loaded)
        custom, custom_errors = load_templates(custom_dir)
        loaded.update(custom)
        errors.update({f"custom/{k}": v for k, v in custom_errors.items()})
        templates.clear()
        templates.update(loaded)
        template_errors.clear()
        template_errors.update(errors)
        custom_names.clear()
        custom_names.update(custom)

    reload_templates()

    def save_custom_template_text(yaml_text: str, *, author_role: str):
        """The ONE validated path for saving a custom template, shared by
        the Jobs-page route, the MCP tool, and the autopilot action. Raises
        TemplateError/YAMLError with the loader's message on a bad template;
        on success the template is on disk and live in the shared dict.
        author_role says who is saving; the loader decides what that role
        may declare (templates.parse_template)."""
        from .templates import parse_template
        template = parse_template(yaml_text, source="custom",
                                  author_role=author_role)
        if template.based_on and template.based_on not in bundled_names:
            raise TemplateError(
                f"template '{template.name}': based_on names no bundled job: "
                f"'{template.based_on}'")
        custom_dir.mkdir(parents=True, exist_ok=True)
        replace_file(custom_dir / f"{template.name}.yaml", yaml_text)
        reload_templates()
        return templates[template.name]

    def save_autopilot_template_text(yaml_text: str):
        """Autopilot's way into the save path above. The author is the
        brain, never the person who started the run."""
        return save_custom_template_text(yaml_text,
                                         author_role=AUTOPILOT_AUTHOR)

    queue = SQLiteTaskQueue(db)
    # The worklog lives next to the database, so dev, tests, and the frozen
    # app each keep their own; the optional mirror dir comes from prefs.
    from pathlib import Path as _P
    from .worklog import Worklog
    worklog = Worklog(_P(settings.db_path).with_name("worklog.md"), prefs)
    # Instance lifetimes are work too (Phase 97): the orchestrator writes
    # one entry per launch when it settles.
    orchestrator.worklog = worklog
    job_files = JobFiles.beside(settings.db_path)
    dispatcher = Dispatcher(
        settings, orchestrator, queue, templates, db, lambda_client,
        image_checker=image_checker, notifier=notifier, worklog=worklog,
        prefs=prefs, model_lookup=hf_inspect_fn, job_files=job_files,
    )
    autopilot = Autopilot(settings, orchestrator, queue, templates, db,
                          notifier=notifier, worklog=worklog,
                          template_saver=save_autopilot_template_text,
                          waiting_reason=dispatcher.waiting_reason,
                          cancel_task=dispatcher.cancel_task)
    from .brains import BrainRegistry
    from .local_runners import LocalRunnerError, LocalRunnerManager
    local_runners = LocalRunnerManager(library_dir_fn=lambda: _library(), db=db,
                                       look_up=lambda ref: _model_metadata(ref))
    pull_manager = localmodels.PullManager()
    brains = BrainRegistry(
        settings, orchestrator, queue, templates,
        local_runners=local_runners,
        gives_embeddings=dispatcher.gives_embeddings,
    )
    # Shells outlive their WebSocket (a refresh reattaches instead of
    # re-setting up whatever was running); see terminal_sessions.py.
    def _report_reaped_shell(session, detached_seconds: float) -> None:
        """A reaped shell is a destroyed workspace: say so, twice.

        The audit log is the record that survives; the notification is what
        reaches a user who was away - which, by definition of this reaper,
        every one of them was. The tail of the screen goes in the body so
        the row answers "what did I lose" rather than only "something died".
        """
        tail = session.tail_text(160)
        minutes = detached_seconds / 60
        db.record_audit(
            "backend", "terminal_reaped",
            f"{session.id}: shell killed after {minutes:.0f}m detached"
            + (f"; last output: {tail}" if tail else ""))
        notifier.notify(
            "terminal_reaped",
            "A terminal shell was closed",
            f"Session {session.id[:8]} had no viewer for {minutes:.0f} "
            f"minutes, so its shell was ended. Anything running in it "
            f"(including an agent) has stopped."
            + (f" Last output: {tail}" if tail else ""),
            ref=session.id)

    term_sessions = TerminalSessionManager(
        grace_seconds=settings.hub.terminal_grace_seconds,
        on_reap=_report_reaped_shell)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # -- the tombstone (Phase 94c) ---------------------------------------
        # Ask, before anything else (and before this run records its own
        # start), whether the PREVIOUS run stopped on purpose. Without the
        # marker a quit and a crash look the same in the log: a 331-second
        # quit on 2026-08-16 was chased for hours as a silent crash. None
        # means "no prior marker", which is not the same as "it crashed" and
        # must not be reported as one.
        terminal_stays = _stop_when_the_terminal_closes(app)
        from .liveness import previous_run_ended_cleanly
        clean = previous_run_ended_cleanly(settings.db_path)
        if clean is False:
            logger.warning(
                "the previous backend run stopped without recording a "
                "shutdown - it was killed or it crashed, rather than being "
                "quit. See the log directory for what it was doing.")
            db.note("backend", "backend_died_unrecorded",
                    "the previous run left no shutdown marker")
        # A full disk does not keep Manifold from starting (Phase 161): a
        # machine that runs has to be seen, and ended, all the same.
        db.note("backend", "backend_started", f"pid {os.getpid()}")
        if getattr(app.state, "usual_port_taken", False):       # desktop.py
            here = f"127.0.0.1:{own_port()}"
            notifier.notify(
                "other_port", f"Manifold answers on port {own_port()} this time",
                f"Another program has port 8000. The app, the MCP bridge and "
                f"manifold-agent find the new port by themselves. A program that "
                f"you pointed to localhost:8000 does not: give it {here}, or end "
                f"the other program and start Manifold again.")
        if settings.config_ignored:
            said = "; ".join(settings.config_ignored)
            notifier.notify_once(
                "setting_ignored", "Part of config.yaml has no effect",
                f"{said}.", ref=said)
        if settings.env_ignored:
            said = "; ".join(settings.env_ignored)
            notifier.notify_once(
                "setting_ignored", "Check the names in Manifold's .env",
                f"{said}. The file is {env_file}; a change counts after a restart.",
                ref=f".env: {said}")
        # Re-attach to instances still running on Lambda (e.g. after a
        # backend restart) before starting the loops, so the dispatcher and
        # idle watcher see them immediately. Best-effort; never blocks boot.
        orchestrator.awake.begin(db.last_watched_at())
        adopted = await orchestrator.adopt_running_instances()
        if adopted:
            logger.info("reconnect-on-startup: adopted %d instance(s)", adopted)
        # A launch left mid-boot by the restart (common under --reload) has a
        # real instance still booting on Lambda; resume its wait so it does not
        # hang in 'booting' forever while it bills. Runs after adopt so already-
        # active launches are just settled, not re-dialed.
        async def resume_launches():
            resumed = await orchestrator.resume_pending_launches()
            if resumed:
                logger.info("resumed %d launch(es) left mid-boot", resumed)

        # An agent loop is in-memory; a run left 'running' by a previous
        # process is dead. Say so instead of showing it running forever.
        started_at = utcnow()

        async def close_autopilot_runs():
            left = autopilot.close_left_running(started_at)
            if left:
                logger.info("closed %d autopilot run(s) left running", left)

        # Phase 119: agent-harness sessions are durable, so a session the
        # previous process left running or waiting for approval is PAUSED
        # (interrupted_by_restart), not failed: its approval cards expire,
        # each unfinished tool call gets a result saying what is known
        # about it, and a person can resume it.
        async def pause_sessions():
            recovered = app.state.harness.recover_after_restart()
            if recovered:
                logger.info("paused %d agent harness session(s) left running by "
                            "the previous backend", len(recovered))
                db.note("backend", "harness_sessions_recovered", json.dumps(
                    {"sessions": recovered, "reason": "interrupted_by_restart"}))

        # Phase 134: a model comparison is not resumed. After the sessions
        # above, whose rows it closes.
        async def close_comparisons():
            stopped = app.state.eval_runner.recover()
            if stopped:
                logger.info("closed %d model comparison(s) left running by the "
                            "previous backend", len(stopped))

        # Phase 581: a machine that somebody asked to end while the previous
        # backend went away.
        async def finish_endings():
            orchestrator.finish_endings()

        async def recall_local_models():
            local_runners.recall()

        left_open = [resume_launches, close_autopilot_runs, pause_sessions,
                     close_comparisons, finish_endings, recall_local_models]

        async def close_what_was_left() -> bool:
            """In this order, before any request. False: this computer's disk
            is full, and the rest is for later. None of them touches what this
            backend has started itself."""
            try:
                while left_open:
                    await left_open[0]()
                    del left_open[0]
            except (OSError, sqlite3.OperationalError) as exc:
                if not disk_is_full(exc):
                    raise
                logger.warning("what the previous backend left open waits: %s", exc)
            return not left_open

        async def close_it_later():
            while not await close_what_was_left():
                await asyncio.sleep(LEFT_OPEN_SECONDS)

        closing = (None if await close_what_was_left()
                   else asyncio.create_task(close_it_later()))
        dispatcher.start()
        term_sessions.start()
        # Phase 117: the autowake reconciler. After the launches above
        # were resumed, so a wake a restart interrupted is matched to its
        # launch rather than started again.
        app.state.autowake.start()
        updates.start()
        # A heartbeat that measures its own oversleep. If a synchronous call
        # ever blocks the event loop, every request stalls at once and each
        # handler still looks innocent on its own; this is the only line
        # that names the real condition. One timer per second.
        lag_task = None
        if settings.diagnostics.loop_lag_seconds > 0:
            from .diagnostics import loop_lag_monitor
            lag_task = asyncio.create_task(loop_lag_monitor(
                threshold_seconds=settings.diagnostics.loop_lag_seconds))
        yield
        # The other half of the tombstone. This runs on a GRACEFUL stop:
        # uvicorn caught SIGTERM/SIGINT, its terminal closed, the app was quit, or the test
        # harness exited the context. desktop.py says why the app stopped
        # and watches `stop_begun`; when a stop hangs, it ends the process
        # and writes this row itself.
        app.state.stop_begun = True
        orchestrator.closing = True
        db.note("backend", "backend_stopped",
                getattr(app.state, "stop_reason", "lifespan shutdown"))
        # Only when a person closed it: `uvicorn --reload` stops at every save.
        dispatcher.say_what_runs_on(ping=hasattr(app.state, "stop_reason"))
        if closing is not None:
            closing.cancel()
        # Phase 119: harness sessions stop FIRST. Each running session is
        # cancelled and writes paused/interrupted_by_restart itself, and its
        # running command is killed; that needs the SSH connections and
        # tunnels orchestrator.shutdown() closes below. Runs are waited for
        # up to 10 s; a rollback in progress is waited for until it ends
        # (HarnessRuntime.stop), so it is never cut in half and its record
        # is written before the database closes. The
        # MCP connections close after the sessions that use them. Guarded:
        # this runs first, and a surprise here must not skip the steps
        # below (the dispatcher, the SSH connections, the database).
        try:
            await app.state.eval_runner.stop()
            await app.state.harness.stop()
            await app.state.harness_mcp.close()
            # A manifold op an interrupted session left running (say, a
            # termination past its rescue), or a termination whose request
            # ended with the quit, finishes while the connections it needs
            # still exist. Bounded.
            left = await harness_manifold_ops.finish_in_flight(
                timeout=HARNESS_OPS_SHUTDOWN_WAIT_SECONDS)
            if left:
                logger.warning("%d GPU operation(s) did not finish in time and "
                               "were stopped", left)
        except Exception:
            logger.exception("stopping the agent harness failed; continuing shutdown")
        if lag_task is not None:
            lag_task.cancel()
        await updates.stop()
        await autopilot.stop()
        await app.state.autowake.stop()
        await dispatcher.stop()
        await term_sessions.stop()
        await local_runners.stop_all()
        await app.state.demo.stop()
        await app.state.google_login.stop()
        await brains.aclose()
        dispatcher.say_what_is_not_ended(ping=hasattr(app.state, "stop_reason"))
        await orchestrator.shutdown()
        await lambda_client.close()
        db.close()
        terminal_stays()

    # SafeJSONResponse writes every answer a route returns (see the class);
    # ManifoldRoute is set before any route is declared, so every route in
    # the app, gateway_api's included, reads its body under the same rule.
    app = FastAPI(title="Manifold", lifespan=lifespan,
                  default_response_class=SafeJSONResponse,
                  dependencies=[Depends(nothing_is_dropped)])
    app.router.route_class = ManifoldRoute
    app.state.orchestrator = orchestrator
    app.state.settings = settings
    app.state.dispatcher = dispatcher
    app.state.terminal_sessions = term_sessions
    app.state.queue = queue
    app.state.brains = brains
    app.state.local_runners = local_runners
    app.state.demo = Demo(demo_argv())

    def _signed_in_to_google() -> None:
        # What Google said of the login before is about another one.
        orchestrator.providers.get_provider("gcp").login_needed = None

    app.state.google_login = google_login.GoogleLogin(_signed_in_to_google)
    app.state.pull_manager = pull_manager
    app.state.research_keys = research_keys
    app.state.autopilot = autopilot
    autopilot.still_coming = brains.still_coming

    # Single-use download credentials (auth.NonceStore): browser <a>
    # downloads cannot send the Authorization header, and the long-lived
    # token must never ride a query string (uvicorn's access log records
    # the request line, secret and all).
    nonces = NonceStore()
    app.state.download_nonces = nonces
    # Phase 85: where pulled .gguf models live on THIS machine. On app.state
    # so the desktop build (DATA_ROOT outside the repo) and tests can point
    # it elsewhere without reaching into config.
    app.state.model_library = localmodels.library_dir(DATA_ROOT)
    app.state.datasets_root = DATA_ROOT

    # Phase 79: tokens resolve to NAMED principals. The .env token is
    # "owner"; additional tokens are minted through /principals and land
    # in api_principals as hashes. The resolver is built even when
    # enforcement is off so the routes below exist consistently.
    principal_resolver = PrincipalResolver(settings.api_token, db)

    # Phase 80: the role table is BUILT at the very end of create_app
    # (RoleTable.build walks the finished route table and refuses to boot
    # over an unclassified route). A mutable holder is handed to the
    # middleware now; Starlette instantiates the stack lazily, so the
    # table is populated before the first request can arrive.
    role_table_holder: list = []

    class _Roles:
        """Deferred view over the holder, so the middleware can be
        constructed before the routes exist."""
        @staticmethod
        def role_for(path: str, method: str) -> str | None:
            return (role_table_holder[0].role_for(path, method)
                    if role_table_holder else None)

    # Added before the token check, so that it runs inside of it.
    app.add_middleware(Once, db=db)

    if settings.api_token and not mock:
        # Empty token = no middleware: mock mode and the test harness stay
        # a zero-credential demo.
        #
        # `and not mock` because the token OUTLIVES the mode. Real mode mints
        # one and persists it to .env; every later MOCK start then read it
        # back and demanded it, so a single accidental real-mode start
        # permanently gated the "Try it in 90 seconds, no credentials" demo
        # behind a credential. Mock mode has nothing to protect - a mock
        # client, no cloud, no spend - and NetworkGuardMiddleware is
        # installed unconditionally, so an untokened backend still refuses
        # any non-loopback caller. Found by the 2026-08-14 pre-launch audit.
        #
        # Added BEFORE CORS on purpose -
        # add_middleware prepends, so CORS (added last) wraps auth. The
        # other way around, the browser preflight OPTIONS (which never
        # carries Authorization) would 401 before CORS could answer it, and
        # 401s would lack Access-Control-Allow-Origin, which the :3000 dev
        # dashboard reads as a network error instead of the token gate.
        app.add_middleware(
            TokenAuthMiddleware, resolver=principal_resolver, nonces=nonces,
            env_path=str(env_file), roles=_Roles(),
        )

    # The dashboard (Phase 2) runs on localhost:3000 and is the only
    # expected browser client; the backend itself binds to localhost.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Times every request and logs the ones that crossed the threshold, so
    # "No answer after 30s (/instances)" stops being unanswerable after the
    # fact: either the log names the slow endpoint, or it says nothing and
    # the backend was fine while the browser stalled. Registered before the
    # network guard so the guard stays outermost.
    if settings.diagnostics.slow_request_seconds > 0:
        from .diagnostics import RequestTimer
        app.add_middleware(
            RequestTimer,
            threshold_seconds=settings.diagnostics.slow_request_seconds)

    # Phase 81: added LAST = OUTERMOST, and unconditionally. The network
    # policy is judged before any credential conversation: an unauthorized
    # transport gets a refusal, not a 401 inviting it to try a token.
    app.add_middleware(
        NetworkGuardMiddleware,
        token_configured=bool(settings.api_token),
        allow_plaintext=settings.server.allow_plaintext_lan,
    )

    # Every JSON refusal of the app is written by SafeJSONResponse, which
    # cannot fail: a refusal often quotes the request, and what a request
    # can carry (a lone surrogate, NaN, bytes that are not UTF-8) is not
    # always writable. A handler that built a plain JSONResponse turned
    # such a refusal into a 500; a test reads this file and fails on one.
    #
    # The first two handlers send FastAPI's own answer whenever it can be
    # written, so those bodies stay byte for byte what clients read today.
    @app.exception_handler(RequestValidationError)
    async def _request_invalid(request, exc: RequestValidationError):
        def unknown(error) -> bool:
            return error.get("type") == "extra_forbidden"
        secrets = request.url.path.startswith(
            ("/settings/", "/research-keys", "/model-servers"))
        if secrets or any(map(unknown, exc.errors())):
            # The settings routes and the research-key vault carry secrets. FastAPI's answer repeats
            # the offending input (a misnamed field holding the key, a key
            # sent as a list), so here each error keeps only where and
            # what was wrong, never the value. The same for a field that no
            # request has, on any route: nobody knows what is in it.
            errors = [{k: v for k, v in error.items() if k in ("type", "loc", "msg")}
                      if secrets or unknown(error) else error
                      for error in exc.errors()]
            return SafeJSONResponse(status_code=422, content={"detail": errors})
        try:
            return await request_validation_exception_handler(request, exc)
        except (ValueError, TypeError, RecursionError):
            # The raw errors, not jsonable_encoder(exc.errors()): that is
            # the call that just failed (it decodes a bytes `input` as
            # UTF-8). The writer encodes each error on its own and leaves
            # out the `input` it cannot write.
            return SafeJSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.exception_handler(StarletteHTTPException)
    async def _http_refusal(request, exc: StarletteHTTPException):
        try:
            return await http_exception_handler(request, exc)
        except (ValueError, TypeError, RecursionError):
            return SafeJSONResponse(
                status_code=exc.status_code, content={"detail": exc.detail},
                headers=getattr(exc, "headers", None))

    @app.exception_handler(LaunchRejected)
    async def _launch_rejected(request, exc: LaunchRejected):
        return SafeJSONResponse(status_code=exc.status_code,
                                content={"detail": exc.detail})

    @app.exception_handler(TerminationBlocked)
    async def _termination_blocked(request, exc: TerminationBlocked):
        # 409 with the evidence: the rescue already ran, so this names the
        # files it could NOT save, and `rescue` says what it did save.
        # Clients show both and offer force=true. Never a silent block.
        #
        # With `home_files` it is another question (HomeFilesAtRisk): nothing
        # was tried yet, and lose_home_files=true is the answer, not force.
        content = {
            "detail": str(exc),
            "blocked": True,
            "instance_id": exc.instance_id,
            "unpersisted_files": exc.files,
            "rescue": exc.report,
        }
        if isinstance(exc, HomeFilesAtRisk):
            content["home_files"] = exc.home
            if exc.kind == "Cluster":
                content["cluster_id"] = content.pop("instance_id")
        return SafeJSONResponse(status_code=409, content=content)

    @app.exception_handler(TerminationRefused)
    async def _termination_refused(request, exc: TerminationRefused):
        # 409 and, crucially, the OWNER: a refusal that would not say whose
        # box it is leaves the caller exactly where it started, which is
        # how a box gets terminated on a second try instead of a question.
        # purpose is included for the same reason - "Tally extraction run"
        # ends the discussion faster than any policy text.
        # A refused cluster teardown names the CLUSTER under cluster_id: a
        # cluster id under instance_id is a value of the wrong kind, and
        # terminate_instance with it is a 404 (review round four).
        id_key = {"Cluster": "cluster_id", "Launch": "launch_id",
                  "Job": "task_id"}.get(exc.kind, "instance_id")
        return SafeJSONResponse(
            status_code=409,
            content={
                "detail": str(exc),
                "refused": True,
                id_key: exc.instance_id,
                "owner": exc.owner,
                "purpose": exc.purpose,
                "caller": exc.caller,
                "override": {"confirm_owner": exc.owner},
            },
        )

    @app.exception_handler(MachinesLeftRunning)
    async def _machines_left(request, exc: MachinesLeftRunning):
        return SafeJSONResponse(status_code=409, content={
            "detail": str(exc), "left_running": True,
            "override": {"leave_running": True}})

    @app.exception_handler(LambdaAPIError)
    async def _lambda_error(request, exc: LambdaAPIError):
        return SafeJSONResponse(
            status_code=exc.status if exc.status >= 400 else 502,
            content={"detail": f"Lambda API: {exc.said}",
                     "code": exc.code, "suggestion": exc.suggestion},
        )

    @app.exception_handler(sqlite3.OperationalError)
    @app.exception_handler(OSError)
    async def _disk_full(request, exc: Exception):
        if not disk_is_full(exc):
            raise exc               # a 500, as without this handler
        return SafeJSONResponse(status_code=507, content={"detail": DISK_FULL})

    @app.exception_handler(localmodels.LocalModelError)
    async def _local_model_error(request, exc: localmodels.LocalModelError):
        return SafeJSONResponse(status_code=exc.status, content={"detail": str(exc)})

    @app.exception_handler(VaultFileError)
    async def _vault_file_error(request, exc: VaultFileError):
        # The research-key file cannot be read (not UTF-8, unreadable). A
        # 500 hid the reason; the file is the owner's to fix (round 19).
        return SafeJSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ProviderError)
    async def _provider_error(request, exc: ProviderError):
        # A cloud's refusal that no route translated itself. The commonest
        # (Phase 117): DELETE /instances on a Shadeform box that is still
        # being created, which Shadeform will not delete. The provider
        # wrote the sentence that matters ("It is NOT terminated. Try
        # again in a minute."), and a bare "Internal Server Error" threw it
        # away. Same split as the catalog routes: 503 when the cloud could
        # not be read, 502 when it answered with a refusal.
        status = 503 if isinstance(exc, ProviderUnavailable) else 502
        return SafeJSONResponse(status_code=status,
                                content={"detail": str(exc)
                                         or type(exc).__name__})

    # -- meta -------------------------------------------------------------------

    @app.get("/health")
    async def health():
        # version: so a client built from an older tree (a frozen MCP bridge
        # spawned before an upgrade) can NOTICE it is behind. Twice, a tool
        # shipped that a running agent provably needed and could not call -
        # and nothing told it a newer surface existed.
        return {"status": "ok", "mock": mock, "version": _version()}

    @app.get("/updates")
    async def newer_version():
        """This version and the newest release, as far as it is known. `newer`
        is null when it is not, and `asks` false when nothing is asked."""
        return updates.state()

    @app.get("/skill", response_class=PlainTextResponse)
    async def agent_skill():
        """The agent onboarding document (docs/manifold-skill.md): how an
        LLM should drive Manifold. Served so agents can fetch it at session
        start (the MCP get_skill tool reads this route)."""
        path = RESOURCE_ROOT / "docs" / "manifold-skill.md"
        if not path.exists():
            raise HTTPException(404, "manifold-skill.md not bundled")
        return path.read_text(encoding="utf-8")

    # -- settings (first-run setup; secrets go to .env, never echoed back) --------

    @app.get("/this-computer")
    async def this_computer(request: Request):
        """`shows_folders_in`: the program that shows a folder of the computer
        Manifold runs on, by its name. null when it has none, and for somebody
        at another computer, who would not see it."""
        return {"shows_folders_in": show_folder.file_manager()
                if from_this_machine(request.scope) else None}

    @app.post("/this-computer/show")
    async def show_a_folder(req: ShowFolderRequest, request: Request):
        """Show a folder that Manifold copied files to, in Finder or whatever
        this computer has: a job's results, what was saved before a machine
        was ended, or a training file made of run records."""
        if not from_this_machine(request.scope):
            raise HTTPException(
                403, "The folder is on the computer Manifold runs on, and opens there only.")
        try:
            await show_folder.show(show_folder.ours(req.path, [
                settings.tasks.results_dir, orchestrator._data_safety().local_dir,
                str(Path(app.state.datasets_root) / "datasets")]))
        except (show_folder.NotShown, OSError) as exc:
            raise HTTPException(409, str(exc))
        return {"shown": req.path}

    @app.post("/demo")
    async def start_demo(request: Request):
        """Start the demo beside this backend, or show the one that runs, in
        this computer's browser. It ends with DELETE /demo, or with us."""
        if not from_this_machine(request.scope):
            raise HTTPException(
                403, "The demo opens on the computer Manifold runs on. "
                     "Open Manifold there to start it.")
        if mock:
            raise HTTPException(409, "This is the demo, or mock mode, already.")
        try:
            url = await app.state.demo.start()
        except DemoError as exc:
            raise HTTPException(409, str(exc))
        return {"demo_url": url}

    @app.delete("/demo")
    async def end_demo():
        """End the demo that was started here. Its files are deleted."""
        await app.state.demo.stop()
        return {"demo_url": None}

    def _no_google_login(request: Request) -> str | None:
        """Why nobody can sign in to Google from here, or None."""
        if mock:
            return "In mock mode Google is made up."
        if getattr(orchestrator.providers.get_provider("gcp"), "uses_a_file", False):
            return ("Manifold uses a credentials file for Google "
                    "(GOOGLE_APPLICATION_CREDENTIALS), and no login.")
        if not from_this_machine(request.scope):
            return ("Google's page opens on the computer Manifold runs on. "
                    "Open Manifold there to sign in.")
        if google_login.installed() is None:
            return ("Google's gcloud program is not on this computer. Get it "
                    "from https://cloud.google.com/sdk/docs/install.")
        return None

    def _google_login(request: Request) -> dict:
        login = app.state.google_login
        return {
            "state": login.state, "problem": login.problem,
            # By Google's last answer; null while it has not said.
            "needed": getattr(orchestrator.providers.get_provider("gcp"),
                              "login_needed", None),
            "why_not": _no_google_login(request),
        }

    @app.get("/google-login")
    async def google_login_state(request: Request):
        """Whether somebody has to sign in to Google, whether that can be done
        from here (`why_not` is null then), and how far it is."""
        return _google_login(request)

    @app.post("/google-login")
    async def sign_in_to_google(request: Request):
        """Open Google's sign-in page in this computer's browser, by its own
        gcloud program. Again, when somebody closed the page."""
        if why_not := _no_google_login(request):
            raise HTTPException(409, why_not)
        await app.state.google_login.start(google_login.installed())
        db.record_audit(current_principal(), "google_login",
                        "opened Google's sign-in page on this computer")
        return _google_login(request)

    @app.get("/settings/status")
    async def settings_status():
        """Configuration status only — booleans, never secret values."""
        return {
            "mock": mock,
            # Mock mode as `--demo` starts it: beside the app, for one visit.
            "demo": mock and os.environ.get("MANIFOLD_DEMO") == "1",
            "demo_command": demo_command(),
            # Where the demo is that was started from here, while it runs.
            "demo_url": app.state.demo.url,
            # In the demo itself: who started it, and so who ends it.
            "demo_of_the_app": os.environ.get("MANIFOLD_DEMO_OF_THE_APP") == "1",
            "agent_command": agent_command(own_port()),
            # What connects Claude Code to this install, and what checks that.
            "connect_command": register_command(),
            "doctor_command": doctor_command(),
            "lambda_configured": bool(settings.lambda_api_key),
            "gcp_configured": bool(settings.gcp.project_id),
            "shadeform_configured": bool(settings.shadeform_api_key),
            "s3_configured": bool(
                settings.s3_access_key_id and settings.s3_secret_access_key
            ),
            "tailscale_available": bool(settings.tailscale_authkey),
            "proxy_protected": bool(settings.proxy_api_key),
            "policy_active": policy.active,
            # Presence only, like everything above: IS a token enforced,
            # never what it is.
            "auth_required": bool(settings.api_token),
            "model_keys": [
                {"name": name, "title": service.title,
                 "configured": bool(os.environ.get(name)),
                 "models": {brain.name: brain.model
                            for brain in settings.hub.api_brains
                            if brain.api_key_env == name}}
                for name, service in model_keys.services(settings.hub).items()],
            "env_path": str(env_file),
            # The max-lifetime ceiling's bounds, so the launch form can state
            # the real minimum instead of letting the user discover it as a
            # 400. The floor is not arbitrary: the clock starts at launch
            # acceptance, so it has to cover the boot budget.
            "max_lifetime_min_seconds": max_lifetime_bounds(settings)[0],
            "max_lifetime_max_seconds": max_lifetime_bounds(settings)[1],
            "boot_timeout_seconds": settings.launch.boot_timeout_seconds,
        }

    def _require_header_safe_key(key: str, cloud: str) -> None:
        """A cloud API key travels in an HTTP header, which holds printable
        ASCII only. Any other character (an accented letter, a line break
        from a careless paste) failed while the validation request was
        being built, which is a 500, not an answer. Refused here, before
        the key is used or written, and without repeating it."""
        if not (key.isascii() and key.isprintable()):
            raise HTTPException(
                422, f"The {cloud} API key holds a character no API key "
                     f"can contain (a line break, a tab or a non-ASCII "
                     f"character). Copy the key again and paste it "
                     f"without anything around it.")

    def _require_one_line(what: str, *values: str) -> None:
        """.env holds one KEY=value per line, and update_env_file writes a
        value exactly as it is. A value with a line break therefore wrote
        a second line: another key, read at the next start. Refused before
        anything is validated or written, without repeating the value, by
        the writer's own rule (config.env_value_problem: it must read back
        from .env exactly), so a real path holding a no-break space, a
        joiner or an emoji is still saved, and one holding " #" is not
        saved as another path. The two cloud keys get this rule too, after
        the header rule: printable ASCII can still read back differently
        (" #", "${...}")."""
        for value in values:
            problem = env_value_problem("SETTING", value)
            if problem is not None:
                raise HTTPException(
                    422, f"{what} cannot be saved in .env exactly as written: "
                         f"it holds {problem}.")

    def _must_count(values: dict[str, str]) -> None:
        """Refuse to save what the next start would not read: .env never counts
        more than what Manifold was started with, not even where that is empty.
        Asked before a cloud is, so that nothing is half done (Phase 524)."""
        for name, value in values.items():
            if STARTED_WITH.get(name, value) != value:
                raise HTTPException(
                    409, f"Not saved. {name} is set in the environment that Manifold was "
                         f"started in, and that counts before what is saved here. "
                         f"Change it there.")

    def _save_env(updates: dict[str, str]) -> None:
        """update_env_file, with a refusal as a 422 that names the keys and
        never the values: a value is checked on its own line first
        (_require_one_line), but the whole file must also still read the
        same afterwards (an unclosed quote earlier in .env), which only
        the writer can tell."""
        try:
            update_env_file(env_file, updates)
        except ValueError as exc:
            raise HTTPException(422, f"Not saved: {exc}") from exc

    def _default_follows(name: str) -> str | None:
        """Make the cloud that was just set up the default one, when the
        default is not set up itself. Every launch that named no cloud was
        refused then, an agent's too, until somebody found the setting."""
        usual = prefs.get().providers.default_provider
        try:
            if mock or usual == name or not orchestrator.providers.get_provider(
                    usual).unconfigured_reason():
                return None
        except ValueError:
            pass                        # a cloud that this version does not know
        prefs.update({"providers": {"default_provider": name}})
        db.record_audit(
            current_principal(), "preferences_update",
            f"providers.default={name}, because {usual} is not set up")
        return name

    @app.post("/settings/lambda-key")
    async def set_lambda_key(req: LambdaKeyRequest):
        """Validate a Lambda API key against the live API, persist it to
        .env, and hot-swap the running client. The key is never logged,
        audited, or returned."""
        nonlocal settings
        # Stripped like the Shadeform key: a key selected by hand from a
        # web page often brings a space, and a header value cannot end in
        # one (the HTTP library refuses it, quoting the header).
        api_key = req.api_key.strip()
        _must_count({"LAMBDA_API_KEY": api_key})
        _require_header_safe_key(api_key, "Lambda")
        _require_one_line("The Lambda API key", api_key)
        candidate = lambda_client_factory(api_key)
        try:
            types = await candidate.list_instance_types()
        except LambdaAPIError as exc:
            await candidate.close()
            # Only 401 is about the key (Phase 555).
            if exc.status == 401:
                raise HTTPException(400, f"Lambda rejected this key: {exc.said}")
            if exc.status == 403:
                raise HTTPException(
                    400, f"Lambda knows this key, but refuses its account: {exc.said} "
                         f"Nothing was saved. Save the key here again once that is settled.")
            raise HTTPException(502, f"The key could not be checked, so it was not "
                                     f"saved. Lambda answered: {exc.said}")
        except ProviderUnreachable as exc:
            await candidate.close()
            raise HTTPException(502, f"The key could not be checked, so it "
                                     f"was not saved. {exc}")
        except Exception as exc:
            await candidate.close()
            # The exception's own text is never returned: an HTTP library's
            # error can quote the Authorization header, which is the key.
            raise HTTPException(
                502, f"Could not validate the key with Lambda "
                     f"({type(exc).__name__}); nothing was saved.")

        account = "the Lambda account of the key before this one"
        left: list[dict] = []
        try:
            if not mock and db.live_launches_on("lambda"):
                try:
                    seen = {box.id for box in await candidate.list_instances()}
                except Exception as exc:   # noqa: BLE001 - its text can quote the key
                    raise HTTPException(
                        502, f"The key works, but Lambda did not say what runs "
                             f"in its account ({type(exc).__name__}), so nothing "
                             f"was saved. Try again.")
                left = orchestrator.machines_left(
                    "lambda", account, visible=seen, leave_running=req.leave_running)
            _save_env({"LAMBDA_API_KEY": api_key})
        except Exception:
            await candidate.close()
            raise
        settings = replace(settings, lambda_api_key=api_key)
        orchestrator.settings = settings
        dispatcher.settings = settings
        if not mock and isinstance(lambda_client, SwappableLambdaClient):
            old = lambda_client.inner
            lambda_client.inner = candidate
            orchestrator.leave_behind("lambda", account, left)
            await old.close()
        else:
            # Mock mode keeps serving the demo catalog; the key is saved
            # for the next real-mode start.
            await candidate.close()
        db.record_audit(
            current_principal(), "settings_lambda_key",
            f"Lambda API key validated ({len(types)} instance types visible) "
            f"and saved to .env",
        )
        return {
            "valid": True,
            "instance_types_visible": len(types),
            "applied_live": not mock,
            "new_default": _default_follows("lambda"),
        }

    @app.post("/settings/shadeform-key")
    async def set_shadeform_key(req: ShadeformKeyRequest):
        """Validate a Shadeform API key with one read-only call, save it to
        .env as SHADEFORM_API_KEY, and hand it to the running provider.

        The key is never logged, audited or returned: the answer says that
        a key is set and how long it is, nothing more. Validation lists
        instances, which costs nothing and starts nothing.

        Every Shadeform key has full access to the account (there is no
        read-only kind), so this is an admin route.
        """
        nonlocal settings
        api_key = req.api_key.strip()
        if not api_key:
            raise HTTPException(422, "The Shadeform API key is empty.")
        _must_count({"SHADEFORM_API_KEY": api_key})
        _require_header_safe_key(api_key, "Shadeform")
        _require_one_line("The Shadeform API key", api_key)
        factory = shadeform_provider_factory or RealShadeformProvider
        candidate = factory(api_key)
        try:
            visible = await candidate.list_instances(fresh=True)
        except ProviderAuthRefused as exc:
            # First: it is a ProviderUnreachable too (see its docstring),
            # but here it is an answer, and the answer is "no".
            raise HTTPException(
                400, f"Shadeform did not accept this key: {exc}")
        except ProviderUnreachable as exc:
            # Not the exception's text: it can quote the request's headers.
            raise HTTPException(
                502, f"Could not reach Shadeform to validate the key "
                     f"({type(exc).__name__}); nothing was saved.")
        except ProviderError as exc:
            # Too many requests, for example: nothing about the key.
            raise HTTPException(502, f"The key could not be checked, so it was not "
                                     f"saved. {str(exc).rstrip('.')}.")

        account = "the Shadeform account of the key before this one"
        left = [] if mock else orchestrator.machines_left(
            "shadeform", account, visible={box.id for box in visible},
            leave_running=req.leave_running)
        _save_env({"SHADEFORM_API_KEY": api_key})
        settings = replace(settings, shadeform_api_key=api_key)
        orchestrator.settings = settings
        dispatcher.settings = settings
        applied_live = False
        if not mock:
            live = orchestrator.providers.get_provider("shadeform")
            if hasattr(live, "set_api_key"):
                live.set_api_key(api_key)
                orchestrator.leave_behind("shadeform", account, left)
                applied_live = True
        # In mock mode the demo catalog keeps serving; the key is saved for
        # the next real-mode start.
        db.record_audit(
            current_principal(), "settings_shadeform_key",
            f"Shadeform API key validated ("
            f"{counted(len(visible), 'Manifold instance')} visible) and saved to .env",
        )
        return {
            "valid": True,
            "configured": True,
            "key_length": len(api_key),
            "manifold_instances_visible": len(visible),
            "applied_live": applied_live,
            "new_default": _default_follows("shadeform") if applied_live else None,
        }

    @app.post("/settings/gcp-config")
    async def set_gcp_config(req: GCPConfigRequest):
        """Save which Google project pays, use it from now on, and ask Google
        once whether it lets us in. `problem` is what stands in the way, and
        no reason to forget the project: the login is made in a terminal,
        before or after this. `note`: what stays in the project before."""
        nonlocal settings
        creds = req.credentials_file.strip()
        if len(req.project_id.strip()) < 4:
            # The model's min_length counts spaces; a blank id would replace
            # a working GCP_PROJECT_ID with nothing.
            raise HTTPException(
                422, "The Google Cloud project id is empty or too short.")
        _require_one_line("A Google Cloud setting", req.project_id.strip(),
                          req.default_zone.strip(), creds)
        if creds:
            # A credentials file is the exception (headless installs). If
            # one is named, it must exist NOW: a typo'd path would
            # otherwise surface as an inscrutable SDK error at next boot,
            # long after anyone remembers typing it.
            # The path saved is the one checked: absolute, with ~ expanded.
            # The SDK expands neither ~ nor a relative path against the
            # folder this check ran in, so "~/sa.json" passed here and was
            # not found at the next start. Symlinks are kept, not resolved:
            # a key rotated by repointing its link keeps working, and a
            # symlink loop is simply "not found" (resolve() raised on it).
            # ".." is kept too: after a symlinked folder it means the link
            # target's parent, as open() reads it (os.path.abspath removed
            # it as text and saved another file).
            import os as _os
            from pathlib import Path as _Path
            try:
                checked = _Path(creds).expanduser()
                if not checked.is_absolute():
                    checked = _Path(_os.getcwd()) / checked
                # Readable by this process too: the SDK opens it at start.
                found = checked.is_file() and _os.access(checked, _os.R_OK)
            except (OSError, RuntimeError):
                # No permission, a name too long, or "~name" for a user
                # this machine does not know (expanduser raises).
                found = False
            if not found:
                raise HTTPException(
                    422, f"credentials file not found or not readable: {creds}. Leave it "
                         f"empty to use ADC (gcloud auth "
                         f"application-default login), the normal path.")
            creds = str(checked)
            _require_one_line("A Google Cloud setting", creds)
        project = req.project_id.strip()
        # Only the keys actually provided are written. Writing an empty
        # GOOGLE_APPLICATION_CREDENTIALS would OVERRIDE working ADC with a
        # broken pointer - the SDK treats the variable's presence as an
        # instruction.
        updates = {"GCP_PROJECT_ID": project}
        if req.default_zone.strip():
            updates["GCP_DEFAULT_ZONE"] = req.default_zone.strip()
        if creds:
            updates["GOOGLE_APPLICATION_CREDENTIALS"] = creds
        _must_count(updates)
        for name, key in ENV_OR_GCP.items():
            named = getattr(settings.gcp, key)
            if key in settings.gcp_in_config and updates.get(name, named) != named:
                raise HTTPException(
                    409, f"Not saved. gcp.{key} in config.yaml counts before what is "
                         f"saved here. Change it there, and start Manifold again.")
        cloud = None if mock else orchestrator.providers.get_provider("gcp")
        applied_live = hasattr(cloud, "use_project")
        before = cloud.project_id if applied_live else ""
        moves = before not in ("", project)
        left = orchestrator.machines_left(
            "gcp", f"the project {before}",
            leave_running=req.leave_running) if moves else []
        _save_env(updates)
        zone = req.default_zone.strip() or settings.gcp.default_zone
        creds = creds or settings.gcp.credentials_file
        if applied_live:
            cloud.use_project(project, zone, creds)
        db.record_audit(
            current_principal(), "settings_gcp_config",
            f"GCP configuration saved to .env (project {project})"
            + ("" if applied_live else "; takes effect on next backend start"))
        answer: dict = {"valid": True, "applied_live": applied_live,
                        "problem": None, "note": None, "new_default": None}
        if moves:
            orchestrator.leave_behind("gcp", f"the project {before}", left)
            volumes = ", ".join(row["name"] for row in db.list_volumes())
            if volumes:
                answer["note"] = (
                    f"Data volumes stay in the project they were made in and "
                    f"cost money there until they are deleted: {volumes}.")
        if applied_live:
            settings = replace(settings, gcp=replace(
                settings.gcp, project_id=project, default_zone=zone,
                credentials_file=creds))
            orchestrator.settings = settings
            dispatcher.settings = settings
            answer["new_default"] = _default_follows("gcp")
            try:
                await cloud.list_instance_types()
                answer["problem"] = await cloud.what_is_in_the_way()
            except ProviderError as exc:
                answer["problem"] = str(exc)
        return answer

    @app.post("/settings/s3-keys")
    async def set_s3_keys(req: S3KeysRequest):
        """Persist S3-adapter credentials to .env. Tried on one filesystem
        of each region first. Not saved only when Lambda turned them down
        and they open none; `note` says what came of it."""
        nonlocal settings
        _must_count({"S3_ACCESS_KEY_ID": req.access_key_id,
                     "S3_SECRET_ACCESS_KEY": req.secret_access_key})
        _require_one_line("An S3 key", req.access_key_id, req.secret_access_key)
        note = "no filesystem visible to try them on"
        opened: list[str] = []       # the regions where they opened one
        try:
            filesystems = await lambda_client.list_filesystems()
        except (LambdaAPIError, ProviderUnreachable):
            filesystems = []
        if filesystems and not mock:
            # One filesystem of each region: a key pair belongs to one region.
            one_each = {fs.region: fs for fs in reversed(filesystems)}

            async def tried(fs: FilesystemInfo) -> StorageError | None:
                probe = S3AdapterStorage(
                    region=fs.region, bucket=fs.id,
                    access_key_id=req.access_key_id,
                    secret_access_key=req.secret_access_key)
                try:
                    await run_in_threadpool(probe.check)
                except StorageError as exc:
                    return exc
                return None
            answers = dict(zip(one_each, await asyncio.gather(
                *map(tried, one_each.values()))))
            opened = sorted(region for region, no in answers.items() if no is None)
            note = f"they open the filesystems in {', '.join(opened)}"
            if not opened:
                said: dict[str, list[str]] = {}
                for region in sorted(answers):
                    said.setdefault(answers[region].kind, []).append(str(answers[region]))
                if "keys" in said and not said.keys() & {"silent", "refused"}:
                    raise HTTPException(400, " ".join(["Not saved.", *said["keys"]]))
                note = next(said[kind][0] for kind in ("silent", "refused", "no_address")
                            if kind in said)
        _save_env({
            "S3_ACCESS_KEY_ID": req.access_key_id,
            "S3_SECRET_ACCESS_KEY": req.secret_access_key,
        })
        settings = replace(
            settings,
            s3_access_key_id=req.access_key_id,
            s3_secret_access_key=req.secret_access_key,
        )
        orchestrator.settings = settings
        dispatcher.settings = settings
        storage_cache.clear()   # rebuild storage clients with the new keys
        db.record_audit(
            current_principal(), "settings_s3_keys",
            f"S3 adapter keys saved to .env "
            f"({'validated' if opened else 'not validated'}: {note})",
        )
        return {"saved": True, "validated": bool(opened), "note": note}

    def _model_service(name: str, key: str) -> model_keys.Service:
        """The one whose key is called `name` and can be changed to `key` here."""
        known = model_keys.services(settings.hub)
        if name not in known:
            raise HTTPException(404, f"'{name[:80]}' is not the key of a service with "
                                     f"models. There are: {', '.join(known)}.")
        _must_count({name: key})
        return known[name]

    def _use_model_key(name: str, key: str) -> None:
        """Save it, and have it count at once. "" takes it away."""
        nonlocal settings
        _save_env({name: key})
        os.environ[name] = key
        if name == model_keys.HF_TOKEN:
            settings = replace(settings, hf_token=key)
            orchestrator.settings = settings
            dispatcher.settings = settings

    @app.post("/settings/model-key")
    async def set_model_key(req: ModelKeyRequest):
        """Try the key of Hugging Face or of a frontier API, save it to .env and
        use it from now on. It is never logged, audited or returned."""
        key = req.key.strip()
        service = _model_service(req.name, key)
        _require_header_safe_key(key, service.title)
        _require_one_line(f"The {service.title} key", key)
        works, note = False, "In mock mode nobody was asked whether it works."
        if not mock:
            try:
                works, note = await model_keys.try_key(service, key)
            except model_keys.KeyRefused as exc:
                raise HTTPException(400, str(exc)) from None
            except model_keys.KeyNotTried as exc:
                raise HTTPException(502, str(exc)) from None
        _use_model_key(req.name, key)
        db.record_audit(current_principal(), "settings_model_key",
                        f"{req.name} saved to .env ({'it works' if works else note})")
        return {"saved": True, "works": works or None, "note": note}

    @app.delete("/settings/model-key/{name}")
    async def remove_model_key(name: str):
        """Take the key out of .env and stop using it."""
        _model_service(name, "")
        _use_model_key(name, "")
        db.record_audit(current_principal(), "settings_model_key",
                        f"{name} taken out of .env")
        return {"removed": name}

    # -- model servers of somebody's own (Phase 567) --------------------------------

    @app.get("/model-servers")
    async def list_model_servers():
        """The servers added under Settings. `models` is null while one does not answer."""
        return {"servers": [{
            "name": row["name"], "address": row["base_url"],
            "has_key": bool(os.environ.get(model_servers.key_name(row["name"]))),
            "added_by": row["created_by"], "added_at": row["created_at"],
            "models": await brains.models_on(row["name"]),
            "warning": model_servers.read_along(row["base_url"]),
        } for row in db.list_model_servers()]}

    @app.post("/model-servers", status_code=201)
    async def add_model_server(req: ModelServerRequest):
        """Ask the server for its models, and keep its address when it answers. Its
        models can be used from now on, as "local:<name>/<model>"."""
        name, key = req.name.strip().lower(), req.key.strip()
        if not model_servers.NAME.fullmatch(name):
            raise HTTPException(422, "The name may hold lowercase letters, digits and "
                                     "dashes, 32 at most, and begins with a letter or digit.")
        try:
            address = model_servers.address(req.address)
        except model_servers.NotAnAddress as exc:
            raise HTTPException(422, str(exc)) from None
        if key:
            _require_header_safe_key(key, name)
            _require_one_line(f"The key of {name}", key)
            _must_count({model_servers.key_name(name): key})
        taken = {ep.name: ep.base_url for ep in settings.hub.local_endpoints}
        taken |= {row["name"]: row["base_url"] for row in db.list_model_servers()}
        runners = {ep["name"] for ep in local_runners.running_endpoints()}
        if name in taken or name in runners:
            raise HTTPException(409, f"There is a model server called {name} already. "
                                     f"Take another name, or remove that one first.")
        same = next((n for n, url in taken.items() if url.rstrip("/") == address), None)
        if same:
            raise HTTPException(409, f"Manifold knows this address already, as {same}.")
        parts = urlsplit(address)
        if model_servers.is_here(address) and str(parts.port) == own_port():
            raise HTTPException(422, "That is the address of Manifold itself.")
        paid = next((b.name for b in settings.hub.api_brains
                     if urlsplit(b.base_url).hostname == parts.hostname), None)
        if paid:
            raise HTTPException(422, f"That is the paid API of {paid}. Save its key under "
                                     f"Settings, Keys for models.")
        try:
            models = await model_servers.look(address, key)
        except model_servers.NoServer as exc:
            raise HTTPException(502, f"Not added. {exc}") from None
        if key:
            _use_model_key(model_servers.key_name(name), key)
        db.add_model_server(name, address, current_principal())
        brains.look_again()
        db.record_audit(current_principal(), "model_server_add",
                        f"{name}: {address}{', with a key' if key else ''}")
        return {"name": name, "address": address, "models": models,
                "warning": model_servers.read_along(address)}

    @app.delete("/model-servers/{name}")
    async def remove_model_server(name: str):
        """Forget its address and its key. The server itself is left as it is."""
        if not db.delete_model_server(name):
            raise HTTPException(404, f"There is no model server called {name}.")
        if os.environ.get(model_servers.key_name(name)):
            _use_model_key(model_servers.key_name(name), "")
        brains.look_again()
        db.record_audit(current_principal(), "model_server_remove", name)
        return {"removed": name}

    # -- preferences (the Settings-page policies; not secrets) ---------------------

    @app.get("/preferences")
    async def get_preferences():
        """The three policies the Settings page edits, plus the vocabulary a
        client needs to render them (so the UI never hardcodes the lists)."""
        from .preferences import NOTIFICATION_KINDS
        return {
            "preferences": prefs.get().to_dict(),
            "gateable_actions": list(GATEABLE_ACTIONS),
            "notification_kinds": list(NOTIFICATION_KINDS),
            # The legal values for preferences.providers.default_provider:
            # the clouds THIS backend registered, so the Settings control
            # can never offer a name the launch path would refuse.
            "registered_providers": sorted(
                n for n, _ in orchestrator.providers.items()),
            # What the guardrails fall back to when unset (0) here - the
            # Settings page shows these as placeholders.
            "guardrail_defaults": {
                "max_concurrent_instances":
                    settings.guardrails.max_concurrent_instances,
                "max_hourly_spend_usd":
                    settings.guardrails.max_hourly_spend_usd,
            },
        }

    @app.put("/preferences")
    async def update_preferences(patch: PreferencesPatch):
        # The default provider is the one preference whose legal values are
        # not knowable inside preferences.py: they are the providers THIS
        # backend registered. Checked here, where the registry is in reach,
        # and REFUSED rather than clamped - a silently-ignored write would
        # read as "saved" and then send every default launch to the old
        # cloud. The orchestrator checks again at launch time.
        asked = patch.model_dump(exclude_unset=True)
        wrong = wrong_preferences(asked)
        if wrong:
            raise HTTPException(422, f"Nothing was saved. {'; '.join(wrong)}.")
        requested = (patch.providers or {}).get("default_provider")
        if requested is not None:
            registered = sorted(n for n, _ in orchestrator.providers.items())
            if requested not in registered:
                raise HTTPException(
                    422,
                    f"Unknown provider '{requested}'. Registered providers: "
                    f"{', '.join(registered) or '(none)'}.")
        updated = prefs.update(asked)
        db.record_audit(
            current_principal(), "preferences_update",
            f"approvals={sorted(updated.approvals.gated_actions())} "
            f"data_safety.to_local={updated.data_safety.to_local} "
            f"data_safety.if_unsaveable={updated.data_safety.if_unsaveable} "
            f"providers.default={updated.providers.default_provider}",
        )
        return {"preferences": updated.to_dict()}

    # -- notifications --------------------------------------------------------------

    @app.get("/notifications")
    async def list_notifications(unread_only: bool = False, limit: RowCount = 50):
        return {
            "notifications": notifier.list(unread_only=unread_only, limit=limit),
            "total": notifier.count(unread_only=unread_only),
            "unread": notifier.unread_count(),
        }

    @app.post("/notifications/read")
    async def mark_notifications_read(req: NotificationsReadRequest):
        return {"marked": notifier.mark_read(req.ids)}

    @app.delete("/notifications")
    async def clear_notifications():
        return {"cleared": notifier.clear()}

    # -- agent context (Phase 120: SQLite-backed, principal-scoped, CAS) ----------

    from .agent_context import (
        AgentContextManager,
        ContextAccessDenied,
        ContextVersionConflict,
    )

    context_mgr = AgentContextManager(db=db)
    app.state.agent_contexts = context_mgr

    @app.post("/agent/handshake")
    async def agent_handshake(req: AgentHandshakeRequest):
        try:
            context, resumed = context_mgr.handshake(
                req.session_id,
                protocol=req.protocol,
                principal=current_principal(),
                role=current_role(),
                reset=req.reset,
            )
        except ContextAccessDenied as exc:
            raise HTTPException(403, str(exc)) from exc
        return {"status": "ok", "resumed": resumed, "context": context.to_dict()}

    @app.get("/agent/context/{session_id}")
    async def get_agent_context_route(session_id: str):
        try:
            context = context_mgr.get_context(
                session_id,
                principal=current_principal(),
                role=current_role(),
            )
        except ContextAccessDenied as exc:
            raise HTTPException(403, str(exc)) from exc
        if not context:
            raise HTTPException(404, "Context not found")
        return context.to_dict()

    @app.post("/agent/context/{session_id}/update")
    async def update_agent_context_route(session_id: str, req: AgentContextUpdateRequest):
        updates = req.model_dump(exclude_none=True)
        expected = updates.pop("expected_version", None)
        try:
            context = context_mgr.update_context(
                session_id,
                updates,
                principal=current_principal(),
                role=current_role(),
                expected_version=expected,
            )
        except ContextAccessDenied as exc:
            raise HTTPException(403, str(exc)) from exc
        except ContextVersionConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        if not context:
            raise HTTPException(404, "Context not found")
        return {"status": "ok", "context": context.to_dict()}

    # -- instances ----------------------------------------------------------------

    async def _catalog_for(provider: str) -> dict:
        """The instance-type catalog for ONE provider, one response shape.

        The dashboard has sent ?provider= since the GCP toggle appeared, and
        this route ignored it - so selecting Google Cloud showed LAMBDA's
        catalog, prices and availability with Google's name above it. In a
        product whose rule is that a number on a spend screen is provider
        data or absent, that was the worst available bug. Found by the owner
        toggling the two and seeing identical lists (2026-08-14).

        Lambda keeps its original, field-complete path. Everything else goes
        through the provider registry, whose GCP stub returns an EMPTY
        catalog in real mode - "you cannot launch GCP types yet" said as
        data - and a small, clearly-GCP-shaped catalog in mock mode.
        """
        if provider == "lambda":
            types = await lambda_client.list_instance_types()
            db.note_machine_types(
                provider, {name: t.description for name, t in types.items()})
            return {
                name: {
                    "description": t.description,
                    "gpu_description": t.gpu_description,
                    "price_usd_per_hour": t.price_cents_per_hour / 100,
                    "specs": t.specs,
                    "regions_with_capacity": t.regions_with_capacity,
                }
                for name, t in sorted(types.items())
            }
        try:
            cloud = orchestrator.providers.get_provider(provider)
        except ValueError:
            known = ", ".join(sorted(n for n, _ in orchestrator.providers.items()))
            raise HTTPException(
                422, f"Unknown provider '{provider}'. Registered: {known}.")
        # Same translation /launch-options and /gcp/quota already do. Without
        # it a provider that cannot answer - an ADC whose refresh token aged
        # out is the ordinary case - propagates out of the route as a bare
        # 500, and the launch form renders the whole panel as "HTTP 500".
        # The provider layer has already written the sentence that fixes it
        # ("Run `gcloud auth application-default login`... nothing else needs
        # changing"); throwing that away and showing a status code instead is
        # the same failure as an empty list standing in for an unasked
        # question. Reported by the owner from the front page, 2026-08-19.
        try:
            specs = await cloud.list_instance_types()
        except ProviderUnavailable as exc:
            raise HTTPException(503, str(exc))
        except ProviderError as exc:
            raise HTTPException(502, str(exc))
        db.note_machine_types(provider, {t.name: t.description for t in specs})
        basis = ""
        basis_region = ""
        quota_metrics: dict[str, str] = {}
        if provider == "gcp":
            from .providers import gcp_catalog
            basis = gcp_catalog.PRICE_BASIS
            basis_region = gcp_catalog.PRICE_BASIS_REGION
            # The regional quota metric each shape is gated on, joined by
            # catalog name. Structured, because the alternative is the
            # client re-deriving it from a display string or keeping its own
            # copy of the accelerator -> metric table, and a second copy
            # drifts from gcp_catalog.quota_metric the first time Google
            # adds a family. A shape that is not on the shelf gets NO
            # metric: absent, never guessed.
            quota_metrics = {e.name: gcp_catalog.quota_metric(e)
                             for e in gcp_catalog.SHELF}
        return {
            t.name: {
                "description": t.description,
                "gpu_description": (
                    f"{t.gpu_type} ({t.gpu_ram_gb} GB)"
                    if t.gpus and t.gpu_type else "N/A"),
                "price_usd_per_hour": t.price_cents_per_hour / 100,
                **({"price_usd_by_region": {
                    gcp_catalog.zone_to_region(zone): cents / 100
                    for zone, cents in t.prices_by_region.items()}}
                   if provider == "gcp" else {}),
                # Dated list price, not a live meter: the label rides every
                # entry so no screen can show the number without it.
                **({"price_basis": basis} if basis else {}),
                # The region that price is quoted in; the others that Google
                # names a price for are in price_usd_by_region.
                **({"price_basis_region": basis_region} if basis_region
                   else {}),
                **({"driver_cuda": t.driver_cuda} if t.driver_cuda else {}),
                **({"quota_metric": quota_metrics[t.name]}
                   if t.name in quota_metrics else {}),
                "specs": {"vcpus": t.vcpus, "memory_gib": t.ram_gb,
                          "storage_gib": t.disk_gb, "gpus": t.gpus},
                # Capacity is only stated for a cloud whose catalog reports
                # it. GCP's lists the zones a type is SOLD in, and stock in
                # them is unknown until a launch asks. Those zones used to
                # go out here as "regions_with_capacity", which told every
                # reader a zone had a machine that nobody had checked. Now
                # that key is null for such a cloud (unknown, never []),
                # and the zones go out under their own name.
                "regions_with_capacity": t.regions_with_capacity,
                **({} if t.reports_capacity
                   else {"regions_offered": list(t.regions_available)}),
            }
            for t in sorted(specs, key=lambda x: x.name)
        }

    def _launch_regions(entry: dict) -> list[str]:
        """Where one /instance-types entry can be asked for: the regions
        with capacity when the cloud reports that, else the regions the
        type is offered in."""
        with_capacity = entry.get("regions_with_capacity")
        if with_capacity is not None:
            return with_capacity
        return entry.get("regions_offered") or []

    @app.get("/machine-types")
    async def machine_types():
        """What each cloud calls its machines, from every catalog ever read:
        {"lambda": {"gpu_1x_a10": "1x A10 (24 GB PCIe)"}}. Asks no cloud. What a
        machine costs and where it is free: /instance-types. `regions`: where a
        region is, "Iowa, USA" for us-central1 (Google's zones are us-central1-a)."""
        words: dict[str, dict[str, str]] = {}
        for (provider, name), description in db.machine_types().items():
            words.setdefault(provider, {})[name] = description
        return {"machine_types": words, "regions": PLACES}

    @app.get("/instance-types")
    async def instance_types(provider: str = "lambda", template: str = ""):
        """The machines of one cloud. With a template, each one that a job of it
        would be refused says why, as `unsuitable` (Phase 321)."""
        machines = await _catalog_for(provider)
        if not template:
            return machines
        job = templates.get(template)
        if job is None:
            raise HTTPException(404, f"Unknown template '{template}'.")
        from .estimates import too_small
        for name, machine in machines.items():
            why = (orchestrator.wrong_processor(job, instance_type=name, provider=provider)
                   or too_small(job, SimpleNamespace(
                       name=name, gpus=machine["specs"]["gpus"], gpu_ram_gb=None,
                       gpu_type=machine["gpu_description"],
                       description=machine["description"]))
                   or driver_refuses(job.image, machine.get("driver_cuda"),
                                     machine["description"]))
            if why:
                machine["unsuitable"] = why
        return machines

    @app.get("/gpu-guide")
    async def gpu_guide_route(provider: str = "lambda"):
        """The hardware ladder: curated notes joined to live catalog numbers.

        Words from gpu_guide.py, numbers from the provider via the SAME
        catalog call /instance-types serves - so a price shown here can
        never disagree with the launch form beside it, and there is no
        second price path to go stale.
        """
        from . import gpu_guide
        return gpu_guide.build_guide(await _catalog_for(provider))

    @app.get("/gcp/quota")
    async def gcp_quota(region: str = ""):
        """GPU quota for the operator's GCP project, global + one region.

        Fresh projects hold ZERO GPU quota, and that - not code - is what
        blocks a first GCP launch. The launch form shows this number before
        the click; the error after the click links the request page.

        Every GPU row Google returned comes back unfiltered - an agent
        asking this question wants the whole answer, and the console link
        opens the same list. Which rows can actually gate a launch is the
        caller's judgement, not this route's."""
        cloud = orchestrator.providers.get_provider("gcp")
        # An UNCONFIGURED project first, because that is the path that
        # actually happens: a Lambda-only install still has a real
        # RealGCPProvider registered, so it has a gpu_quota method, and that
        # method returns [] without asking Google when there is no project
        # id. The 503 below never fired for it and the route answered
        # `{"quotas": [], "project": ""}` - an empty list standing in for a
        # question nobody asked, which is what this pair of checks exists to
        # stop. unconfigured_reason() is the sentence that fixes it.
        reason = getattr(cloud, "unconfigured_reason", lambda: None)()
        if reason:
            raise HTTPException(503, reason)
        fetch = getattr(cloud, "gpu_quota", None)
        if fetch is None:
            # A provider that cannot read quota must not answer with zero.
            # `{"quotas": []}` is indistinguishable from "Google says you
            # hold none", and that reading turns a healthy project into a
            # blocker on the launch form. 503 is what the credential-less
            # path already returns, and callers already handle it.
            raise HTTPException(
                503,
                "This Google Cloud provider cannot read quota, so Manifold "
                "cannot say what the project holds.")
        from .providers.gcp_catalog import zone_to_region
        target = zone_to_region(region) if region else "us-central1"
        try:
            rows = await fetch(target)
        except ProviderUnavailable as exc:
            raise HTTPException(503, str(exc))
        except ProviderError as exc:
            raise HTTPException(502, str(exc))
        project = getattr(cloud, "project_id", "")
        # Agents act on this data: fixture rows must be self-identifying.
        out = {"quotas": rows, "project": project, "mock": mock}
        if project:
            # Without a project id there is no honest link to give: that URL
            # lands on whichever project the browser used last, which is not
            # the one these numbers describe.
            out["request_url"] = (
                f"https://console.cloud.google.com/iam-admin/quotas"
                f"?project={project}")
        return out

    async def _provider_targets(resolved: str, want_specs: bool = False
                                ) -> tuple[dict, list | None]:
        """One cloud's launch targets, exactly as GET /launch-options has
        always built them: (the options dict, the catalog specs when
        want_specs asks for them, else None).

        Raises what the provider raises (ProviderUnavailable,
        ProviderError, LambdaAPIError). The caller decides what an
        unreadable cloud means: the one-cloud route fails the request, the
        all-clouds route names the cloud and carries on."""
        cloud = orchestrator.providers.get_provider(resolved)
        capacity_unknown: set[str] = set()
        specs = None
        if resolved == "lambda":
            types = await lambda_client.list_instance_types()
            filesystems = await lambda_client.list_filesystems()
            if want_specs:
                specs = await cloud.list_instance_types()
        else:
            specs = await cloud.list_instance_types()
            # Google's data volumes (Phase 322): a target in the zone of a free
            # one names it. How full it is cannot be asked from outside the
            # machine, so its filesystem_bytes_used is null, never 0.
            storage = (await orchestrator.storage_for_launch(resolved)
                       if specs and cloud.filesystem_supported else {})
            filesystems = [
                FilesystemInfo(id=fs["name"], name=fs["name"], mount_point="",
                               region=fs["region"], is_in_use=False, bytes_used=None)
                for fs in storage.get("filesystems", []) if "in_use_by" not in fs]
            # Types whose (type, region) rows below are "sold here", not
            # "in stock here": this cloud's catalog does not report
            # capacity. Each such row says so (see below).
            capacity_unknown = {spec.name for spec in specs
                                if not spec.reports_capacity}
            # Same adaptation /instance-types makes for a non-Lambda
            # catalog, so a GPU reads identically on both routes. The
            # region list handed to launch_options is where the type can
            # be ASKED for; whether that is live capacity is stated per
            # row, not implied by the row existing.
            types = {
                spec.name: InstanceTypeInfo(
                    name=spec.name,
                    description=spec.description,
                    gpu_description=(
                        f"{spec.gpu_type} ({spec.gpu_ram_gb} GB)"
                        if spec.gpus and spec.gpu_type else "N/A"),
                    price_cents_per_hour=spec.price_cents_per_hour,
                    prices_by_region=spec.prices_by_region,
                    specs={"vcpus": spec.vcpus, "memory_gib": spec.ram_gb,
                           "storage_gib": spec.disk_gb, "gpus": spec.gpus},
                    regions_with_capacity=list(spec.regions_available),
                )
                for spec in specs
            }
        # Whose types these are, for a launch that then forgets the cloud.
        db.note_machine_types(
            resolved, {name: t.description for name, t in types.items()})
        options = launch_options(types, filesystems, provider=resolved)
        options["provider"] = resolved
        if resolved != "lambda" and specs and cloud.filesystem_supported:
            options |= placement.storage_beside(storage)
        # A cloud that does not report capacity (GCP): its rows are the
        # zones each type is offered in. Without this they read exactly
        # like Lambda's rows, which ARE live capacity. Present only for
        # such a cloud, so Lambda's payload is what it always was.
        unknown_rows = [row for row in options["targets"]
                        if row["instance_type"] in capacity_unknown]
        for row in unknown_rows:
            row["capacity"] = "unknown"
        if unknown_rows:
            options["capacity_note"] = (
                f"{resolved} does not report live capacity. These targets "
                f"are where each type is offered, not where it is in "
                f"stock; only a launch finds out, and it says so if the "
                f"zone is out.")
        return options, specs

    async def _read_provider_targets(name: str, want_specs: bool):
        """(name, options, specs, reason) for one cloud of an all-clouds
        read. Never raises: a cloud that is not set up, did not answer in
        time or failed is returned with the reason and no options, so the
        caller can name it beside the clouds that did answer. An outage is
        never turned into an empty target list."""
        cloud = orchestrator.providers.get_provider(name)
        reason = cloud.unconfigured_reason()
        if reason:
            return name, None, None, reason
        try:
            options, specs = await asyncio.wait_for(
                _provider_targets(name, want_specs),
                timeout=PLACEMENT_READ_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            return name, None, None, (
                f"{name} did not answer within "
                f"{PLACEMENT_READ_TIMEOUT_SECONDS:.0f} seconds; its "
                f"capacity is unknown, not empty")
        except LambdaAPIError as exc:
            return name, None, None, f"Lambda API: {exc.said}"
        except ProviderError as exc:
            return name, None, None, str(exc) or type(exc).__name__
        except Exception as exc:   # noqa: BLE001 - named in the answer
            # Only the type: an unexpected exception's text is not known
            # to be free of request details.
            logger.warning("launch options: reading %s failed: %s", name,
                           type(exc).__name__)
            return name, None, None, (
                f"{name} could not be read ({type(exc).__name__})")
        return name, options, specs, None

    async def _fit_by_type(model_id: str, specs: dict
                           ) -> tuple[dict, dict]:
        """Phase 115's compiler run over every catalog type, for the
        all-clouds target list: (a summary of the model and the plan's
        assumptions, {(provider, instance_type): candidate}).

        The options go in with no policy reason attached, so a candidate's
        "blocked" here is only the engine's own refusal (a quantized
        checkpoint this GPU generation cannot load). Policy and budget are
        judged per (type, region) row by the caller."""
        model = await _model_metadata(model_id)
        options = [replace(option, blocked="")
                   for option in _launch_options(specs)]
        plan = compile_serving_plan(model, PlanRequest(model_id=model_id),
                                    options, max_candidates=None)
        by_type = {(c["provider"], c["instance_type"]): c
                   for c in plan["candidates"]}
        summary = {
            "model_id": model_id,
            "workload": plan["workload"],
            "engine": plan["engine"],
            "target_context": plan["target_context"],
            "weights_gb": plan["weights_gb"],
            "warnings": plan["warnings"],
            "note": ("fit is the serving compiler's verdict for the "
                     "default agent workload; POST /models/plan "
                     "(plan_model_deployment) gives the full plan and "
                     "takes the other workloads"),
        }
        return summary, by_type

    async def _all_launch_options(model_id: str | None,
                                  persistent: bool) -> dict:
        """GET /launch-options?provider=all: every configured cloud, read
        in parallel, as one ranked list (see placement.py for the order).
        Read-only: nothing is launched, queued, audited or stored."""
        names = sorted(n for n, _ in orchestrator.providers.items())
        want_specs = bool(model_id)
        reads = await asyncio.gather(
            *(_read_provider_targets(name, want_specs) for name in names))
        unavailable_providers: dict[str, str] = {}
        answered: list[str] = []
        specs_by_provider: dict[str, list] = {}
        rows: list[dict] = []
        unavailable: list[dict] = []
        capacity_notes: dict[str, str] = {}
        storage_notes: dict[str, str] = {}
        for name, options, specs, reason in reads:
            if reason is not None:
                unavailable_providers[name] = reason
                continue
            answered.append(name)
            if specs is not None:
                specs_by_provider[name] = specs
            cloud = orchestrator.providers.get_provider(name)
            lists_filesystems = (cloud.filesystem_supported
                                 and "filesystems_unknown" not in options)
            note = placement.storage_note(
                name, options, filesystem_supported=cloud.filesystem_supported)
            if note:
                storage_notes[name] = note
            if options.get("capacity_note"):
                capacity_notes[name] = options["capacity_note"]
            unavailable += [{"provider": name, "instance_type": itype}
                            for itype in options["unavailable"]]
            for row in options["targets"]:
                basis, basis_region = _price_basis(
                    name, row["instance_type"], row["region"])
                row["storage"] = placement.row_storage(
                    filesystem=row["filesystem"],
                    lists_filesystems=lists_filesystems,
                    filesystem_supported=cloud.filesystem_supported)
                if not row["filesystem"]:
                    # No filesystem, so no size to report: null, not the
                    # 0 the one-cloud rows have always carried.
                    row["filesystem_bytes_used"] = None
                # Rows of a cloud that reports capacity exist BECAUSE the
                # region has it; said outright here, where they sit next
                # to rows that say "unknown".
                row.setdefault("capacity", "available")
                if basis:
                    row["price_basis"] = basis
                    row["price_basis_region"] = basis_region
                rows.append(row)

        model = None
        fit_by_type: dict = {}
        if model_id:
            model, fit_by_type = await _fit_by_type(model_id,
                                                    specs_by_provider)
        principal = current_principal()
        for row in rows:
            price = row["price_usd_per_hour"]
            reasons = []
            refusal, _allowed = _policy_block(
                row["instance_type"], [row["region"]], price)
            if refusal:
                reasons.append(refusal)
            over = orchestrator.price_over_budget(round(price * 100),
                                                  principal)
            if over:
                reasons.append(over)
            if model_id:
                candidate = fit_by_type.get(
                    (row["provider"], row["instance_type"]))
                row["_fit"] = candidate
                # null: a machine the compiler does not size (no GPU).
                row["fit"] = None if candidate is None else {
                    "verdict": candidate["verdict"],
                    "context": candidate["context"],
                    "context_lowered_from":
                        candidate["context_lowered_from"],
                }
                if candidate is not None and candidate["blocked"]:
                    reasons.append(candidate["blocked"])
            if reasons:
                row["blocked"] = "; ".join(reasons)
        targets, blocked_targets = placement.rank_targets(
            rows, by_fit=bool(model_id), persistent=persistent)
        out = {
            "provider": placement.ALL_PROVIDERS,
            "providers": answered,
            # ALWAYS present. {} means every registered cloud answered;
            # a cloud named here was NOT read, and says nothing about
            # its capacity.
            "unavailable_providers": unavailable_providers,
            "targets": targets,
            # Refused by policy.yaml, the spend limit or the engine, with
            # the reason on each row. Never in `targets`.
            "blocked_targets": blocked_targets,
            "unavailable": sorted(
                unavailable,
                key=lambda u: (u["provider"], u["instance_type"])),
            "ranking": placement.ranking_applied(
                by_fit=bool(model_id), persistent=persistent),
            "capacity_notes": capacity_notes,
            "storage_notes": storage_notes,
            "budget_note": (
                "blocked_targets holds what the hourly spend limit refuses "
                "on price alone. What is already running is counted when a "
                "launch is requested, so a target listed here can still be "
                "refused then."),
            # Agents act on this data: fixture state is self-identifying.
            "mock": mock,
        }
        if model is not None:
            out["model"] = model
        return out

    @app.get("/launch-options")
    async def launch_options_route(provider: str | None = None,
                                   model_id: str | None = None,
                                   persistent: bool = False):
        """Launchable (type, region, filesystem) targets one cloud can
        satisfy right now, ranked so options co-located with the user's
        existing data come first. The launch form and any agent use this to
        pick an available, co-located target instead of guessing a region.

        Which cloud: the account's default provider (Phase 102) unless
        ?provider= names another. Agents are taught to copy a target
        straight into launch_gpu, so after a default flip this route MUST
        follow - Lambda targets against a GCP default are a list of
        guaranteed rejections. Every row names its own provider, and so
        does the response.

        "Right now" holds for a cloud that reports live capacity (Lambda).
        One that does not (GCP) gets its rows marked capacity "unknown"
        and a capacity_note on the response: the rows are where each type
        is offered, and only a launch finds out whether it is in stock.

        ?provider=all (Phase 117) is the explicit cross-cloud question:
        every configured cloud at once, ranked by model fit (?model_id=),
        then persistent storage (?persistent=true), then price. A cloud
        that could not be read is named in unavailable_providers beside
        the targets from the ones that answered. Without provider=all
        this route answers exactly as it did before that existed.
        """
        if provider == placement.ALL_PROVIDERS:
            if model_id is not None and not (
                    0 < len(model_id) <= 300 and storable(model_id)):
                raise HTTPException(
                    422, "model_id must be 1 to 300 characters of "
                         "storable text")
            return await _all_launch_options(model_id, persistent)
        if model_id is not None or persistent:
            # Refused, not ignored: an answer ranked the old way would
            # read as if the model or the storage had been considered.
            raise HTTPException(
                422, "model_id and persistent rank targets across clouds "
                     "and need provider=all")
        try:
            resolved = orchestrator.resolve_provider(provider)
        except LaunchRejected as exc:
            # Same shape /instance-types uses for an unknown provider.
            raise HTTPException(422, exc.detail)
        cloud = orchestrator.providers.get_provider(resolved)
        others = "" if provider else orchestrator.other_clouds(resolved)
        try:
            options, _specs = await _provider_targets(resolved)
        except ProviderUnavailable as exc:
            raise HTTPException(503, f"{exc}{others}")
        except ProviderError as exc:
            raise HTTPException(502, f"{exc}{others}")
        # An empty target list from a cloud nobody has set up yet would read
        # as "no capacity anywhere". Present ONLY when there is a reason, so
        # its absence still means what it always meant.
        reason = cloud.unconfigured_reason()
        if reason:
            options["unavailable_reason"] = reason + others
        # Agents act on this data: fixture state must be self-identifying
        # (an agent once had to spot a TEST-NET IP to detect mock mode).
        options["mock"] = mock
        return options

    @app.get("/regions")
    async def list_regions(provider: str = "lambda"):
        if provider != "lambda":
            # A provider's region list is ITS OWN: for GCP these are zones,
            # taken from the same live catalog the launch form shows, so
            # the dropdown can never offer a place the shelf is not.
            zones: list[str] = []
            for rung in (await _catalog_for(provider)).values():
                for z in _launch_regions(rung):
                    if z not in zones:
                        zones.append(z)
            # The one that somebody named when they connected the cloud.
            usual = getattr(orchestrator.providers.get_provider(provider), "default_zone", "")
            return {"regions": [
                {"code": z, "name": region_place(z), **({"usual": True} if z == usual else {})}
                for z in sorted(zones)]}
        """The full region universe with human names, so the launch form can
        show every region and grey out the ones a chosen GPU can't use.

        Order: the known NA regions east->west first, then any extra region
        the live catalog reports (named if we know it, else its code). If the
        Lambda client is unconfigured, we still return the static NA set."""
        return {
            "regions": [
                {"code": c, "name": region_place(c)}
                for c in await orchestrator.lambda_regions()
            ]
        }

    @app.post("/instances", status_code=202)
    async def launch_instance(req: LaunchRequest):
        launch = await orchestrator.request_launch(
            instance_type=req.instance_type,
            region=req.region,
            filesystem=req.filesystem,
            extra_filesystems=req.extra_filesystems,
            connection_mode=req.connection_mode,
            ssh_key_name=req.ssh_key_name,
            name=req.name,
            idle_timeout_seconds=req.idle_timeout_seconds,
            max_lifetime_seconds=req.max_lifetime_seconds,
            max_active_seconds=req.max_active_seconds,
            provider=req.provider,
            created_by=current_principal(),
            purpose=req.purpose,
            bootstrap=req.bootstrap,
        )
        return {"launch": boot.for_reading(launch)}

    @app.post("/instances/{instance_id}/idle-timeout")
    async def set_idle_timeout(instance_id: str, req: IdleTimeoutRequest):
        """Update the per-instance idle timeout. clamped to min/max."""
        launch = db.find_launch_by_instance(instance_id)
        if not launch:
            raise HTTPException(404, f"No launch found for instance {instance_id}")
        
        # The same bound the launch path applies, one definition in the
        # orchestrator (a number that is not finite is refused there).
        value = idle_timeout_within_bounds(settings, req.idle_timeout_seconds)

        db.update_launch(launch["id"], idle_timeout_seconds=value)
        if value is not None:
            db.record_audit(current_principal(), "idle_timeout_update", f"{instance_id} timeout set to {value}s")
        else:
            db.record_audit(current_principal(), "idle_timeout_update", f"{instance_id} timeout restored to default")
            
        return {"idle_timeout_seconds": value}

    @app.post("/instances/{instance_id}/max-lifetime")
    async def set_max_lifetime(instance_id: str, req: MaxLifetimeRequest):
        """Set (or clear) this instance's maximum total lifetime.

        The bound is REJECTED, never silently clamped, and it is the same
        bound the launch path applies — one definition, in the orchestrator,
        so the two write paths cannot drift apart and leave a hole.
        """
        return {"max_lifetime_seconds": orchestrator.change_time_limit(
            instance_id, "max_lifetime", req.max_lifetime_seconds,
            actor=current_principal())}

    @app.post("/instances/{instance_id}/max-active")
    async def set_max_active(instance_id: str, req: MaxActiveRequest):
        """Set (or clear) the limit that counts from when it was ready. An
        agent's launch can have one, and nobody could change it (Phase 516)."""
        return {"max_active_seconds": orchestrator.change_time_limit(
            instance_id, "max_active", req.max_active_seconds,
            actor=current_principal())}

    @app.get("/ssh-keys")
    async def list_ssh_keys():
        """The keys in the Lambda account. `opens` says of each whether its
        private half is on this computer (null: that cannot be told), and
        `default` is the one that a launch takes which names none."""
        keys = await lambda_client.list_ssh_keys()
        local = None if mock else await run_in_threadpool(orchestrator.local_keys)
        return {
            "ssh_keys": [k.name for k in keys],
            "opens": {k.name: local.opens(k.public_key) if local else None
                      for k in keys},
            "default": orchestrator.default_key(keys, local),
        }

    @app.post("/ssh-keys", status_code=201)
    async def add_this_computers_ssh_key():
        """Put the public half of this computer's SSH key into the Lambda
        account. A computer without a usable key gets one first, in ~/.ssh."""
        if mock:
            raise HTTPException(409, "This is the demo: it has no Lambda account.")
        registered = await lambda_client.list_ssh_keys()
        local = await run_in_threadpool(orchestrator.local_keys)
        fits = next((k for k in registered if local.opens(k.public_key)), None)
        if fits:
            return {"name": fits.name, "added": False, "made": False}
        own = local.own()
        made = own is None
        if made:
            try:
                own = await run_in_threadpool(make_key)
            except FileExistsError as exc:
                raise HTTPException(409, (
                    f"{exc.filename} exists, and Manifold cannot use it. Move it away "
                    f"and try again.")) from exc
            except OSError as exc:
                raise HTTPException(
                    500, f"No key could be made in ~/.ssh: {exc.strerror}") from exc
        names = {k.name for k in registered}
        name = next(n for n in ("manifold", *(f"manifold-{i}" for i in range(2, 1000)))
                    if n not in names)
        # Without its comment, which is often this person's name and computer.
        await lambda_client.add_ssh_key(name, " ".join(own.public_key.split()[:2]))
        db.record_audit(current_principal(), "ssh_key_added",
                        f"'{name}' at Lambda, from {own.path}"
                        + (" (made for it)" if made else ""))
        return {"name": name, "added": True, "made": made}

    @app.get("/instances")
    async def list_instances():
        fleet = await orchestrator.fleet()
        instances = fleet["instances"]
        # Hoisted: ONE query for the whole fleet, not one per instance inside
        # the loop. This route is the hottest in the app (the home page polls
        # it every 2s), and an N+1 here would put a query per box behind every
        # tick — the shape of the pile-up Phase 93 had to undo.
        latest_telemetry = db.latest_telemetry([i["id"] for i in instances])
        for inst in instances:
            # Loaded ONCE and shared by the three helpers below: this runs on
            # a poll x N instances, and the same row answering all three
            # questions is both cheaper and impossible to get inconsistent.
            launch = db.find_launch_by_instance(inst["id"])
            # Idle auto-termination countdown + keep-alive switch state, so
            # the card can warn BEFORE the dispatcher acts (a live instance
            # vanished mid-test-session with no warning; never again).
            # Without a connection only for a machine that has never answered:
            # the idle timeout ends no other one (Phase 270).
            silent = dispatcher.never_answered_for(inst["id"], launch)
            inst["idle"] = (
                dispatcher.idle_status(inst["id"], silent)
                if inst["connection_state"] == "connected" or silent is not None
                else None
            )
            # WHY the sweep judges it that way (Phase 94). idle_seconds alone
            # cannot distinguish a model loading its weights from a box
            # nobody wants — an agent read "up 6 min, no user processes" as
            # abandoned and terminated a vLLM instance 60 seconds from
            # serving. The dispatcher already knew better; it just had no
            # way to say so. Unconditional, unlike idle: "unreachable" is
            # itself the answer a reader needs most.
            inst["activity"] = dispatcher.activity_status(inst["id"], launch)
            # The last GPU reading the dispatcher recorded, or None if this box
            # has never been sampled. None and not a row of zeroes: a reader
            # must be able to tell "never measured" from "measured, idle", and
            # `at` rides along so a stale sample cannot be drawn as a live one.
            # This is the same data the dispatcher already collects every 30s,
            # served from SQLite - NOT a second live stream. A live read costs
            # an SSH port-forward per instance every 2 seconds, which is
            # affordable for one focused chart and not for a fleet list.
            inst["telemetry"] = latest_telemetry.get(inst["id"])
            # There only when a disk is known to be nearly full (Phase 173).
            low_disks = dispatcher.low_disks(inst["id"])
            if low_disks:
                inst["low_disks"] = low_disks
            # The max-lifetime ceiling sits on the INSTANCE, deliberately not
            # inside inst["idle"]: idle is None for a box that is not
            # connected, and a box that has dropped off SSH while past its
            # ceiling is precisely the one whose limit the user needs to see.
            inst.update(dispatcher.ceiling_status(inst["id"], launch))
            # The launch bootstrap (Phase 104), read off the detached row -
            # no probe, because this route is polled every 2s per instance.
            # The key is ABSENT for a launch that had no script and for one
            # whose script has not started yet: "we have nothing to say" is
            # not one of the four states and is not invented into one.
            if launch and launch.get("bootstrap"):
                report = boot.report(
                    db.find_detached_by_note(boot.note_for(launch["id"])),
                    connected=inst["connection_state"] == "connected")
                if report is not None:
                    inst["bootstrap"] = report
        # Agents act on this data: fixture state must be self-identifying
        # (an agent once had to spot a TEST-NET IP to detect mock mode).
        return {**fleet, "mock": mock}

    @app.post("/instances/{instance_id}/keep-alive")
    async def set_keep_alive(instance_id: str, req: KeepAliveRequest):
        """Switch idle auto-termination off (enabled=true) or back on."""
        return dispatcher.set_keep_alive(instance_id, req.enabled)

    @app.post("/instances/{instance_id}/name")
    async def rename_instance(instance_id: str, req: RenameRequest):
        """Set the display name Manifold shows for this instance. Lambda
        fixes the real name at launch, so this is a local overlay; an empty
        name is the one it has at its cloud."""
        db.set_instance_name(instance_id, req.name.strip())
        db.record_audit(current_principal(), "instance_renamed",
                        f"{instance_id} -> {req.name.strip()!r}")
        return {"instance_id": instance_id, "name": req.name.strip()}

    @app.delete("/instances/{instance_id}")
    async def terminate_instance(instance_id: str, force: bool = False,
                                 confirm_owner: str = "",
                                 lose_home_files: bool = False,
                                 save_here: bool = False):
        # caller is passed HERE and not read inside the orchestrator, because
        # the background loops that also call terminate() (idle sweep,
        # ceiling) act for the system rather than a principal and must not be
        # ownership-checked. A request, by definition, has someone behind it.
        return await harness_manifold_ops.finish_if_cancelled(
            orchestrator.terminate(
                instance_id, force=force, caller=current_principal(),
                confirm_owner=confirm_owner, lose_home_files=lose_home_files,
                save_here=save_here))

    @app.post("/instances/{instance_id}/restart", status_code=202)
    async def restart_instance(instance_id: str, confirm_owner: str = ""):
        """Have the cloud restart a machine that does not answer over SSH."""
        try:
            return await orchestrator.restart(
                instance_id, caller=current_principal(),
                confirm_owner=confirm_owner)
        except RestartRefused as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/instances/{instance_id}/sync")
    async def sync_instance(instance_id: str):
        return await orchestrator.sync_ephemeral(instance_id)

    @app.post("/instances/{instance_id}/rescue")
    async def rescue_instance(instance_id: str):
        """Run the data-safety policy NOW, without terminating: save this
        instance's ephemeral files to the persistent volume and/or pull them
        down to this machine. The same code termination runs — so the report
        you get here is exactly what a termination would do."""
        return {"rescue": await orchestrator.rescue(instance_id)}

    @app.post("/instances/{instance_id}/ide-attach")
    async def attach_ide(instance_id: str):
        if mock:
            raise HTTPException(
                409, "This machine is invented: there is nothing to connect to, "
                     "and your ~/.ssh/config was not changed.")
        conn = orchestrator.connections.get(instance_id)
        if conn is None or conn.ssh_connection() is None:
            raise HTTPException(409, orchestrator.no_connection(instance_id))

        # The same keys as Manifold's own connection. The IDE's ssh verifies
        # the host against the key that Manifold already pinned.
        key_files = (await run_in_threadpool(conn.key_files)
                     or [os.path.expanduser(settings.ssh.private_key_path)])
        try:
            write_ssh_config_block(
                instance_id=instance_id,
                host_ip=conn.host,
                ssh_key_path=key_files,
                known_hosts_path=str(orchestrator.host_keys.known_hosts()),
                # The user and port the managed connection itself dialled.
                ssh_user=conn.username,
                ssh_port=conn.port,
            )
        except ValueError as exc:
            # A value the cloud reported would have written a second
            # directive into ~/.ssh/config. Nothing was written.
            raise HTTPException(502, str(exc))

        db.record_audit(current_principal(), "ide_attach", f"Generated SSH config block for instance {instance_id}")
        return get_ide_urls(instance_id)

    asked_again = AskedAgain()

    @app.post("/instances/{instance_id}/run")
    async def run_instance_command(instance_id: str, req: RunCommandRequest,
                                   request: Request):
        """Run one command on the instance over the managed SSH connection.

        This is the SSH-parity endpoint for agents: everything a shell could
        do, but through the guarded gateway, so every command lands in the
        audit log with its exit code. Output is capped so a runaway command
        cannot flood the response. Long-running work belongs in a job (run_job
        streams logs and survives restarts) - this is for the quick, real
        commands in between.

        One that has not ended after `timeout` seconds goes on. The answer
        has what it printed so far, exit_code null, still_running, and a
        `handle` for GET /instances/{id}/detached/{handle}.
        """
        from . import detached as det
        conn = orchestrator.connections.get(instance_id)
        if conn is None or conn.ssh_connection() is None:
            raise HTTPException(409, orchestrator.no_connection(instance_id))
        dispatcher.touch_activity(instance_id)
        times = asked_again.times(instance_id, req.command)
        handle = det.new_handle()
        # The box answers in time whether or not the command has ended.
        patience = math.ceil(req.timeout) + det.RUN_LINK_SECONDS
        request.scope[ASKED_TO_WAIT] = req.timeout
        try:
            got = det.parse_run(handle, *await conn.run(
                det.run_line(handle, req.command, req.timeout), timeout=patience))
        except CommandTimeout:
            raise HTTPException(
                409, f"no answer from the box after {patience:.0f}s: the "
                     f"connection may be stalled. The command may have started "
                     f"and may still be running, so look before you start it "
                     f"again.")
        except ConnectionError as exc:
            raise HTTPException(409, str(exc))
        cap = req.max_output_chars
        answer = {
            "instance_id": instance_id,
            "exit_code": got.exit_code,
            "stdout": both_ends(got.stdout, cap, got.stdout_left_out),
            "stderr": both_ends(got.stderr, cap, got.stderr_left_out),
            "truncated": len(got.stdout) > cap or len(got.stderr) > cap,
        }
        how = f"exit {got.exit_code}"
        if got.exit_code is None:
            db.create_detached(
                handle=handle, instance_id=instance_id, command=req.command,
                note="run_command", created_by=current_principal(),
                pid=got.pid, keeps_awake=False)
            how = f"still running, {handle}"
            answer |= {
                "still_running": True, "handle": handle, "pid": got.pid,
                "detail": (
                    f"The command goes on; this is what it printed so far. Do "
                    f"not start it again: detached_status with this handle "
                    f"waits for its end and has the rest. `kill -- -{got.pid}` "
                    f"stops it. By itself it does not keep the box from its "
                    f"idle timeout, as run_detached does."),
            }
        elif hint := advice(
                times, req.command, db.open_detached(instance_id, every=True),
                next((task["id"] for task in db.running_tasks()
                      if task["instance_id"] == instance_id
                      and not dispatcher._is_server(task)), None)):
            answer["hint"] = hint
        db.record_audit(
            current_principal(), "instance_command",
            f"{instance_id}: {req.command[:200]!r} -> {how}",
        )
        return answer

    @app.post("/instances/{instance_id}/run-detached", status_code=202)
    async def run_detached_command(instance_id: str, req: RunDetachedRequest):
        """Start long work that outlives this request - and the backend.

        The command is written VERBATIM to a script on the box over SFTP
        (file bytes, never interpolated into a shell line), launched under
        setsid with a wrapper that records the exit code on completion.
        While it runs, the telemetry loop's probe counts it as activity, so
        the box protects itself from the idle sweep without anyone
        remembering to poll or set keep-alive. Poll GET
        /instances/{id}/detached/{handle} for status and the log tail.
        """
        from . import detached as det
        conn = orchestrator.connections.get(instance_id)
        if conn is None or conn.ssh_connection() is None:
            raise HTTPException(409, orchestrator.no_connection(instance_id))
        # Before the start: when its answer is lost, the work may be running
        # with nothing registered to protect the box.
        dispatcher.touch_activity(instance_id)
        # The write-launch-parse-register sequence lives in detached.py, so
        # the launch-bootstrap sweep runs the identical one (Phase 104).
        try:
            started = await det.start_detached(
                conn, db, instance_id=instance_id, command=req.command,
                note=req.note, created_by=current_principal())
        except ConnectionError as exc:
            raise HTTPException(409, str(exc))
        except det.DetachedStartRejected as exc:
            raise HTTPException(exc.status, exc.message)
        handle, pid = started["handle"], started["pid"]
        db.record_audit(
            current_principal(), "detached_started",
            f"{instance_id}: {handle} pid {pid} "
            f"{(req.note or req.command)[:160]!r}")
        return {"handle": handle, "instance_id": instance_id, "pid": pid,
                "log_path": f"~/.manifold/detached/{handle}.log",
                "to_wait": wait_for_detached(instance_id, handle)}

    def _detached_for_reading(row: dict) -> dict:
        """A detached command as the caller may see it. What a launch's script says
        is for those who can run commands there: it is where a token stands."""
        if boot.is_bootstrap_note(row["note"]) and not role_allows(current_role(), "operator"):
            return {key: value for key, value in row.items() if key != "command"}
        return row

    @app.get("/instances/{instance_id}/detached/{handle}")
    async def detached_status(instance_id: str, handle: str,
                              wait_seconds: FiniteFloat = 0.0,
                              after: LogPosition = 0):
        """Where a detached command stands: running | exited | vanished |
        unreachable. Unreachable is a state of the CONNECTION, not of the
        command - a box we cannot probe is never reported as stopped.

        `wait_seconds` (at most 300) holds the answer until the command has
        ended or the time is over. `log_tail` is the end of its log; with
        `after`, the `next_after` of an earlier answer, of what was written
        since then."""
        from . import detached as det
        if not det.HANDLE_RE.match(handle):
            raise HTTPException(404, f"no detached command {handle!r}")
        row = db.get_detached(handle)
        if row is None or row["instance_id"] != instance_id:
            raise HTTPException(404, f"no detached command {handle!r} "
                                     f"on {instance_id}")

        if wait_seconds > 0 and row["exited_at"] is None:
            await det.wait_until_ended(
                lambda: orchestrator.connections.get(instance_id), handle,
                row["pid"], min(float(wait_seconds), 300.0))
            row = db.get_detached(handle) or row

        def payload(state: str, exit_code, log_tail, log_bytes=None, errors=""):
            shown = _detached_for_reading(row)
            return {
                "handle": handle, "instance_id": instance_id, "state": state,
                "exit_code": exit_code, "started_at": row["started_at"],
                **{key: shown[key] for key in ("command", "reason") if shown.get(key)},
                "note": row["note"],
                "created_by": row["created_by"], "log_tail": log_tail,
                # Where the next call goes on reading: where this one did, as
                # long as the log cannot be read.
                "next_after": after if log_bytes is None else log_bytes,
                # A run_command that took long: its stderr has a file of its own.
                **({"stderr_tail": errors} if errors else {}),
            }

        conn = orchestrator.connections.get(instance_id)
        reachable = conn is not None and conn.ssh_connection() is not None
        if row["exited_at"] is not None and not reachable:
            # Settled in the registry; the box (and its log) may be gone.
            state = "exited" if row["exit_code"] is not None else "vanished"
            return payload(state, row["exit_code"], None)
        if not reachable:
            return payload("unreachable", None, None)
        try:
            _code, stdout, _err = await conn.run(
                det.probe_line(handle, after), timeout=20.0)
        except ConnectionError:
            return payload("unreachable", None, None)
        state, exit_code, log_tail, log_bytes, errors = det.parse_probe(stdout, after)
        if state == "running":
            dispatcher.touch_activity(instance_id)
        elif state in ("exited", "vanished") and row["exited_at"] is None:
            row["reason"] = await det.why_it_failed(conn, handle, exit_code)
            db.finish_detached(handle, exit_code if state == "exited" else None,
                               row["reason"])
            # This poll may be the FIRST place a bootstrap's failure is
            # seen - the telemetry probe is the other, and which one wins
            # depends on whether anybody happened to be looking. Both call
            # the same helper; notify_once keyed on the handle means one
            # ping either way (see bootstrap.announce_exit).
            boot.announce_exit(
                notifier, machine=db.machine_name(instance_id), handle=handle,
                note=row["note"],
                exit_code=exit_code if state == "exited" else None)
        # A settled registry row is the tie-breaker for a probe that could
        # not read the exit file (e.g. cleaned up on the box).
        if state == "unknown" and row["exited_at"] is not None:
            state = "exited" if row["exit_code"] is not None else "vanished"
            exit_code = row["exit_code"]
        return payload(state, exit_code, log_tail, log_bytes, errors)

    @app.get("/instances/{instance_id}/detached")
    async def list_detached_commands(instance_id: str):
        return {"detached": [_detached_for_reading(row)
                             for row in db.list_detached(instance_id)]}

    @app.post("/instances/{instance_id}/endpoints", status_code=201)
    async def register_model_endpoint(instance_id: str,
                                      req: RegisterEndpointRequest):
        """Adopt a hand-started model server into the OpenAI proxy.

        The port is a LOOPBACK port on the instance, reached only over the
        managed SSH connection; nothing new listens anywhere. Once
        registered, the model is routed at localhost:8000/v1 like any
        template-served one, appears in /v1/models when it answers, and its
        proxy traffic counts as activity for the idle sweep."""
        conn = orchestrator.connections.get(instance_id)
        if conn is None or conn.ssh_connection() is None:
            raise HTTPException(409, orchestrator.no_connection(instance_id))
        # A port a running TEMPLATE server already publishes is not a
        # hand-started server to adopt; registering it would advertise the
        # same socket twice under two names. (Re-registering a port that is
        # already a registration stays an upsert - restarting a server on
        # its own port is the normal case.)
        for ep in serving.list_serving_endpoints(
                templates, db, instance_id=instance_id):
            if ep.port == req.port and not ep.registered:
                raise HTTPException(
                    409,
                    f"port {req.port} on {instance_id} is already served by "
                    f"task {ep.task_id} ({ep.template}, model "
                    f"{ep.model_id!r}); it is routed already")
        db.register_endpoint(instance_id=instance_id, port=req.port,
                             model_id=req.model_id, note=req.note,
                             created_by=current_principal())
        # Whatever answered on this port before is not necessarily what
        # answers now (an upsert is "I restarted a server here"): the
        # dispatcher forgets the old readiness and agent verdict, so the
        # new server is probed instead of inheriting them.
        dispatcher.endpoint_registration_changed(instance_id, req.port)
        # Into the subagent registry too (Phase 114): a registered endpoint
        # is a first-class served model everywhere, not only in /v1.
        dispatcher.sync_subagent_endpoints()
        dispatcher.touch_activity(instance_id)
        db.record_audit(
            current_principal(), "endpoint_registered",
            f"{instance_id}: {req.model_id!r} on loopback:{req.port}"
            + (f" ({req.note})" if req.note else ""))
        return {"instance_id": instance_id, "port": req.port,
                "model_id": req.model_id}

    @app.get("/instances/{instance_id}/endpoints")
    async def list_model_endpoints(instance_id: str):
        """What was registered by hand on this instance (`endpoints`), and
        every model server on it with its LoRA adapters (`servers`; null
        while there is no connection)."""
        return {"endpoints": db.list_registered_endpoints(instance_id),
                "servers": await gateway.servers_on(instance_id)
                if instance_id in orchestrator.connections else None}

    @app.delete("/instances/{instance_id}/endpoints/{port}")
    async def deregister_model_endpoint(instance_id: str, port: DbIntInPath):
        if not db.delete_registered_endpoint(instance_id, port):
            raise HTTPException(
                404, f"no registered endpoint on {instance_id}:{port}")
        dispatcher.endpoint_registration_changed(instance_id, port)
        dispatcher.sync_subagent_endpoints()
        db.record_audit(
            current_principal(), "endpoint_deregistered",
            f"{instance_id}: loopback:{port}")
        return {"instance_id": instance_id, "port": port, "removed": True}

    @app.get("/instances/{instance_id}/metrics")
    async def instance_metrics(instance_id: str):
        sidecar = orchestrator.sidecar_for(instance_id)
        if sidecar is None:
            raise HTTPException(409, orchestrator.no_connection(instance_id))
        try:
            return await sidecar.metrics()
        except SidecarError as exc:
            # The program gives no answer there: the same payload from
            # nvidia-smi alone.
            payload = await orchestrator.gpu_metrics_via_ssh(instance_id)
            if payload is None:
                raise _sidecar_error_to_http(exc)
            return payload

    async def _drive_terminal(
        ws: WebSocket,
        session: TerminalSession,
        *,
        persistent: bool,
        on_input=None,
    ) -> None:
        """Shared WS half of every terminal: attach (replays scrollback),
        forward input/resize, and on the way out decide the shell's fate. A
        plain socket drop (refresh, frozen tab) DETACHES a persistent session
        - the shell keeps running for a reattach; an explicit {"type":
        "close"} from the panel's x button kills it."""
        await session.attach(ws)
        killed = False
        try:
            while True:
                msg = await ws.receive_json()
                if on_input:
                    on_input()
                kind = msg.get("type")
                if kind == "input":
                    session.write_input(msg.get("data", ""))
                elif kind == "resize":
                    session.resize(
                        int(msg.get("cols", 80)), int(msg.get("rows", 24)))
                elif kind == "ack":
                    # Flow control: the browser rendered this many more chars.
                    session.ack(int(msg.get("bytes", 0)))
                elif kind == "close":
                    killed = True
                    term_sessions.kill(session.id)
                    # GONE, not a bare close: the panel reconnects on an
                    # unexplained one, and this shell is not coming back.
                    await ws.close(code=WS_SHELL_GONE)
                    return
        except (WebSocketDisconnect, KeyError, ValueError, OSError,
                TypeError, AttributeError, OverflowError):
            # The last three: a message that is not an object, or a size
            # that is not a number (int(None), int(Infinity)). The peer
            # sent nonsense; the socket ends the same way as a drop.
            pass
        finally:
            if not killed:
                if persistent and not session.exited:
                    session.detach(ws)
                else:
                    term_sessions.kill(session.id)

    async def _what_runs(key: str) -> dict:
        """What closing this terminal would end. `running` is null when that
        cannot be told; `program` is a name, where there is one."""
        session = term_sessions.get(key)
        running, program = (await asyncio.to_thread(session.what_runs)
                            if session else (False, None))
        return {"running": running, "program": program}

    @app.get("/instances/{instance_id}/terminal/running")
    async def instance_terminal_running(instance_id: str, session: str):
        return await _what_runs(f"inst:{instance_id}:{session}")

    @app.get("/local/terminal/running")
    async def local_terminal_running(request: Request, session: str):
        if not from_this_machine(request.scope):
            raise HTTPException(403, "The terminal of the computer that Manifold "
                                     "runs on can be used only there.")
        return await _what_runs(f"local:{session}")

    @app.websocket("/instances/{instance_id}/terminal")
    async def instance_terminal(ws: WebSocket, instance_id: str):
        """Browser terminal: xterm.js <-> this WS <-> SSH shell session.

        Rides the managed connection — no ttyd, nothing new listening on
        the instance. Protocol: client sends JSON {type: "input"|"resize"|
        "close"}, server sends raw text frames of terminal output. All
        traffic counts as activity for idle detection.

        Pass ?session=<id> to make the shell survive the socket: reconnect
        with the same id (after a refresh) and it reattaches with scrollback
        instead of starting over. No session id = the old ephemeral behavior.
        """
        await ws.accept()
        sid = ws.query_params.get("session", "")
        # Did the client believe a shell was already here? A restored dock
        # tab and any reconnect say yes; a freshly opened tab says nothing.
        # Only the browser knows this - the backend cannot tell a new id
        # from one whose shell it reaped (and after a restart it remembers
        # neither), which is exactly how the notice came to fire on tabs
        # that never had a previous shell.
        resuming = ws.query_params.get("resume", "") == "1"
        key = f"inst:{instance_id}:{sid}" if sid else ""
        touch = lambda: dispatcher.touch_activity(instance_id)  # noqa: E731

        existing = term_sessions.get(key) if key else None
        if existing is not None:
            touch()
            await _drive_terminal(ws, existing, persistent=True,
                                  on_input=touch)
            return

        conn = orchestrator.connections.get(instance_id)
        ssh = conn.ssh_connection() if conn else None
        if ssh is None:
            # In the reason and not as terminal output: the panel comes back
            # for the shell, and what it still shows is worth more than this.
            await ws.close(code=WS_NO_CONNECTION, reason=(
                f"No SSH connection to this machine now "
                f"(state: {conn.state.value})." if conn else
                "Manifold has no connection to this machine. It may have ended."))
            return

        try:
            process = await when_there_is_room(lambda: ssh.create_process(
                term_type="xterm-256color", term_size=(80, 24)))
        except asyncssh.ChannelOpenError as exc:
            logger.info("no terminal on %s: %s", instance_id, exc.reason)
            await ws.close(code=WS_NO_CONNECTION, reason=(
                "This machine takes no more terminals, commands and transfers "
                "at the same time. Close one, or wait."))
            return
        touch()
        session = TerminalSession(
            key or f"inst:{instance_id}:ephemeral-{id(process)}",
            write_input=lambda data: process.stdin.write(data),
            resize=lambda cols, rows: process.change_terminal_size(cols, rows),
            close=process.close,
            on_output=touch,
        )

        async def pump_output():
            while True:
                # Backpressure: if the browser is behind, pause BEFORE reading
                # more so the SSH channel window fills and the remote shell
                # throttles itself, instead of buffering unboundedly here.
                await session.await_writable()
                data = await process.stdout.read(4096)
                if not data:
                    break
                await session.feed(data)
            await session.mark_exited()

        session.pump_task = asyncio.create_task(pump_output())
        term_sessions.register(session)
        if sid and resuming:
            # The client expected a shell here and we are building a NEW one,
            # so whatever was there is gone. Recorded into scrollback so it
            # survives the attach and any later reattach.
            #
            # `resuming` is the whole difference between a true report and a
            # false one: a first connect on a fresh tab id lands here too,
            # and telling it that its previous shell ended is a lie about the
            # one thing this message exists to tell the truth about.
            await session.feed(_replaced_shell_notice())
        await _drive_terminal(ws, session, persistent=bool(sid),
                              on_input=touch)

    @app.websocket("/local/terminal")
    async def local_terminal(ws: WebSocket):
        """A shell on THIS machine, in the dashboard - the local half of the
        hub. Same wire protocol as the instance terminal, so the same panel
        drives both.

        Who may have it (see DECISIONS.md, Phase 238). This shell reads
        whatever the backend's user can, .env included, so on a shared
        backend it is only for someone who is at this computer: an operator's
        token from elsewhere is not enough. A web page is stopped by its
        Origin, checked HERE because CORS middleware does not cover
        WebSockets. And there is a switch (hub.local_terminal).
        """
        refused = ""
        if not from_this_machine(ws.scope):
            refused = ("This terminal is a shell on the computer that Manifold "
                       "runs on, and it opens only there.")
        elif ws.headers.get("origin", "").split("://", 1)[-1].split(":")[
                0].lower() not in ("localhost", "127.0.0.1"):
            await ws.close(code=4403)       # another web page: not a word
            return
        elif not settings.hub.local_terminal:
            refused = ("The local terminal is switched off "
                       "(hub.local_terminal in config.yaml).")
        if refused:
            # Accepted first: a browser is told neither the text nor the code
            # of a connection that never opened, and would keep on trying.
            await ws.accept()
            await ws.send_text(f"\r\n[manifold] {refused}\r\n")
            await ws.close(code=4403)
            return
        if os.name == "nt":
            await ws.accept()
            await ws.send_text("\r\n[manifold] the local terminal is not "
                               "supported on Windows yet\r\n")
            # GONE: retrying cannot help, so the panel must stop trying.
            await ws.close(code=WS_SHELL_GONE)
            return

        await ws.accept()
        sid = ws.query_params.get("session", "")
        resuming = ws.query_params.get("resume", "") == "1"   # see above
        key = f"local:{sid}" if sid else ""
        existing = term_sessions.get(key) if key else None
        if existing is not None:
            await _drive_terminal(ws, existing, persistent=True)
            return

        import fcntl
        import pty
        import shutil
        import struct
        import termios

        shell = os.environ.get("SHELL") or shutil.which("zsh") or "/bin/sh"
        # ?model=<id>: pre-wire this shell to a model served through the
        # OpenAI-compatible proxy, so any OpenAI-compatible CLI started in
        # it (aider, opencode, ...) talks to the user's own served model
        # with zero setup. Values land in the child's ENV only - nothing is
        # interpolated into a shell command.
        model = ws.query_params.get("model", "")[:200]
        proxy_root = f"http://127.0.0.1:{own_port()}"
        proxy_base = f"{proxy_root}/v1"
        env = await asyncio.to_thread(in_our_terminal, for_programs())
        codex_command = ""
        if model:
            from . import client_configs
            # The credential /v1 actually accepts: the dedicated proxy key when
            # set, else the API token (real mode always has one). When neither
            # is set the proxy is open and the placeholder only satisfies SDKs
            # that refuse an empty key string.
            gw_key = settings.proxy_api_key or settings.api_token or "unused"
            window = None
            with contextlib.suppress(Exception):    # not known: said nowhere
                window, _ = _context_window(await brains.list_brains(), model)
            env.update({
                "OPENAI_BASE_URL": proxy_base,
                "OPENAI_API_BASE": proxy_base,      # older SDKs
                "OPENAI_API_KEY": gw_key,
                "MANIFOLD_MODEL": model,
                "OPENCODE_CONFIG_CONTENT": json.dumps(client_configs.opencode_config(
                    proxy_base, "{env:OPENAI_API_KEY}", model, window)),
                **client_configs.claude_code_env(proxy_root, gw_key, model, window),
            })
            codex_command = shlex.join(["codex", *client_configs.codex_options(
                proxy_base, "OPENAI_API_KEY", window), "-m", model])
        folder = opens_in()
        pid, fd = pty.fork()
        if pid == 0:                       # child: become the user's shell
            # The child must NEVER return into this code: if exec fails (a
            # bad $SHELL, permissions), falling through would run a second
            # FastAPI process against the parent's inherited fds and
            # database handles. _exit skips all of that - no unwinding, no
            # atexit, no shared-state teardown.
            try:
                # What we ignore, every program in the shell would ignore too: started
                # with "&" from a script we ignore SIGINT, and Ctrl-C did nothing here.
                for one in signal.valid_signals():
                    with contextlib.suppress(OSError, ValueError):   # SIGKILL has no other
                        signal.signal(one, signal.SIG_DFL)
                with contextlib.suppress(OSError):
                    os.chdir(folder)
                os.execvpe(shell, [shell, "-l"], env)
            except BaseException:
                pass
            os._exit(127)

        loop = asyncio.get_event_loop()
        # Bounded so a firehose can't grow unboundedly here: when it fills, we
        # stop reading the pty (below), leaving output in the kernel's pty
        # buffer, whose backpressure eventually throttles the local shell.
        out_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)
        reader_paused = False

        def on_readable():
            nonlocal reader_paused
            if out_queue.full():
                # The pump is behind; pause reading and let the pty buffer
                # hold the data. pump_output re-arms us after it drains one.
                loop.remove_reader(fd)
                reader_paused = True
                return
            try:
                data = os.read(fd, 4096)
            except OSError:
                data = b""
            out_queue.put_nowait(data or None)
            if not data:
                loop.remove_reader(fd)

        loop.add_reader(fd, on_readable)

        def resize_pty(cols: int, rows: int) -> None:
            size = struct.pack("HHHH", rows, cols, 0, 0)
            fcntl.ioctl(fd, termios.TIOCSWINSZ, size)

        # Idempotent teardown. Two paths end a shell - explicit kill
        # (close_pty) and the shell exiting on its own (pump EOF) - and
        # both run for one session (exit, then the WS funnel's kill). The
        # guard makes the second call a no-op, because BOTH halves are
        # unsafe to repeat once the kernel recycles the identifier: a
        # closed fd NUMBER may now be an unrelated descriptor, and a
        # reaped PID may now lead an unrelated process group that a
        # second killpg would hang up.
        torn_down = False

        def teardown_once() -> None:
            nonlocal torn_down
            if torn_down:
                return
            torn_down = True
            try:
                loop.remove_reader(fd)
            except Exception:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
            # Hangup + reap the whole process group (see _end_shell_group):
            # a closed tab must never leave zombies or orphaned children.
            # An escalation to SIGKILL is worth an audit row: it means
            # something inside the shell ignored the hangup, and the last
            # output is the best clue to what that was.
            _end_shell_group(
                pid, label=shell,
                on_escalation=lambda: db.record_audit(
                    current_principal(), "terminal_sigkill_escalation",
                    f"{shell} pgid {pid} ignored SIGHUP; last output: "
                    f"{session.tail_text()!r}"))

        def close_pty() -> None:
            teardown_once()

        def in_front() -> int:
            # The number of a closed one may be another file by now.
            group = pid if torn_down else os.tcgetpgrp(fd)
            return 0 if group == pid else group

        session = TerminalSession(
            key or f"local:ephemeral-{pid}",
            write_input=lambda data: os.write(fd, data.encode()),
            resize=resize_pty,
            close=close_pty,
            in_front=in_front,
        )

        # A 4096-byte pty read can split a multi-byte UTF-8 sequence (a TUI's
        # box glyphs, spinners, emoji); decoding each chunk in isolation
        # turned the split halves into U+FFFD garbage on screen. The
        # incremental decoder holds the partial sequence until its tail
        # arrives in the next chunk.
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        async def pump_output():
            nonlocal reader_paused
            while True:
                # Backpressure: hold off while the browser is behind, so the
                # queue stays full and the pty reader stays paused.
                await session.await_writable()
                data = await out_queue.get()
                if reader_paused and not session.exited:
                    reader_paused = False
                    loop.add_reader(fd, on_readable)
                if data is None:
                    break
                text = decoder.decode(data)
                if text:
                    await session.feed(text)
            tail = decoder.decode(b"", final=True)
            if tail:
                await session.feed(tail)
            # The shell exited on its own: close the master fd and reap.
            # Neither happened here before - a shell that exited while
            # DETACHED leaked its master fd (and sat as a zombie, pre-65)
            # until the backend itself exited.
            teardown_once()
            await session.mark_exited()

        session.pump_task = asyncio.create_task(pump_output())
        term_sessions.register(session)
        if sid and resuming:
            # Asked for a session we no longer have: say so, and point at
            # the conversations that DID survive. The earlier shell opened in
            # the same folder, so that is where any Claude Code transcripts
            # for it were written.
            await session.feed(_replaced_shell_notice(local_cwd=folder))
        if model:
            # Through feed(), so the banner lands in scrollback and a
            # reattach after refresh replays it too. Never print credentials.
            await session.feed(
                f"\r\n[manifold] this shell is wired to your served model:"
                f"\r\n[manifold]   OPENAI_BASE_URL={proxy_base}"
                f"\r\n[manifold]   ANTHROPIC_BASE_URL={proxy_root}"
                f"\r\n[manifold]   MANIFOLD_MODEL={model}"
                f"\r\n[manifold] ready for: claude  |  opencode  |  "
                f"aider --model openai/$MANIFOLD_MODEL  |  manifold-agent"
                f"\r\n[manifold] codex asks OpenAI unless you start it with all of this:"
                f"\r\n{codex_command}"
                f"\r\n\r\n")
        db.record_audit(current_principal(), "local_terminal_open",
                        f"{shell} (model env: {model})" if model else shell)
        await _drive_terminal(ws, session, persistent=bool(sid))

    # -- chat with a served model -----------------------------------------------

    def _serving_task(instance_id: str, *, model_id: str | None = None,
                      port: int | None = None) -> dict | None:
        """A live model endpoint on this instance - a template server OR a
        registered endpoint - from the shared registry (serving.py). Shaped
        like the task dict the chat code has always used: id, port,
        model_id, template (None for a registered endpoint)."""
        ep = serving.find_endpoint(templates, db, instance_id,
                                   model_id=model_id, port=port)
        if ep is None:
            return None
        return {"id": ep.task_id, "port": ep.port, "model_id": ep.model_id,
                "template": ep.template, "registered": ep.registered,
                "instance_id": ep.instance_id}

    @app.get("/instances/{instance_id}/model")
    async def instance_model(instance_id: str, model_id: str | None = None,
                             port: OptionalDbInt = None):
        """Is a model being served here, which one, and is it answering yet?

        `serving` means a server is running (a template job or a registered
        endpoint); `ready` means its API actually responds (vLLM finished
        loading). The chat panel shows a loading state while
        serving-but-not-ready. An instance can serve several models on
        different ports (Phase 114): the top-level fields describe the one
        selected by model_id/port (else the first), and `endpoints` lists
        them all."""
        endpoints = serving.list_serving_endpoints(
            templates, db, instance_id=instance_id)
        task = _serving_task(instance_id, model_id=model_id, port=port)
        if task is None:
            return {"serving": False, "ready": False,
                    "endpoints": [e.to_dict() for e in endpoints]}
        readiness = await dispatcher.model_ready(
            instance_id, task["id"], task["port"], agent_probe=True
        )
        template = templates.get(task["template"] or "")
        advice = parser_advice(
            template, (queue.get(task["id"]) or {}).get("parameters") or {}) if template else {}
        return {
            "serving": True,
            "ready": readiness["ready"],
            "status_detail": readiness["error"],
            # Phase 115: verified for agents, not just answering. False
            # until a real tool call came back; None = not tested yet.
            "agent_ready": readiness["agent_ready"],
            "agent_probe": readiness["agent_probe"],
            "tool_calling_verified": readiness["tool_calling_verified"],
            "reasoning_detected": readiness["reasoning_detected"],
            "reasoning_inline": readiness["reasoning_inline"],
            "context_window_reported": readiness["context_window_reported"],
            # true: it cannot chat, and agent_ready stays false (Phase 398).
            "gives_embeddings": readiness["gives_embeddings"],
            "probe_error": readiness["probe_error"],
            **advice,
            "task_id": task["id"],
            "template": task["template"],
            "registered": task["registered"],
            "model_id": task["model_id"],
            "port": task["port"],
            "endpoints": [e.to_dict() for e in endpoints],
        }

    @app.post("/instances/{instance_id}/chat")
    async def instance_chat(instance_id: str, req: ChatRequest):
        """Relay a chat completion to the model served on the instance,
        streaming the OpenAI-style SSE response straight through. The model
        listens on the instance's loopback; this rides the managed SSH
        connection — the chat never touches the public internet unencrypted."""
        task = _serving_task(instance_id, model_id=req.model_id,
                             port=req.port)
        if task is None:
            if req.model_id is not None or req.port is not None:
                raise HTTPException(
                    409,
                    f"No model matching "
                    f"{req.model_id or ''}{' on port ' + str(req.port) if req.port else ''} "
                    f"is being served on this instance.")
            raise HTTPException(
                409,
                "No model is being served on this instance. Queue a "
                "vllm-serve job first (Jobs page), or register a "
                "hand-started server, then chat once it is running.",
            )
        model_client = orchestrator.model_client_for(instance_id)
        if model_client is None:
            raise HTTPException(409, orchestrator.no_connection(instance_id))
        readiness = await dispatcher.model_ready(
            instance_id, task["id"], task["port"]
        )
        if not readiness["ready"]:
            raise HTTPException(
                503,
                f"{task['model_id']} is still loading on this instance "
                f"({readiness['error']}). Large models take a few minutes to "
                f"download and load; try again shortly.",
            )
        if readiness.get("gives_embeddings"):
            raise HTTPException(
                409, f"{task['model_id']} is an embedding model. It answers at "
                     f"/v1/embeddings and cannot chat.")

        db.record_audit(
            current_principal(), "chat",
            f"{instance_id}: {counted(len(req.messages), 'message')} -> "
            f"{task['model_id']}" + (" [tools]" if req.tools else ""),
        )
        dispatcher.touch_activity(instance_id)

        import json

        # This one server. The gateway asks again for fewer tokens when a
        # model's window has no room for that many (Phase 335).
        plan = Plan(requested=task["model_id"], attempts=[Attempt(
            client=model_client, port=task["port"],
            upstream_model=task["model_id"], kind="instance",
            label=task["model_id"], instance_id=instance_id,
            task_id=task["id"])])

        if req.tools:
            return StreamingResponse(
                _chat_with_tools(instance_id, task, plan, req),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache",
                         "X-Accel-Buffering": "no"},
            )

        payload = {
            "model": task["model_id"],
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
        }

        async def relay():
            # As /v1 does it: what the model thinks is no part of its answer.
            events = ChatStreamNormalizer(MiddlewareOptions(repair_tools=False))
            encoder = OpenAIStreamEncoder(fallback_id=f"chat-{task['id']}",
                                          fallback_model=task["model_id"],
                                          include_usage=True)

            def lines(seen: list) -> list[str]:
                return [line for item in seen for line in (
                    [f'data: {{"error": {json.dumps(item.message)}}}\n\n']
                    if isinstance(item, StreamError) else encoder.feed(item))]

            try:
                async for event in gateway.chat_stream(plan, payload):
                    for line in lines(events.feed_sse(event)):
                        yield line
                for line in lines(events.finish()):
                    yield line
            except RouteError as exc:
                # Mid-stream failure: surface it as an SSE event the panel
                # can render instead of silently truncating the reply.
                yield f'data: {{"error": {json.dumps(str(exc))}}}\n\n'

        return StreamingResponse(
            relay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _chat_with_tools(instance_id: str, task: dict,
                               plan: Plan, req: ChatRequest):
        """Tool loop between the user and the served model.

        Each turn the model may reply with one JSON tool call; the backend
        executes it through the guarded paths (chat_tools.py) and feeds the
        observation back. Plain text ends the loop as the final answer.
        Emits SSE: {"tool": ...} progress events, then one delta chunk with
        the answer (turn-at-once — tools mode trades token streaming for
        arms; the plain relay above still streams)."""
        import json as _json

        from .agent import make_room, parse_action
        from .chat_tools import (
            MAX_TOOL_TURNS,
            TOOLS_PROMPT,
            ChatToolExecutor,
        )

        executor = ChatToolExecutor(orchestrator, queue, templates, db,
                                    instance_id, dispatcher.waiting_reason,
                                    dispatcher.cancel_task, task["id"])
        history = [{"role": "system", "content": TOOLS_PROMPT}] + req.messages
        said = len(history)         # after these comes what the tools returned

        async def next_reply() -> dict:
            """Older results go when the conversation has become too long for the
            model, as in Autopilot. What the person wrote is never touched."""
            while True:
                plan.clamped_max_tokens = None
                try:
                    reply = await gateway.chat_completion(plan, {
                        "model": task["model_id"],
                        "messages": history,
                        "max_tokens": req.max_tokens,
                        "temperature": req.temperature,
                    })
                except RouteError as exc:
                    if (exc.code == "context_length_exceeded"
                            and make_room(history[said:])):
                        continue
                    raise
                no_room = (plan.clamped_max_tokens is not None
                           and reply["choices"][0].get("finish_reason") == "length")
                if no_room and make_room(history[said:]):
                    continue
                return reply

        def delta(text: str, finish: str | None) -> str:
            chunk = {"choices": [{"delta": {"content": text},
                                  "finish_reason": finish}]}
            return f"data: {_json.dumps(chunk)}\n\n"

        try:
            for turn in range(MAX_TOOL_TURNS + 1):
                choice = (await next_reply())["choices"][0]
                # A tool that the model only considered is not run (Phase 375).
                text = answer_only(choice["message"]["content"] or "")
                parsed, _err = parse_action(text)
                if (choice.get("finish_reason") == "length"
                        and not text.lstrip().startswith(("{", "`"))):
                    parsed = None       # perhaps the first half of a thought
                if parsed is None or turn == MAX_TOOL_TURNS:
                    # Plain text (or out of turns): the final answer.
                    yield delta(text, choice.get("finish_reason"))
                    break
                action, args = parsed["action"], parsed["args"]
                observation = await executor.execute(action, args)
                yield ("data: " + _json.dumps({"tool": {
                    "action": action, "args": args,
                    "ok": "error" not in observation,
                    "error": observation.get("error"),
                }}) + "\n\n")
                history.append({"role": "assistant", "content": text})
                history.append({"role": "user",
                                "content": _json.dumps(observation)})
                dispatcher.touch_activity(instance_id)
            yield "data: [DONE]\n\n"
        except RouteError as exc:
            yield f'data: {{"error": {_json.dumps(str(exc))}}}\n\n'

    # -- the /v1 gateway (Phase 116) -----------------------------------------------
    # Point an OpenAI, Anthropic (Claude Code) or Responses (Codex) client
    # at http://localhost:8000/v1 and it talks to a model served on one of
    # your instances, or to a local engine. Requests ride the managed SSH
    # connection's pooled tunnels. The gateway adds NO listener on any
    # instance and launches nothing: it only reaches models already
    # running, whose launch already cleared the budget/concurrency guards.
    # (One opt-in exception since Phase 117, wired further down: an
    # autowake alias asks _deploy to launch its pinned machine, through
    # those same guards. Off unless config.yaml switches it on.)
    # Routing, replica choice, failover and telemetry: gateway_router.py.
    # The protocol routes themselves: gateway_api.py.

    async def _gateway_readiness(instance_id: str, task_id: str, port: int):
        view = await dispatcher.model_ready(instance_id, task_id, port)
        return {**view, "served": dispatcher.served_models(task_id),
                "engine": dispatcher.served_engine(task_id)}

    gateway = Gateway(
        list_endpoints=lambda: serving.list_serving_endpoints(
            templates, db, connections=orchestrator.connections),
        readiness=_gateway_readiness,
        model_client_for=orchestrator.model_client_for,
        db=db, brains=brains,
        api_names=tuple(b.name for b in settings.hub.api_brains),
        tunables=settings.gateway,
        touch_activity=dispatcher.touch_activity,
        # A machine that somebody started by hand has a connection and no launch.
        may_come=lambda: bool(orchestrator.connections) or db.a_machine_is_on(),
        invalidate_readiness=dispatcher.invalidate_readiness,
    )
    app.state.gateway = gateway
    register_gateway_routes(app, gateway=gateway, settings=settings,
                            principal_resolver=principal_resolver,
                            env_file=env_file,
                            # The same condition that installs the token
                            # middleware for every other route.
                            token_enforced=not mock)

    # -- the agent harness (Phase 119) ---------------------------------------------
    # Coding-agent sessions driven by any model the gateway above can reach
    # (app/harness/, docs/agent-harness.md). Built here because the runtime
    # asks this gateway for every model call; its routes are further down,
    # next to Autopilot's. manifold_ops inside a session calls the SAME
    # orchestrator, queue and templates the routes use (the runtime builds
    # its ManifoldServices from them per run), so no guard is bypassed.
    #
    # External MCP servers come from a JSON file next to the database. It
    # is re-read on every use (an edit needs no restart) and a bad file
    # never stops the backend: GET /harness/mcp-servers reports the error.
    # ${VAR} references in it resolve from this process's environment at
    # connect time and are never returned, logged or stored.
    mcp_servers_path = mcp_config_path(settings.db_path,
                                       settings.harness.mcp_servers_file)
    harness_mcp = McpClientManager(
        lambda: load_mcp_config(mcp_servers_path, os.environ),
        call_timeout=settings.harness.mcp_call_timeout_seconds)
    harness_store = HarnessStore(db)
    harness = HarnessRuntime(
        settings=settings, db=db, store=harness_store,
        events=EventHub(harness_store), gateway=gateway,
        orchestrator=orchestrator, queue=queue, templates=templates,
        dispatcher=dispatcher, notifier=notifier, mcp=harness_mcp,
        # Spill files live beside the database: sandboxed per test, and in
        # the data dir (gitignored) in development.
        scratch_root=Path(settings.db_path).parent / "harness-scratch",
        # Mock mode runs with no API token, so local workspaces are refused
        # there (DESIGN 20.4); the runtime needs to know.
        mock_mode=mock,
        # A symlinked .env or vault is kept and written through (rounds 9,
        # 22, 23), so a root holding the real file is refused (round 24).
        # The MCP servers file too: a model that can write it picks the
        # host command Manifold starts and approves its own tools (round 25).
        secret_files=(env_file, research_keys.path, mcp_servers_path))
    app.state.harness = harness
    app.state.harness_mcp = harness_mcp
    # Phase 120: true parallel multi-agent & multi-LoRA swarm orchestrator.
    swarm = SwarmOrchestrator(
        runtime=harness, db=db, settings=settings, subagent_engine=engine,
    )
    harness.swarm = swarm
    app.state.swarm = swarm
    # Phase 123: automated multi-model shootout / replay evaluation runner.
    from .harness.eval_runner import EvalError, EvalRunner
    eval_runner = EvalRunner(runtime=harness)
    app.state.eval_runner = eval_runner
    # The idle reaper asks the harness at every verdict whether a session is
    # running on the box (review round 19): a long command or an approval
    # wait touches no activity, and the box was reaped mid-command.
    dispatcher.harness_in_use = harness.instance_in_use
    dispatcher.over_spend_limit = harness.over_spend_limit

    def _gateway_http_error(err: RouteError) -> HTTPException:
        headers = ({"Retry-After": str(int(err.retry_after))}
                   if err.retry_after is not None else None)
        return HTTPException(err.status, err.message, headers=headers)

    @app.get("/gateway/metrics")
    async def gateway_metrics(limit: RowCount = 100, protocol: str | None = None,
                              since: str | None = None):
        """What the /v1 gateway has served: the newest requests, totals
        per protocol and model, and each replica's last-read load. A null
        anywhere means "not measured" (a non-streamed request has no
        time-to-first-token; a server that reported no usage has no token
        counts), never zero."""
        if protocol is not None and protocol not in GATEWAY_PROTOCOLS:
            raise HTTPException(
                422, f"Unknown protocol '{protocol}'. One of: "
                     f"{', '.join(GATEWAY_PROTOCOLS)}.")
        if since is not None:
            from datetime import datetime, timezone
            # Rows are stamped in UTC; compare like with like, whatever
            # offset the caller wrote theirs in.
            try:
                moment = datetime.fromisoformat(since.replace("Z", "+00:00"))
                if moment.tzinfo is None:
                    moment = moment.replace(tzinfo=timezone.utc)
                since = moment.astimezone(timezone.utc).isoformat()
            except (ValueError, OverflowError):
                raise HTTPException(
                    422, "`since` must be an ISO-8601 timestamp, for "
                         "example 2026-12-10T12:00:00Z.")
        # `protocol` and `since` filter both halves, so the summary always
        # describes the same set of requests the list is drawn from.
        requests = db.list_proxy_requests(
            limit=limit, protocol=protocol, since=since)
        if not role_allows(current_role(), "operator"):
            # A viewer sees THAT a request failed and how (error_code), not
            # the sentence: the field is absent for them, never blanked.
            for row in requests:
                row.pop("error", None)
        return {
            "requests": requests,
            "summary": db.proxy_request_summary(since=since,
                                                protocol=protocol),
            # Keyed "<instance>:<port>": {"load": ..., "age_seconds": n}.
            # load null = that replica's /metrics could not be read. Loads
            # are read only while a model has two or more replicas, so
            # check age_seconds before trusting a reading; a replica
            # missing here was never asked.
            "replicas": gateway.loads_snapshot(),
        }

    @app.get("/gateway/aliases")
    async def get_gateway_aliases():
        """Model aliases: a name clients may ask for, and the ordered
        targets that answer to it. An alias that is stored but can no
        longer be used (its API brain was removed from config.yaml, say)
        is listed under "invalid" with the reason, and is not routed.
        "answering" are those with a target that can be used right now."""
        return {**gateway.config(), "answering": await gateway.answering_aliases()}

    def _context_window(known: list, model: str) -> tuple[int | None, str | None]:
        """The smallest window that a server of `model` has (None: not known),
        and how to raise it when the engine sets it."""
        smallest = min((b for b in known if model in (b.ref, b.model) and b.context_length),
                       key=lambda b: b.context_length, default=None)
        return ((smallest.context_length, smallest.raise_context) if smallest
                else (None, None))

    @app.get("/gateway/client-config")
    async def get_gateway_client_config(
        client: str = "claude-code",
        model: str | None = None,
    ):
        """One-command wiring snippets for Claude Code, Codex CLI, OpenCode,
        Aider, Cursor, or curl (Phase 122). Never returns raw secret values:
        uses ${MANIFOLD_PROXY_KEY} / ${MANIFOLD_API_TOKEN} placeholders or
        'unused' when open on localhost."""
        from . import client_configs

        base_url = f"http://127.0.0.1:{own_port()}"
        auth_mode = (
            "proxy_key" if settings.proxy_api_key
            else "api_token" if settings.api_token
            else "open"
        )
        known = []          # what the picker shows, with each context window
        paid: list[str] = []
        ready_models: list[str] | None = []
        try:
            known = await brains.list_brains()
        except Exception:
            logger.exception("could not list the models")
            ready_models = None         # not known, which is not "none"
        if not (model and model.strip()):
            try:
                listed = await gateway.list_models()
                paid = [m["id"] for m in listed if m.get("paid_api")]
                # /v1/models leaves the engines of this computer out unless
                # they are switched on there; by their full name they answer.
                # A model that costs nothing for each request goes first.
                ready_models = [m["id"] for m in listed if m["id"] not in paid] + [
                    b.ref for b in known if b.kind in ("local", "server") and b.ready
                ] + paid or ready_models
            except Exception:
                logger.exception("could not list the gateway's models")
                ready_models = None
        wanted = (model or "").strip() or next(iter(ready_models or []), "")
        context_tokens, raise_context = _context_window(known, wanted)
        try:
            return client_configs.generate_client_config(
                client,
                base_url=base_url,
                model=model,
                auth_mode=auth_mode,
                ready_models=ready_models,
                context_tokens=context_tokens,
                raise_context=raise_context,
                paid_api=wanted in paid,
            )
        except client_configs.ClientConfigError as exc:
            raise HTTPException(422, str(exc))

    @app.put("/gateway/aliases")
    async def put_gateway_aliases(request: Request):
        """Replace the alias configuration. A target that is a paid
        frontier API ("api:<name>") is refused unless its alias sets
        allow_paid: true - the gateway never sends a request to a paid API
        any other way."""
        return await _save_aliases(request, gateway.save_config)

    @app.patch("/gateway/aliases")
    async def patch_gateway_aliases(request: Request):
        """Change only what is named: {"aliases": {"coder": {...}, "old": null}}
        writes one alias and takes another away, and keeps all others, those
        that somebody else saved a moment ago as well."""
        return await _save_aliases(request, gateway.change_config)

    async def _save_aliases(request: Request, save):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "Request body is not valid JSON.")
        # One name, one meaning: an autowake alias (Phase 117) and a plain
        # alias may not share a name.
        if isinstance(body, dict) and isinstance(body.get("aliases"), dict):
            clash = sorted({name for name, spec in body["aliases"].items()
                            if spec is not None} & {
                row["name"] for row in db.list_autowake_aliases()})
            if clash:
                raise HTTPException(
                    422, f"{', '.join(clash)}: already an autowake alias "
                         f"(DELETE /gateway/autowake-aliases/<name> first)")
        try:
            saved = save(body)
        except AliasConfigError as exc:
            raise HTTPException(422, str(exc))
        paid = sorted(name for name, alias in saved["aliases"].items()
                      if alias["allow_paid"])
        db.record_audit(
            current_principal(), "gateway_aliases",
            f"{len(saved['aliases'])} alias(es): "
            f"{', '.join(sorted(saved['aliases'])) or 'none'}"
            + (f"; paid API allowed for: {', '.join(paid)}" if paid else ""))
        return saved

    async def _lora_route(action: str, instance_id: str, req: LoraRequest):
        if instance_id not in orchestrator.connections:
            raise HTTPException(404, orchestrator.no_connection(instance_id))
        try:
            result = await gateway.lora(
                action, instance_id, name=req.lora_name, path=req.lora_path,
                port=req.port)
        except RouteError as err:
            db.record_audit(
                current_principal(), f"lora_{action}_refused",
                f"{instance_id}: {req.lora_name!r}: {err.message[:200]}")
            raise _gateway_http_error(err)
        db.record_audit(
            current_principal(), f"lora_{action}",
            f"{instance_id}:{result['port']} {result['lora_name']}"
            + (f" from {result['lora_path']}" if action == "load" else ""))
        if action == "unload":
            # The subagent engine remembers adapters it found loaded; this
            # one is not any more.
            engine.loaded_adapters.discard(
                (f"{instance_id}:{result['port']}", result["lora_name"]))
        return result

    @app.post("/instances/{instance_id}/loras/load")
    async def load_lora(instance_id: str, req: LoraRequest):
        """Load a LoRA adapter on a running vllm-serve or sglang-serve
        server. lora_path is a path ON THE INSTANCE and must be inside
        /data/outputs/ or /data/models/. Once loaded, the adapter is a
        model name: ask the /v1 gateway for it by lora_name."""
        if not req.lora_path:
            raise HTTPException(422, "lora_path is required")
        return await _lora_route("load", instance_id, req)

    @app.post("/instances/{instance_id}/loras/unload")
    async def unload_lora(instance_id: str, req: LoraRequest):
        """Unload a LoRA adapter by name."""
        return await _lora_route("unload", instance_id, req)

    # -- file bridge (upload/download over the managed SSH connection) -------------

    @app.post("/downloads/token")
    async def mint_download_token():
        """Mint a single-use, short-lived nonce for the two browser
        download links (file download and folder archive). Minting itself
        requires the normal auth - this route is NOT exempt - and the
        nonce then stands in for the token on exactly one GET, so the
        long-lived secret never appears in a query string or the access
        log. When no token is enforced the nonce is minted but never
        checked, which keeps the dashboard on a single code path."""
        return {"nonce": nonces.mint(current_principal()),
                "expires_in_seconds": nonces.ttl_seconds}

    # -- api principals (Phase 79) -------------------------------------------------

    def _require_credential_authority(target_role: str) -> None:
        """Who may mint/revoke which credentials (Phase 80).

        The route itself is admin-only (ROUTE_ROLES), so anyone here
        holds admin. One rule remains ABOVE that: only the owner token
        touches ADMIN credentials. An admin principal minting another
        admin would let a leaked admin token escalate laterally forever;
        the .env token stays the sole authority over its own tier."""
        if not settings.api_token:
            raise HTTPException(
                409, "API auth is not enabled (no MANIFOLD_API_TOKEN "
                     "configured), so there is nothing for a principal "
                     "to authenticate against.")
        if target_role == "admin" and current_principal() != "owner":
            raise HTTPException(
                403, "Only the owner token (the MANIFOLD_API_TOKEN in "
                     ".env) may mint or revoke admin credentials.")

    @app.post("/principals", status_code=201)
    async def create_principal(req: PrincipalRequest):
        """Mint a named token with a role. The value is in THIS response
        and nowhere else - the database keeps only its hash. Name it
        after the caller it is for (an agent, a coworker's laptop, a
        script), because the name is what every launch, task, and audit
        row will carry."""
        role = req.role.strip().lower()
        if role not in ROLES:
            raise HTTPException(
                422, f"Unknown role '{req.role}'. Roles: "
                     f"{', '.join(ROLES)} (viewer observes, operator "
                     f"works, admin governs).")
        _require_credential_authority(role)
        name = req.name.strip().lower()
        if not valid_principal_name(name):
            raise HTTPException(
                422, "Principal names are 2-32 chars of [a-z0-9-], and "
                     "the built-in actor names (owner, backend, autopilot, "
                     "api, anonymous) are reserved.")
        if db.principal_by_name(name) is not None:
            raise HTTPException(
                409, f"A principal named '{name}' already exists "
                     f"(revoked names are kept for attribution history; "
                     f"pick a new name).")
        ceiling = req.max_hourly_spend_usd
        # `not (ceiling > 0)` rather than `ceiling <= 0`: NaN fails every
        # comparison, so it must be the ACCEPTING test that it fails.
        if ceiling is not None and not (math.isfinite(ceiling) and ceiling > 0):
            raise HTTPException(
                422, "max_hourly_spend_usd must be a positive number of "
                     "dollars per hour, or omitted for no ceiling.")
        token = secrets.token_urlsafe(32)
        db.create_principal(name=name, token_hash=hash_token(token),
                            created_by=current_principal(), role=role,
                            max_hourly_spend_usd=ceiling)
        db.record_audit(
            current_principal(), "principal_created",
            f"{name} ({role})"
            + (f" ceiling ${ceiling:.2f}/hr" if ceiling else ""))
        return {"name": name, "role": role, "token": token,
                "max_hourly_spend_usd": ceiling,
                "note": "Shown once. Store it now; only its hash is kept."}

    @app.get("/principals")
    async def list_principals():
        """Names and liveness only - never token values, never hashes."""
        return {"principals": db.list_principals(),
                "auth_enabled": bool(settings.api_token)}

    @app.get("/policy")
    async def get_policy():
        """The launch policy as ENFORCED right now: which file, which
        rules, per role. Read-only by design - the policy changes by
        editing policy.yaml and restarting, so the change is a reviewed
        commit, not a click."""
        from .policy import describe
        return describe(policy)

    @app.delete("/principals/{name}")
    async def revoke_principal(name: str):
        row = db.principal_by_name(name)
        if row is None:
            raise HTTPException(404, f"No principal named '{name}'.")
        _require_credential_authority(row.get("role") or "operator")
        if row["revoked_at"]:
            raise HTTPException(409, f"'{name}' is already revoked.")
        db.revoke_principal(name)
        db.record_audit(current_principal(), "principal_revoked", name)
        return {"revoked": name}

    ALLOWED_FILE_ROOTS = ("/lambda/nfs/", "/workspace/ephemeral/")

    def _resolve_remote_path(instance_id: str, path: str) -> str:
        """Resolve a user/agent-supplied path to a safe absolute remote path.

        Relative paths land on the instance's persistent filesystem. The
        result must stay under the same sanctioned roots templates may
        mount — no traversal out of them."""
        if not path.startswith("/"):
            filesystem = db.filesystem_of(instance_id)
            if not filesystem:
                raise HTTPException(
                    409,
                    f"No filesystem recorded for {instance_id}; use an "
                    f"absolute path under /lambda/nfs/ or /workspace/ephemeral/.",
                )
            path = f"/lambda/nfs/{filesystem}/{path}"
        resolved = posixpath.normpath(path)
        if not any(resolved.startswith(root) for root in ALLOWED_FILE_ROOTS):
            raise HTTPException(
                400,
                f"Path must stay under {' or '.join(ALLOWED_FILE_ROOTS)} "
                f"(got {resolved!r}).",
            )
        return resolved

    def _connected(instance_id: str):
        conn = orchestrator.connections.get(instance_id)
        if conn is None or conn.ssh_connection() is None:
            raise HTTPException(
                409,
                f"No connected instance {instance_id}. Files move over the "
                f"managed SSH connection, so the instance must be running "
                f"and connected.",
            )
        return conn

    async def _upload_target(
            instance_id: str, path: str,
            refusal: str = ("Nothing was uploaded and nothing was lost: the "
                            "file is still on your machine.")):
        """(connection, absolute path) of a file that may be written there."""
        conn = _connected(instance_id)
        remote = _resolve_remote_path(instance_id, path)
        # The third write site under /lambda/nfs/<name>, guarded like the
        # other two. An upload creates the folders on its way, so without
        # this it CREATES the mount point on the boot disk: the bytes die
        # with the instance while the audit row below records a durable
        # location, and the volume can never be mounted on that box again.
        await orchestrator.assert_mounted_path(instance_id, remote,
                                               refusal=refusal)
        return conn, remote

    @contextmanager
    def _upload_errors(what: str = "upload"):
        try:
            yield
        except (uploads.UploadRefused, folder_download.CannotPack) as exc:
            raise HTTPException(exc.status, exc.message)
        except ConnectionError as exc:
            raise HTTPException(409, str(exc))
        except Exception as exc:
            raise HTTPException(
                502, f"{what} failed: {str(exc) or type(exc).__name__}")

    def _uploaded(instance_id: str, name: str, result: dict) -> None:
        dispatcher.touch_activity(instance_id)
        db.record_audit(
            current_principal(), "file_upload",
            f"{name} -> {instance_id}:{result['path']} ({result['bytes']} bytes)",
        )

    def _made_ours(instance_id: str):
        """For uploads.receive: who may write into a folder was changed."""
        return lambda folder: db.record_audit(
            current_principal(), "folder_made_writable",
            f"{instance_id}:{folder} was made the login user's, for an "
            f"upload")

    @app.post("/instances/{instance_id}/files/upload")
    async def upload_file(instance_id: str, file: UploadFile,
                          dest: str = Form("inbox/")):
        """Upload a local file to the instance in one form. `dest` ending in
        '/' is a directory (keeps the original filename); relative paths
        land on the persistent filesystem, and are REFUSED when that path is
        not a mounted filesystem right now.

        The form is collected on this machine before any of it is sent on,
        so a large file is better sent with PUT."""
        name = file.filename or "upload.bin"
        conn, remote = await _upload_target(
            instance_id, dest + name if dest.endswith("/") else dest)

        async def chunks():
            while chunk := await file.read(1024 * 1024):
                yield chunk

        with _upload_errors():
            result = await uploads.receive(
                conn, remote, chunks(), on_made_ours=_made_ours(instance_id))
        _uploaded(instance_id, name, result)
        return {"path": result["path"], "bytes": result["bytes"]}

    @app.get("/instances/{instance_id}/files/upload")
    async def upload_arrived(instance_id: str, path: str, total: ByteCount,
                             checksums: bool = False):
        """How much of a file of `total` bytes has arrived, which is where
        an upload goes on. Refuses what the upload itself would refuse,
        before anything is sent. `checksums` adds the SHA-256 of what is
        there, for a sender that wants to know whether it is its own file."""
        conn, remote = await _upload_target(instance_id, path)
        with _upload_errors():
            return await uploads.arrived(conn, remote, total,
                                         checksums=checksums)

    @app.put("/instances/{instance_id}/files/upload")
    async def upload_bytes(instance_id: str, request: Request, path: str,
                           total: ByteCount, offset: ByteCount = 0,
                           sha256: Annotated[str | None, Query(
                               pattern="^[0-9a-f]{64}$")] = None,
                           unpack: bool = False):
        """The bytes of a file as the request's body, from `offset` on. They
        are written to the instance as they come in. The file is
        `<path>.part` there until the last of its `total` bytes is written.
        Whatever breaks off goes on from what GET answers. `sha256`, of the
        whole file, is compared on the instance before the file gets its
        name.

        `unpack`: the file is a tar archive of a folder. It is unpacked into
        the folder that `path` lies in, and removed."""
        conn, remote = await _upload_target(instance_id, path)
        with _upload_errors():
            result = await uploads.receive(
                conn, remote, request.stream(), offset=offset, total=total,
                sha256=sha256, unpack=unpack,
                on_write=lambda: dispatcher.touch_activity(instance_id),
                on_made_ours=_made_ours(instance_id))
        if result["complete"]:
            _uploaded(instance_id, result["path"].rsplit("/", 1)[-1], result)
        return result

    @app.delete("/instances/{instance_id}/files/upload")
    async def upload_discard(instance_id: str, path: str):
        """Remove what has arrived of an upload that nobody goes on with
        (`<path>.part`). A file that is complete is not touched."""
        conn, remote = await _upload_target(instance_id, path)
        with _upload_errors():
            return {"path": remote,
                    "removed": await uploads.discard(conn, remote)}

    @app.get("/instances/{instance_id}/files/download")
    async def download_file(instance_id: str, path: str,
                            offset: DbInt = 0, max_bytes: OptionalDbInt = None,
                            sha256: str | None = None, check: bool = False):
        """Stream a file down from the instance over SFTP.

        `offset`/`max_bytes` serve a byte range, and X-File-Size always
        carries the full remote size, so a client can go on after a break.
        `sha256` is of the `offset` bytes the client has. They are compared
        on the instance first, and 412 says that its file begins with others
        (Phase 165): the same place can hold another file by now. With
        max_bytes=0 that is all that is done, which is how the MCP
        download_file tool makes sure of a file that has come. `check` only
        says whether the file can be had, as for a folder.
        """
        conn = _connected(instance_id)
        remote = _resolve_remote_path(instance_id, path)

        try:
            total = await conn.sftp_size(remote, or_root=True)
        except FileNotFoundError:
            raise HTTPException(404, f"{remote} not found on the instance")
        except ConnectionError as exc:
            raise HTTPException(409, str(exc))
        except Exception as exc:
            raise HTTPException(502, f"download failed: {exc}")
        if offset < 0 or offset > total:
            raise HTTPException(
                416,
                f"offset {offset} is outside the file (size {total}); the "
                f"remote file may have changed since the last chunk",
            )
        if sha256 is not None:
            with _upload_errors("download"):
                there = await uploads.sha256_there(conn, remote, offset)
            if there != sha256:
                raise HTTPException(
                    412, f"the first {offset} bytes of {remote} are not the "
                         f"ones that arrived; the file is another one now")

        # Pull the first chunk BEFORE responding, so missing files are a
        # real 404 instead of a broken 200 stream.
        if check:
            max_bytes = 0
        length = total - offset if max_bytes is None \
            else max(0, min(max_bytes, total - offset))
        gen = conn.sftp_read(remote, offset=offset, max_bytes=length, or_root=True)
        first = b""
        try:
            first = await gen.__anext__()
        except StopAsyncIteration:
            pass                     # empty file: valid, zero-byte download
        except FileNotFoundError:
            raise HTTPException(404, f"{remote} not found on the instance")
        except ConnectionError as exc:
            raise HTTPException(409, str(exc))
        except Exception as exc:
            raise HTTPException(502, f"download failed: {exc}")

        if check:
            return {"path": remote, "size_bytes": total}
        dispatcher.touch_activity(instance_id)
        if max_bytes != 0:               # 0: only the comparison was asked for
            db.record_audit(current_principal(), "file_download",
                            f"{instance_id}:{remote}")

        async def stream():
            async with contextlib.aclosing(gen):
                if first:
                    yield first
                async for chunk in gen:
                    # Its machine is in use for as long as a file comes, and
                    # that can be longer than the idle limit.
                    dispatcher.touch_activity(instance_id)
                    yield chunk

        headers = {
            "Content-Disposition": _as_attachment(posixpath.basename(remote)),
            # So a browser can show how much is left, and one that got less
            # does not take it for the whole file.
            "Content-Length": str(length),
            "X-File-Size": str(total),
            "X-Offset": str(offset),
        }
        if sha256 is not None:
            headers["X-Offset-SHA256"] = sha256
        return StreamingResponse(
            stream(), media_type="application/octet-stream", headers=headers)

    def _as_attachment(name: str) -> str:
        """A header can carry only Latin letters, and a file's name anything."""
        plain = re.sub(r'[^ -~]|["\\]', "_", name)
        return (f'attachment; filename="{plain}"; '
                f"filename*=utf-8''{quote(name, safe='')}")

    # -- file navigator (sidecar-backed browse/usage/delete + tar.gz archive) -------

    def _sidecar_or_409(instance_id: str):
        sidecar = orchestrator.sidecar_for(instance_id)
        if sidecar is None:
            raise HTTPException(409, orchestrator.no_connection(instance_id))
        return sidecar

    def _sidecar_error_to_http(exc: SidecarError):
        message = str(exc)
        if not isinstance(exc, SidecarRefused):
            return HTTPException(502, message)
        if "not found" in message:
            return HTTPException(404, message)
        if "recursive" in message:
            return HTTPException(409, message)
        return HTTPException(400, message)

    @app.get("/instances/{instance_id}/files/list")
    async def fs_list(instance_id: str, root_name: str = "persistent",
                      path: str = ""):
        """One directory level, read on the machine (local disk speed).

        Under the persistent root the volume's mount is asserted first: an
        instance's `filesystems` list means ATTACHED on GCP, not mounted, so
        without this an unmounted volume lists the empty boot-disk directory
        and answers "zero entries" for a disk that may be full. That is an
        empty list standing in for a failed question, and no caller can tell
        it from the real thing."""
        if root_name == "persistent":
            await orchestrator.assert_mounted_path(
                instance_id, f"{volumes.MOUNT_ROOT}/{path.strip('/')}",
                refusal=("Nothing was listed: an empty answer from that path "
                         "would have said the volume holds nothing, when in "
                         "fact Manifold never looked at it."))
        try:
            return await _sidecar_or_409(instance_id).list_dir(root_name, path)
        except SidecarError as exc:
            raise _sidecar_error_to_http(exc)

    @app.get("/instances/{instance_id}/files/usage")
    async def fs_usage(instance_id: str, root_name: str = "persistent",
                       path: str = ""):
        """Recursive child sizes, heaviest first — the cleanup view.

        Mount asserted for the same reason fs_list asserts it, with a
        sharper edge: this view exists to decide what to DELETE. An
        unmounted volume measures the empty boot-disk directory and reports
        a volume with nothing worth keeping in it."""
        if root_name == "persistent":
            await orchestrator.assert_mounted_path(
                instance_id, f"{volumes.MOUNT_ROOT}/{path.strip('/')}",
                refusal=("Nothing was measured: sizes from that path would "
                         "have described the boot disk, not the volume, and "
                         "this is the view people delete from."))
        try:
            return await _sidecar_or_409(instance_id).usage(root_name, path)
        except SidecarError as exc:
            raise _sidecar_error_to_http(exc)

    @app.delete("/instances/{instance_id}/files")
    async def fs_delete(instance_id: str, root_name: str, path: str,
                        recursive: bool = False):
        """Delete a file or directory on the instance. Destructive and
        audited; directories require recursive=true (the UI confirms).

        The mount assertion matters most here, because this route both
        destroys and reports success. Against an unmounted volume it would
        delete whatever the boot disk happens to hold at that path and
        answer as though the volume had been cleaned - so somebody freeing
        space would free none, be told it worked, and find the volume just
        as full next time. Refusing is the only honest answer available."""
        if root_name == "persistent":
            await orchestrator.assert_mounted_path(
                instance_id, f"{volumes.MOUNT_ROOT}/{path.strip('/')}",
                refusal=("Nothing was deleted: that path is not the volume "
                         "right now, so the delete would have hit the boot "
                         "disk and reported the volume cleaned."))
        try:
            result = await _sidecar_or_409(instance_id).delete_path(
                root_name, path, recursive
            )
        except SidecarError as exc:
            raise _sidecar_error_to_http(exc)
        dispatcher.touch_activity(instance_id)
        db.record_audit(
            current_principal(), "file_delete",
            f"{instance_id} {root_name}:{path}"
            + (" (recursive)" if recursive else ""),
        )
        return result

    @app.get("/instances/{instance_id}/files/archive")
    async def fs_archive(instance_id: str, path: str, check: bool = False):
        """Download a whole directory as one .tar.gz. tar runs ON the instance
        (compression where bandwidth is cheap) and what it writes is sent on
        as it comes. With `check`, only say whether it can be had: a refusal
        of the download itself would take the place of the page.

        Mount asserted because of what this archive is FOR: people take one
        before terminating a box. Against an unmounted volume it would tar
        the empty boot-disk directory and hand back a valid, well-formed,
        empty archive of the data they were trying to save - and they would
        have no way to tell until they needed it."""
        conn = _connected(instance_id)
        remote = _resolve_remote_path(instance_id, path)
        await _assert_archivable(instance_id, remote)
        name = posixpath.basename(remote)
        if not name:
            raise HTTPException(400, "cannot archive a filesystem root")
        with _upload_errors("download"):
            as_root = await folder_download.look(conn, remote)
        if check:
            return {"path": remote}
        db.record_audit(current_principal(), "file_archive", f"{instance_id}:{remote}")
        return _packed(instance_id, conn, remote, name, as_root=as_root)

    @app.get("/instances/{instance_id}/files/tree")
    async def fs_tree(instance_id: str, path: str, check: bool = False):
        """Every file below a folder, with its size and time, so that a download
        can ask for what it lacks. `kind` is "file" when it is no folder, also
        when nothing is there: the download of a file says that. With `check`
        only the kind: a large folder takes a minute or more."""
        conn = _connected(instance_id)
        remote = _resolve_remote_path(instance_id, path)
        with _upload_errors("download"):
            if not await conn.sftp_is_folder(remote):
                return {"path": remote, "kind": "file"}
        if check:
            return {"path": remote, "kind": "folder"}
        await _assert_archivable(instance_id, remote)
        [(root_name, below)] = [
            (name, remote[len(root):])
            for name, root in (("persistent", "/lambda/nfs/"),
                               ("ephemeral", "/workspace/ephemeral/"))
            if remote.startswith(root)]
        try:
            said = await _sidecar_or_409(instance_id).files_below(root_name, below)
        except SidecarRefused as exc:
            raise HTTPException(422, f"{remote} cannot be downloaded: {exc}")
        except SidecarError as exc:
            raise _sidecar_error_to_http(exc)
        return {"path": remote, "kind": "folder", **said}

    @app.post("/instances/{instance_id}/files/archive")
    async def fs_archive_some(instance_id: str, body: SomeFilesBody):
        """Some files of a folder as one .tar.gz, by their names in it."""
        conn = _connected(instance_id)
        remote = _resolve_remote_path(instance_id, body.path)
        for name in body.names:
            if (posixpath.normpath(name) != name or "\0" in name
                    or name.startswith(("/", "../")) or name in (".", "..")):
                raise HTTPException(400, f"{name!r} is not the name of a file in "
                                         f"{remote}")
        await _assert_archivable(instance_id, remote)
        db.record_audit(current_principal(), "file_archive",
                        f"{instance_id}:{remote} ({len(body.names)} files)")
        return _packed(instance_id, conn, remote, posixpath.basename(remote),
                       body.names)

    async def _assert_archivable(instance_id: str, remote: str) -> None:
        await orchestrator.assert_mounted_path(
            instance_id, remote,
            refusal=("Nothing was archived: that path is not the volume "
                     "right now, so the archive would have held the boot "
                     "disk's contents under the volume's name."))

    def _packed(instance_id: str, conn, remote: str, name: str,
                names: list[str] | None = None, as_root: bool = False):
        """The answer that carries an archive while tar makes it."""
        dispatcher.touch_activity(instance_id)

        def tell(title: str, body: str) -> None:
            db.note("backend", "file_archive_incomplete",
                    f"{instance_id}:{remote}: {body}")
            if names is None:       # else who asked compares, and asks again
                notifier.notify("data_transferred", title, body, ref=instance_id)

        async def stream():
            packed = folder_download.pack(conn, remote, lambda said: tell(
                f"{name}.tar.gz: files changed while they were packed",
                f"What came of these may be a mix of old and new: {said}"),
                names, as_root=as_root)
            try:
                async with contextlib.aclosing(packed):
                    async for block in packed:
                        dispatcher.touch_activity(instance_id)
                        yield block
            except (ConnectionError, folder_download.CannotPack) as exc:
                tell(f"The download of {name}.tar.gz broke off",
                     f"What arrived is not complete: {exc}")
                raise

        return StreamingResponse(
            stream(),
            media_type="application/gzip",
            headers={
                "Content-Disposition": _as_attachment(f"{name}.tar.gz")
            },
        )

    @app.get("/instances/{instance_id}/files/recent")
    async def instance_recent_files(instance_id: str, hours: FiniteFloat = 24,
                                    limit: RowCount = 50):
        """Recently changed files on the instance (ephemeral + persistent),
        read on the machine — the 'what is my job producing?' view."""
        try:
            return await _sidecar_or_409(instance_id).recent_files(
                hours=hours, limit=limit)
        except SidecarError as exc:
            raise _sidecar_error_to_http(exc)

    @app.websocket("/instances/{instance_id}/metrics/stream")
    async def instance_metrics_stream(ws: WebSocket, instance_id: str):
        """Relay: the machine (over SSH) -> this WS -> browser chart."""
        await ws.accept()
        sidecar = orchestrator.sidecar_for(instance_id)
        if sidecar is None:
            await ws.send_json({"error": orchestrator.no_connection(instance_id)})
            await ws.close()
            return
        try:
            async for payload in sidecar.metrics_stream():
                await ws.send_json(payload)
        except WebSocketDisconnect:
            pass
        except SidecarError:
            # The program gives no answer there: nvidia-smi alone, in the same
            # payload shape.
            try:
                while True:
                    payload = await orchestrator.gpu_metrics_via_ssh(
                        instance_id)
                    if payload is None:
                        break
                    await ws.send_json(payload)
                    await asyncio.sleep(3.0)
            except (WebSocketDisconnect, RuntimeError):
                pass
        finally:
            try:
                await ws.close()
            except RuntimeError:
                pass  # already closed by the client

    # -- job templates --------------------------------------------------------------

    def template_text(name: str) -> str | None:
        """The file of a template, or None."""
        path = (custom_dir if name in custom_names else bundled_dir) / f"{name}.yaml"
        return path.read_text(encoding="utf-8") if path.exists() else None

    @app.get("/templates")
    async def list_templates():
        """Valid templates with parameter schemas, plus load errors so a
        broken YAML file is visible instead of silently missing. Custom
        (user-authored) templates carry their raw YAML for editing.

        Favorites first (Phase 107): the picker passed twenty entries, so
        favorited names lead the list in the user's stored order, each
        flagged. The ORDER is decided here, once, so the dashboard select,
        the MCP list_templates tool, and anything else that renders
        templates agree without re-implementing the sort."""
        favorites = list(prefs.get().templates.favorites)
        out = []
        for t in templates.values():
            entry = t.to_api()
            entry["custom"] = t.name in custom_names
            entry["favorite"] = t.name in favorites
            if entry["custom"]:
                entry["yaml"] = template_text(t.name) or ""
            out.append(entry)
        out.sort(key=lambda e: (0, favorites.index(e["name"]))
                 if e["favorite"] else (1, 0))
        return {"templates": out, "errors": template_errors,
                # Where copy_results of a job puts what it wrote, and how much.
                "results": {"folder": settings.tasks.results_dir,
                            "max_gb": settings.tasks.results_max_gb,
                            "max_minutes": settings.tasks.results_max_minutes}}

    @app.post("/templates/custom", status_code=201)
    async def save_custom_template(req: CustomTemplateRequest):
        """Create or update a user template from raw YAML.

        Validated by the SAME loader as bundled templates - the mount jail
        (only /workspace/ephemeral and {persistent}), the parameter schema,
        and the port rules all apply. A custom template gets no powers a
        bundled one lacks; it is a recipe, not an escape hatch. Live
        immediately: the shared dict is reloaded in place, no restart."""
        try:
            template = save_custom_template_text(
                req.yaml, author_role=current_role())
        except Exception as exc:
            raise HTTPException(422, f"template rejected: {exc}")
        db.record_audit(
            current_principal(), "template_saved",
            f"custom template '{template.name}' "
            f"({'overrides bundled' if (bundled_dir / (template.name + '.yaml')).exists() else 'new'})",
        )
        entry = templates[template.name].to_api()
        entry["custom"] = True
        return {"template": entry}

    @app.delete("/templates/custom/{name}")
    async def delete_custom_template(name: str):
        """Remove a user template. Bundled templates cannot be deleted; if
        this one was shadowing a bundled template, the bundled version comes
        back on the reload."""
        if name not in custom_names:
            raise HTTPException(
                404 if name not in templates else 400,
                f"'{name}' is not a custom template"
                + (" (bundled templates cannot be deleted)"
                   if name in templates else ""),
            )
        (custom_dir / f"{name}.yaml").unlink(missing_ok=True)
        reload_templates()
        db.record_audit(current_principal(), "template_deleted", f"custom template '{name}'")
        return {"deleted": name, "restored_bundled": name in templates}

    @app.post("/templates/{name}/copy")
    async def copy_template(name: str, req: TemplateCopyRequest):
        """The YAML of a template under a free name, for somebody who wants to change
        it: what was filled in stands there as the defaults. Nothing is saved;
        POST /templates/custom does that."""
        template = templates.get(name)
        if template is None:
            raise HTTPException(404, f"Unknown template '{name}'")
        try:
            own, text = own_copy(template, template_text(name), templates, bundled_names,
                                 req.parameters, req.with_token)
            text = with_changes(text, req.changes)
        except TemplateError as exc:
            raise HTTPException(422, f"No copy was made: {exc}")
        return {"name": own, "yaml": text}

    # The filesystem that the preview of a job names in its paths. The form
    # asks for a preview after every pause in typing, so Lambda is asked once a
    # minute at most, and a silent Lambda does not hold the preview up.
    preview_filesystem = {"name": "<filesystem>", "ask_after": 0.0}

    async def filesystem_for_preview() -> str:
        if (not mock and isinstance(lambda_client, SwappableLambdaClient)
                and time.monotonic() >= preview_filesystem["ask_after"]):
            preview_filesystem["ask_after"] = time.monotonic() + 60
            try:
                async with asyncio.timeout(3):
                    found = await lambda_client.list_filesystems()
                preview_filesystem["name"] = (
                    found[0].name if found else "<filesystem>")
            except Exception:   # noqa: BLE001 - the name before, or none
                pass
        return preview_filesystem["name"]

    @app.post("/templates/{name}/render")
    async def render_template_route(name: str, parameters: dict):
        template = templates.get(name)
        if template is None:
            raise HTTPException(404, f"Unknown template '{name}'")
        try:
            from .dispatcher import coerce_parameters
            from .templates import render_template
            coerced = coerce_parameters(template, parameters)
            return render_template(template, coerced,
                                   await filesystem_for_preview())
        except ParameterError as exc:
            raise HTTPException(400, str(exc))
        except Exception as exc:
            raise HTTPException(500, f"Render failed: {exc}")

    # -- tasks ------------------------------------------------------------------------

    @app.post("/job-files", status_code=201)
    async def keep_job_file(request: Request, total: ByteCount):
        """Keep a file of `total` bytes, the body of this request, for a job
        that is queued next: its `id` goes into `files` of POST /tasks. It is
        deleted when that job is over, and after a day when none took it."""
        try:
            return await job_files.keep(request.stream(), total)
        except NotComplete as exc:
            raise HTTPException(400, f"Nothing was kept: {exc}.")
        except OSError as exc:
            if not disk_is_full(exc):
                raise
            raise HTTPException(
                507, f"The computer that Manifold runs on has no room to keep the "
                     f"file until its job starts: {exc.strerror}.")

    def _files_of(req: TaskRequest) -> list[dict]:
        """What comes with this job, as its row says it."""
        files = []
        for asked in req.files:
            try:
                path = folder_place(asked.path) if asked.folder else place(asked.path)
            except ValueError as exc:
                raise HTTPException(
                    422, f"Nothing was queued: the file for {asked.path!r} has no "
                         f"place on the filesystem: {exc}.")
            kept = job_files.facts(asked.id)
            if kept is None:
                raise HTTPException(
                    409, f"Nothing was queued: the file for {path} is not kept here "
                         f"(any more). It waits for its job for a day. Send it again.")
            files.append({**kept, "path": path, **({"folder": True} if asked.folder else {})})
        twice = [path for path, n in Counter(file["path"] for file in files).items() if n > 1]
        if twice:
            raise HTTPException(
                422, f"Nothing was queued: two of its files are for {twice[0]}.")
        if files and req.target_instance_id and not db.filesystem_of(req.target_instance_id):
            raise HTTPException(
                409, f"Nothing was queued: files came with this job, and "
                     f"{db.machine_name(req.target_instance_id)} was launched without "
                     f"a filesystem to put them on.")
        return files

    @app.post("/tasks", status_code=202)
    async def enqueue_task(req: TaskRequest):
        # Refused before anything reads it: the run capsule could not be
        # hashed or stored, and the request would die halfway (a 500).
        if not storable(req.model_dump()):
            raise HTTPException(422, UNSTORABLE_TEXT)
        template = templates.get(req.template)
        if template is None:
            raise HTTPException(
                404,
                f"Unknown template '{req.template}'. "
                f"Available: {', '.join(sorted(templates)) or '(none)'}",
            )
        # What only the other kind of job reads was dropped: a job sent with
        # a gpu_type ran on whatever machine was free (Phase 193).
        for_a_new_machine = [name for name in ("gpu_type", "region", "filesystem", "provider")
                             if getattr(req, name)]
        if for_a_new_machine and not req.auto_manage:
            raise HTTPException(
                422, f"Nothing was queued: {', '.join(for_a_new_machine)} only "
                     f"counts with auto_manage: true, which launches a machine "
                     f"for this job. Without it the job runs on a machine that "
                     f"is already connected; target_instance_id names one.")
        if req.target_instance_id and req.auto_manage:
            raise HTTPException(
                422, "Nothing was queued: a job with auto_manage: true gets a "
                     "machine of its own, so target_instance_id cannot count. "
                     "Leave one of them out.")
        # Validate NOW so a bad request fails at enqueue, not minutes later
        # on the instance. The dispatcher re-validates before running.
        try:
            if not req.auto_manage:
                req.parameters = serving.with_port_to_ask(
                    template, req.parameters, templates, db, req.target_instance_id)
            parameters = coerce_parameters(template, req.parameters)
        except ParameterError as exc:
            raise HTTPException(422, str(exc))
        if req.stop_server and not (
                req.target_instance_id and gpu_memory_needed(template, parameters)):
            raise HTTPException(
                422, "Nothing was queued: stop_server only counts for a job that "
                     "needs GPU memory of its own (a training, a merge) on the "
                     "machine that target_instance_id names.")
        if req.copy_results and template.role == "server":
            raise HTTPException(
                422, f"Nothing was queued: {req.template} runs until it is stopped, so "
                     f"there is no end at which copy_results could copy what it wrote.")
        # --trust-remote-code is policy-gated (Phase 115); a refusal is a
        # 403 from the orchestrator, audited, before anything is queued.
        orchestrator.guard_remote_code(
            template_name=req.template, parameters=parameters,
            created_by=current_principal())
        # A network: mesh template queued on its own runs on ONE machine
        # (Phase 118); across nodes only as a cluster group, whose mesh
        # parameters Manifold fills in. Refused (422, audited) otherwise.
        orchestrator.guard_mesh_task(
            template=template, parameters=parameters,
            target_instance_id=req.target_instance_id, group=None,
            created_by=current_principal())
        if req.target_instance_id and not req.auto_manage:
            orchestrator.guard_job_target(
                req.target_instance_id, template, parameters)
            # A loopback port already held on the target box (a running
            # template server or a registered endpoint) is refused NOW,
            # not discovered as a bind error after a multi-GB image pull.
            collisions = serving.port_collisions(
                template, parameters, templates, db, req.target_instance_id)
            if collisions:
                raise HTTPException(409, "; ".join(collisions))
        provider = None
        if req.auto_manage:
            try:
                provider = orchestrator.resolve_provider(req.provider, req.gpu_type)
            except LaunchRejected as exc:
                raise HTTPException(exc.status_code, exc.detail)
            # Fail fast here; the guarded launch path validates again (and
            # enforces budget/concurrency) when the lifecycle actually fires.
            await _check_own_machine(
                template, parameters, req.provider, req.model_dump(),
                brings=[file.model_dump() for file in req.files], follows=bool(req.depends_on))
        depends_on = _validate_dependencies(req.depends_on)
        for artifact in req.input_artifacts:
            if not isinstance(artifact, dict) or not artifact.get("path"):
                raise HTTPException(422, "each input artifact requires a path")
            digest = artifact.get("sha256")
            if digest is not None and (
                    not isinstance(digest, str) or len(digest) != 64
                    or any(c not in "0123456789abcdefABCDEF" for c in digest)):
                raise HTTPException(422, "input artifact sha256 must be 64 hex characters")

        dependency_graph = []
        for dep_id in depends_on or []:
            dep = queue.get(dep_id)
            dependency_graph.append({
                "task_id": dep_id,
                "capsule_id": dep.get("capsule_id") if dep else None,
                "template": dep.get("template") if dep else None,
                "status_at_submission": dep.get("status") if dep else None,
            })

        launch = (db.find_launch_by_instance(req.target_instance_id)
                  if req.target_instance_id and not req.auto_manage else None)
        files = _files_of(req)
        snapshot = build_capsule_snapshot(
            template=template,
            parameters=parameters,
            filesystem=(req.filesystem if req.auto_manage else
                        db.filesystem_of(req.target_instance_id or "")) or "<filesystem>",
            auto_manage=req.auto_manage,
            gpu_type=(req.gpu_type if req.auto_manage else
                      (launch or {}).get("launched_type")),
            provider=(provider if req.auto_manage else
                      (launch or {}).get("provider")),
            region=(req.region if req.auto_manage else (launch or {}).get("region")),
            target_instance_id=(None if req.auto_manage else req.target_instance_id),
            dependency_graph=dependency_graph,
            created_by=current_principal(),
            code_revision=req.code_revision,
            input_artifacts=req.input_artifacts + as_artifacts(files),
            files=files, copy_results=req.copy_results,
        )

        if req.auto_manage:
            task_id = queue.enqueue(
                template=req.template, parameters=req.parameters,
                auto_manage=True, gpu_type=req.gpu_type, region=req.region,
                filesystem=req.filesystem, depends_on=depends_on,
                created_by=current_principal(), capsule_snapshot=snapshot,
                provider=provider, files=files, copy_results=req.copy_results)
            db.record_audit(
                current_principal(), "task_enqueue_auto",
                f"{task_id} ({req.template}) auto-manage {provider} "
                f"{req.gpu_type}/{req.region}/{req.filesystem}"
                + (f" after {', '.join(depends_on)}" if depends_on else ""))
        else:
            task_id = queue.enqueue(template=req.template,
                                    parameters=req.parameters,
                                    target_instance_id=req.target_instance_id,
                                    depends_on=depends_on,
                                    created_by=current_principal(),
                                    capsule_snapshot=snapshot,
                                    stop_server=req.stop_server, files=files,
                                    copy_results=req.copy_results)
            db.record_audit(
                current_principal(), "task_enqueue",
                f"{task_id} ({req.template})"
                + (f" -> {req.target_instance_id}"
                   if req.target_instance_id else "")
                + (f" after {', '.join(depends_on)}" if depends_on else "")
                + (", may stop a server there" if req.stop_server else ""))
        return {"task": queue.get(task_id), **parser_advice(template, parameters)}

    @app.get("/run-capsules")
    async def list_run_capsules(limit: RowCount = 100, group_id: str | None = None):
        # group_id (Phase 118): only the members of one cluster group, each
        # naming its siblings in its own frozen group block.
        # total: how many there are, of which these are the newest (at most 500).
        return {"capsules": db.list_run_capsules(limit, group_id=group_id),
                "total": db.count_run_capsules(group_id)}

    @app.get("/run-capsules/{capsule_id}")
    async def get_run_capsule(capsule_id: str, log_tail: OptionalDbInt = None):
        """One capsule, verified. Without log_tail the result carries every
        log line (the dashboard panel and the export want that).

        log_tail=N returns only the last N lines and says how many were
        left out (logs_omitted), for a reader that wants the hashes,
        environment and cost of a long run without megabytes of log - an
        agent's tool result, chiefly. The integrity flags are computed on
        the whole stored record BEFORE any line is dropped, and
        result.log_line_count and result.logs_sha256 still describe the
        whole log."""
        if log_tail is not None and log_tail < 0:
            raise HTTPException(422, "log_tail must be 0 or more")
        capsule = db.get_run_capsule(capsule_id)
        if capsule is None:
            raise HTTPException(404, "Run capsule not found")
        # For a person: the record itself holds the id only.
        chosen = (capsule["snapshot"].get("environment") or {}).get("target_instance_id")
        capsule["chosen_machine"] = db.machine_name(chosen) if chosen else None
        result = capsule["result"]
        if log_tail is not None and isinstance(result, dict) \
                and isinstance(result.get("logs"), list):
            logs = result["logs"]
            kept = logs[len(logs) - log_tail:] if log_tail < len(logs) \
                else logs
            capsule["logs_omitted"] = len(logs) - len(kept)
            result["logs"] = kept
        return {"capsule": capsule}

    @app.get("/run-capsules/{capsule_id}/export")
    async def export_run_capsule(capsule_id: str, format: str = "json"):
        capsule = db.get_run_capsule(capsule_id)
        if capsule is None:
            raise HTTPException(404, "Run capsule not found")
        if format == "json":
            import json as json_module
            content = json_module.dumps(capsule, indent=2, sort_keys=True,
                                        ensure_ascii=False) + "\n"
            media_type = "application/json"
            extension = "json"
        elif format in ("md", "markdown"):
            content = capsule_markdown(capsule)
            media_type = "text/markdown"
            extension = "md"
        else:
            raise HTTPException(422, "format must be json or markdown")
        return PlainTextResponse(
            content, media_type=media_type,
            headers={"Content-Disposition":
                     f'attachment; filename="{capsule_id}.{extension}"'},
        )

    @app.post("/run-capsules/{capsule_id}/replay", status_code=202)
    async def replay_run_capsule(capsule_id: str):
        source = db.get_run_capsule(capsule_id)
        if source is None:
            raise HTTPException(404, "Run capsule not found")
        if not source["integrity_verified"] or (
                source["result"] is not None
                and not source["result_integrity_verified"]):
            raise HTTPException(409, "Capsule integrity verification failed")
        snapshot = source["snapshot"]
        group = snapshot.get("group")
        if group:
            # Phase 118: one member of a cluster group is half a program (a
            # head waiting for workers that never come, or a worker joining
            # a head that is not there), on a mesh whose addresses may have
            # changed since. A group runs again as a whole, from its route.
            raise HTTPException(
                409, f"capsule {capsule_id} is rank {group.get('rank')} of "
                     f"cluster group {group.get('group_id')} on cluster "
                     f"{group.get('cluster_id')}, and one member is never "
                     f"replayed on its own. Run the group again with POST "
                     f"/clusters/<id>/serve or POST /clusters/<id>/jobs")
        try:
            template = parse_template(
                snapshot["template"]["spec_yaml"],
                source=f"run capsule {capsule_id}",
            )
            parameters = coerce_parameters(template, snapshot["parameters"])
        except Exception as exc:
            raise HTTPException(409, f"Frozen template cannot be replayed: {exc}")
        orchestrator.guard_remote_code(
            template_name=template.name, parameters=parameters,
            created_by=current_principal())
        orchestrator.guard_mesh_task(
            template=template, parameters=parameters,
            target_instance_id=(snapshot.get("environment") or {}).get(
                "target_instance_id"), group=None,
            created_by=current_principal())

        env = snapshot.get("environment") or {}
        auto_manage = bool(env.get("auto_manage"))
        target = env.get("target_instance_id")
        # A deploy with auto_launch pins its task to the LAUNCH, not to an
        # instance id (Phase 115). That pin is carried into the replay the
        # way an instance pin is: dropping it would turn the replay into a
        # floating job that lands on whatever connected box is free.
        target_launch_id = (None if auto_manage or target
                            else env.get("target_launch_id"))
        pinned_instance = None
        if target and not auto_manage:
            conn = orchestrator.connections.get(target)
            if conn is None or conn.state != ConnectionState.CONNECTED:
                raise HTTPException(
                    409, f"The job ran on one machine, and it can only run there "
                         f"again: {orchestrator.no_connection(target)}")
            pinned_instance = target
        if target_launch_id:
            bound = db.get_launch(target_launch_id)
            if bound is None or bound["status"] not in LIVE_LAUNCH_STATUSES:
                ended = ("no longer exists" if bound is None
                         else f"ended as '{bound['status']}'")
                raise HTTPException(
                    409, f"This run was bound to launch {target_launch_id}, "
                         f"which {ended}. A replay does not move a pinned "
                         f"run to another machine; deploy the model again "
                         f"to serve it on a new one")
            # None while the launch is still coming up.
            pinned_instance = bound.get("lambda_instance_id")
        if pinned_instance:
            # A port the pinned box already serves on is refused now, as
            # POST /tasks does. Queued anyway, the replay would wait
            # behind a server that never exits, with no error.
            collisions = serving.port_collisions(
                template, parameters, templates, db, pinned_instance)
            if collisions:
                raise HTTPException(409, "; ".join(collisions))
        replay_provider = env.get("provider") or "lambda"
        if auto_manage:
            await _check_own_machine(template, parameters, replay_provider, {
                key: env.get(key) for key in ("gpu_type", "region", "filesystem")},
                brings=snapshot.get("files"))

        replay_snapshot = build_capsule_snapshot(
            template=template,
            parameters=parameters,
            filesystem=env.get("filesystem") or "<filesystem>",
            auto_manage=auto_manage,
            gpu_type=env.get("gpu_type"),
            provider=env.get("provider"),
            region=env.get("region"),
            target_instance_id=target,
            # A replay repeats the workload, not the old wait graph. Lineage
            # is carried by parent_capsule_id and survives deleted task rows.
            dependency_graph=[],
            created_by=current_principal(),
            code_revision=snapshot.get("code_revision"),
            input_artifacts=snapshot.get("input_artifacts") or [],
            # The same parameters serve the same model, so a deploy's model
            # provenance block rides along (absent on every other capsule).
            model_source=snapshot.get("model"),
            target_launch_id=target_launch_id,
            files=snapshot.get("files"),
            copy_results=bool(snapshot.get("copy_results")),
        )
        task_id = queue.enqueue(
            template=template.name,
            parameters=parameters,
            # Without an id: they are not kept here any more, and are compared
            # with what is on the filesystem before the job starts.
            files=snapshot.get("files"),
            copy_results=bool(snapshot.get("copy_results")),
            auto_manage=auto_manage,
            gpu_type=env.get("gpu_type"),
            region=env.get("region"),
            filesystem=env.get("filesystem"),
            target_instance_id=target if not auto_manage else None,
            target_launch_id=target_launch_id,
            created_by=current_principal(),
            capsule_snapshot=replay_snapshot,
            parent_capsule_id=capsule_id,
            provider=replay_provider if auto_manage else None,
        )
        db.record_audit(current_principal(), "run_capsule_replay",
                        f"{capsule_id} -> {task_id}")
        return {"task": queue.get(task_id),
                "capsule": db.get_run_capsule_for_task(task_id)}

    def _validate_dependencies(dep_ids: list[str]) -> list[str] | None:
        """Enqueue-time dependency checks, all 422s (fail at submit, not
        minutes later on a GPU). Deps may only reference tasks that already
        exist and can still succeed - which, with immutability, is what
        makes the graph a DAG without any cycle detector: a new task cannot
        be depended on by an older one, because the older one's deps were
        frozen before this task existed."""
        deps: list[str] = []
        for dep_id in dep_ids:
            if dep_id in deps:
                continue   # duplicate: harmless, dedupe silently
            dep = queue.get(dep_id)
            if dep is None:
                raise HTTPException(
                    422, f"depends_on: task '{dep_id}' does not exist")
            if dep["status"] in ("failed", "skipped"):
                raise HTTPException(
                    422,
                    f"depends_on: task {dep_id} ({dep['template']}) already "
                    f"{dep['status']} - this pipeline is dead; enqueueing "
                    f"its tail would only produce another skipped job")
            if dispatcher._is_server(dep):
                raise HTTPException(
                    422,
                    f"depends_on: task {dep_id} runs {dep['template']}, a "
                    f"server that never exits on its own - 'after it "
                    f"succeeds' would mean never. To run a batch job "
                    f"against a live server, target the server's instance: "
                    f"server and batch coexist there by design")
            deps.append(dep_id)
        return deps or None

    async def _provider_types(provider: str) -> dict:
        """{name: CloudInstanceTypeSpec} from one registered provider, with
        an unreadable catalog surfaced as the provider's own sentence."""
        try:
            specs = await orchestrator.providers.get_provider(
                provider).list_instance_types()
        except ProviderUnavailable as exc:
            raise HTTPException(503, str(exc))
        except ProviderError as exc:
            raise HTTPException(502, str(exc))
        return {spec.name: spec for spec in specs}

    async def _check_own_machine(template, parameters: dict, provider: str | None,
                                 where: dict, **what) -> None:
        try:
            await own_machine.check(
                orchestrator, template, parameters, provider=provider,
                gpu_type=where["gpu_type"], region=where["region"],
                filesystem=where["filesystem"], created_by=current_principal(), **what)
        except LaunchRejected as exc:
            raise HTTPException(exc.status_code, exc.detail)

    @app.post("/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str, confirm_owner: str = ""):
        """Cancel any job: queued jobs settle as cancelled; running jobs get
        their container stopped on the instance (including servers like
        vllm-serve, which otherwise never exit); an auto-managed job's
        lifecycle tears down whatever it already launched, guarded."""
        try:
            return await dispatcher.cancel_task(
                task_id, caller=current_principal(), confirm_owner=confirm_owner)
        except LaunchRejected as exc:
            raise HTTPException(exc.status_code, exc.detail)

    @app.get("/tasks")
    async def list_tasks():
        """Tasks, each finished one annotated with its actual runtime and
        cost (wall time at the launch's hourly rate) so the user can check
        the pre-launch estimates against reality as history accumulates."""
        costs = db.task_costs()
        tasks = queue.list()
        by_id = {t["id"]: t for t in tasks}
        names = db.machine_names()
        for t in tasks:
            t["machine"] = names.get(t["instance_id"])
            c = costs.get(t["id"])
            t["runtime_seconds"] = c["runtime_seconds"] if c else None
            t["actual_cost_cents"] = c["actual_cost_cents"] if c else None
            t["deps"] = _resolve_deps(t, by_id)
            _why_it_waits(t)
            t["serves"] = _serves(t)
        return {"tasks": tasks}

    def _why_it_waits(task: dict) -> None:
        task["waiting_reason"] = dispatcher.waiting_reason(task)
        if servers := dispatcher.stop_to_start(task):
            task["stop_to_start"] = servers

    def _serves(task: dict) -> str | None:
        """The name that the model of a server job answers to. None: the job
        is no server, or one without an API to ask."""
        endpoint = serving.task_endpoint(
            task, serving.template_for_task(task, templates, db))
        return endpoint[0] if endpoint else None

    def _resolve_deps(task: dict, by_id: dict | None = None) -> list[dict]:
        """depends_on resolved to live rows, so clients render dependency
        chips without re-joining. A deleted parent reports status 'missing'
        rather than vanishing from the list - the edge existed."""
        out = []
        for dep_id in task.get("depends_on") or []:
            dep = by_id.get(dep_id) if by_id is not None else queue.get(dep_id)
            out.append({
                "id": dep_id,
                "template": dep["template"] if dep else None,
                "status": dep["status"] if dep else "missing",
            })
        return out

    @app.get("/tasks/{task_id}")
    async def get_task(task_id: str):
        task = queue.get(task_id)
        if task is None:
            raise HTTPException(404, f"task {task_id} not found")
        task["machine"] = db.machine_names().get(task["instance_id"])
        task["deps"] = _resolve_deps(task)
        _why_it_waits(task)
        task["serves"] = _serves(task)
        return task

    @app.get("/tasks/{task_id}/logs")
    async def get_task_logs(task_id: str, tail: OptionalRowCount = None,
                            after: DbInt = -1,
                            wait_seconds: FiniteFloat = 0.0):
        """The job's log lines after line number `after`, the newest `tail` of
        them, with where the job stands. `wait_seconds` (at most 300) holds
        the answer until the job has ended or the time is over."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + min(float(wait_seconds), 300.0)
        while True:
            task = queue.get(task_id)
            if task is None:
                raise HTTPException(404, f"task {task_id} not found")
            settled = task["status"] in db.FINISHED_STATUSES
            left = deadline - loop.time()
            if settled or left <= 0:
                break
            await asyncio.sleep(min(1.0, left))
        return {"task_id": task_id, "status": task["status"],
                "exit_code": task.get("exit_code"), "settled": settled,
                "waiting_reason": dispatcher.waiting_reason(task),
                "lines": queue.get_logs(task_id, tail, after)}

    @app.get("/tasks/{task_id}/logs/stream")
    async def stream_task_logs(task_id: str, poll_interval: FiniteFloat = 0.2):
        """Stream task log lines as Server-Sent Events (SSE) as they arrive until completion."""
        import json
        if queue.get(task_id) is None:
            raise HTTPException(404, f"task {task_id} not found")
        poll_interval = stream_poll_seconds(poll_interval)

        async def event_generator():
            sent_seq = -1
            while True:
                lines = queue.get_logs(task_id)
                for line in lines:
                    seq = line.get("seq", 0)
                    if seq > sent_seq:
                        sent_seq = seq
                        yield f"data: {json.dumps(line)}\n\n"
                t = queue.get(task_id)
                if t and t.get("status") in ("succeeded", "failed", "skipped"):
                    lines = queue.get_logs(task_id)
                    for line in lines:
                        seq = line.get("seq", 0)
                        if seq > sent_seq:
                            sent_seq = seq
                            yield f"data: {json.dumps(line)}\n\n"
                    break
                await asyncio.sleep(poll_interval)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.get("/tasks/{task_id}/events")
    async def get_task_events(task_id: str):
        if queue.get(task_id) is None:
            raise HTTPException(404, f"task {task_id} not found")
        return {"task_id": task_id, "events": db.get_task_events(task_id)}

    @app.get("/tasks/{task_id}/events/stream")
    async def stream_task_events(task_id: str, poll_interval: FiniteFloat = 0.2,
                                 max_seconds: FiniteFloat = 3600.0):
        """Stream task lifecycle events as Server-Sent Events (SSE) until the
        task settles (or max_seconds elapses).

        Cursor-based on the event row id, exactly like stream_task_logs on
        seq. The old loop deduped on a non-existent 'event' field keyed by a
        second-precision timestamp, so its key was always "None_<second>": it
        silently dropped every event that shared a second with an earlier one
        (queued/launched/started routinely coincide) and re-fetched the whole
        history each tick. A heartbeat comment keeps a long-quiet training run
        alive; max_seconds caps a stuck 'running' task."""
        import json
        if queue.get(task_id) is None:
            raise HTTPException(404, f"task {task_id} not found")
        poll_interval = stream_poll_seconds(poll_interval)

        async def event_generator():
            last_id = 0
            loop = asyncio.get_event_loop()
            deadline = loop.time() + max_seconds
            last_beat = loop.time()
            heartbeat_interval = 15.0
            while True:
                for ev in db.get_task_events_after(task_id, last_id):
                    last_id = ev["id"]
                    yield f"data: {json.dumps(ev)}\n\n"
                t = queue.get(task_id)
                if t and t.get("status") in ("succeeded", "failed", "skipped"):
                    for ev in db.get_task_events_after(task_id, last_id):
                        last_id = ev["id"]
                        yield f"data: {json.dumps(ev)}\n\n"
                    break
                now = loop.time()
                if now >= deadline:
                    yield ": stream timeout (task still running)\n\n"
                    break
                if now - last_beat >= heartbeat_interval:
                    last_beat = now
                    yield ": keep-alive\n\n"
                await asyncio.sleep(poll_interval)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/subagents/dispatch")
    async def dispatch_local_subagent_route(req: DispatchRequest):
        # format_tool_call(prompt, role="coding", tools=None): pass tools and
        # role by keyword so tools never lands in the role slot (which raised
        # ValueError on every call before).
        try:
            payload = engine.format_tool_call(req.prompt, role=req.role,
                                              tools=req.tools)
        except ValueError as exc:
            raise HTTPException(422, str(exc))     # bad role, etc.
        # Map engine failures to clean statuses instead of a raw 500: nothing
        # serving the model -> 503; the model was reached but errored (bad
        # status, transport, or a failed SSH forward) -> 502.
        try:
            if req.lora_name:
                return await engine.dispatch(req.model, payload,
                                             lora_name=req.lora_name)
            return await engine.dispatch(req.model, payload)
        except NoHealthyEndpoint as exc:
            raise HTTPException(503, str(exc))
        except SubagentDispatchError as exc:
            raise HTTPException(502, str(exc))

    @app.get("/subagents/models")
    async def get_subagent_models():
        return {"models": (await engine.status())["models"]}

    @app.get("/subagents/swarm/status")
    async def get_swarm_status():
        snapshot = await engine.status()
        active = snapshot["healthy"]
        active_harness = db.count_active_harness_subagents()
        gw_load: list[dict] | None = []
        try:
            for ep, load in await gateway.load_of_each():
                gw_load.append({
                    "endpoint": ep.key,
                    "model_id": ep.model_id,
                    "served_ids": list(ep.served_ids),
                    "ready": ep.ready,
                    "kv_cache_usage_pct": (
                        round(load.kv_usage * 100, 1)
                        if load is not None and load.kv_usage is not None else None
                    ),
                    "running_requests": (
                        load.running if load is not None else None
                    ),
                    "waiting_requests": (
                        load.waiting if load is not None else None
                    ),
                })
        except Exception:
            logger.exception("could not read the gateway's endpoints")
            gw_load = None      # not known, which is not "none"
        if active > 0 or active_harness > 0:
            health = "ok"
        elif any(engine.endpoints.values()):
            health = "degraded"     # models are registered and none answers
        else:
            health = "idle"         # nothing is served here: nothing is wrong
        return {
            "health": health,
            "queue_depth": engine.queue.qsize(),
            "active_subagents": active,
            "inflight_dispatches": engine.inflight_count,
            "active_harness_subagents": active_harness,
            "loaded_adapters": engine.loaded_adapters_by_endpoint(),
            "gateway_load": gw_load,
        }


    # Literal path declared BEFORE /tasks/{task_id} so "finished" is not
    # captured as a task id.
    @app.delete("/tasks/finished")
    async def clear_finished_tasks():
        """Clear finished (succeeded/failed/skipped) jobs from history.
        Active jobs (queued/running) are left untouched, as is any finished
        task a queued job still depends on, or whose own machine is not
        ended yet."""
        return {"cleared": queue.clear_finished()}

    @app.delete("/tasks/{task_id}")
    async def delete_task(task_id: str):
        task = queue.get(task_id)
        if task is None:
            raise HTTPException(404, f"task {task_id} not found")
        if task["status"] == "running":
            raise HTTPException(
                409, "cannot remove a running job; wait for it to finish")
        if task["status"] == "queued" and task.get("group_id"):
            # A cluster group runs only whole (Phase 118). Removing one
            # queued member left the rest to start alone: a head waiting on
            # a worker that no longer exists, holding its node's GPUs
            # (review round six). Cancel stops the whole group.
            raise HTTPException(
                409,
                f"job {task_id} is rank {task.get('group_rank')} of cluster "
                f"group {task['group_id']}, which runs only whole; removing "
                f"it would leave the other members to start without it. "
                f"Cancel it instead (POST /tasks/{task_id}/cancel), which "
                f"stops the whole group; settled members can be removed "
                f"after that")
        dependents = db.queued_dependents(task_id)
        if dependents:
            names = ", ".join(f"{t['id']} ({t['template']})"
                              for t in dependents)
            raise HTTPException(
                409,
                f"other queued jobs wait for this one: {names}. Remove or "
                f"cancel them first")
        if why := dispatcher.why_not_removed(task):
            raise HTTPException(409, f"job {task_id} cannot be removed yet: {why}")
        queue.delete(task_id)
        return {"deleted": task_id}

    @app.get("/model-presets")
    async def model_presets(
            engine: Literal["auto", "vllm", "sglang", "llamacpp"] = "vllm"):
        """Curated, ungated models for one engine, in groups by the GPU they need.
        "auto" is for whoever leaves the engine to /models/plan (Phase 611)."""
        from .model_catalog import only_llamacpp, presets, sizes
        return {"presets": presets(engine), "sizes": sizes(engine),
                "only_llamacpp": only_llamacpp(engine)}

    @app.get("/local-presets")
    async def local_presets():
        """Models for this computer, and how much memory it has (null: cannot tell)."""
        from .model_catalog import LOCAL_PRESETS
        return {"presets": LOCAL_PRESETS, "memory_gb": localmodels.memory_gb()}

    @app.get("/model-presets/machines")
    async def model_presets_machines(
            provider: str = "lambda",
            engine: Literal["auto", "vllm", "sglang", "llamacpp"] = "vllm"):
        """The cheapest machine of one cloud for each group of the shelf, and the
        largest group that each of its machines can run (Phase 586). A question of
        its own: the shelf is there at once, also while a cloud does not answer."""
        from .model_catalog import machines_for
        job = "vllm-serve" if engine == "auto" else f"{engine}-serve"
        known = machines_for(await instance_types(provider, job), engine)
        for machine in known["cheapest"].values():
            # Said beside its price, and not only when the launch is refused.
            machine["over_limit"] = orchestrator.price_over_budget(
                round(machine["price_usd_per_hour"] * 100), current_principal())
        return known

    # -- distillation ------------------------------------------------------------------

    @app.get("/student-presets")
    async def student_presets():
        """The other end of the shelf: small open bases to distill INTO.

        Static catalog, same shape as /model-presets. It is a separate read
        rather than a field on the generation response below because you
        pick the student BEFORE you describe the task, and a catalog that
        only arrives with the first answer is a catalog nobody can use."""
        from .model_catalog import STUDENT_PRESETS
        return {"presets": STUDENT_PRESETS}

    @app.post("/distill/config")
    async def generate_distill_config(req: DistillConfigRequest):
        """Ask a brain for an axolotl LoRA config; validate it; return it.

        REVIEW ONLY. Nothing is written and no training starts: saving is
        the existing upload route (POST /instances/{id}/files/upload with
        dest=configs/<name>.yaml, so it needs a connected instance) and
        training is the existing axolotl-finetune job. Both stay human
        decisions.

        Validation lives in distill.py and is a security boundary, not a
        lint: axolotl EXECUTES the config on the GPU box, so a model-written
        file is checked against an allowlist before anyone can save it.

        Slow on purpose: a CLI brain is allowed minutes. A client with the
        default 30s request timeout will report a failure while the backend
        is still working, so callers must raise theirs (the dashboard passes
        an explicit timeoutMs)."""
        from . import distill
        from .model_catalog import STUDENT_PRESETS

        try:
            dataset = distill.validate_dataset_name(req.dataset)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        if req.student_model and req.student_model not in {
                s["model_id"] for s in STUDENT_PRESETS}:
            raise HTTPException(
                422,
                f"'{req.student_model}' is not on the student shelf. Pick "
                f"one from GET /student-presets, or leave it empty and let "
                f"the model that writes the config choose.")

        try:
            client, brain_model, brain_port = brains.resolve(req.brain)
        except ValueError as exc:
            raise HTTPException(409, str(exc))

        prompt = distill.build_prompt(
            spec=req.spec, dataset=dataset, students=STUDENT_PRESETS,
            student_model=req.student_model)
        try:
            answer = await short_answer(client, brain_port, {
                "model": brain_model,
                "messages": [{"role": "user", "content": prompt}],
                # A config, not prose: near-greedy keeps the same spec from
                # producing a different set of hyperparameters every click.
                "temperature": 0.2,
            }, tokens=2048)
        except ModelClientError as exc:
            raise HTTPException(502, f"{req.brain} failed: {exc}")
        if answer.cut:
            # The first half of a config can pass every check below.
            raise HTTPException(
                502,
                f"the answer of {req.brain} was cut off at its token "
                f"limit, so the config is not whole. Try again, or pick "
                f"another model.")

        try:
            config = distill.validate_config(
                answer.text, dataset=dataset, students=STUDENT_PRESETS)
        except distill.ConfigRejected as exc:
            raise HTTPException(502, str(exc))

        # An api: brain spends the user's money and a cli: brain acts under
        # their login, so which one wrote this belongs in the audit trail.
        db.record_audit(
            current_principal(), "distill_config",
            f"{req.brain} wrote a training config for {dataset} "
            f"(student {config['base_model']}); review only, nothing saved")
        return {"config": {**config, "brain": req.brain,
                           "suggested_path": distill.config_filename(dataset)}}

    # -- the local model library (Phase 85) ----------------------------------------

    def _library():
        """The library directory, created on demand.

        Read off app.state rather than recomputed, so a test (and the
        desktop build, which moves DATA_ROOT out of the repo) can point it
        somewhere else without reaching into config.
        """
        root = app.state.model_library
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _ollama_binary() -> str:
        """Ollama's path, or "" when it is not installed.

        which_with_fallback, not shutil.which: a macOS app launched from
        Finder inherits launchd's bare PATH and cannot see a Homebrew
        install (the same bug that reported "No brains found" to a user
        logged into all three CLIs).
        """
        from .brains import which_with_fallback
        return which_with_fallback("ollama") or ""

    async def _installed_ollama_models(executable: str) -> list[str] | None:
        """`ollama list`, parsed; None when Ollama did not say. Never
        raises: this decorates the library listing, and a listing that 500s
        because Ollama is mid-upgrade is worse than one that cannot say what
        is installed."""
        if not executable:
            return []
        try:
            proc = await asyncio.create_subprocess_exec(
                executable, "list", env=for_programs(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
        except OSError:
            return None
        try:
            stdout, _ = await asyncio.wait_for(
                proc.communicate(), timeout=OLLAMA_LIST_SECONDS)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            return None
        if proc.returncode != 0:
            return None
        return localmodels.parse_ollama_list(stdout.decode(errors="replace"))

    @app.get("/models/askable")
    async def list_askable_models():
        """The models that a job on the same machine can ask (`needs_model`), for the
        form of such a job. `running: false`: its server is still in the queue, and
        without an instance_id nobody has said for which machine. `gives_embeddings`:
        true for one that is known to answer no questions, else null."""
        return {"models": [
            {"model_id": m.model_id, "port": m.port, "task_id": m.task_id,
             "instance_id": m.instance_id, "running": m.running,
             "machine": db.machine_name(m.instance_id) if m.instance_id else None,
             "gives_embeddings": dispatcher.gives_embeddings(m.task_id) or None}
            for m in serving.askable_models(templates, db)]}

    @app.get("/models/local")
    async def list_local_models():
        """What is in the library on THIS machine, and whether Ollama is
        here to run it.

        `ollama` absent is a normal answer, not an error: the library still
        holds real files, and the UI degrades to "here is the path and the
        command" rather than offering a button that cannot work.
        """
        executable = _ollama_binary()
        installed = await _installed_ollama_models(executable)
        models = []
        for path in sorted(_library().glob("*" + localmodels.GGUF_SUFFIX)):
            suggested = localmodels.default_ollama_name(path.name)
            models.append({
                "name": path.name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "suggested_ollama_name": suggested,
                "installed": (None if installed is None else
                              localmodels.is_installed(suggested, installed)),
            })
        return {"models": models, "library_path": str(_library()),
                "ollama_available": bool(executable),
                "ollama_models": installed}

    @app.get("/models/hub-files")
    async def list_hub_files(repo: str):
        """The .gguf files of a HuggingFace repository, to choose one from.
        `repo` may be a link copied there; `asked` is the file it leads to.
        `file` is null for a model in several parts: a pull brings one file."""
        try:
            name, asked = localmodels.hub_address(repo)
        except localmodels.LocalModelError as exc:
            raise HTTPException(422, str(exc))
        meta = await _model_metadata(name)
        here = {p.name.casefold()
                for p in _library().glob("*" + localmodels.GGUF_SUFFIX)}
        files = []
        whole = {g["files"][0] for g in meta["gguf_files"] if len(g["files"]) == 1}
        for group in meta["gguf_files"]:
            one = group["files"][0] if len(group["files"]) == 1 else None
            if one is None and re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "",
                                      group["files"][0]) in whole:
                continue                # the same model, as one file, is listed
            files.append({
                "quant": group["quant"], "file": one,
                "parts": len(group["files"]), "size_gb": group["size_gb"],
                "in_library": bool(one) and Path(one).name.casefold() in here,
            })
        return {"repo": name, "asked": asked, "reachable": meta["reachable"],
                "error": meta["error"], "files": files,
                "cannot_run": cannot_load(meta, "llamacpp") if files else None,
                "memory_gb": localmodels.memory_gb()}

    @app.post("/models/pull")
    async def pull_model(req: ModelPullRequest):
        """Bring a GGUF model into the library on this computer. From one of:

        - `instance_id` + `name`: `<filesystem>/models/<name>` over the
          connection of that machine.
        - `filesystem` + `name`: the same file while no machine runs. Needs
          Lambda's S3 keys, and a region where Lambda offers it.
        - `hf_repo` + `hf_filename`: the HuggingFace Hub (with `HF_TOKEN`
          from `.env` when it is set).

        One that breaks off goes on when it is asked for again. Waits until
        the model is here; with `background=true` it answers 202 at once, see
        GET /models/pulls.
        """
        if sum(map(bool, (req.instance_id, req.filesystem,
                          req.hf_repo or req.hf_filename))) != 1:
            raise HTTPException(
                422, "say where the model comes from, with one of: instance_id and name, "
                     "filesystem and name, or hf_repo and hf_filename")
        if not (req.hf_repo and req.hf_filename) and (req.hf_repo or req.hf_filename):
            raise HTTPException(
                422, "both hf_repo and hf_filename are required for a HuggingFace pull")
        try:
            expected = localmodels.validate_sha256(req.expected_sha256)
            if req.hf_repo:
                hf_repo = localmodels.validate_hf_repo(req.hf_repo)
                hf_filename = localmodels.validate_hf_filename(req.hf_filename)
            elif not req.name:
                raise HTTPException(422, "name is required: the .gguf file in <filesystem>/models")
            name = localmodels.validate_gguf_name(req.name or Path(hf_filename).name)
            final = localmodels.destination(_library(), name)
        except localmodels.LocalModelError as exc:
            raise HTTPException(422, str(exc))

        job = localmodels.PullJob(pull_id=localmodels.new_pull_id(), name=name, source=None)
        file = {"name": name, "final": final, "expected_sha256": expected, "job": job}
        not_there = (
            "This is the demo: no job really ran, so there is no model to bring here." if mock
            else "gguf-quantize writes <output_name>.gguf into <filesystem>/models; check "
                 "the job finished and the name matches.")
        if req.instance_id:
            conn = _connected(req.instance_id)
            remote = _resolve_remote_path(req.instance_id, f"models/{name}")
            try:
                job.total_bytes = await conn.sftp_size(remote, or_root=True)
            except FileNotFoundError:
                raise HTTPException(404, f"{remote} is not on the instance. {not_there}")
            except ConnectionError as exc:
                raise HTTPException(409, str(exc))
            except Exception as exc:
                raise HTTPException(502, f"pull failed: {exc}")
            job.source, said = "sftp", f"{req.instance_id}:{remote}"
            pull = partial(
                pull_manager.pull_sftp, conn=conn, remote_path=remote, total=job.total_bytes,
                instance_id=req.instance_id, touch_activity=dispatcher.touch_activity, **file)
        elif req.filesystem:
            storage, key = await _storage_for(req.filesystem), f"models/{name}"
            with _storage_errors():
                found = await run_in_threadpool(storage.look, key)
            if found is None:
                raise HTTPException(404, f"{key} is not on {req.filesystem}. {not_there}")
            job.source, job.total_bytes = "storage", found.size_bytes
            said = f"{req.filesystem}:{key}"
            pull = partial(pull_manager.pull_storage, storage=storage,
                           filesystem=req.filesystem, key=key, **file)
        else:
            job.source, said = "huggingface", f"hf:{hf_repo}/{hf_filename}"
            pull = partial(
                pull_manager.pull_huggingface, hf_repo=hf_repo, hf_filename=hf_filename,
                hf_token=os.environ.get("HF_TOKEN", ""), **file)

        principal = current_principal()

        async def whole() -> dict:
            res = await pull()
            db.record_audit(principal, "model_pull",
                            f"{said} -> {final} ({res['bytes_done']} bytes)")
            return res

        if req.background:
            started = pull_manager.start_background(job, whole())
            db.record_audit(principal, "model_pull_started", f"{said} ({job.pull_id})")
            return SafeJSONResponse(status_code=202, content={"pull": started})
        try:
            with _storage_errors():
                res = await whole()
        except ConnectionError as exc:
            raise HTTPException(409, str(exc))
        except (localmodels.LocalModelError, HTTPException):
            raise                   # _local_model_error
        except Exception as exc:
            raise HTTPException(502, f"pull failed: {exc}")
        return {
            "name": name,
            "path": str(final),
            "bytes": res["bytes_done"],
            "sha256": res["sha256"],
            "resumed_from_bytes": res["resumed_from_bytes"],
            "earlier_kept_as": res["earlier_kept_as"],
            "pull_id": res["pull_id"],
            "suggested_ollama_name": localmodels.default_ollama_name(name),
        }

    @app.get("/models/pulls")
    async def list_model_pulls():
        """Active and recent model pull jobs with byte progress and speed, and
        what an earlier Manifold left unfinished ("unfinished"). The same pull
        goes on from `kept_bytes`."""
        pull_manager.recall(_library())
        return {"pulls": pull_manager.list_pulls()}

    @app.post("/models/pulls/{pull_id}/cancel")
    async def cancel_model_pull(pull_id: str, req: PullCancelRequest | None = None):
        """Cancel an in-flight pull (keeps .partial for resume unless
        discard_partial=true)."""
        body = req or PullCancelRequest()
        try:
            res = await pull_manager.cancel_pull(
                pull_id, discard_partial=body.discard_partial, library=_library()
            )
        except localmodels.LocalModelError as exc:
            raise HTTPException(404, str(exc))
        db.record_audit(current_principal(), "model_pull_cancel",
                        f"{pull_id} (discard_partial={body.discard_partial})")
        return {"pull": res}

    @app.delete("/models/local/{name}")
    async def delete_local_model(name: str):
        """Delete a local GGUF (and any .partial) from DATA_ROOT/models to
        reclaim workstation disk space. Refuses while actively pulling."""
        try:
            valid = localmodels.validate_gguf_name(name)
        except localmodels.LocalModelError as exc:
            raise HTTPException(422, str(exc))
        if pull_manager.is_pulling_name(valid):
            raise HTTPException(
                409, f"'{valid}' is currently being pulled; cancel the pull first")
        try:
            res = pull_manager.delete_local_model(_library(), valid)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc))
        except localmodels.LocalModelError as exc:
            raise HTTPException(422, str(exc))
        db.record_audit(current_principal(), "model_delete_local",
                        f"{res['deleted']} ({res['freed_bytes']} bytes freed)")
        return res

    @app.get("/local-runners")
    async def list_local_runners():
        """Detect available local workstation engines (MLX, llama-server,
        Ollama) and list all managed loopback runners."""
        await local_runners.look_at_downloads()
        return {
            "engines": local_runners.detect(),
            "runners": local_runners.list_runners(),
        }

    @app.post("/local-runners/start", status_code=201)
    async def start_local_runner(req: LocalRunnerStartRequest):
        """Start a managed Apple Silicon MLX or llama-server process bound
        strictly to 127.0.0.1 and register it into BrainRegistry + /v1."""
        try:
            runner = await local_runners.start_runner(
                engine=req.engine,
                model=req.model,
                port=req.port,
                ctx_size=req.ctx_size,
                max_tokens=req.max_tokens,
                n_gpu_layers=req.n_gpu_layers,
                parallel=req.parallel,
                cache_type_k=req.cache_type_k,
                cache_type_v=req.cache_type_v,
                flash_attn=req.flash_attn,
                no_thinking=req.no_thinking,
            )
        except LocalRunnerError as exc:
            raise HTTPException(exc.status, exc.message)
        brains._local_cache = None
        db.record_audit(
            current_principal(), "local_runner_start",
            f"{runner['id']} {runner['engine']} {runner['served_model']} on 127.0.0.1:{runner['port']}",
        )
        return {"runner": runner}

    @app.post("/local-runners/{runner_id}/stop")
    async def stop_local_runner(runner_id: str):
        """Gracefully stop a managed local runner (SIGTERM -> SIGKILL -> reap)."""
        try:
            runner = await local_runners.stop_runner(runner_id)
        except LocalRunnerError as exc:
            raise HTTPException(exc.status, exc.message)
        brains._local_cache = None
        db.record_audit(current_principal(), "local_runner_stop", f"{runner_id}")
        return {"runner": runner}

    @app.delete("/local-runners/{runner_id}")
    async def remove_local_runner(runner_id: str):
        """Take one that does not run from the list. Its model stays."""
        try:
            local_runners.remove(runner_id)
        except LocalRunnerError as exc:
            raise HTTPException(exc.status, exc.message)
        return {"removed": runner_id}

    @app.post("/models/install")
    async def install_model(req: ModelInstallRequest):
        """Register a library model with Ollama, which puts it in the brain
        picker.

        No new brain code exists for this: 127.0.0.1:11434 is already a
        probed local endpoint, so an installed model turns up as
        `local:ollama/<name>` within the detection cache window. That is the
        whole point of installing rather than inventing a fourth brain kind.
        """
        try:
            name = localmodels.validate_gguf_name(req.name)
            source = localmodels.destination(_library(), name)
            ollama_name = localmodels.validate_ollama_name(
                req.ollama_name or localmodels.default_ollama_name(name))
        except localmodels.LocalModelError as exc:
            raise HTTPException(422, str(exc))
        if not source.exists():
            raise HTTPException(
                404,
                f"{name} is not in the library ({_library()}). Pull it from "
                f"the instance first.")

        executable = _ollama_binary()
        if not executable:
            raise HTTPException(
                409,
                f"Ollama is not installed on this computer, so there is "
                f"nothing to install into. The model is already yours at "
                f"{source} - install Ollama from ollama.com and run: "
                f"ollama create {ollama_name} -f <Modelfile>")

        installed = await _installed_ollama_models(executable)
        if installed is None and not req.overwrite:
            raise HTTPException(
                503,
                f"Ollama did not say which models it has, so Manifold cannot "
                f"tell whether '{ollama_name}' would replace one. Nothing was "
                f"installed. Start Ollama and try again, or pass overwrite to "
                f"replace a model of that name.")
        if (not req.overwrite
                and localmodels.is_installed(ollama_name, installed)):
            raise HTTPException(
                409,
                f"Ollama already has a model named '{ollama_name}'. Choose "
                f"another name, or pass overwrite to replace it.")

        modelfile = _library() / f"{ollama_name}.Modelfile"
        try:
            modelfile.write_text(localmodels.modelfile_text(
                source,
                num_ctx=req.num_ctx,
                temperature=req.temperature,
                system_prompt=req.system_prompt,
            ), encoding="utf-8")
        except localmodels.LocalModelError as exc:
            raise HTTPException(422, str(exc))

        argv = localmodels.install_argv(executable, ollama_name, modelfile)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv, env=for_programs(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT)
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=600)
        except asyncio.TimeoutError:
            proc.kill()
            raise HTTPException(
                504, "ollama create took over 10 minutes and was stopped.")
        except OSError as exc:
            raise HTTPException(502, f"could not run ollama: {exc}")
        output = stdout.decode(errors="replace")[-2000:]
        if proc.returncode != 0:
            raise HTTPException(
                502,
                f"ollama create exited {proc.returncode}: {output.strip()[-600:]}")

        db.record_audit(current_principal(), "model_install",
                        f"{name} -> ollama:{ollama_name}")
        return {"name": name, "ollama_name": ollama_name,
                # :latest, because that is what Ollama named it and what
                # GET /brains will therefore list. Returning the bare name
                # here sent the user looking for a picker entry that does
                # not exist under that spelling (found at the 2026-08-14
                # real gate, where install promised local:ollama/shot-tagger
                # and the picker showed local:ollama/shot-tagger:latest).
                "brain_ref": f"local:ollama/{ollama_name}:latest",
                "output": output}

    # -- capacity watches ---------------------------------------------------------------

    @app.post("/watches", status_code=201)
    async def create_watch(req: WatchRequest):
        try:
            provider = orchestrator.resolve_provider(req.provider, req.instance_type)
        except LaunchRejected as exc:
            raise HTTPException(exc.status_code, exc.detail)
        types = await _provider_types(provider)
        if req.instance_type not in types:
            raise HTTPException(
                400,
                f"Unknown instance type '{req.instance_type}' at {cloud_name(provider)}. "
                f"Valid types: {', '.join(sorted(types))}",
            )
        if not types[req.instance_type].reports_capacity:
            # A watch fires when the catalog shows capacity. This cloud's
            # catalog never shows it (see CloudInstanceTypeSpec), so the
            # watch could only ever end as 'unanswerable' on its first
            # poll. Said now, to the caller, instead of accepted and then
            # explained in a notification they may have switched off.
            raise HTTPException(
                400,
                f"A capacity watch cannot be set on {provider}: its API "
                f"does not report live capacity. Its catalog lists where "
                f"{req.instance_type} is sold, not where it is in stock, "
                f"so there is nothing for a watch to watch and it would "
                f"never fire. Launch it instead: a launch {provider} "
                f"turns away for capacity says so.",
            )
        if req.auto_launch and not orchestrator.providers.get_provider(
                provider).filesystem_supported:
            # Refused here, not at fire time. auto_launch attaches the
            # watch's filesystem, and a scratch-only cloud refuses every
            # launch that names one, so the watch would announce
            # "Auto-launching" and then always be turned away.
            raise HTTPException(
                400, f"auto_launch attaches a filesystem, and a "
                     f"{cloud_name(provider)} machine cannot have one, so it "
                     f"could never launch there. Create the watch without "
                     f"auto_launch to be notified when {req.instance_type} "
                     f"has capacity, then launch it yourself.")
        if req.region is not None and not req.region.strip():
            raise HTTPException(
                422, "region is empty: name one, or leave it out to watch every region")
        if req.auto_launch:
            if not req.filesystem:
                raise HTTPException(
                    400, "auto_launch requires a filesystem to attach"
                )
            if req.region is None:
                raise HTTPException(
                    400, "auto_launch attaches a filesystem, and a filesystem belongs to "
                         "one region: name that region.")
            try:
                await orchestrator.check_later_launch(
                    instance_type=req.instance_type, region=req.region,
                    filesystem=req.filesystem, provider=provider,
                    created_by=current_principal())
            except LaunchRejected as exc:
                raise HTTPException(
                    exc.status_code,
                    f"This watch could never launch anything. {exc.detail} "
                    f"Without auto-launch it can still tell you when "
                    f"{req.instance_type} is free.")
        watch_id = db.create_watch(
            instance_type=req.instance_type, region=req.region,
            filesystem=req.filesystem, auto_launch=req.auto_launch,
            created_by=current_principal(), provider=provider,
        )
        db.record_audit(
            current_principal(), "watch_create",
            f"{watch_id}: {req.instance_type} in {req.region or 'any region'}"
            f"{' (auto-launch)' if req.auto_launch else ''}",
        )
        return {"watch": db.get_watch(watch_id)}

    @app.get("/watches")
    async def list_watches():
        watches = db.list_watches()
        for watch in watches:
            if watch["status"] == "available" and (later := db.launched_since(
                    watch["triggered_at"], provider=watch["provider"],
                    instance_type=watch["instance_type"], region=watch["region"],
                    created_by=watch["created_by"])):
                watch["launched_since"] = later
        return {
            "watches": watches,
            "auto_launch_enabled": settings.watches.auto_launch_enabled,
        }

    @app.delete("/watches/{watch_id}")
    async def cancel_watch(watch_id: str):
        if db.get_watch(watch_id) is None:
            raise HTTPException(404, f"watch {watch_id} not found")
        db.update_watch(watch_id, status="cancelled")
        db.record_audit(current_principal(), "watch_cancelled", watch_id)
        return {"watch": db.get_watch(watch_id)}

    # -- autopilot (agent runs driven by a model served on an instance) ------------

    async def _brain_of_a_run(ref: str) -> tuple:
        """(client_fn, model id, port) of the model that is to drive a run. 409:
        it cannot answer now."""
        if ref.startswith("instance:"):
            instance_id = ref.partition(":")[2]
            serving = _serving_task(instance_id)
            if serving is None:
                raise HTTPException(
                    409,
                    f"No model is being served on {instance_id}. "
                    "Queue a vllm-serve job there first; the running model "
                    "is then the one that drives the run.",
                )
            readiness = await dispatcher.model_ready(
                instance_id, serving["id"], serving["port"]
            )
            if not readiness["ready"]:
                raise HTTPException(
                    409,
                    f"The model {serving['model_id']} is still loading "
                    f"({readiness['error']}). Wait until it is ready, then "
                    f"start the run.",
                )
            if orchestrator.model_client_for(instance_id) is None:
                raise HTTPException(409, orchestrator.no_connection(instance_id))
            brain_model, brain_port = serving["model_id"], serving["port"]
            client_fn = None      # per-turn resolution via the orchestrator
        else:
            try:
                client, brain_model, brain_port = brains.resolve(ref)
            except ValueError as exc:
                raise HTTPException(409, str(exc))
            client_fn = lambda: client  # noqa: E731
        return client_fn, brain_model, brain_port

    @app.post("/autopilot/runs", status_code=202)
    async def start_autopilot_run(req: AutopilotRequest):
        # The brain can be any registered kind: instance:<id> (a model
        # served on a Manifold GPU), local:<endpoint>/<model> (Ollama /
        # LM Studio on this machine), or api:<name> (frontier API with a
        # key in .env). brain_instance_id remains as the legacy spelling.
        ref = req.brain or (f"instance:{req.brain_instance_id}"
                            if req.brain_instance_id else None)
        if not ref:
            raise HTTPException(422, "pick a model for the run: `brain` is instance:<id>, "
                                     "local:<name>, cli:<name> or api:<name>")
        client_fn, brain_model, brain_port = await _brain_of_a_run(ref)

        # Approval policy: an explicit per-run list wins; then the legacy
        # boolean (true = gate everything); otherwise the saved Settings
        # policy, which defaults to launches only.
        if req.approve_actions is not None:
            unknown = set(req.approve_actions) - set(GATEABLE_ACTIONS)
            if unknown:
                raise HTTPException(
                    422,
                    f"cannot gate {', '.join(sorted(unknown))}. Gateable "
                    f"actions: {', '.join(GATEABLE_ACTIONS)}")
            gated = frozenset(req.approve_actions)
        elif req.require_approval is not None:
            gated = frozenset(GATEABLE_ACTIONS) if req.require_approval \
                else frozenset()
        else:
            gated = prefs.get().approvals.gated_actions()

        if req.unlimited_steps:
            max_steps = 0    # unlimited: an explicit user choice
        else:
            cap = settings.autopilot.max_steps_cap
            max_steps = min(
                req.max_steps or settings.autopilot.max_steps_default, cap)
        run_id = autopilot.start_run(
            goal=req.goal,
            brain_ref=ref,
            brain_model=brain_model,
            brain_port=brain_port,
            max_steps=max_steps,
            client_fn=client_fn,
            gated_actions=gated,
            created_by=current_principal(),
            token_budget=req.token_budget,
        )
        return {"run": db.get_agent_run(run_id)}

    @app.get("/brains")
    async def list_brains():
        """Every model that can drive Manifold right now: served on a GPU
        instance, running locally (Ollama/LM Studio), or a frontier API
        with a key configured."""
        from dataclasses import asdict
        return {"brains": [asdict(b) for b in await brains.list_brains()]}

    @app.get("/autopilot/approvals")
    @app.get("/approvals/pending")
    async def list_pending_approvals():
        """Actions waiting on a human Approve/Deny (approval-gated runs).

        timeout_seconds is part of the answer, not a detail: an undecided
        approval AUTO-DENIES when it expires, so a client that does not show
        the clock is hiding the most important thing about the card.

        timeout_seconds is Autopilot's clock. An agent-harness card (run_id
        "harness:<session>", Phase 119) carries its own `args.expires_at`,
        and a non-admin does not see the cards of LOCAL-workspace harness
        sessions at all: their previews describe this machine, and only an
        admin may decide them."""
        role = current_role()
        return {
            # Shared by everyone: the runtime makes each card servable, so
            # no single card can take the list down (review round 5).
            "approvals": harness.pending_approvals(role=role),
            "timeout_seconds": settings.autopilot.approval_timeout_seconds,
        }

    @app.post("/autopilot/approvals/{approval_id}")
    @app.post("/approvals/{approval_id}")
    async def decide_approval(approval_id: str, req: ApprovalDecision):
        status = "approved" if req.approve else "denied"
        # Phase 119 (DESIGN 20.6): approving a harness card for a LOCAL
        # session runs that command on this machine, and approving an
        # external MCP call sends it to a server the admin did not open to
        # operators ("operators": true). Both need the admin role. Autopilot
        # cards are unchanged: the route's operator role decides them.
        card = db.get_approval(approval_id)
        if card is None:
            raise HTTPException(404, f"approval {approval_id} not found")
        if (harness.approval_needs_admin(card)
                and not role_allows(current_role(), "admin")):
            raise HTTPException(
                403, f"{current_principal()} has role {current_role()}; deciding "
                     f"this agent-harness approval needs admin (it is for a "
                     f"local-workspace session, or for an MCP server that is "
                     f"not open to operators)")
        if req.allow_for_session:
            # Phase 126. Checked before the card is decided, so a refusal
            # leaves it pending. The rule is the runtime's, not the route's.
            if not req.approve:
                raise HTTPException(
                    422, "allow_for_session goes with approve: true; a denial "
                         "cannot allow anything")
            try:
                harness.check_session_allow(
                    card, principal=current_principal(), role=current_role())
            except HarnessError as exc:
                raise _harness_refusal(exc) from exc
        if not db.decide_approval(approval_id, status):
            raise HTTPException(
                409, "already decided (or expired) - the run has moved on")
        db.record_audit(current_principal(), f"approval_{status}",
                        f"approval {approval_id}")
        out = {"approval": db.get_approval(approval_id)}
        if req.allow_for_session:
            out["command_allow"] = harness.grant_session_allow(
                card, principal=current_principal())
        return out

    @app.get("/autopilot/runs")
    async def list_autopilot_runs(limit: RowCount = 50):
        # Each row carries what the run DID (see agent.run_effect), so the
        # list can stop calling a run that accomplished nothing a success.
        # Derived from the stored steps rather than a column: no migration,
        # and runs recorded before this existed are judged too.
        return {"runs": [{**r, **_what_it_did(db.get_agent_steps(r["id"]))}
                         for r in db.list_agent_runs(limit)],
                "total": db.count_agent_runs()}

    def _what_it_did(steps: list[dict]) -> dict:
        from .agent import run_effect, still_on
        return {**run_effect(steps), "still_on": still_on(db, steps)}

    @app.get("/autopilot/runs/{run_id}")
    async def get_autopilot_run(run_id: str):
        run = db.get_agent_run(run_id)
        if run is None:
            raise HTTPException(404, f"run {run_id} not found")
        steps = db.get_agent_steps(run_id)
        return {**run, **_what_it_did(steps), "steps": steps}

    @app.post("/autopilot/runs/{run_id}/resume")
    async def resume_autopilot_run(run_id: str, req: AutopilotGoOn):
        """A run that stopped before it was done goes on from its last step
        (Phase 585): Manifold was closed, its model gave no answer, or a limit
        was used up."""
        run = db.get_agent_run(run_id)
        if run is None:
            raise HTTPException(404, f"run {run_id} not found")
        # It launches in the name of who started it.
        if (run["created_by"] not in (None, current_principal())
                and current_role() != "admin"):
            raise HTTPException(
                403, f"{run['created_by']} started this run, and what it launches counts "
                     f"as theirs. Only they or an admin can let it go on.")
        ref = req.brain or run["brain_instance_id"]
        if ":" not in ref:                  # from before there were other kinds
            ref = f"instance:{ref}"
        client_fn, brain_model, brain_port = await _brain_of_a_run(ref)
        try:
            autopilot.go_on(
                run_id, client_fn=client_fn, brain_ref=ref, brain_model=brain_model,
                brain_port=brain_port, more_steps=req.more_steps,
                more_tokens=req.more_tokens)
        except ValueError as exc:
            raise HTTPException(409, str(exc))
        return {"run": db.get_agent_run(run_id)}

    @app.post("/autopilot/runs/{run_id}/cancel")
    async def cancel_autopilot_run(run_id: str):
        run = db.get_agent_run(run_id)
        if run is None:
            raise HTTPException(404, f"run {run_id} not found")
        if run["status"] != "running":
            raise HTTPException(409, f"run is already {run['status']}")
        autopilot.cancel_run(run_id)
        db.record_audit(current_principal(), "run_cancelled", run_id)
        return {"cancelling": True}

    # -- the agent harness (Phase 119) ------------------------------------------------
    # Thin closures over `harness`, the runtime built after the gateway.
    # Every rule lives in runtime.py, which takes the caller's principal
    # AND role: who may see a session (a LOCAL session's turns, events and
    # approval cards are admin-only: reading them 404s for everyone else
    # and the list leaves it out; its control routes answer 403, which
    # does confirm the id exists; and its id, tool names and ok flags do
    # appear in the viewer-readable audit log and the bell, never a
    # command, path or argument - DESIGN 11.2 and 20.6), who may control
    # one (its creator or an admin), the local-workspace, mock-mode and
    # MCP-server refusals, budgets and approvals. A route cannot forget a
    # check it never makes. A HarnessError is the runtime's refusal, with
    # its own status and sentence. The tools' own audit rows use the actor
    # "harness"; the rows written here use the caller.

    def _harness_refusal(exc: HarnessError) -> HTTPException:
        return HTTPException(exc.status, exc.message)

    @app.post("/harness/sessions", status_code=201)
    async def create_harness_session(req: HarnessSessionCreate):
        """Start an agent session: check the workspace, ask the gateway
        about the model, freeze the system prompt and the tool list. With
        `message`, the first run starts at once; otherwise it is `idle`
        until a message arrives."""
        try:
            return await harness.create_session(
                req, principal=current_principal(), role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.get("/harness/sessions")
    async def list_harness_sessions(limit: int = 100):
        """Sessions, newest first, without their prompts or turns. Local
        sessions are listed for admins only."""
        limit = max(1, min(int(limit), 1000))
        return {"sessions": harness.list_sessions(role=current_role(), limit=limit),
                "total": harness.count_sessions(role=current_role())}

    @app.get("/harness/sessions/{session_id}")
    async def get_harness_session(session_id: str, turns_after: int | None = None):
        """One session: its turns (only those after step `turns_after`
        when given), checkpoints, pending approvals, and spend, context
        and cache figures. A figure nobody reported is null, never 0."""
        try:
            return harness.get(session_id, role=current_role(), turns_after=turns_after)
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.get("/harness/sessions/{session_id}/events")
    async def harness_session_events(session_id: str, request: Request,
                                     after: int = 0, stream: bool = True,
                                     live: bool = True,
                                     wait_seconds: FiniteFloat = 25.0,
                                     max_seconds: FiniteFloat = 3600.0):
        """The session's event feed after the cursor `after` (an event id).

        stream=true: Server-Sent Events, an `id: <n>` and a `data: <json>`
        line per event, and a keep-alive comment every 15 s while nothing
        happens, until max_seconds pass (reconnect with after=<last id>; an
        EventSource's Last-Event-ID header is honoured the same way).

        stream=false: a JSON long-poll for clients that cannot hold a
        stream, such as the MCP bridge: {events, next_after, more, status,
        status_reason}. It waits up to wait_seconds for the first new event,
        but only while something is coming: the session is running, waiting
        for an approval, or at rest with status_reason waiting_for_rollback
        (a message whose run starts when a rollback of its workspace ends).
        Otherwise the answer is immediate. A page holds at most 500 events;
        `more` is true when events after next_after already exist. `status`
        is the session's status NOW, which can be at rest while older
        events are still unread, so a client follows until the status is
        at rest, the reason is not waiting_for_rollback, AND more is false.

        live=false (with stream=false) is for a client that pays for every
        answer, such as an agent: no streamed text, and the wait goes on
        past the first event until the session stops running, a tool call
        waits for an approval, or wait_seconds are over.

        Streamed-text events are deleted once the turn holding the full
        text is saved, so a cursor older than a finished turn skips them;
        that turn's assistant_turn event carries the whole reply."""
        if stream and not live:
            raise HTTPException(422, "live=false goes with stream=false: a stream "
                                     "is always live")
        # Refused BEFORE any streaming starts: once a 200 and the SSE
        # headers are sent, a 404 can no longer be said.
        try:
            session = harness.visible_session(session_id, role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc
        cursor = max(0, int(after))
        last_event_id = request.headers.get("last-event-id", "").strip()
        # isascii() too: isdigit() is also true for characters such as
        # "²", which int() refuses (a 500). Anything else is ignored.
        if last_event_id.isascii() and last_event_id.isdigit():
            # The LENGTH is judged before int(): Python refuses to convert
            # more than 4300 digits (a ValueError, so a 500). Without its
            # leading zeros, a number longer than SQLITE_MAX_INTEGER's 19
            # digits is past every event id whatever its digits are.
            digits = last_event_id.lstrip("0")
            too_long = len(digits) > len(str(SQLITE_MAX_INTEGER))
            cursor = max(cursor, SQLITE_MAX_INTEGER if too_long else int(digits or "0"))
        # An event id is a SQLite row id, never above SQLITE_MAX_INTEGER,
        # so a larger cursor means exactly "nothing new"; passed to SQLite
        # as it is, it failed the query (a 500).
        cursor = min(cursor, SQLITE_MAX_INTEGER)

        if not stream:
            wait = max(0.0, min(float(wait_seconds), 300.0))
            # A run waiting for a rollback is coming too: parking for it
            # keeps a follower from ending its loop before the run starts.
            busy = (session["status"] in ("running", "waiting_approval")
                    or session.get("status_reason") == WAITING_FOR_ROLLBACK_REASON)
            wait_for = harness.events.wait if live else harness.events.wait_until_needed
            events = await wait_for(session_id, cursor, wait if busy else 0.0)
            next_after = events[-1]["id"] if events else cursor
            # No await between these two reads: the runtime writes a status
            # and its session_status event in one step, so `status` and
            # `more` describe the same moment.
            now = db.get_harness_session(session_id)
            more = bool(db.harness_events_after(session_id, next_after, limit=1,
                                                streamed_text=live))
            answer = {"session_id": session_id, "events": events,
                      "next_after": next_after, "more": more,
                      "status": now["status"], "status_reason": now["status_reason"]}
            if now["status"] not in ("running", "waiting_approval"):
                # Beside the model's own words about it (run_record.py).
                answer["did"] = harness.did(now)
            return answer

        limit_seconds = max(0.0, min(float(max_seconds), 86400.0))

        async def event_stream():
            position = cursor
            loop = asyncio.get_running_loop()
            deadline = loop.time() + limit_seconds
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    yield (f": stream ended after max_seconds; reconnect with "
                           f"after={position}\n\n")
                    return
                events = await harness.events.wait(
                    session_id, position, min(HARNESS_SSE_KEEPALIVE_SECONDS, remaining))
                if not events:
                    yield KEEPALIVE_COMMENT
                    continue
                for event in events:
                    position = event["id"]
                    yield f"id: {event['id']}\ndata: {json.dumps(event)}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream",
                                 headers=SSE_HEADERS)

    @app.post("/harness/sessions/{session_id}/messages", status_code=202)
    async def send_harness_message(session_id: str, req: HarnessMessageRequest):
        """A user message. While the session runs it steers: it is taken
        at the next safe boundary (after the tool calls in flight). At rest
        it starts a new run. A cancelled session takes nothing (409)."""
        try:
            result = await harness.send_message(
                session_id, req.content, principal=current_principal(),
                role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc
        # The message text is NOT audited: the audit log is viewer-readable
        # and a local session's details are admin-only (DESIGN 20.6). It
        # is in the session's own history.
        db.record_audit(current_principal(), "harness_session_message", json.dumps(
            {"session": session_id, "inbox_id": result["inbox_id"],
             "started": result["started"]}, sort_keys=True))
        return {"session_id": session_id, **result}

    @app.post("/harness/sessions/{session_id}/interrupt")
    async def interrupt_harness_session(session_id: str,
                                        req: HarnessInterruptRequest | None = None):
        """Stop a running session. The reply so far is kept, a running
        command is killed, a pending approval expires, and unfinished tool
        calls get results saying what is known. Ends `paused`
        (interrupted_by_user), or `cancelled` with cancel=true. A run still
        waiting for a rollback (status_reason waiting_for_rollback) is
        dropped before it starts; its message stays queued for resume. A
        message sent while the interrupt is still stopping the run starts a
        new run once it has stopped; during a cancel it is refused (409)."""
        try:
            return await harness.interrupt(
                session_id, principal=current_principal(), role=current_role(),
                cancel=bool(req is not None and req.cancel))
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.post("/harness/sessions/{session_id}/resume")
    async def resume_harness_session(session_id: str,
                                     req: HarnessResumeRequest | None = None):
        """Start a new run of a paused or failed session (or one with
        something left to answer). May set a new token_budget or
        spend_limit_usd first, for a session paused on one of them."""
        try:
            return await harness.resume(
                session_id, principal=current_principal(), role=current_role(),
                token_budget=req.token_budget if req is not None else None,
                spend_limit_usd=req.spend_limit_usd if req is not None else None)
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.post("/harness/sessions/{session_id}/fork", status_code=201)
    async def fork_harness_session(session_id: str, req: HarnessForkRequest):
        """A new idle session holding this one's history through the
        nearest complete step at or before from_step (it shares the frozen
        prompt, so the model's prefix cache is shared too). rollback=true
        also puts the shared workspace back to how it was after that step,
        saving the current state first."""
        try:
            return await harness.fork(
                session_id, req.from_step, principal=current_principal(),
                role=current_role(), title=req.title, rollback=req.rollback)
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.post("/harness/sessions/{session_id}/rollback")
    async def rollback_harness_session(session_id: str, req: HarnessRollbackRequest):
        """Restore the workspace to one of this session's checkpoints, or,
        without a checkpoint_id, undo the newest change that is not undone
        yet (409 when none is left). The current state is checkpointed first
        (so this is undoable), ignored files are never deleted, and every session sharing the workspace is
        told. Refused while any of them is running or waiting for approval,
        and when the current config no longer allows the session's local
        root or sandbox. A revoked MCP server does not refuse it: a
        rollback touches only the workspace (runtime.rollback)."""
        try:
            return await harness.rollback(
                session_id, req.checkpoint_id, principal=current_principal(),
                role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    # -- Phase 123: Agent Run Capsules, Model Shootouts & Distillation Export --

    @app.post("/harness/sessions/{session_id}/seal-capsule", status_code=201)
    async def seal_harness_capsule_route(
        session_id: str, req: SealCapsuleRequest | None = None
    ):
        """Seal an immutable, SHA-256-verified Agent Run Capsule for a harness
        session. Answers with its summary, like the list; GET
        /agent-capsules/{id} has the whole capsule."""
        from . import agent_capsules
        body = req or SealCapsuleRequest()
        try:
            capsule = await harness.seal_capsule(
                session_id,
                principal=current_principal(),
                role=current_role(),
                parent_capsule_id=body.parent_capsule_id,
                verification_command=body.verification_command,
                verification_passed=body.verification_passed,
            )
            return {"capsule": agent_capsules.summary(capsule)}
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.get("/agent-capsules")
    async def list_agent_capsules_route(
        session_id: str | None = None,
        eval_id: str | None = None,
        limit: RowCount = 100,
    ):
        """List immutable Agent Run Capsules with SHA-256 integrity verified on
        read. Each is a summary: GET /agent-capsules/{id} adds the
        trajectory and the patch."""
        from . import agent_capsules
        ids = db.list_agent_capsule_ids(
            session_id=session_id,
            eval_id=eval_id,
            include_local=current_role() == "admin",
            limit=max(1, min(int(limit), 500)),
        )

        def read() -> list[dict]:
            return [agent_capsules.summary(agent_capsules.attach_integrity(
                        db.get_agent_capsule(capsule_id))) for capsule_id in ids]
        # In a thread: each one is read and hashed whole, and with a hundred
        # of them everything else stood still for half a second (Phase 145).
        return {"capsules": await asyncio.to_thread(read),
                "total": db.count_agent_capsules(
                    session_id=session_id, eval_id=eval_id,
                    include_local=current_role() == "admin")}

    @app.post("/agent-capsules/export-dataset")
    async def export_agent_capsules_dataset_route(req: ExportDatasetRequest):
        """Convert sealed Agent Run Capsules into a secret-redacted training
        dataset (openai_messages | sharegpt_tools | dpo_pairs) written to
        DATA_ROOT/datasets/ or to an instance's persistent filesystem, plus a
        reviewable distillation recipe."""
        from .harness import distill_export

        role = current_role()
        capsules: list[dict] = []
        for cid in req.capsule_ids:
            cap = db.get_agent_capsule(cid)
            if cap is None:
                raise HTTPException(404, f"agent capsule {cid} not found")
            if cap.get("workspace_kind") == "local" and role != "admin":
                raise HTTPException(404, f"agent capsule {cid} not found")
            capsules.append(cap)

        try:
            dataset_name = distill_export.validate_export_filename(req.dataset_name)
            extra = tuple(
                s for s in (settings.api_token, settings.proxy_api_key)
                if isinstance(s, str) and len(s) >= 8
            )
            rows, redactions, stats = distill_export.build_dataset_rows(
                capsules,
                fmt=req.format,
                only_verified_passing=req.only_verified_passing,
                include_reasoning=req.include_reasoning,
                extra_secrets=extra,
                sessions={cap["session_id"]: db.get_harness_session(cap["session_id"])
                          for cap in capsules},
            )
        except distill_export.DistillExportError as exc:
            raise HTTPException(exc.status, exc.message)
        if not rows:
            raise HTTPException(422, distill_export.nothing_exported(
                stats, req.format, req.only_verified_passing))

        if req.destination == "local":
            try:
                path, size_bytes, earlier = distill_export.write_local_dataset(
                    app.state.datasets_root, dataset_name, rows
                )
            except distill_export.DistillExportError as exc:
                raise HTTPException(exc.status, exc.message)
            dest_path = str(path)
        else:
            if not req.instance_id:
                raise HTTPException(
                    422, "instance_id is required when destination is 'remote'"
                )
            if not db.filesystem_of(req.instance_id):
                raise HTTPException(
                    409,
                    f"{db.machine_name(req.instance_id)} has no filesystem, so there "
                    f"is no place for the dataset",
                )
            conn, remote = await _upload_target(
                req.instance_id, f"datasets/{dataset_name}",
                refusal="Nothing was exported.")
            payload = distill_export.dataset_bytes(rows)

            async def chunks():
                yield payload

            with _upload_errors():
                done = await uploads.receive(
                    conn, remote, chunks(),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    earlier=earlier_name(remote),
                    on_made_ours=_made_ours(req.instance_id))
            dest_path, size_bytes = done["path"], done["bytes"]
            earlier = posixpath.basename(done.get("earlier", "")) or None

        recipe = distill_export.build_distillation_recipe(
            dataset_name=dataset_name,
            fmt=req.format,
            rows=rows,
            student_base_model=req.student_base_model,
        )
        db.record_audit(
            current_principal(),
            "agent_capsule_dataset_export",
            json.dumps({
                "format": req.format,
                "destination": req.destination,
                "dataset_name": dataset_name,
                "exported_rows": stats["exported_rows"],
                "redactions": redactions,
            }, sort_keys=True),
        )
        return {
            "destination": req.destination,
            "path": dest_path,
            "bytes": size_bytes,
            # What a file that had the name already is called now.
            **({"earlier": earlier} if earlier else {}),
            "format": req.format,
            "redactions": redactions,
            "stats": stats,
            "recipe": recipe,
        }

    @app.get("/agent-capsules/{capsule_id}")
    async def get_agent_capsule_route(capsule_id: str):
        """Read one immutable Agent Run Capsule with SHA-256 integrity verified."""
        from . import agent_capsules
        cap = db.get_agent_capsule(capsule_id)
        if cap is None:
            raise HTTPException(404, f"agent capsule {capsule_id} not found")
        if cap.get("workspace_kind") == "local" and current_role() != "admin":
            raise HTTPException(404, f"agent capsule {capsule_id} not found")
        return {"capsule": agent_capsules.attach_integrity(cap)}

    @app.get("/agent-capsules/{capsule_id}/export")
    async def export_agent_capsule_route(
        capsule_id: str,
        format: Literal["json", "markdown"] = "json",
    ):
        """Export one immutable Agent Run Capsule as verified JSON or Markdown."""
        from . import agent_capsules
        cap = db.get_agent_capsule(capsule_id)
        if cap is None:
            raise HTTPException(404, f"agent capsule {capsule_id} not found")
        if cap.get("workspace_kind") == "local" and current_role() != "admin":
            raise HTTPException(404, f"agent capsule {capsule_id} not found")
        verified = agent_capsules.attach_integrity(cap)
        if format == "markdown":
            return PlainTextResponse(
                agent_capsules.export_capsule_markdown(verified),
                media_type="text/markdown; charset=utf-8",
            )
        return verified

    @app.get("/harness/evals")
    async def list_harness_evals_route(limit: RowCount = 50):
        """List model shootout evaluations and their comparative scorecards."""
        return {
            "evals": eval_runner.list_evals(
                role=current_role(), limit=max(1, min(int(limit), 200))
            ),
            "total": eval_runner.count_evals(role=current_role()),
        }

    @app.post("/harness/evals", status_code=201)
    async def create_harness_eval_route(req: HarnessEvalCreateRequest):
        """Launch an automated multi-model shootout across isolated git worktrees."""
        try:
            return await eval_runner.start_eval(
                name=req.name,
                workspace_root=req.workspace_root,
                candidates=[c.model_dump() for c in req.candidates],
                source_capsule_ids=req.source_capsule_ids,
                tasks=[t.model_dump() for t in req.tasks],
                max_steps_per_task=req.max_steps_per_task,
                budget_usd_cap=req.budget_usd_cap,
                principal=current_principal(),
                role=current_role(),
            )
        except EvalError as exc:
            raise HTTPException(exc.status, exc.message)

    @app.get("/harness/evals/{eval_id}")
    async def get_harness_eval_route(eval_id: str):
        """Read one model shootout evaluation with runs and truthful scorecard."""
        try:
            return eval_runner.get_eval(eval_id, role=current_role())
        except EvalError as exc:
            raise HTTPException(exc.status, exc.message)

    @app.post("/harness/evals/{eval_id}/cancel")
    async def cancel_harness_eval_route(eval_id: str):
        """Cancel an in-flight model shootout evaluation cleanly."""
        try:
            return await eval_runner.cancel_eval(
                eval_id, principal=current_principal(), role=current_role()
            )
        except EvalError as exc:
            raise HTTPException(exc.status, exc.message)

    # -- Phase 120: multi-agent & multi-LoRA swarm orchestration ------------------

    @app.post("/harness/sessions/{session_id}/subagents", status_code=201)
    async def spawn_harness_subagent_route(session_id: str, req: SwarmSpawnRequest):
        """Spawn a specialized multi-turn child subagent session with role
        tool isolation, optional git worktree isolation, heterogeneous model
        or dynamic LoRA routing, and inherited depth/concurrency/budget caps."""
        try:
            return await swarm.spawn_subagent(
                session_id,
                role=req.role,
                goal=req.goal,
                model_ref=req.model_ref,
                lora_name=req.lora_name,
                lora_path=req.lora_path,
                workspace_mode=req.workspace_mode,
                max_steps=req.max_steps,
                token_budget=req.token_budget,
                spend_limit_usd=req.spend_limit_usd,
                allow_nesting=req.allow_nesting,
                principal=current_principal(),
                role_level=current_role(),
            )
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.get("/harness/sessions/{session_id}/swarm")
    async def get_harness_swarm_route(session_id: str):
        """Full live recursive tree of a coordinator session and all its
        spawned subagents (roles, models/LoRAs, statuses, worktree diff stats,
        tokens, truthful observed tok/s, and costs)."""
        try:
            return await swarm.swarm_tree(session_id, role_level=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.get("/harness/sessions/{session_id}/tier-policy")
    async def get_harness_tier_policy_route(session_id: str):
        """Read a session's explicit hybrid local <-> cloud-GPU escalation
        policy and escalation usage counters (Phase 121)."""
        try:
            return harness.get_tier_policy(session_id, role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.put("/harness/sessions/{session_id}/tier-policy")
    async def set_harness_tier_policy_route(session_id: str, req: TierPolicyRequest):
        """Configure, clear, or arm next-turn deep-model escalation on a
        harness session (Phase 121). A setting that is left out keeps the
        value it has."""
        try:
            return await harness.set_tier_policy(
                session_id,
                req.model_dump(exclude_unset=True),
                principal=current_principal(),
                role=current_role(),
            )
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.put("/harness/sessions/{session_id}/limits")
    async def set_harness_session_limits(session_id: str, req: HarnessLimitsRequest):
        """Set, raise or take away a session's token_budget and
        spend_limit_usd, whatever it is doing: a running session is held to
        them before its next model call. One that is paused on a limit goes on
        with POST .../resume (Phase 451)."""
        try:
            return harness.set_limits(
                session_id, req.model_dump(exclude_unset=True),
                principal=current_principal(), role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.put("/harness/sessions/{session_id}/model")
    async def set_harness_session_model(session_id: str, req: HarnessModelRequest):
        """Another model for a session that is not running (Phase 584). Its
        conversation, folder and limits stay. It goes on with a message or
        with POST .../resume."""
        try:
            return await harness.set_model(
                session_id, req.model, context_window=req.context_window,
                tool_mode=req.tool_mode,
                principal=current_principal(), role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.delete("/harness/sessions/{session_id}/command-allows/{allow_id}")
    async def revoke_harness_command_allow(session_id: str, allow_id: str):
        """Take back one "allow for this session" (Phase 126): the command
        asks again from its next call. The session's creator or an admin;
        admin only for a local session. The allows are listed in the
        session view (`command_allows`)."""
        try:
            return harness.revoke_command_allow(
                session_id, allow_id, principal=current_principal(), role=current_role())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.post("/harness/subagents/{subagent_id}/message", status_code=202)
    async def message_harness_subagent_route(subagent_id: str, req: SwarmMessageRequest):
        """Send follow-up guidance or steer a spawned subagent."""
        try:
            return await swarm.message_subagent(
                subagent_id,
                req.message,
                principal=current_principal(),
                role_level=current_role(),
            )
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.post("/harness/subagents/{subagent_id}/wait")
    async def wait_harness_subagent_route(
        subagent_id: str, req: SwarmWaitRequest | None = None
    ):
        """Wait reactively for a spawned subagent to finish and return its
        structured outcome (summary, diff stat, verification result, usage)."""
        sub = db.get_harness_subagent(subagent_id)
        if sub is None:
            raise HTTPException(404, f"subagent {subagent_id} not found")
        timeout = req.timeout_seconds if req is not None else 120.0
        try:
            return await swarm.wait_subagents(
                sub["parent_session_id"],
                [subagent_id],
                timeout_seconds=timeout,
                principal=current_principal(),
                role_level=current_role(),
            )
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.post("/harness/subagents/{subagent_id}/integrate")
    async def integrate_subagent_diff_route(
        subagent_id: str, req: SwarmIntegrateRequest | None = None
    ):
        """Merge a finished helper's changes into its coordinator's folder,
        after a safety checkpoint. HTTP 409: a conflict, or a merge that
        could not start; no file was changed. HTTP 200 with `applied: false`:
        the workspace failed during the merge, and `outcome` ("partial" or
        "unknown") with `detail` says what is known."""
        body = req or SwarmIntegrateRequest()
        try:
            result = await swarm.integrate_subagent_diff(
                subagent_id,
                strategy=body.strategy,
                cleanup_after=body.cleanup_after,
                principal=current_principal(),
                role_level=current_role(),
            )
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc
        if result["outcome"] in ("conflict", "unchanged"):
            return SafeJSONResponse(status_code=409, content=result)
        return result

    @app.post("/harness/subagents/{subagent_id}/cancel")
    async def cancel_harness_subagent_route(
        subagent_id: str, req: SwarmCancelRequest | None = None
    ):
        """Cancel a subagent (cascading to nested children) and optionally
        clean up its git worktree."""
        try:
            return await swarm.cancel_subagent(
                subagent_id,
                cleanup_worktree=(req.cleanup_worktree if req is not None else None),
                principal=current_principal(),
                role_level=current_role(),
            )
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc

    @app.get("/harness/local-folders")
    async def list_harness_local_folders(request: Request):
        """The folders on this machine local sessions may work in: the ones
        in config.yaml (harness.local_roots) and the ones added from the
        app. `off_reason` says why no local session can start whatever is
        listed (null when one can); `can_add` whether this caller is on the
        backend's own machine, which adding needs."""
        return {**await harness.local_folders_view(),
                "can_add": from_this_machine(request.scope)}

    @app.post("/harness/local-folders", status_code=201)
    async def allow_harness_local_folder(req: HarnessLocalFolderRequest, request: Request):
        """Let local agent sessions work in this folder and everything under
        it, from now on. Refused for a folder no session may open (your home
        folder, Manifold's own data, a git directory, ...) and for a caller
        on another machine, whatever their key."""
        if not from_this_machine(request.scope):
            raise HTTPException(
                403, "A folder can only be allowed from the computer Manifold runs on. "
                     "Open Manifold there to add it; removing one works from here.")
        try:
            folder = await harness.allow_local_folder(req.path, principal=current_principal())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc
        return {"folder": folder, **await harness.local_folders_view(), "can_add": True}

    @app.delete("/harness/local-folders/{folder_id}")
    async def remove_harness_local_folder(folder_id: str, request: Request):
        """Stop letting sessions work in an added folder. A session already
        in it stops before its next tool call. Works from any machine:
        taking access away needs no more than the admin role."""
        try:
            harness.remove_local_folder(folder_id, principal=current_principal())
        except HarnessError as exc:
            raise _harness_refusal(exc) from exc
        return {"removed": folder_id, **await harness.local_folders_view(),
                "can_add": from_this_machine(request.scope)}

    @app.get("/harness/sandbox")
    async def harness_sandbox_options():
        """Where the commands of a new local session can run: in a Docker
        container or directly on this machine, and the reason for each one
        that cannot be picked now. `default` is what a session gets when
        nothing is picked, `image` the Docker image it would use."""
        return await harness.sandbox_options()

    @app.get("/harness/mcp-servers")
    async def harness_mcp_servers(refresh: bool = False):
        """The external MCP servers in mcp_servers.json: names, transport,
        flags, and env/header KEY names only, never values. refresh=true
        connects each valid, enabled server that is not connected, which
        lists its tools (a connected server keeps the list it gave when it
        connected); that starts the configured programs, so it is
        audited. Every open connection is pinged first: connected is true
        only when it answered, null when that cannot be told (no answer in
        time, or a -32000 error), false when it had ended (refresh=true then reconnects it)."""
        if refresh:
            db.record_audit(current_principal(), "harness_mcp_refresh",
                            json.dumps({"config_path": str(mcp_servers_path)}))
        return await harness.mcp_servers_view(refresh)

    # -- audit (agent activity) -----------------------------------------------------

    # -- research keys (Phase 100) ------------------------------------------

    def _research_key_entry(name: str, present: dict[str, int],
                            meta: dict[str, dict]) -> dict:
        m = meta.get(name, {})
        return {
            "name": name,
            "present": name in present,
            # None when the value is gone - never 0, which would claim a
            # measured length for a key that does not exist.
            "length": present.get(name),
            "note": m.get("note") or "",
            "created_by": m.get("created_by"),
            "created_at": m.get("created_at"),
            "updated_at": m.get("updated_at"),
            "last_used_at": m.get("last_used_at"),
            "last_used_by": m.get("last_used_by"),
        }

    @app.get("/research-keys")
    async def list_research_keys():
        """Names, presence, length, and annotation. NEVER values: this is
        the same presence/length/status tier the doctor reports secrets at.

        The view is the UNION of the file and the metadata table, because
        the file is hand-editable: a hand-added key appears (provenance
        unknown), and a metadata row whose value was hand-deleted shows
        present=false instead of vanishing - both discrepancies are shown
        rather than smoothed over."""
        present = research_keys.names()
        meta = db.list_research_key_meta()
        names = sorted(set(present) | set(meta))
        return {"keys": [_research_key_entry(n, present, meta)
                         for n in names]}

    @app.put("/research-keys/{name}")
    async def set_research_key(name: str, req: SetResearchKeyRequest):
        """Deposit or rotate a key. Upsert: rotating overwrites in place
        and keeps the original depositor's provenance."""
        complaint = validate_name(name) or validate_value(req.value)
        if complaint:
            raise HTTPException(422, complaint)
        replaced = research_keys.set(name, req.value)
        db.upsert_research_key_meta(
            name=name, note=req.note, created_by=current_principal(),
            replaced=replaced)
        db.record_audit(
            current_principal(), "research_key_set",
            f"{name}: {'replaced' if replaced else 'created'}, "
            f"{len(req.value)} chars"
            + (f" ({req.note})" if req.note else ""))
        return _research_key_entry(name, research_keys.names(),
                                   db.list_research_key_meta())

    @app.post("/research-keys/{name}/value")
    async def read_research_key(name: str, req: RevealResearchKeyRequest):
        """Hand out one key value. POST, not GET, because it is honest
        about its side effects: the fetch stamps last-used and writes an
        audit row carrying the caller's required purpose.

        This can only ever return keys from the research vault file;
        Manifold's own .env is a different file this handler cannot read,
        so asking for e.g. "lambda_api_key" is a 404, not a disclosure."""
        value = research_keys.get(name)
        if value is None:
            available = ", ".join(sorted(research_keys.names()))
            raise HTTPException(
                404, f"no research key named {name!r}; available: "
                     f"{available or 'none stored yet'}")
        db.touch_research_key(name, current_principal())
        db.record_audit(current_principal(), "research_key_read",
                        f"{name}: {req.purpose}")
        return {"name": name, "value": value}

    @app.delete("/research-keys/{name}")
    async def delete_research_key(name: str):
        """Remove a key for every agent on the account. Deliberately not
        exposed as an MCP tool: agents rotate by overwriting; deletion is
        a human housekeeping action (Settings or this route directly)."""
        if not research_keys.delete(name):
            raise HTTPException(404, f"no research key named {name!r}")
        db.delete_research_key_meta(name)
        db.record_audit(current_principal(), "research_key_deleted", name)
        return {"deleted": name}

    def _local_harness_audit(tool: str, args: dict, result: str) -> tuple[dict, str]:
        """(args, result) as an MCP bridge row about a local harness session
        may record them: only workspace_kind (a start) or session_id (any
        other harness tool on a local session), and a refusal without its
        text, which can name the folder, a file in it, or the configured
        local_roots. Rows about any other session pass through unchanged."""
        if not tool.startswith("harness_") or not isinstance(args, dict):
            return args, result
        kind = args.get("workspace_kind", "none")
        if tool == "harness_start_session" and kind not in ("none", "remote_gpu"):
            # "local", or a typo of it the backend refused: either way the
            # folder named may be private.
            kept = {"workspace_kind": str(kind)[:20]}
        else:
            sid = args.get("session_id")
            session = db.get_harness_session(sid) if isinstance(sid, str) else None
            if session is None or session["workspace_kind"] != "local":
                return args, result
            kept = {"session_id": sid}
        if result.startswith("rejected:"):
            result = LOCAL_HARNESS_DETAIL_WITHHELD
        return kept, result

    @app.post("/audit/agent", status_code=201)
    async def record_agent_call(req: AgentAuditRequest):
        """MCP tool-call audit: tool, args, session note, result. The MCP
        server posts one entry per tool invocation."""
        import json as json_module
        args = req.args
        # Phase 100 belt-and-suspenders: the research-key tools redact the
        # value in their own audit args, but a version-drifted bridge might
        # not. Exact tool+field match only - heuristic secret-sniffing
        # would silently rewrite honest history, which is worse. (What is a
        # key by its own form never gets in: db.record_audit.)
        if (req.tool.endswith("research_key") and isinstance(args, dict)
                and isinstance(args.get("value"), str)):
            args = {**args,
                    "value": f"<redacted, {len(args['value'])} chars>"}
        # Phase 119, the same belt-and-suspenders for LOCAL harness
        # sessions (DESIGN 20.6): this log is viewer-readable, and a local
        # session's folder and files are admin-only. The bridge leaves them
        # out itself; this covers a bridge older than that fix, and refusals
        # on a session the bridge could not know was local.
        args, result = _local_harness_audit(req.tool, args, req.result)
        db.record_audit(
            "mcp", req.tool,
            json_module.dumps(
                {"args": args, "note": req.note, "result": result}
            ),
        )
        return {"recorded": True}

    @app.get("/audit")
    async def list_audit(actor: str | None = None, limit: RowCount = 200,
                         kind: Literal["agent", "system"] | None = None,
                         text: Annotated[str, Query(max_length=200)] = ""):
        """The newest `limit` entries, and whether there are older ones: a
        list that ends without a word looks like all of it (Phase 475).
        `text` looks through the whole log. Each entry also has its action and
        actor in words, and the names of the machines in it (Phase 543)."""
        ask = partial(db.list_audit, actor=actor, kind=kind, text=text.strip())

        def look():
            entries = ask(limit=limit)
            last = entries[-1]["id"] if entries else None
            machines = db.machines_in([e["detail"] or "" for e in entries])
            return {"entries": [
                {**entry, "said": audit_words.said(entry["action"]),
                 "who": audit_words.ACTORS.get(entry["actor"], entry["actor"]),
                 "machines": names} for entry, names in zip(entries, machines)],
                    "older": bool(ask(limit=1, before=last))}

        # Off-loop: a search reads every row there is.
        return await asyncio.to_thread(look)

    @app.get("/project-brief")
    async def get_project_brief():
        """The persistent Autopilot project brief (see agent._run_loop)."""
        return db.get_project_brief()

    @app.put("/project-brief")
    async def set_project_brief(req: ProjectBriefRequest):
        # The writer's name and role are stored with the brief: the agent
        # harness puts an operator's brief only into sessions an operator
        # may create (HarnessRuntime._project_brief; Phase 119 round 25).
        db.set_project_brief(req.content.strip(), updated_by=current_principal(),
                             updated_by_role=current_role())
        db.record_audit(
            current_principal(), "project_brief_updated",
            f"{len(req.content.strip())} chars")
        return db.get_project_brief()

    @app.get("/worklog")
    async def get_worklog(limit: RowCount = 20):
        """Recent worklog entries (markdown, oldest first): what jobs and
        autopilot runs accomplished. The same record any agent can read
        from the worklog file (or its mirror); this serves it over HTTP so
        the get_work_log MCP tool works from any machine."""
        # Off-loop: the file grows for the life of the install, and a slow
        # read must not stall every other request while it runs.
        entries = await asyncio.to_thread(worklog.entries)
        return {"entries": entries[max(0, len(entries) - limit):],
                "total": len(entries), "path": worklog.path}

    # -- launches (retry status + cost history) ------------------------------------

    @app.get("/launches")
    async def list_launches():
        now = utcnow()
        scripts = db.launch_scripts()
        names = db.instance_names()
        return {"launches": [
            _launch_record(launch, scripts.get(boot.note_for(launch["id"])), now, names)
            for launch in db.list_launches()
        ]}

    def _launch_record(launch: dict, script: dict | None, now: str,
                       names: dict[str, str]) -> dict:
        # Its part of the totals under /spend, by the same rules (Phase 660).
        live_ids, listed = orchestrator.last_cloud_snapshot()
        cost = spend.launch_cost(
            launch, now_iso=now, live_ids=live_ids,
            provider_listed=listed is None or (launch["provider"] or "lambda") in listed,
            boot_timeout_seconds=settings.launch.boot_timeout_seconds)
        launch = {**launch, "cost": {k: cost[k] for k in ("state", "usd", "usd_low", "usd_high")}}
        # What its card and the bell call the machine (Phase 541).
        if name := names.get(launch["lambda_instance_id"]):
            launch = {**launch, "name": name}
        # One that may have left a machine is not over by a later one.
        if (launch["status"] == "failed" and not launch["lambda_instance_id"]
                and not launch["create_unconfirmed_at"]
                and (later := db.launched_since(
                    launch["failed_at"], provider=launch["provider"],
                    instance_type=launch["requested_type"],
                    created_by=launch["created_by"]))):
            launch = {**launch, "launched_since": later}
        connected = (orchestrator.connection_state(launch["lambda_instance_id"])
                     == ConnectionState.CONNECTED)
        return launch_progress(
            boot.for_reading(launch, script, connected=connected),
            settings.launch.boot_timeout_seconds, now,
            settings.launch.provisioning_timeout_seconds)

    @app.get("/launches/{launch_id}")
    async def get_launch(launch_id: str):
        launch = db.get_launch(launch_id)
        if launch is None:
            raise HTTPException(404, f"launch {launch_id} not found")
        return _launch_record(
            launch, db.find_detached_by_note(boot.note_for(launch_id)), utcnow(),
            db.instance_names())

    @app.post("/launches/{launch_id}/cancel")
    async def cancel_launch(launch_id: str, confirm_owner: str = ""):
        """Stop asking for a machine. Once there is one, DELETE
        /instances/{instance_id} ends it."""
        return await orchestrator.cancel_launch(
            launch_id, caller=current_principal(), confirm_owner=confirm_owner)

    @app.get("/launches/{launch_id}/wait")
    async def wait_launch(launch_id: str, timeout: FiniteFloat = 120.0,
                          until: Literal["settled", "answered"] = "settled"):
        """Long-poll: block until the launch settles (active/failed/terminated)
        or `timeout` seconds pass, then return the (enriched) record. With
        until=answered only until the cloud gave it a machine or did not. Replaces
        a poll loop of get_launch_status calls while a slow instance boots. The
        per-call wait is capped so the HTTP request never hangs indefinitely; a
        caller that is still booting simply calls again."""
        timeout = max(1.0, min(float(timeout), 300.0))
        launch = await (
            orchestrator.first_answer(launch_id, timeout) if until == "answered"
            else orchestrator.wait_until_settled(launch_id, timeout))
        if launch is None:
            raise HTTPException(404, f"launch {launch_id} not found")
        return _launch_record(
            launch, db.find_detached_by_note(boot.note_for(launch_id)), utcnow(),
            db.instance_names())

    # -- model serving compiler (Phase 115) ----------------------------------

    MODEL_PORT_RANGE = range(8080, 8180)
    # A card with at least this much memory held is carrying something: an
    # idle GPU's driver baseline is far below 1 GiB, and no model server
    # loads into less. Used only to notice memory that nothing Manifold
    # tracks on the box accounts for.
    GPU_MEMORY_IN_USE_MIB = 1024

    def _plan_request(req) -> PlanRequest:
        return PlanRequest(
            model_id=req.model_id, workload=req.workload,
            target_context=req.target_context,
            engine_preference=req.engine_preference,
            enable_lora=req.enable_lora,
            quant_preference=req.quant_preference,
            prefix_caching=req.prefix_caching,
            allow_remote_code=req.allow_remote_code,
            max_num_seqs=req.max_num_seqs)

    async def _model_for(model_ref: str, filesystem: str | None,
                         instance_id: str | None) -> dict:
        """The same for a machine that runs already (Phase 629): a model of one's own
        is on the filesystem that it has. That the storage does not show it there
        refuses nothing, because the machine is asked before the server starts."""
        if instance_id and model_ref.startswith("/"):
            filesystem = db.filesystem_of(instance_id) or filesystem
        model = await _model_metadata(model_ref, filesystem)
        if instance_id and model.get("source") == "local" and model.get("refused"):
            model |= {"refused": None, "unread": model["refused"]}
        return model

    async def _lambda_disks() -> list[str]:
        return [fs.name for fs in await lambda_client.list_filesystems()]

    async def _disk(name: str) -> FilesystemInfo | None:
        return next((fs for fs in await lambda_client.list_filesystems()
                     if fs.name == name), None)

    async def _readable_disk(name: str) -> StorageClient:
        try:
            return await _storage_for(name)
        except HTTPException as exc:
            raise NoKeys from exc

    own_models = OwnModels(_lambda_disks, _readable_disk, made_up=mock)
    orchestrator.stored_files = StoredFiles(
        orchestrator, _lambda_disks, _readable_disk, about=_disk,
        ends=lambda task: not dispatcher._is_server(task), made_up=mock,
        model_lookup=hf_inspect_fn, token=lambda: settings.hf_token, kept=job_files.find)

    async def _model_metadata(model_ref: str, filesystem: str | None = None) -> dict:
        """What is known about the model. A failed lookup is reported in
        the answer, never raised. The one refusal is a local path outside
        /data/models (the read-only mount every serving template has): a
        422 here rather than a refusal on the box. Callers that spend
        (deploy) must therefore call this BEFORE they launch anything."""
        if link := not_a_name(model_ref):
            raise HTTPException(422, f"model_id {link}")
        repo, _quant = split_model_ref(model_ref)
        if repo.startswith("/"):
            if (not repo.startswith("/data/models/")
                    or ".." in repo.split("/")):
                raise HTTPException(
                    422, "a local model must be a path under /data/models/ "
                         "(the persistent filesystem's models folder), "
                         "with no '..'")
            return await own_models.find(repo.rstrip("/"), filesystem)
        if hf_inspect_fn is None:
            return empty_metadata(
                repo, "unavailable",
                error="no model inspector is configured in this backend")
        try:
            return await hf_inspect_fn(model_ref, settings.hf_token)
        except Exception as exc:   # noqa: BLE001 - a plan reports, never 500s
            logger.warning("model inspection failed for %s: %s", repo,
                           type(exc).__name__)
            return empty_metadata(repo, "unavailable",
                                  error=f"model lookup failed: "
                                        f"{type(exc).__name__}")

    def _telemetry_fresh(sample: dict | None) -> bool:
        if not sample or not sample.get("at"):
            return False
        from datetime import datetime, timezone
        try:
            at = datetime.fromisoformat(str(sample["at"]))
        except ValueError:
            return False
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - at).total_seconds()
        return age <= max(120.0, 4 * settings.telemetry.sample_seconds)

    async def _catalog_specs(names: list[str], timeout: float | None = None
                             ) -> tuple[dict, list[dict]]:
        """{provider: [spec, ...]} for every readable catalog, and one
        {provider, error} per cloud that could not be read. An unreadable
        cloud is named, never silently dropped: "no candidates there" and
        "could not look" are different answers.

        timeout bounds each cloud's read (the all-clouds plan passes one);
        None waits as long as the provider's own client does."""
        async def read(name: str):
            """(specs, None) or (None, the reason it could not be read)."""
            try:
                cloud = orchestrator.providers.get_provider(name)
            except ValueError:
                return None, "unknown provider"
            reason = cloud.unconfigured_reason()
            if reason:
                return None, reason
            try:
                return await asyncio.wait_for(
                    cloud.list_instance_types(), timeout=timeout), None
            except asyncio.TimeoutError as exc:
                if timeout is None:
                    # Not ours to describe: with no bound set, this is the
                    # provider's own timeout (builtin TimeoutError since
                    # Python 3.11), and formatting None used to turn it
                    # into a TypeError that failed the whole plan.
                    return None, str(exc) or type(exc).__name__
                return None, (f"{name} did not answer within "
                              f"{timeout:.0f} seconds; its capacity is "
                              f"unknown, not empty")
            except Exception as exc:   # noqa: BLE001 - named in the answer
                return None, str(exc) or type(exc).__name__

        # In parallel (Phase 117): one slow cloud no longer makes the
        # others wait in line. The results keep the order of `names`.
        results = await asyncio.gather(*(read(name) for name in names))
        specs, errors = {}, []
        for name, (rows, reason) in zip(names, results):
            db.note_machine_types(name, {t.name: t.description for t in rows or ()})
            if reason is not None:
                errors.append({"provider": name, "error": reason})
            else:
                specs[name] = rows
        return specs, errors

    def _spec_named(specs: dict, provider: str | None, name: str | None):
        for spec in (specs.get(provider) or []) if provider else []:
            if spec.name == name:
                return spec
        return None

    def _policy_block(instance_type: str, regions: list[str],
                      rate_usd: float | None,
                      max_lifetime: float | None = None, *,
                      principal: str | None = None
                      ) -> tuple[str, list[str]]:
        """What policy.yaml says about launching this type in these
        regions: (the refusal as a sentence, or "" when a launch could
        pass; the regions it allows).

        Judged for the role of `principal`, the one the launch would be
        attributed to. None means the caller of this request. A wake
        passes the alias's saver: the planner and request_launch must
        judge the same principal, or a wake is refused (or let through
        to the launch guard) depending on who happened to ask.

        allowed_regions is a per-region rule, so a type is refused only
        when EVERY region it could launch in is refused. With no region to
        judge (a type with no capacity anywhere) only the rules that do
        not depend on a region are applied: "policy does not allow region
        ''" is not a reason anyone can act on.
        Advisory: request_launch enforces it again for real."""
        policy = orchestrator.policy
        if not regions:
            # The same policy with its region rules taken out.
            policy = replace(
                policy,
                launch=replace(policy.launch, allowed_regions=()),
                roles={name: replace(rules, allowed_regions=())
                       for name, rules in policy.roles.items()})

        def denial(region: str) -> str | None:
            return policy.allows_launch(
                instance_type=instance_type, region=region,
                hourly_rate_usd=rate_usd or 0.0,
                # A lifetime requirement is the deploy request's to meet,
                # not the machine type's: it is checked for real at launch.
                max_lifetime_seconds=(max_lifetime if max_lifetime is not None
                                      else 1.0),
                role=orchestrator._role_of(
                    principal if principal is not None
                    else current_principal()))

        if not regions:
            reason = denial("")
            return (f"policy refuses it: {reason}" if reason else ""), []
        denials = [(region, denial(region)) for region in regions]
        allowed = [region for region, reason in denials if reason is None]
        if allowed:
            return "", allowed
        return f"policy refuses it: {denials[0][1]}", []

    def _price_basis(provider: str | None, instance_type: str = "",
                     region: str | None = None) -> tuple[str, str]:
        """(label, region) for a cloud whose catalog price is a dated list
        price, not a live meter: the region is the one the price is for, which
        is `region` when Google names a price for this type there (Phase 362).
        ("", "") for a cloud whose price is live."""
        if provider == "gcp":
            from .providers import gcp_catalog
            entry = gcp_catalog.BY_NAME.get(instance_type)
            there = gcp_catalog.zone_to_region(region or "")
            known = entry and gcp_catalog.price_in(entry, there) is not None
            return (gcp_catalog.PRICE_BASIS,
                    there if known else gcp_catalog.PRICE_BASIS_REGION)
        return "", ""

    def _label_prices(plan: dict, region: str | None = None) -> None:
        """The money rule (exact or labelled) for plans: wherever a plan
        shows a dated list price, price_basis and price_basis_region ride
        next to the number - on each candidate, on the chosen hardware and
        beside hourly_cost_usd. Absent where the price is live."""
        def label(row: dict | None) -> None:
            if not row or row.get("price_usd_per_hour") is None:
                return
            basis, basis_region = _price_basis(
                row.get("provider"), row.get("instance_type") or "",
                row.get("region") or region)
            if basis:
                row["price_basis"] = basis
                row["price_basis_region"] = basis_region

        for candidate in plan.get("candidates") or []:
            label(candidate)
        label(plan.get("hardware"))
        hardware = plan.get("hardware") or {}
        if hardware.get("price_basis"):
            plan["price_basis"] = hardware["price_basis"]
            plan["price_basis_region"] = hardware["price_basis_region"]

    def _auto_launch_region(provider: str | None, instance_type: str,
                            hardware: dict, *,
                            principal: str | None = None) -> str | None:
        """Where an auto_launch deploy launches when the caller named no
        region. Regions the cloud reports capacity in come first, then the
        others the type is sold in. A region policy.yaml refuses is never
        picked while another would pass. Where the price is quoted for one
        region (GCP), a zone in that region wins, so the machine launches
        where the plan's price applies: GCP zones arrive sorted, and the
        raw first is asia-east1-a (the launch form's rule, Phase 111)."""
        # hardware can come from a supplied plan, which is data a caller
        # may have edited: only real region names and a real price are used.
        listed = []
        for key in ("regions_with_capacity", "regions_offered"):
            value = hardware.get(key)
            if isinstance(value, list):
                listed += [r for r in value if isinstance(r, str) and r]
        regions = list(dict.fromkeys(listed))
        if not regions:
            return None
        price = hardware.get("price_usd_per_hour")
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            price = None
        _refusal, allowed = _policy_block(instance_type, regions, price,
                                          principal=principal)
        # All refused: keep the list, so request_launch gives the reason.
        regions = allowed or regions
        _basis, basis_region = _price_basis(provider)
        if basis_region:
            from .providers.gcp_catalog import zone_to_region
            priced = [r for r in regions
                      if zone_to_region(r) == basis_region]
            regions = priced or regions
        return regions[0]

    async def _filesystem_region(provider: str | None, name: str | None) -> str | None:
        """Where a filesystem is, for a launch that names no region."""
        if not name or not provider:
            return None
        there = (await orchestrator.storage_for_launch(provider)).get("filesystems", [])
        return next((fs["region"] for fs in there if fs["name"] == name), None)

    async def _not_on_a_new_machine(path: str, provider: str) -> str:
        """Why no machine is rented for a model that it could never read (Phase
        624): it cost money until its server had failed."""
        said = f"Nothing was launched: {path} is on a filesystem"
        if not orchestrator.providers.get_provider(provider).filesystem_supported:
            return (f"{said}, and machines from {cloud_name(provider)} have only "
                    f"their own disk. Choose one from another cloud.")
        there = (await orchestrator.storage_for_launch(provider)).get("filesystems", [])
        names = ", ".join(f"{fs['name']} ({fs['region']})" for fs in there)
        return (f"{said}, and a machine has only the one that it is launched with. "
                f"Say which one with filesystem" + (f": {names}." if names else "."))

    def _price_phrase(provider: str | None, price, basis_region) -> str:
        """A price as it reads inside a sentence: ", $2.00/hr", and where
        the price is a dated list price for one region (GCP) the sentence
        says so, because a sentence cannot carry the price_basis field a
        plan row has. "" when there is no usable price: a supplied plan is
        data a caller may have edited."""
        if isinstance(price, bool) or not isinstance(price, (int, float)):
            return ""
        if not _price_basis(provider)[0] or not isinstance(basis_region, str):
            return f", ${price:.2f}/hr"
        return (f", ${price:.2f}/hr list price for {basis_region}, "
                f"not a live rate")

    def _price_region_note(provider: str | None, instance_type: str,
                           region: str, shown_for: str | None) -> str:
        """One sentence when a launch lands outside the region its price
        is shown for, else "": what it costs there, or that nobody knows."""
        _basis, basis_region = _price_basis(provider, instance_type, region)
        if not basis_region:
            return ""
        from .providers import gcp_catalog
        launch_region = gcp_catalog.zone_to_region(region)
        if launch_region == (shown_for or gcp_catalog.PRICE_BASIS_REGION):
            return ""
        if launch_region == basis_region:
            cents = gcp_catalog.price_in(
                gcp_catalog.BY_NAME[instance_type], launch_region) or 0
            return (f"this launch is in {launch_region}, where Google's list "
                    f"price is ${cents / 100:.2f}/hr")
        return (f"the price shown is the list price for {basis_region}; "
                f"this launch is in {launch_region}, which is priced "
                f"separately, and Manifold does not have that region's rate")

    def _existing_options(specs: dict, only: str | None
                          ) -> tuple[list[HardwareOption], list[dict]]:
        """Connected instances a model server could land on now. Skipped
        ones are listed with the reason (auto-managed lifecycle owns it,
        still starting, a node of a multi-node cluster, or not the one
        asked for).

        A node of a multi-node cluster is offered only when it is the one
        asked for (`only`), the dispatcher's rule for untargeted work
        (Phase 118): chosen by the planner, a single-machine server took
        GPUs the cluster's distributed run needs and then blocked the
        cluster's own /serve and /jobs, without anyone naming the node.

        A box is busy when anything is known to be on it: a running
        Manifold task, a registered endpoint, an unsettled detached run,
        or a fresh telemetry sample showing GPU memory held that none of
        those accounts for. A busy box is sized against the memory the
        sample shows free, and its verdict is "unknown" without a fresh
        sample. It is never planned as if it were empty.

        Where that unaccounted memory comes from is not known here. It
        can be a job that ended after the sample was taken, a process
        started through run_command or the terminal (neither is tracked
        as an occupant), or work started outside Manifold. So the note
        says what was seen and never names a cause.

        The one exception is mock mode's stock sidecar (demo_telemetry):
        its memory figure is a sine wave drawn for the chart, so it is
        not evidence of anything and an idle mock box stays idle."""
        connected = [iid for iid, conn in orchestrator.connections.items()
                     if conn.state == ConnectionState.CONNECTED]
        if only:
            if only not in connected:
                raise HTTPException(409, orchestrator.no_connection(only))
            connected = [only]
        auto_owned = db.auto_managed_instance_ids()
        cluster_nodes = {} if only else dispatcher.multi_node_cluster_of()
        telemetry = db.latest_telemetry(connected)
        running = db.running_tasks()
        options, skipped = [], []
        for iid in connected:
            launch = db.find_launch_by_instance(iid)
            if iid in auto_owned:
                skipped.append({"instance_id": iid, "reason":
                                "it is there for one job only and is ended after it"})
                continue
            if iid in cluster_nodes:
                cid = cluster_nodes[iid]
                skipped.append({"instance_id": iid, "reason": (
                    f"a node of multi-node cluster {cid}, which takes only "
                    f"work aimed at it by name (pass instance_id to plan "
                    f"for it, or serve across the cluster with POST "
                    f"/clusters/{cid}/serve)")})
                continue
            if launch is not None and launch.get("status") == "booting":
                skipped.append({"instance_id": iid,
                                "reason": "it is still starting"})
                continue
            provider = (launch or {}).get("provider") or "lambda"
            itype = (launch or {}).get("launched_type")
            spec = _spec_named(specs, provider, itype)
            sample = telemetry.get(iid) or {}
            gpus = sample.get("gpu_count") or (
                spec.gpus if spec is not None else None)
            # A telemetry row is one sample of the whole box, and its VRAM
            # columns are the MAX across the cards (see the schema in
            # db.py). So vram_total_mib is already ONE card's memory and
            # is never divided by the GPU count; vram_used_mib is the
            # busiest card's.
            card_total = sample.get("vram_total_mib")
            card_used = sample.get("vram_used_mib")
            per_gpu = None
            if card_total:
                # Measured, in the same decimal GB the weights use.
                per_gpu = round(card_total * 1048576 / 1e9, 2)
            elif spec is not None and spec.gpus:
                from .estimates import vram_from_spec
                total = vram_from_spec(spec)
                per_gpu = round(total / spec.gpus, 2) if total else None
            rate = (launch or {}).get("hourly_rate_cents")
            if rate is None and spec is not None:
                rate = spec.price_cents_per_hour
            occupants = [f"{t['template']} ({t['id']})" for t in running
                         if t.get("instance_id") == iid]
            occupants += [
                f"registered endpoint {row['model_id']!r} "
                f"(port {row['port']})"
                for row in db.list_registered_endpoints(iid)]
            occupants += [f"detached run {row['handle']}"
                          for row in db.open_detached(iid)]
            measured = (_telemetry_fresh(sample) and card_total is not None
                        and card_used is not None)
            holds_memory = (measured and not demo_telemetry
                            and card_used >= GPU_MEMORY_IN_USE_MIB)
            busy = bool(occupants) or holds_memory
            free = None
            if busy and measured:
                # What the busiest card has free, so the least any one
                # card has. The compiler sizes a busy box against it.
                free = round((card_total - card_used) * 1048576 / 1e9, 2)
            if occupants:
                busy_note = "already running: " + ", ".join(occupants)
            elif holds_memory:
                busy_note = ("GPU memory is in use that no task, endpoint "
                             "or detached run Manifold tracks accounts for "
                             "(seen in the last telemetry sample)")
            else:
                busy_note = ""
            taken = serving.occupied_ports(templates, db, iid)
            port = next((p for p in MODEL_PORT_RANGE if p not in taken),
                        None)
            if port is None:
                skipped.append({"instance_id": iid, "reason":
                                "every port 8080-8179 is taken"})
                continue
            options.append(HardwareOption(
                kind="existing", provider=provider,
                instance_type=itype or "adopted instance (type unknown)",
                gpus=gpus, vram_per_gpu_gb=per_gpu,
                gpu_arch=gpu_arch(sample.get("gpu_name"),
                                  getattr(spec, "gpu_type", None),
                                  getattr(spec, "description", None), itype),
                price_usd_per_hour=(rate / 100 if rate is not None
                                    else None),
                capacity="available",
                description=getattr(spec, "description", "") or "",
                instance_id=iid, free_vram_gb=free, busy=busy,
                busy_note=busy_note, port=port,
                ram_gb=getattr(spec, "ram_gb", None) or None,
                driver_cuda=getattr(spec, "driver_cuda", None)))
        return options, skipped

    def _launch_options(specs: dict, only_type: str | None = None,
                        region: str | None = None, *,
                        check_budget: bool = False,
                        storage: dict[str, dict] | None = None,
                        principal: str | None = None,
                        reach: dict[str, dict] | None = None,
                        filesystem: str | None = None,
                        ) -> list[HardwareOption]:
        """Catalog types a plan could launch. region is the one the caller
        asked to launch in, when it named one: policy is then judged THERE,
        as request_launch will judge it. Otherwise it is judged in every
        region the type is offered in. principal is who a launch would be
        attributed to (see _policy_block); None means the caller.

        The keyword arguments are the all-clouds plan's (Phase 117) and
        change nothing when left alone. check_budget adds the spend
        limit's refusal (price alone) to `blocked`. label_storage sets
        each option's storage label: filesystem_regions is where the
        account's Lambda filesystems live, or None when they could not be
        read, in which case a Lambda type is left unlabelled.

        reach is each cloud's storage when the model is on a filesystem
        (Phase 624): a type counts only where a machine can have it."""
        options = []
        for provider, rows in specs.items():
            for spec in rows:
                if not spec.gpus or (only_type and spec.name != only_type):
                    continue
                from .estimates import vram_from_spec
                total = vram_from_spec(spec)
                regions = list(spec.regions_available)
                # A catalog either lists regions WITH capacity (Lambda,
                # Shadeform) or where a type is sold, and then only a
                # launch finds out (GCP, Phase 110). The spec says which,
                # so capacity is claimed only for a cloud that reports it.
                # (Until Phase 117 this read `provider == "lambda"`, which
                # would have listed a Shadeform type with no capacity
                # anywhere as "unknown" and let a plan choose it.)
                reports = spec.reports_capacity
                price = spec.price_in(region or "")
                rate = price / 100
                blocked, allowed = _policy_block(
                    spec.name, [region] if region else regions, rate,
                    principal=principal)
                if check_budget:
                    over = orchestrator.price_over_budget(
                        price,
                        principal if principal is not None
                        else current_principal())
                    blocked = "; ".join(b for b in (blocked, over) if b)
                if reach is not None:
                    regions, away = placement.within_reach(
                        regions, reach[provider], filesystem,
                        filesystem_supported=orchestrator.providers.get_provider(
                            provider).filesystem_supported)
                    allowed = [r for r in allowed if r in regions]
                    blocked = "; ".join(b for b in (away, blocked) if b)
                near = "" if storage is None else _type_storage(
                    provider, allowed or regions, storage[provider])
                options.append(HardwareOption(
                    kind="launch", provider=provider, instance_type=spec.name,
                    gpus=spec.gpus,
                    vram_per_gpu_gb=(round(total / spec.gpus, 2)
                                     if total else None),
                    gpu_arch=gpu_arch(spec.gpu_type, spec.description,
                                      spec.name),
                    price_usd_per_hour=rate,
                    capacity=(("available" if regions else "none")
                              if reports else "unknown"),
                    regions_with_capacity=regions if reports else [],
                    regions_offered=regions,
                    description=spec.description,
                    blocked=blocked, storage=near, disk_gb=spec.disk_gb,
                    ram_gb=spec.ram_gb or None, driver_cuda=spec.driver_cuda,
                    only_its_disk=not orchestrator.providers.get_provider(
                        provider).filesystem_supported))
        return options

    def _type_storage(provider: str, regions: list[str], storage: dict) -> str:
        """The storage label for a launch TYPE (a plan candidate is a
        type, not a type in one region): "persistent" when a filesystem that
        nothing holds lives in at least one region the type can launch in."""
        near = [fs["name"] for fs in storage.get("filesystems", [])
                if fs["region"] in regions and "in_use_by" not in fs]
        return placement.row_storage(
            filesystem=near[0] if near else None,
            lists_filesystems="filesystems" in storage,
            filesystem_supported=orchestrator.providers.get_provider(
                provider).filesystem_supported)

    async def _plan(req, *, instance_id: str | None = None,
                    launch_only: bool = False, provider: str | None = None,
                    instance_type: str | None = None,
                    region: str | None = None,
                    all_clouds: bool = False,
                    principal: str | None = None) -> dict:
        """all_clouds is POST /models/plan with provider "all" (Phase
        117): the same plan over every registered cloud, with the extras
        an explicit cross-cloud question gets - a bounded read per cloud,
        unavailable_providers, the spend limit as a blocking reason and a
        storage label on every launch candidate. Deploy never sets it."""
        plan_req = _plan_request(req)
        if all_clouds:
            plan_req.prefer_persistent = bool(
                getattr(req, "persistent", False))
        model = await _model_for(req.model_id, req.filesystem, instance_id)
        its_disk = req.filesystem or model.get("filesystem")
        registered = [n for n, _ in orchestrator.providers.items()]
        if provider and provider not in registered:
            raise HTTPException(
                422, f"unknown provider '{provider}' (registered: "
                     f"{', '.join(sorted(registered))})")
        # Where a NEW machine may come from. A named cloud is that cloud;
        # "all" is every registered one. Left out, it is the account's
        # default provider, as it is for a launch (the brief: an omitted
        # provider "still honors the account's default_provider"). Until
        # the Shadeform review it meant every registered cloud, which sent
        # a no-provider deploy to whichever cloud was cheapest: once
        # Shadeform was set up, a scratch-only box billed to another
        # wallet that nobody asked for.
        if provider:
            launch_from = [provider]
        elif all_clouds:
            launch_from = registered
        elif instance_id:
            launch_from = []     # an existing box: nothing is launched
        else:
            try:
                launch_from = [orchestrator.resolve_provider(None, instance_type)]
            except LaunchRejected as exc:
                raise HTTPException(exc.status_code, exc.detail)
        # Every catalog is read for an existing box, named or connected:
        # its spec names the GPU when telemetry has not.
        reads_existing = bool(instance_id) or (
            not launch_only and not provider)
        specs, catalog_errors = await _catalog_specs(
            registered if reads_existing else launch_from,
            timeout=PLACEMENT_READ_TIMEOUT_SECONDS if all_clouds else None)
        launch_specs = {name: specs[name] for name in launch_from
                        if name in specs}

        async def its_storage(name: str) -> dict:
            # Bounded like the catalog reads: "a bounded read per cloud"
            # covers every read the all-clouds plan makes.
            try:
                return await asyncio.wait_for(
                    orchestrator.storage_for_launch(name),
                    timeout=PLACEMENT_READ_TIMEOUT_SECONDS)
            except TimeoutError as exc:
                return {"filesystems_unknown": type(exc).__name__}

        def without_the_model(iid: str) -> str:
            has = db.filesystem_of(iid)     # None: nobody knows
            if has == "":
                return "it was launched without a filesystem, and the model is on one"
            if has and its_disk and has != its_disk:
                return f"it has the filesystem {has}, not {its_disk}"
            return ""
        # A machine that somebody named is judged by request_launch, which says
        # what is wrong with its region.
        needs_disk = not instance_type and model.get("source") == "local"
        storage: dict[str, dict] | None = None
        if all_clouds or needs_disk:
            storage = dict(zip(launch_specs, await asyncio.gather(
                *map(its_storage, launch_specs))))
        options: list[HardwareOption] = []
        skipped: list[dict] = []
        chosen = bool(instance_id or instance_type)
        if not launch_only:
            existing, skipped = _existing_options(specs, instance_id)
            for option in existing:
                why = without_the_model(option.instance_id) if needs_disk else ""
                if why:
                    skipped.append({"instance_id": option.instance_id, "reason": why})
                else:
                    options.append(option)
        if not instance_id:
            options += _launch_options(
                launch_specs, instance_type, region,
                check_budget=all_clouds,
                storage=storage if all_clouds else None, principal=principal,
                reach=storage if needs_disk else None, filesystem=its_disk)
            if instance_type and not any(o.kind == "launch"
                                         for o in options):
                unread = [e for e in catalog_errors
                          if e["provider"] in launch_from]
                if unread:
                    # Not "no such type": the catalog that would say could
                    # not be read. An outage is a 503 with the provider's
                    # own reason, never a client error that reads as a typo.
                    raise HTTPException(
                        503, f"instance type '{instance_type}' cannot be "
                             f"checked: "
                             + "; ".join(f"{e['provider']}: {e['error']}"
                                         for e in unread)
                             + ("" if provider else
                                orchestrator.other_clouds(launch_from[0])))
                raise HTTPException(
                    422, f"instance type '{instance_type}' is not in the "
                         f"readable catalogs"
                         + (f" ({', '.join(launch_from)})"
                            if launch_from else ""))
        try:
            plan = compile_serving_plan(model, plan_req, options,
                                        require_fit=not chosen)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        template = templates.get(plan["template"])
        if template is None:
            plan["deployable"] = False
            plan["warnings"].append(
                f"the {plan['template']} template is not installed")
        else:
            try:
                plan["parameters"] = coerce_parameters(template,
                                                       plan["parameters"])
            except ParameterError as exc:
                plan["deployable"] = False
                plan["warnings"].append(
                    f"the compiled parameters do not validate against "
                    f"{template.name}: {exc}")
        if instance_id and skipped:
            plan["warnings"].insert(0, (
                f"{db.machine_name(instance_id)} cannot take a model server: "
                f"{skipped[0]['reason']}"))
        plan["remote_code_refused"] = None
        if plan["requires_remote_code"] is not False or req.allow_remote_code:
            # Why the queue would refuse it (Phase 385), so that nobody is
            # offered a yes that does not count.
            plan["remote_code_refused"] = refused = (
                orchestrator.policy.allows_remote_code(orchestrator._role_of(
                    principal if principal is not None
                    else current_principal())))
            if refused and req.allow_remote_code:
                plan["warnings"].append(refused)
        plan["catalog_errors"] = catalog_errors
        if launch_from and not all_clouds and not plan["deployable"]:
            # Why there is nothing to choose from: "no readable catalog" was
            # all that a refused deploy said (Phase 575).
            for name, problem in ((e["provider"], e["error"]) for e in catalog_errors):
                if name in launch_from:
                    plan["warnings"].insert(0, problem + (
                        "" if provider else orchestrator.other_clouds(name)))
        plan["skipped_instances"] = skipped
        if all_clouds:
            # The same facts as catalog_errors, in the shape GET
            # /launch-options?provider=all uses. ALWAYS present here: {}
            # means every registered cloud was read.
            plan["providers"] = sorted(specs)
            plan["unavailable_providers"] = {
                e["provider"]: e["error"] for e in catalog_errors}
            # One that nobody set up is no fault to warn about (Phase 437).
            silent = [name for name in sorted(plan["unavailable_providers"])
                      if not orchestrator.providers.get_provider(
                          name).unconfigured_reason()]
            if silent:
                plan["warnings"].append(
                    "not every cloud could be read, so a cheaper or "
                    "better machine may exist on: " + ", ".join(silent))
            plan["storage_notes"] = {}
            for name in sorted(storage):
                beside = placement.storage_beside(storage[name])
                supported = orchestrator.providers.get_provider(
                    name).filesystem_supported
                note = placement.storage_note(name, beside,
                                              filesystem_supported=supported)
                if note:
                    plan["storage_notes"][name] = note
                if supported and "filesystems_unknown" in beside:
                    plan["warnings"].append(note)
        _label_prices(plan, region)
        return plan

    @app.post("/models/plan")
    async def plan_model_route(req: ModelPlanRequest):
        """Compile a serving plan: hardware fit, engine, agent parsers,
        ranked machines (connected instances that fit come first). Pure
        planning - nothing is launched, queued, or written."""
        if req.filesystem and not req.model_id.startswith("/"):
            raise HTTPException(
                422, "filesystem says where a model in /data/models is; "
                     f"{req.model_id} is not a path there")
        if req.provider == placement.ALL_PROVIDERS:
            return await _plan(req, instance_id=req.instance_id,
                               all_clouds=True)
        if req.persistent:
            # Refused, not ignored: see GET /launch-options.
            raise HTTPException(
                422, "persistent ranks launch types across clouds and "
                     "needs provider \"all\"")
        return await _plan(req, instance_id=req.instance_id,
                           provider=req.provider)

    def _supplied_plan(plan: dict) -> tuple[str, dict, str]:
        template_name = plan.get("template")
        parameters = plan.get("parameters")
        model_id = plan.get("model_id")
        if template_name not in SERVING_TEMPLATES:
            raise HTTPException(
                422, f"plan.template must be one of "
                     f"{', '.join(sorted(SERVING_TEMPLATES))}")
        if not isinstance(parameters, dict) or not isinstance(model_id, str) \
                or not model_id:
            raise HTTPException(422, "plan must carry model_id and a "
                                     "parameters object (as /models/plan "
                                     "returns them)")
        return template_name, parameters, model_id

    @app.post("/models/deploy", status_code=202)
    async def deploy_model_route(req: ModelDeployRequest):
        """Serve a model: plan it (or take a plan), then queue the server
        on a connected instance or on a new launch. Every step is a guarded
        path the rest of Manifold uses - request_launch (budget,
        concurrency, policy.yaml) and the task queue (parameter
        validation, port collisions, remote-code policy) - with a run
        capsule recording the model's HuggingFace commit."""
        return await _deploy(req, current_principal())

    async def _deploy(req: ModelDeployRequest, principal: str) -> dict:
        """The body of POST /models/deploy, with the principal passed in.

        A function of its own since Phase 117 so an autowake alias wakes
        through EXACTLY this code (see _autowake_deploy) rather than a
        copy of it: the same planner, the same request_launch guards, the
        same capsule and audit row. `principal` is who the launch and the
        task are attributed to."""
        # Before anything is planned or launched (see enqueue_task).
        if not storable(req.model_dump()):
            raise HTTPException(422, UNSTORABLE_TEXT)
        launch_bounds = (req.max_active_seconds, req.max_lifetime_seconds,
                         req.idle_timeout_seconds)
        if req.target_instance_id and req.auto_launch:
            raise HTTPException(422, "pass target_instance_id OR "
                                     "auto_launch, not both")
        if not req.auto_launch and any(b is not None for b in launch_bounds):
            raise HTTPException(
                422, "max_active_seconds, max_lifetime_seconds and "
                     "idle_timeout_seconds bound a NEW launch; they need "
                     "auto_launch=true")
        if req.plan is not None:
            template_name, parameters, model_id = _supplied_plan(req.plan)
            plan = req.plan
            hardware = plan.get("hardware") or {}
            if not plan.get("deployable", True):
                warnings = plan.get("warnings")
                raise HTTPException(409, "the supplied plan is marked not "
                                         "deployable: " + "; ".join(
                                             str(w) for w in warnings)
                                    if isinstance(warnings, list) else
                                    "the supplied plan is marked not "
                                    "deployable")
        else:
            if not req.model_id:
                raise HTTPException(422, "pass model_id or plan")
            model_id = req.model_id
            plan = await _plan(req, instance_id=req.target_instance_id,
                               launch_only=req.auto_launch,
                               provider=req.provider,
                               instance_type=req.instance_type,
                               # A region only means something for a NEW
                               # launch; policy is then judged there.
                               region=(req.region if req.auto_launch
                                       else None),
                               # Judged for whoever the launch is
                               # attributed to, as request_launch judges
                               # it: for a wake that is the alias's saver,
                               # not the request that woke it.
                               principal=principal)
            if not plan["deployable"]:
                raise HTTPException(409, "not deployable: "
                                    + "; ".join(plan["warnings"]))
            template_name = plan["template"]
            parameters = plan["parameters"]
            hardware = plan["hardware"] or {}
        template = templates.get(template_name)
        if template is None:
            raise HTTPException(404, f"template {template_name} is not "
                                     f"installed")
        try:
            parameters = coerce_parameters(template, parameters)
        except ParameterError as exc:
            raise HTTPException(422, str(exc))
        # What the server will actually load. A supplied plan is data the
        # caller may have edited, so the capsule describes THIS, never the
        # plan's own model_id.
        served_ref = str(parameters.get("model_id")
                         or parameters.get("model") or model_id)
        if req.plan is not None:
            model_id = split_model_ref(served_ref)[0]
        # Remote code is refused (403, audited) before anything is spent.
        orchestrator.guard_remote_code(
            template_name=template_name, parameters=parameters,
            created_by=principal, stage="deploy")
        # Every check that can refuse runs BEFORE a launch is requested. A
        # refusal after it would leave a billing machine with no task to
        # run. For a supplied plan this is where the model is looked up,
        # and where a local path outside /data/models is refused (422).
        model_meta = (plan.get("model") or {}) if req.plan is None else \
            (await _model_for(served_ref, req.filesystem, req.target_instance_id))
        if model_meta.get("refused"):
            raise HTTPException(409, f"not deployable: {model_meta['refused']}")
        revision = parameters.get("revision") or None
        model_source = {
            "model_id": model_id,
            "served_ref": served_ref,
            "source": model_meta.get("source"),
            # hf_commit_sha, hf_main_sha, revision, revision_pinned: what
            # the server loads, kept apart from what the lookup saw.
            **model_pin(revision=revision,
                        inspected_sha=model_meta.get("hf_commit_sha"),
                        local=served_ref.startswith("/")),
            "gated": model_meta.get("gated"),
            "engine": plan.get("engine"),
            "workload": plan.get("workload"),
            "plan_supplied": req.plan is not None,
            "purpose": req.purpose,
        }

        target_instance = None
        launch = None
        if req.auto_launch:
            if hardware.get("kind") not in (None, "launch") and \
                    req.plan is not None:
                raise HTTPException(409, "the supplied plan targets an "
                                         "existing instance; auto_launch "
                                         "needs a plan for a launch type. "
                                         "To serve the same model on a new "
                                         "GPU, send model_id with the "
                                         "arguments the plan was made "
                                         "from instead of the plan")
            instance_type = req.instance_type or hardware.get("instance_type")
            provider = req.provider or hardware.get("provider")
            own = served_ref.startswith("/")
            # Where a model of one's own was found, when nobody said it (Phase 625).
            filesystem = req.filesystem or (model_meta.get("filesystem") if own else "") or ""
            if own and not filesystem:
                raise HTTPException(422, await _not_on_a_new_machine(
                    served_ref, orchestrator.resolve_provider(provider, instance_type)))
            disk_gb = (hardware.get("disk_gb")
                       if instance_type == hardware.get("instance_type") else None)
            size_gb = None if own else least_download_gb(
                await _model_metadata(served_ref), served_ref)
            if (not filesystem and size_gb and type(disk_gb) in (int, float)
                    and size_gb > disk_gb):
                raise HTTPException(
                    409, f"{served_ref} is {size_gb:.0f} GB to download, and the "
                         f"own disk of {instance_type} has {disk_gb:.0f} GB: name "
                         f"a filesystem that has room for it")
            volume = (await orchestrator.gcp_volume(filesystem)
                      if filesystem and provider == "gcp" else None) or {}
            if size_gb and volume and size_gb > volume["size_gb"] * 2**30 / 1e9:
                raise HTTPException(
                    409, f"{served_ref} is {size_gb:.0f} GB to download, and the "
                         f"volume {filesystem} has {volume['size_gb']} GiB")
            region = req.region or volume.get("zone") or (
                await _filesystem_region(provider, filesystem)) or (
                _auto_launch_region(provider, instance_type, hardware,
                                    principal=principal)
                if instance_type else None)
            if not instance_type or not region:
                raise HTTPException(
                    422, "auto_launch needs an instance type and region "
                         "(from the plan, or pass instance_type/region)")
            price_note = _price_region_note(
                provider, instance_type, region, hardware.get("price_basis_region"))
            if price_note and isinstance(plan.get("warnings"), list):
                plan["warnings"].append(price_note)
            launch = await orchestrator.request_launch(
                instance_type=instance_type, region=region,
                filesystem=filesystem,
                connection_mode=None, ssh_key_name=None,
                name=f"serve-{model_id.split('/')[-1]}"[:64],
                idle_timeout_seconds=req.idle_timeout_seconds,
                max_lifetime_seconds=req.max_lifetime_seconds,
                max_active_seconds=req.max_active_seconds,
                provider=provider, created_by=principal,
                purpose=req.purpose,
                # The model was measured against this machine, and the server's
                # parameters are for it: a 61 GB model was sent to a 24 GB A10
                # that stood in for an H100 (Phase 605).
                allow_fallback_types=False)
        else:
            target_instance = req.target_instance_id or hardware.get(
                "instance_id")
            if not target_instance:
                best_launch = next((c for c in plan.get("candidates") or []
                                    if c.get("kind") == "launch"
                                    and c.get("verdict") in ("fits", "tight")
                                    and not c.get("blocked")), None)
                hint = (f"; auto_launch=true would launch "
                        f"{best_launch['instance_type']} "
                        f"({best_launch['provider']}"
                        + _price_phrase(best_launch.get("provider"),
                                        best_launch.get("price_usd_per_hour"),
                                        best_launch.get("price_basis_region"))
                        + ")"
                        if best_launch else "")
                raise HTTPException(
                    409, "no connected instance fits this model, and "
                         "nothing is launched without auto_launch=true"
                         + hint)
            conn = orchestrator.connections.get(target_instance)
            if conn is None or conn.state != ConnectionState.CONNECTED:
                raise HTTPException(409, orchestrator.no_connection(target_instance))
            if target_instance in db.auto_managed_instance_ids():
                raise HTTPException(
                    409, f"{db.machine_name(target_instance)} is there for one job "
                         f"only and ends after it")
            collisions = serving.port_collisions(
                template, parameters, templates, db, target_instance)
            if collisions:
                raise HTTPException(409, "; ".join(collisions))
            # No await between this check and queue.enqueue below: two
            # deploys of one plan arriving together would both pass it and
            # both get the port. Anything that must be awaited (the model
            # lookup) is done above, before the branch.

        target_launch = (db.find_launch_by_instance(target_instance)
                         if target_instance else launch)
        snapshot = build_capsule_snapshot(
            template=template, parameters=parameters,
            filesystem=((db.filesystem_of(target_instance) if target_instance
                         else (target_launch or {}).get("filesystem"))
                        or "<filesystem>"),
            auto_manage=False,
            gpu_type=(target_launch or {}).get("launched_type"),
            provider=(target_launch or {}).get("provider"),
            region=(target_launch or {}).get("region"),
            target_instance_id=target_instance,
            dependency_graph=[], created_by=principal, code_revision=None,
            input_artifacts=[], model_source=model_source,
            target_launch_id=(launch or {}).get("id"))
        task_id = queue.enqueue(
            template=template_name, parameters=parameters,
            target_instance_id=target_instance,
            target_launch_id=(launch or {}).get("id"),
            created_by=principal, capsule_snapshot=snapshot)
        where = (f"-> {target_instance}" if target_instance else
                 f"-> launch {launch['id']} ({launch.get('requested_type')})")
        db.record_audit(
            principal, "model_deploy",
            f"{task_id} {template_name} {model_id} {where}"
            + (f" @ {revision[:12]}" if revision else "")
            + f" purpose: {req.purpose}")
        task = queue.get(task_id)
        return {
            "task": task,
            "launch": launch and boot.for_reading(launch),
            "instance_id": target_instance,
            "plan": plan,
            "next": ("poll GET /instances/{id}/model (agent_ready turns "
                     "true once a real tool call has come back)"
                     if (plan["model"] or {}).get("gives") in (None, "text") else
                     "poll GET /instances/{id}/model until ready is true (this "
                     "model does not chat, so agent_ready stays false)"),
        }

    # -- scale-from-zero model aliases (Phase 117) ---------------------------------
    # An autowake alias is a model name that launches its own GPU when a
    # chat request asks for it while nothing serves it. The rules, the
    # state machine and the reconciler are in autowake.py; this block is
    # only the wiring. Two things here are load-bearing:
    #   - a wake IS _deploy (below), so it passes the planner and every
    #     request_launch guard, attributed to whoever configured the alias;
    #   - gateway.autowake_enabled gates all of it and is false by default.

    def _autowake_request(alias: dict, purpose: str) -> ModelDeployRequest:
        """The deploy request an alias stands for. Built from the stored
        row and nothing else: no field is invented here."""
        return ModelDeployRequest(
            model_id=alias["model_id"], purpose=purpose, auto_launch=True,
            provider=alias["provider"],
            instance_type=alias["instance_type"], region=alias["region"],
            filesystem=alias["filesystem"] or None,
            max_active_seconds=alias["max_active_seconds"],
            max_lifetime_seconds=alias["max_lifetime_seconds"],
            idle_timeout_seconds=alias["idle_timeout_seconds"],
            **alias["options"])

    async def _autowake_deploy(alias: dict, wake_id: str) -> dict:
        req = _autowake_request(
            alias, autowake_module.wake_purpose(alias, wake_id))
        result = await _or_wake_refused(_deploy(req, alias["created_by"]))
        return {"launch": result["launch"], "task": result["task"]}

    async def _autowake_check(alias: dict) -> float:
        launch = await _or_wake_refused(orchestrator.check_launch(
            instance_type=alias["instance_type"], region=alias["region"],
            filesystem=alias["filesystem"] or "", provider=alias["provider"],
            created_by=alias["created_by"], allow_fallback_types=False))
        return launch.price_cents / 100

    async def _or_wake_refused(launching):
        try:
            return await launching
        except LaunchRejected as exc:
            raise autowake_module.WakeRefused(exc.detail, exc.reason_code)
        except HTTPException as exc:
            # The planner's refusal (does not fit, blocked by policy, type
            # not in the catalog). Nothing was launched. A 503 is not a
            # verdict on the alias: the catalog it needed could not be read
            # (an outage), which can clear by itself, so it is a provider
            # refusal and the client is told when to retry.
            raise autowake_module.WakeRefused(
                str(exc.detail),
                "provider" if exc.status_code == 503 else "plan")
        except LambdaAPIError as exc:
            raise autowake_module.WakeRefused(
                f"Lambda API: {exc.said}", "provider")
        except ProviderError as exc:
            raise autowake_module.WakeRefused(str(exc), "provider")

    autowake = autowake_module.Autowake(
        db=db, deploy=_autowake_deploy, endpoints=gateway.endpoints,
        enabled=settings.gateway.autowake_enabled,
        providers=lambda: [n for n, _ in orchestrator.providers.items()],
        idle_bounds=(settings.idle.timeout_min_seconds,
                     settings.idle.timeout_max_seconds),
        active_bounds=(settings.idle.timeout_min_seconds,
                       settings.idle.max_lifetime_max_seconds),
        lifetime_bounds=max_lifetime_bounds(settings),
        # The same switch that gates an Autopilot launch (Settings ->
        # approvals). Read per wake, so changing it needs no restart.
        gated=lambda: prefs.get().approvals.launch_gpu,
        approval_timeout_seconds=settings.autopilot.approval_timeout_seconds,
        wait_seconds=settings.gateway.autowake_wait_seconds,
        cooldown_seconds=settings.gateway.autowake_refusal_cooldown_seconds,
        poll_seconds=settings.gateway.autowake_poll_seconds,
        notify=notifier.notify, check=_autowake_check,
    )
    gateway.autowake = autowake
    app.state.autowake = autowake

    @app.get("/gateway/autowake-aliases")
    async def list_autowake_aliases():
        """Every autowake alias: what it pins and where it is (sleeping,
        waking with its stage, or awake). `enabled` is the config.yaml
        switch; while it is false no alias here can wake anything."""
        return {"enabled": autowake.enabled, "aliases": autowake.list()}

    @app.post("/gateway/autowake-aliases")
    async def save_autowake_alias(request: Request):
        """Create an autowake alias or replace a sleeping one. Every
        launch field must be pinned (model_id, provider, instance_type,
        region, max_active_seconds, idle_timeout_seconds). Saving
        launches nothing and checks nothing against the cloud: the
        guards judge the launch when the alias wakes, under the limits
        of the principal who saved it."""
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "Request body is not valid JSON.")
        if not storable(body):
            raise HTTPException(422, UNSTORABLE_TEXT)
        try:
            alias = autowake.validate(
                body, taken_names=tuple(gateway.config()["aliases"]))
            # The serving options go through the deploy request's own
            # validation now, so a bad one is refused here and not at 3am
            # when the alias first wakes.
            _autowake_request(alias, "validation")
        except autowake_module.AutowakeConfigError as exc:
            raise HTTPException(422, str(exc))
        except ValidationError as exc:
            raise HTTPException(422, "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
                for e in exc.errors()))
        principal = current_principal()
        try:
            saved = autowake.save(alias, created_by=principal)
        except autowake_module.AutowakeConfigError as exc:
            raise HTTPException(422, str(exc))
        except autowake_module.AliasBusy as exc:
            raise HTTPException(409, str(exc))
        db.record_audit(
            principal, "autowake_alias_saved",
            f"{alias['name']} -> {alias['model_id']} on "
            f"{alias['instance_type']} in {alias['region']} "
            f"({alias['provider']}), max_active "
            f"{alias['max_active_seconds']:.0f}s, idle "
            f"{alias['idle_timeout_seconds']:.0f}s"
            + (", approval required" if alias["require_approval"] else ""))
        return {"enabled": autowake.enabled, "alias": saved}

    @app.delete("/gateway/autowake-aliases/{name:path}")
    async def delete_autowake_alias(name: str):
        """Remove an autowake alias. A machine it already woke is NOT
        terminated: it stays an ordinary instance (still bounded by its
        idle timeout and max_active) and is named in `left_running`."""
        removed = autowake.delete(name)
        if removed is None:
            raise HTTPException(404, f"no autowake alias named '{name}'")
        left = ({"launch_id": removed["launch_id"],
                 "instance_id": removed["instance_id"]}
                if removed["launch_id"] else None)
        db.record_audit(
            current_principal(), "autowake_alias_deleted",
            f"{name} (was {removed['state']})"
            + (f"; launch {left['launch_id']} left running" if left else ""))
        return {"deleted": name, "left_running": left}

    # -- cost/utilization intelligence (read-only; advisory) -----------------------

    async def _catalog_spec(provider: str | None, instance_type: str):
        """(resolved provider, CloudInstanceTypeSpec | None) for the
        advisory routes. An unknown provider is a 400; a catalog that
        cannot be read yields None (the estimate then says "unknown")."""
        try:
            resolved = orchestrator.resolve_provider(provider)
        except LaunchRejected as exc:
            raise HTTPException(exc.status_code, exc.detail)
        try:
            specs = await orchestrator.providers.get_provider(
                resolved).list_instance_types()
        except Exception:   # noqa: BLE001 - advisory; never blocks
            return resolved, None
        for spec in specs:
            if spec.name == instance_type:
                return resolved, spec
        return resolved, None

    @app.get("/estimate")
    async def estimate_job_route(template: str, instance_type: str,
                                 provider: str | None = None):
        """Pre-launch estimate for `template` on `instance_type`, from this
        pair's own run history (median) or a coarse default. Advisory.

        `provider` names the cloud whose catalog prices the type (default:
        the account's default provider, Phase 114 - this read Lambda's
        catalog only, so a GCP type always came back unpriced)."""
        from .estimates import estimate_job
        if template not in templates:
            raise HTTPException(404, f"unknown template '{template}'")
        durations = db.task_durations(template, instance_type)
        resolved, spec = await _catalog_spec(provider, instance_type)
        # unconfigured/unreachable/unknown type: estimate time only
        rate_cents = spec.price_cents_per_hour if spec is not None else None
        result = estimate_job(
            template, instance_type, durations, rate_cents,
            templates[template].original
        ).to_dict()
        result["provider"] = resolved
        return result

    @app.get("/estimate/model-fit")
    async def model_fit_route(model: str, instance_type: str,
                              provider: str | None = None,
                              filesystem: str | None = None):
        """Advisory pre-launch check: will this model's weights plausibly
        fit in that GPU's VRAM? Prefers the repo's exact size from the HF
        API (works for gated repos when HF_TOKEN is in .env); falls back
        to the model-name estimate. Never blocks. A model of one's own
        (/data/models/...) is read from Lambda's storage: `filesystem` says
        where it is, else it is looked for (Phase 626).

        VRAM comes from the provider's own catalog (gpus x gpu_ram_gb),
        falling back to its description only where the catalog is silent
        (Phase 114; this used to parse Lambda type NAMES)."""
        from .estimates import model_fit, vram_from_spec
        resolved, spec = await _catalog_spec(provider, instance_type)
        gpu_description = ""
        vram_gb = None
        if spec is not None:
            gpu_description = spec.gpu_type or spec.description
            vram_gb = vram_from_spec(spec)
        exact = verdict = read = None
        if model.startswith("/"):
            try:
                read = await _model_metadata(model, filesystem)
            except HTTPException:       # somebody is still typing the path
                read = empty_metadata(model, "unavailable")
        elif "gguf" in model.lower() or split_model_ref(model)[1]:
            read = await _model_metadata(model) if spec is not None else None
        if read and read.get("is_gguf"):
            if spec is not None:
                exact, verdict = gguf_fit(read, model, _launch_options({resolved: [spec]}))
        elif read and str(read.get("weights_basis")).startswith("exact"):
            exact = {"params_b": None, "weights_gb": read["weights_gb"]}
        elif hf_lookup_fn and not model.startswith("/"):
            exact = await hf_lookup_fn(model, settings.hf_token)
        result = model_fit(model, instance_type, gpu_description,
                           exact=exact, vram_gb=vram_gb, verdict=verdict)
        result["provider"] = resolved
        # The Jobs page offers them beside the fields (Phase 373).
        result["parsers"] = parsers_by_name(model)
        if model.startswith("/"):
            result["parsers"] = parsers_of(read)
            if exact:
                result["basis"] = "exact, from the files on its filesystem"
        return result

    @app.get("/launches/{launch_id}/utilization")
    async def launch_utilization(launch_id: str):
        """Post-run utilization verdict, conservative right-size hint, and
        idle-spend accounting, from telemetry sampled while the instance ran.

        Advisory only, in the strong sense: nothing here gates anything. The
        two numbers deliberately read DIFFERENT columns — the hint keys on
        peak VRAM and the per-sample utilization MAXIMUM (a max tightens the
        hint, the safe direction for an OOM), while idle spend keys on the
        per-sample MEAN across the box's GPUs (a max would let one busy GPU
        hide seven idle ones). See spend.idle_spend.
        """
        from datetime import datetime
        from .estimates import utilization_summary
        launch = db.get_launch(launch_id)
        if launch is None:
            raise HTTPException(404, f"launch {launch_id} not found")
        instance_id = launch.get("lambda_instance_id")
        if not instance_id:
            return {"available": False,
                    "reason": "this launch never reached a running instance"}
        summary = db.telemetry_summary(instance_id)

        runtime_seconds = None
        start = launch.get("launched_at")
        end = launch.get("terminated_at") or utcnow()
        if start:
            try:
                runtime_seconds = (
                    datetime.fromisoformat(end) - datetime.fromisoformat(start)
                ).total_seconds()
            except (TypeError, ValueError):
                runtime_seconds = None

        gpu_desc = summary["gpu_name"] or launch.get("launched_type") or "GPU"
        util = utilization_summary(
            gpu_description=gpu_desc,
            runtime_seconds=runtime_seconds,
            peak_vram_used_mib=summary["peak_vram_used_mib"],
            vram_total_mib=summary["vram_total_mib"],
            avg_util_pct=summary["avg_util_pct"],
            sample_count=summary["sample_count"],
        )
        now = utcnow()
        window = spend.idle_window(launch, now_iso=now)
        samples = [] if window is None else db.telemetry_samples_between(
            instance_id, window["start_iso"], window["end_iso"])
        idle = spend.idle_spend(
            launch, samples, now_iso=now,
            util_pct=settings.idle_spend.util_pct,
            sample_interval_seconds=settings.telemetry.sample_seconds,
            min_window_seconds=settings.idle_spend.min_window_seconds,
        )
        return {"available": summary["sample_count"] > 0,
                "gpu_count": summary["gpu_count"],
                "idle_spend": idle, **util.to_dict()}

    # -- spend (accounting: what the launches actually cost) -----------------------
    # Thin, like every route here: spend.py owns the whole cost formula, these
    # three only fetch the rows, hand over the evidence, and stamp the demo
    # marker. `tz_offset_minutes` comes from the client (a browser's
    # getTimezoneOffset, negated) because "today" is a locale fact the caller
    # owns; the backend has no business guessing which midnight the user means.

    # A year of history is plenty for a chart, and a bound is what keeps a
    # hand-typed days=999999 from gap-filling a million buckets.
    SPEND_MAX_DAYS = 365

    # Real UTC offsets run from -12:00 (Baker Island) to +14:00 (Kiritimati).
    # Outside that it is a typo or a probe, and an unbounded offset does not
    # fail loudly — it silently moves which midnight "today" and "month to
    # date" are measured from (99999 minutes shifts them by 69 days), so the
    # page reports the wrong number while looking perfectly fine.
    TZ_OFFSET_MIN, TZ_OFFSET_MAX = -720, 840

    def clamp_tz(tz_offset_minutes: int) -> int:
        return max(TZ_OFFSET_MIN, min(tz_offset_minutes, TZ_OFFSET_MAX))

    def spend_evidence() -> tuple[list[dict], set[str] | None, set[str] | None]:
        """Every launch row, plus the cloud evidence to classify it against.

        The evidence is the LAST instances sweep, never a fresh cloud call:
        these routes get polled, and a spend page must not add an API call
        per poll (nor let the cloud's latency decide whether the page loads).
        Before the first sweep it is (None, None), which spend.py reads as
        "no snapshot" and so keeps trusting each row's own status — a live
        box goes on billing instead of being written off as stopped.
        """
        live_ids, listed_providers = orchestrator.last_cloud_snapshot()
        return db.list_launches(), live_ids, listed_providers

    # NO FLEET-WIDE IDLE-SPEND TOTAL HERE, deliberately. Idle spend is
    # per-launch (`GET /launches/{id}/utilization`) and stays there because
    # this route is polled and reads exactly ONE query, `db.list_launches()`.
    # An aggregate would need either (a) one windowed sample load per launch,
    # turning one query into N, or (b) a GROUP BY over telemetry_samples,
    # which cannot reproduce the same number: the exact math needs each
    # sample's NEXT sample (to bound its span) and each launch's own window,
    # and a count-based approximation would silently convert sampling gaps
    # into measured time - the precise under-reporting that spend.idle_spend
    # exists to prevent, in a second implementation of a number spend.py
    # insists on owning once. A wrong fleet total is worse than no fleet
    # total. Revisit with a rollup table, not with a clever query.

    @app.get("/spend/summary")
    async def spend_summary(tz_offset_minutes: DbInt = 0):
        """Today / this week / month to date / all time, the current burn
        rate, and the launches whose cost is NOT known (never counted as $0)."""
        rows, live_ids, listed_providers = spend_evidence()
        summary = spend.summarize(
            rows, now_iso=utcnow(),
            tz_offset_minutes=clamp_tz(tz_offset_minutes),
            live_ids=live_ids, listed_providers=listed_providers,
            boot_timeout_seconds=settings.launch.boot_timeout_seconds,
            monthly_budget_usd=prefs.get().guardrails.monthly_budget_usd,
        )
        # Storage (Phase 95): filesystems bill per GB-month for as long as
        # they exist, and none of it appears in launch-based spend - a real
        # ~$50/month sat invisible in every number this product could report
        # until a manual audit found it. Lambda's API publishes NO rate, so
        # this is an ESTIMATE at the rate the user wrote in config.yaml,
        # kept in its own block and never folded into the launch totals -
        # the same discipline as `unresolved`. None (absent, not $0) when
        # the rate is switched off or the filesystems cannot be read.
        storage_estimate = None
        rate = settings.storage.rate_usd_per_gb_month
        if rate > 0:
            try:
                # The estimate is an extra: while Lambda is silent, the
                # known totals do not wait for it.
                async with asyncio.timeout(5):
                    fs_list = await lambda_client.list_filesystems()
                # The dollars are computed FROM the displayed GB, so the
                # block can never contradict itself - a reader multiplying
                # the two shown numbers must land on the shown estimate.
                # A filesystem that Lambda gives no number for: the sum is not
                # known, and this ends as unreadable.
                gb = round(sum(f.bytes_used for f in fs_list) / 1e9, 3)
                storage_estimate = {
                    "filesystems": len(fs_list),
                    "gb_used": gb,
                    "rate_usd_per_gb_month": rate,
                    "usd_per_month_estimate": round(gb * rate, 2),
                    "note": ("Estimated at the rate in config.yaml "
                             "(storage.rate_usd_per_gb_month) - Lambda "
                             "publishes no rate via API, and its bytes_used "
                             "counter can lag real contents by hours (a "
                             "just-deleted or just-written volume reads "
                             "stale). Not included in the launch totals "
                             "above; verify against your invoice."),
                }
            except Exception:   # noqa: BLE001 - unreadable is absent, not $0
                storage_estimate = None
        # Fixture spend has to be self-identifying wherever it is shown: a
        # dollar figure in a screenshot with no demo marker is the worst
        # artifact this project could publish.
        return {**summary, "storage_estimate": storage_estimate, "mock": mock}

    @app.get("/spend/series")
    async def spend_series(bucket: str = "day", days: DbInt = 30,
                           tz_offset_minutes: DbInt = 0):
        """Spend over time, oldest first, gap-filled with zeros.
        bucket: day | week | month."""
        rows, live_ids, listed_providers = spend_evidence()
        try:
            # spend.py owns the valid bucket names; re-listing them here would
            # be a second copy of the contract, free to drift.
            points = spend.series(
                rows, now_iso=utcnow(), bucket=bucket,
                days=max(1, min(days, SPEND_MAX_DAYS)),
                tz_offset_minutes=clamp_tz(tz_offset_minutes),
                live_ids=live_ids, listed_providers=listed_providers,
                boot_timeout_seconds=settings.launch.boot_timeout_seconds,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"series": points, "mock": mock}

    @app.get("/spend/breakdown")
    async def spend_breakdown(by: str = "instance_type", days: DbInt = 30,
                              tz_offset_minutes: DbInt = 0):
        """Where the money went, biggest first.
        by: instance_type | region | provider | status | created_by | purpose."""
        rows, live_ids, listed_providers = spend_evidence()
        try:
            groups = spend.breakdown(
                rows, now_iso=utcnow(), by=by,
                days=max(1, min(days, SPEND_MAX_DAYS)),
                tz_offset_minutes=clamp_tz(tz_offset_minutes),
                live_ids=live_ids, listed_providers=listed_providers,
                boot_timeout_seconds=settings.launch.boot_timeout_seconds,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"breakdown": groups, "mock": mock}

    # -- GPU workspaces (legacy cluster-shaped persistence/API) --------------------

    @app.post("/clusters/launch")
    async def launch_cluster_route(req: ClusterLaunchRequest):
        try:
            return await orchestrator.launch_cluster(
                instance_type=req.instance_type,
                region=req.region,
                filesystem=req.filesystem,
                node_count=req.node_count,
                connection_mode=req.connection_mode,
                ssh_key_name=req.ssh_key_name,
                name=req.name,
                # None = the account default; resolved (and an unknown name
                # refused) inside the orchestrator, like every launch.
                provider=req.provider,
                created_by=current_principal(),
                mesh_mode=req.mesh_mode or None,
            )
        except LaunchRejected as e:
            raise HTTPException(e.status_code, str(e))

    # The cluster sweep writes node and cluster status on the telemetry
    # tick. Reading through it here (synchronous, DB-only) means a node
    # never reads 'booting' for up to a tick after its launch went active:
    # before Phase 118 a node's status was read live off its launch row on
    # every request, and the routes keep that (review round seven).
    def _with_burn(cluster: dict) -> dict:
        """The cluster with what its machines cost now (Phase 208). The page
        multiplied a price list by the node count, also for an ended one."""
        launches = [db.get_launch(node["instance_id"])
                    for node in cluster["nodes"]]
        return {**cluster, "burn_usd_per_hour": spend.burn_per_hour(launches)}

    @app.get("/clusters")
    async def list_clusters_route():
        for cid in db.live_cluster_ids():
            orchestrator.sweep_cluster_now(cid)
        return {"clusters": [_with_burn(c) for c in db.list_clusters()]}

    @app.get("/clusters/{cluster_id}")
    async def get_cluster_route(cluster_id: str):
        if cluster_id in db.live_cluster_ids():   # as the sweep chooses
            orchestrator.sweep_cluster_now(cluster_id)
        cluster = db.get_cluster(cluster_id)
        if not cluster:
            raise HTTPException(404, f"Cluster {cluster_id} not found")
        return _with_burn(cluster)

    @app.get("/clusters/{cluster_id}/mesh")
    async def cluster_mesh_route(cluster_id: str):
        # Phase 118: the mesh between a cluster's nodes, as the mesh stage
        # last found it. Facts the orchestrator recorded; never a key.
        if cluster_id in db.live_cluster_ids():
            orchestrator.sweep_cluster_now(cluster_id)
        status = orchestrator.cluster_mesh_status(cluster_id)
        if status is None:
            raise HTTPException(404, f"Cluster {cluster_id} not found")
        return status

    def _cluster_option(nodes_plan: dict, specs: dict,
                        port: int) -> HardwareOption:
        """The whole cluster as ONE machine for the serving compiler (Phase
        118): per-node GPUs and memory as the head's telemetry (else the
        catalog) says, and `nodes` the node count. Its price is per node;
        the compiler reports the cluster's hourly cost as node count x
        price. It is planned as idle, and the route makes that true before
        it gets here: cluster_group_plan refused a cluster with anything
        Manifold tracks on a node (a task, a registered endpoint, a
        detached run), and _cluster_memory_held one whose telemetry shows
        GPU memory held on a node."""
        cluster = nodes_plan["cluster"]
        head = nodes_plan["members"][0]
        provider = cluster.get("provider") or "lambda"
        itype = cluster.get("gpu_type")
        spec = _spec_named(specs, provider, itype)
        sample = db.latest_telemetry([head["instance_id"]]).get(
            head["instance_id"]) or {}
        gpus = sample.get("gpu_count") or (spec.gpus if spec is not None
                                           else None)
        card_total = sample.get("vram_total_mib")
        per_gpu = None
        if card_total:
            per_gpu = round(card_total * 1048576 / 1e9, 2)
        elif spec is not None and spec.gpus:
            from .estimates import vram_from_spec
            total = vram_from_spec(spec)
            per_gpu = round(total / spec.gpus, 2) if total else None
        launch = db.get_launch(head["launch_id"]) or {}
        rate = launch.get("hourly_rate_cents")
        if rate is None and spec is not None:
            rate = spec.price_cents_per_hour
        return HardwareOption(
            kind="existing", provider=provider,
            instance_type=itype or "unknown",
            gpus=gpus, vram_per_gpu_gb=per_gpu,
            gpu_arch=gpu_arch(sample.get("gpu_name"),
                              getattr(spec, "gpu_type", None),
                              getattr(spec, "description", None), itype),
            price_usd_per_hour=(rate / 100 if rate is not None else None),
            capacity="available",
            description=getattr(spec, "description", "") or "",
            instance_id=head["instance_id"], port=port,
            ram_gb=getattr(spec, "ram_gb", None) or None,
            nodes=len(nodes_plan["members"]))

    def _cluster_memory_held(nodes_plan: dict) -> list[str]:
        """The nodes whose fresh telemetry sample shows GPU memory held (at
        least GPU_MEMORY_IN_USE_MIB on the busiest card), one line each.

        This is the evidence _existing_options reads for one box, applied
        to every node: memory that nothing Manifold tracks accounts for (a
        process started through run_command or the terminal, or outside
        Manifold). A single box is planned around it with a lower memory
        share for the server. A cluster plan sets none (vllm-cluster has
        no such parameter, and the compiler's cluster mapping does not
        lower sglang-cluster's mem_fraction_static), so a cluster is
        refused instead: a false "no", never a false "fits". No sample,
        or a stale one, is not evidence of anything. Mock mode's stock
        sidecar draws its memory figure for the chart, so it is not
        evidence either (demo_telemetry)."""
        if demo_telemetry:
            return []
        samples = db.latest_telemetry(
            [m["instance_id"] for m in nodes_plan["members"]])
        held = []
        for member in nodes_plan["members"]:
            sample = samples.get(member["instance_id"]) or {}
            used = sample.get("vram_used_mib")
            total = sample.get("vram_total_mib")
            if (_telemetry_fresh(sample) and used is not None
                    and total is not None and used >= GPU_MEMORY_IN_USE_MIB):
                held.append(f"rank {member['rank']} "
                            f"({member['instance_id']}): {used} of {total} "
                            f"MiB held on its busiest GPU")
        return held

    @app.post("/clusters/{cluster_id}/serve", status_code=202)
    async def serve_on_cluster_route(cluster_id: str,
                                     req: ClusterServeRequest):
        """Serve one model across every node of a mesh-ready cluster
        (Phase 118): compile the plan with the cluster as one machine
        (tensor parallel within a node, pipeline parallel across nodes),
        then queue the head and its workers as ONE cluster group with
        linked run capsules. The head's API binds 127.0.0.1 on node 0 and
        is reached only through the managed SSH forward; once it answers,
        the /v1 gateway serves it like any model (/v1/models,
        /v1/chat/completions, /v1/messages, /v1/responses)."""
        principal = current_principal()
        if not storable(req.model_dump()):
            raise HTTPException(422, UNSTORABLE_TEXT)
        nodes_plan = orchestrator.cluster_group_plan(cluster_id)
        cluster = nodes_plan["cluster"]
        held = _cluster_memory_held(nodes_plan)
        if held:
            raise HTTPException(
                409, f"cluster {cluster_id} has GPU memory in use that no "
                     f"task, endpoint or detached run Manifold tracks "
                     f"accounts for (seen in the last telemetry sample): "
                     + "; ".join(held)
                     + ". A model served across the cluster claims most of "
                       "every GPU, so it is not planned beside that memory; "
                       "free it first")
        model = await _model_metadata(req.model_id, cluster.get("filesystem") or None)
        provider = cluster.get("provider") or "lambda"
        specs, catalog_errors = await _catalog_specs([provider])
        option = _cluster_option(nodes_plan, specs, req.port)
        if not option.gpus:
            # TP x PP must be every GPU of the cluster. Planning around a
            # guessed count of 1 gave TP 1 x PP N: one GPU per node.
            unread = "; ".join(e["error"] for e in catalog_errors)
            raise HTTPException(
                409, f"how many GPUs each node of cluster {cluster_id} has "
                     f"is not known: no telemetry sample from the head "
                     f"says, and the {provider} catalog "
                     + (f"could not be read ({unread})" if unread else
                        f"does not list {cluster.get('gpu_type')!r}")
                     + ". Tensor parallel x pipeline parallel must cover "
                       "every GPU, so nothing is planned around a guess; "
                       "retry once the head reports telemetry")
        plan_req = PlanRequest(
            model_id=req.model_id, workload=req.workload,
            target_context=req.target_context,
            engine_preference=req.engine_preference,
            quant_preference=req.quant_preference,
            prefix_caching=req.prefix_caching,
            allow_remote_code=req.allow_remote_code,
            max_num_seqs=req.max_num_seqs)
        try:
            # The cluster is the machine the caller chose: an "unknown"
            # verdict may be used (with its warning), a "no" never.
            plan = compile_serving_plan(model, plan_req, [option],
                                        require_fit=False)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        plan["catalog_errors"] = catalog_errors
        _label_prices(plan)
        if not plan["deployable"]:
            raise HTTPException(409, "not deployable on this cluster: "
                                + "; ".join(plan["warnings"]))
        template = templates.get(plan["template"])
        if template is None:
            raise HTTPException(404, f"template {plan['template']} is not "
                                     f"installed")
        shared = dict(plan["parameters"])
        if req.served_model_name:
            shared["served_model_name"] = req.served_model_name
        rdma = template.cluster.allow_rdma if template.cluster else ""
        if rdma:
            shared[rdma] = req.allow_rdma_fabric
        served_ref = str(shared.get("model_id") or req.model_id)
        revision = shared.get("revision") or None
        model_source = {
            "model_id": req.model_id, "served_ref": served_ref,
            "source": model.get("source"),
            **model_pin(revision=revision,
                        inspected_sha=model.get("hf_commit_sha"),
                        local=served_ref.startswith("/")),
            "gated": model.get("gated"), "engine": plan.get("engine"),
            "workload": plan.get("workload"), "plan_supplied": False,
            "purpose": req.purpose,
        }
        result = await cluster_jobs.submit_group(
            orchestrator=orchestrator, queue=queue, db=db,
            templates=templates, template=template, shared_parameters=shared,
            cluster_id=cluster_id, created_by=principal,
            image_checker=image_checker, model_source=model_source,
            stage="cluster serve")
        head_task = result["tasks"][0]
        served_as = serving.task_model_id(head_task)
        db.record_audit(
            principal, "cluster_serve",
            f"group {result['group_id']} {template.name} {req.model_id} on "
            f"cluster {cluster_id} ({len(result['tasks'])} nodes, TP "
            f"{shared.get('tensor_parallel')} x PP "
            f"{shared.get('pipeline_parallel')}) as {served_as!r} "
            f"purpose: {req.purpose}")
        return {
            **result,
            "plan": plan,
            "served_model": served_as,
            "head": {"task_id": head_task["id"],
                     "instance_id": head_task["target_instance_id"],
                     "port": shared.get("port")},
            "next": ("poll GET /tasks/<head task id> until running, then "
                     "GET /instances/<head instance>/model until ready; the "
                     "model is then listed by GET /v1/models and served on "
                     "/v1/chat/completions, /v1/messages and /v1/responses"),
        }

    @app.post("/clusters/{cluster_id}/jobs", status_code=202)
    async def run_on_cluster_route(cluster_id: str, req: ClusterJobRequest):
        """Run a network: mesh template (ray-cluster, deepspeed-cluster,
        vllm-cluster, sglang-cluster, or an admin's own) as ONE cluster
        group across a mesh-ready cluster's nodes (Phase 118). Shared
        parameters come from the request; rank, node count, mesh addresses,
        mesh interface and role are filled in per node from the proven
        mesh, and refused if the caller sets them."""
        principal = current_principal()
        if not storable(req.model_dump()):
            raise HTTPException(422, UNSTORABLE_TEXT)
        template = templates.get(req.template)
        if template is None:
            raise HTTPException(
                404, f"Unknown template '{req.template}'. Available: "
                     f"{', '.join(sorted(templates)) or '(none)'}")
        result = await cluster_jobs.submit_group(
            orchestrator=orchestrator, queue=queue, db=db,
            templates=templates, template=template,
            shared_parameters=req.parameters, cluster_id=cluster_id,
            created_by=principal, image_checker=image_checker,
            stage="cluster job")
        db.record_audit(
            principal, "cluster_job",
            f"group {result['group_id']} {template.name} on cluster "
            f"{cluster_id} ({len(result['tasks'])} nodes)"
            + (f" purpose: {req.purpose}" if req.purpose else ""))
        return result

    @app.post("/clusters/{cluster_id}/terminate")
    async def terminate_cluster_route(cluster_id: str, force: bool = False,
                                      confirm_owner: str = "",
                                      lose_home_files: bool = False):
        # caller is passed here, as on DELETE /instances/{id}: a request
        # has someone behind it, so the ownership guard applies (Phase
        # 118). A refusal is TerminationRefused, answered 409 with the
        # owner by its exception handler. A node blocked on unsaved files
        # is NOT an error: it is in the per-node report, with its files.
        try:
            return await harness_manifold_ops.finish_if_cancelled(
                orchestrator.terminate_cluster(
                    cluster_id, force=force, caller=current_principal(),
                    confirm_owner=confirm_owner,
                    lose_home_files=lose_home_files))
        except LaunchRejected as e:
            raise HTTPException(e.status_code, str(e))

    # -- filesystems & storage ------------------------------------------------------

    @app.get("/filesystems")
    async def list_filesystems():
        copies = db.saved_copies()
        return {
            "filesystems": [
                {
                    "name": fs.name,
                    "region": fs.region,
                    "mount_point": fs.mount_point,
                    "is_in_use": fs.is_in_use,
                    "bytes_used": fs.bytes_used,
                    # What the copies of ended machines took, and when that
                    # was measured. null: never measured.
                    "saved_copies": copies.get(fs.name),
                }
                for fs in await lambda_client.list_filesystems()
            ],
            # Self-identifying fixture state; see /instances.
            "mock": mock,
        }

    @app.post("/filesystems", status_code=201)
    async def create_filesystem(req: CreateFilesystemRequest):
        """Create a persistent filesystem in a region, without leaving for
        the Lambda console. Creation is free; storage bills by GB-month
        actually used."""
        return await orchestrator.create_filesystem(req.name, req.region)

    @app.delete("/filesystems/{name}")
    async def delete_filesystem(name: str, confirm_name: str = ""):
        """Permanently delete a filesystem. Refuses while attached to an
        instance, and (428) until confirm_name repeats the exact name -
        the response explains what would be destroyed. No force flag:
        there is no rescue path for a whole filesystem."""
        return await orchestrator.delete_filesystem(
            name, confirm_name=confirm_name)

    # -- GCP data volumes (Phase 112) ------------------------------------------------
    #
    # Deliberately NOT part of /filesystems. That route is Lambda's registry
    # and every field on it (mount_point from Lambda, is_in_use, bytes_used)
    # is something Lambda can answer and a detached Persistent Disk cannot.
    # A volume that appeared there carrying bytes_used=0 would assert "empty"
    # about a disk that may be full, which is the truthful-or-absent rule's
    # exact forbidden move. Volumes get their own route, their own fields,
    # and no invented ones. `_storage_for` will 404 a volume name for the
    # same reason - an honest refusal, not a gap.

    @app.get("/volumes")
    async def list_volumes():
        body = await orchestrator.list_volumes()
        # Self-identifying fixture state, like every sibling route: an agent
        # in the zero-spend demo would otherwise report disks billing at
        # $10-20/month that do not exist.
        body["mock"] = mock
        return body

    @app.post("/volumes", status_code=201)
    async def create_volume(req: CreateVolumeRequest):
        """Create a GCP data volume: a Persistent Disk that survives the
        instances it is attached to, mounted at /lambda/nfs/<name>.

        Creation bills immediately and by PROVISIONED size, attached or
        not - unlike a Lambda filesystem, which bills by what it holds."""
        return await orchestrator.create_volume(
            req.name, req.zone, req.size_gb, caller=current_principal())

    @app.delete("/volumes/{name}")
    async def delete_volume(name: str, confirm_name: str = ""):
        """Permanently delete a data volume. Refuses while GCE reports it
        attached, and (428) until confirm_name repeats the exact name. No
        force flag: there is no rescue path for a whole volume, and
        Manifold cannot even read a detached disk to tell you what is on
        it."""
        return await orchestrator.delete_volume(
            name, confirm_name=confirm_name, caller=current_principal())

    async def _storage_for(filesystem: str) -> StorageClient:
        filesystems = {fs.name: fs for fs in await lambda_client.list_filesystems()}
        if filesystem not in filesystems:
            if db.get_volume(filesystem):
                raise HTTPException(404, (
                    f"{filesystem} is a data volume at Google Cloud: its files can be read "
                    f"only on a running machine that has it."))
            raise HTTPException(
                404,
                f"Unknown filesystem '{filesystem}'. "
                f"Available: {', '.join(sorted(filesystems)) or '(none)'}",
            )
        fs = filesystems[filesystem]
        if fs.id not in storage_cache:
            try:
                storage_cache[fs.id] = storage_factory(fs)
            except ValueError as exc:
                # Browsing persistent files rides the Lambda S3 "Files" API,
                # whose access keys live in .env separately from the Lambda
                # API key. Without them the factory raises; surface that as a
                # clear 503 instead of an opaque 500 that decodes to nothing,
                # and teach the keyless route so a user without keys is not
                # blind (field report: "no instance = blind filesystem").
                raise HTTPException(
                    503,
                    f"{exc}. They are saved under Settings, S3 storage keys. Lambda gives "
                    f"them out for some regions only (docs.lambda.com/platform/regions). Without them the "
                    f"files can be seen while a machine runs that has this filesystem: "
                    f"with Browse on its card, or with an agent's list_persistent_files.",
                ) from exc
        return storage_cache[fs.id]

    @contextmanager
    def _storage_errors(key: str = "", unsure: str = ""):
        """`key`: what is not there when the storage says KeyError. `unsure`:
        what to do when Lambda did not answer."""
        try:
            yield
        except KeyError:
            if not key:
                raise
            raise HTTPException(404, f"file '{key}' not found")
        except StorageError as exc:
            more = f" {unsure}" if unsure and exc.kind == "silent" else ""
            raise HTTPException(exc.status, f"{exc}{more}") from exc

    @app.get("/storage/files")
    async def list_storage_files(filesystem: str, prefix: str = ""):
        storage = await _storage_for(filesystem)
        with _storage_errors():
            files = await run_in_threadpool(storage.list_files, prefix, LIST_LIMIT + 1)
        cut = {"only_first": LIST_LIMIT} if len(files) > LIST_LIMIT else {}
        return {
            "filesystem": filesystem,
            **cut,
            "files": [
                {"key": f.key, "size_bytes": f.size_bytes,
                 "last_modified": f.last_modified}
                for f in files[:LIST_LIMIT]
            ],
        }

    @app.get("/storage/folder")
    async def look_into_storage_folder(filesystem: str, folder: str = "", text: str = ""):
        """What lies in one folder of a filesystem ("" or a name that ends with
        "/"), with the size of each folder in it. `text` looks for files by a
        part of their name instead, through all folders below."""
        storage = await _storage_for(filesystem)
        with _storage_errors():
            seen = await run_in_threadpool(storage_folders.look_in, storage, folder, text)
        if folder == f"{BACKUP_DIR}/":
            for saved in seen["folders"]:
                if machine := storage_folders.saved_from(db, saved["name"]):
                    saved["machine"] = machine
        return {"filesystem": filesystem, **seen}

    @app.get("/storage/folder/archive")
    async def download_storage_folder(filesystem: str, folder: str, check: bool = False):
        """A whole folder of the filesystem as one .tar file, without a machine.
        `check` only says whether it can be had."""
        storage = await _storage_for(filesystem)
        with _storage_errors(f"a file of {folder}"):
            try:
                archive = await run_in_threadpool(storage_folders.Archive, storage, folder)
            except storage_folders.NotAsOne as exc:
                raise HTTPException(409, str(exc)) from None
        if check:
            archive.close()
            return {"folder": folder, "size_bytes": archive.total}
        db.record_audit(current_principal(), "file_download", f"{filesystem}:{folder}")
        return StreamingResponse(
            archive.pieces(), media_type="application/x-tar",
            headers={"Content-Disposition": _as_attachment(f"{archive.name}.tar"),
                     "Content-Length": str(archive.total)})

    @app.delete("/storage/folder")
    async def delete_storage_folder(filesystem: str, folder: str, files: RowCount):
        """Delete a folder and all that is in it. `files` is how many files it
        had when a person agreed: nothing is deleted when that has changed."""
        storage = await _storage_for(filesystem)

        async def delete():
            what, done = f"{filesystem}:{folder}", None
            try:
                done = await run_in_threadpool(storage_folders.delete, storage, folder, files)
            except storage_folders.NotDeleted as exc:
                raise HTTPException(409, str(exc)) from None
            except storage_folders.PartlyDeleted as exc:
                db.record_audit(current_principal(), "file_delete",
                                f"{what} ({exc.gone} of its {files} files)")
                raise HTTPException(exc.status, str(exc)) from None
            db.record_audit(current_principal(), "file_delete",
                            f"{what} ({done['files']} files, {done['size_bytes']} bytes)")
            if folder == f"{BACKUP_DIR}/":
                db.forget_saved_copies(filesystem)      # that they are there is not true any more
            return done

        # To its end also when whoever asked has left.
        with _storage_errors():
            return await harness_manifold_ops.finish_if_cancelled(delete())

    @app.get("/storage/text")
    async def read_stored_text(filesystem: str, path: str):
        """A text file of the filesystem, to read it or to change it."""
        storage = await _storage_for(filesystem)
        with _storage_errors(path):
            try:
                read = await run_in_threadpool(stored_text.read, storage, path)
            except stored_text.NoText as exc:
                raise HTTPException(415, str(exc)) from None
            except KeyError:
                # Not the 404 of a filesystem that is not there: this file can be written.
                return SafeJSONResponse(
                    {"detail": f"file '{path}' not found", "missing": path}, status_code=404)
        db.record_audit(current_principal(), "file_download", f"{filesystem}:{path} (read)")
        return {"filesystem": filesystem, **read}

    @app.put("/storage/text")
    async def save_stored_text(req: StoredTextRequest):
        """Write a changed text file, or a new one."""
        storage = await _storage_for(req.filesystem)

        async def save():
            try:
                saved = await run_in_threadpool(
                    stored_text.save, storage, req.path, req.text, req.mark)
            except stored_text.NotSaved as exc:
                raise HTTPException(409, f"Nothing was saved: {exc}.") from None
            db.record_audit(
                current_principal(), "file_upload",
                f"{req.filesystem}:{saved['key']} ({saved['size_bytes']} bytes, "
                f"{'changed' if req.mark else 'written'} in the page)")
            return saved

        with _storage_errors(unsure="Open the file again to see whether it was saved."):
            return {"filesystem": req.filesystem,
                    **await harness_manifold_ops.finish_if_cancelled(save())}

    @app.delete("/storage/files/{key:path}")
    async def delete_storage_file(key: str, filesystem: str):
        storage = await _storage_for(filesystem)
        with _storage_errors(key, "Whether the file was deleted is not known: load the "
                                  "list again."):
            await run_in_threadpool(storage.delete_file, key)
        db.record_audit(current_principal(), "file_delete", f"{filesystem}:{key}")
        return {"deleted": key}

    @app.get("/storage/files/{key:path}")
    async def download_storage_file(key: str, filesystem: str, check: bool = False):
        """A file of the filesystem, without a machine. `check` only says
        whether it can be had, as for a file on a machine."""
        storage = await _storage_for(filesystem)
        with _storage_errors(key):
            download = await run_in_threadpool(storage_transfer.Download, storage, key)
        if check:
            download.close()
            return {"key": key, "size_bytes": download.total}
        db.record_audit(current_principal(), "file_download", f"{filesystem}:{key}")
        return StreamingResponse(
            download.pieces(), media_type="application/octet-stream",
            headers={"Content-Disposition": _as_attachment(posixpath.basename(key)),
                     "Content-Length": str(download.total)})

    @app.put("/storage/files/{key:path}")
    async def upload_storage_file(request: Request, key: str, filesystem: str,
                                  total: ByteCount, replace: bool = False):
        """Put a file of `total` bytes, the body of this request, on the
        filesystem without a machine. It has its name there when all of it has
        arrived. One of that name is replaced only with `replace`."""
        try:
            key = place(key)
        except ValueError as exc:
            raise HTTPException(422, f"Nothing was sent: {key!r} is no place on the "
                                     f"filesystem: {exc}.")
        storage = await _storage_for(filesystem)
        try:
            with _storage_errors(unsure="Load the list again to see whether the file is there."):
                await storage_transfer.receive(storage, key, request.stream(), total,
                                               replace=replace)
        except storage_transfer.AlreadyThere as exc:
            raise HTTPException(
                409, f"Nothing was sent: {key} is on {filesystem} already, with "
                     f"{exc.file.size_bytes} bytes from {exc.file.last_modified}. "
                     f"replace=true puts this file in its place.")
        except (NotComplete, ClientDisconnect) as exc:
            raise HTTPException(
                400, f"The file is not on {filesystem}: "
                     f"{str(exc) or 'whoever sent it left'}.")
        db.record_audit(current_principal(), "file_upload",
                        f"{filesystem}:{key} ({total} bytes)")
        return {"filesystem": filesystem, "key": key, "bytes": total}

    # -- the dashboard itself (static export) ------------------------------------------
    # When the exported dashboard exists (dashboard/out in dev, ui/ inside a
    # PyInstaller bundle), serve it at "/" so the whole product is ONE
    # process. Mounted last: every API route above wins first. Next's static
    # export writes each route as <route>.html, so a direct load of /jobs
    # falls back to jobs.html.
    import sys as _sys

    ui_dir = (RESOURCE_ROOT / "ui" if getattr(_sys, "frozen", False)
              else RESOURCE_ROOT / "dashboard" / "out")
    if (ui_dir / "index.html").exists():
        # StarletteHTTPException is imported at the top: importing it here
        # too would make it a local name of create_app, unbound in the
        # exception handler registered above.
        from starlette.staticfiles import StaticFiles

        class ExportedUI(StaticFiles):
            async def get_response(self, path: str, scope):
                # StaticFiles reports "not found" two ways: raising 404, or
                # returning the export's 404.html page (when a same-named
                # directory of route payloads exists). Catch both and retry
                # with the route's <path>.html file.
                try:
                    response = await super().get_response(path, scope)
                except StarletteHTTPException as exc:
                    if exc.status_code != 404 or "." in path:
                        raise
                    return await super().get_response(f"{path}.html", scope)
                if response.status_code == 404 and "." not in path:
                    try:
                        return await super().get_response(f"{path}.html", scope)
                    except StarletteHTTPException:
                        pass
                return response

        app.mount("/", ExportedUI(directory=str(ui_dir), html=True), name="ui")

    # Phase 80: compile the role table against the FINISHED route set.
    # Raises on any route missing from auth.ROUTE_ROLES, so an endpoint
    # cannot exist without a decision about who may call it. Built even
    # when auth is off, so the harness fails on unclassified routes too.
    role_table_holder.append(RoleTable.build(app))

    return app


def mock_seed_days_from_env(raw: str) -> int:
    """MANIFOLD_MOCK_SEED_DAYS, turned into a number the seeder will accept.

    A demo knob must never be able to stop the backend from starting, and
    both of the obvious wrong values used to do exactly that: `abc` raised
    from int(), and `400` raised from the seeder's own 1..365 check, either
    one killing the process at startup. So: unreadable input is ignored,
    an out-of-range number is clamped, and both say so in the log.
    """
    from .mock_seed import MAX_SEED_DAYS, MIN_SEED_DAYS

    if not raw.strip():
        return 0
    try:
        days = int(raw)
    except ValueError:
        logger.warning(
            "MANIFOLD_MOCK_SEED_DAYS=%r is not a whole number; starting with "
            "no demo history (set it to 1..%d to seed some)",
            raw, MAX_SEED_DAYS,
        )
        return 0
    if days <= 0:
        return 0                      # 0 and negatives are both "off"
    clamped = min(max(days, MIN_SEED_DAYS), MAX_SEED_DAYS)
    if clamped != days:
        logger.warning(
            "MANIFOLD_MOCK_SEED_DAYS=%d is outside the seeder's %d..%d "
            "window; seeding %d day(s) of demo history instead",
            days, MIN_SEED_DAYS, MAX_SEED_DAYS, clamped,
        )
    return clamped


def mock_mode(asked: str) -> bool:
    """MANIFOLD_MOCK as a person writes it. Only "1" counted, so "true" started
    the real mode, with the real keys, for somebody who had asked for the demo."""
    mock = yes_or_no(asked) if asked.strip() else False
    if mock is None:
        raise SystemExit(f"manifold: refusing to start: MANIFOLD_MOCK is {asked!r}. "
                         f"Write 1 for the demo without real machines, or leave it out.")
    return mock


def create_default_app() -> FastAPI:
    """Uvicorn entry point (run with --factory so importing this module
    never requires credentials): reads MANIFOLD_MOCK to pick the mode.

    In mock mode, MANIFOLD_MOCK_CAPACITY_FAILURES=N scripts N
    insufficient-capacity errors before launches succeed, so the
    dashboard's retry states can be demonstrated end to end.

    Also in mock mode, MANIFOLD_MOCK_SEED_DAYS=N fabricates N days of demo
    launch history (0, the default, is off) so the spend page has a past to
    show. It is forced to 0 outside mock mode: invented dollar amounts must
    never reach the real ledger.
    """
    mock = mock_mode(os.environ.get("MANIFOLD_MOCK", ""))
    seed_days = mock_seed_days_from_env(
        os.environ.get("MANIFOLD_MOCK_SEED_DAYS", ""))
    lambda_client = None
    if mock:
        # Same tolerance as MANIFOLD_MOCK_SEED_DAYS: a mistyped demo knob
        # must never stop the backend from starting.
        try:
            failures = int(os.environ.get("MANIFOLD_MOCK_CAPACITY_FAILURES", "0"))
        except ValueError:
            logger.warning(
                "ignoring MANIFOLD_MOCK_CAPACITY_FAILURES=%r: not a number",
                os.environ.get("MANIFOLD_MOCK_CAPACITY_FAILURES"))
            failures = 0
        if failures:
            lambda_client = MockLambdaClient(
                scripted_launch_errors=[capacity_error() for _ in range(failures)]
            )
    # Phase 82: the launch policy, loaded strictly. Missing = permissive;
    # invalid = refuse to boot. A guard that fails open because of a typo
    # is a hole shaped exactly like a guard, so PolicyError is fatal here
    # (the same posture as a token that cannot be persisted).
    from .config import DATA_ROOT
    from .policy import PolicyError, load_policy
    try:
        policy = load_policy(DATA_ROOT / "policy.yaml")
    except PolicyError as exc:
        raise SystemExit(f"manifold: refusing to start: {exc}") from exc

    # Logs to a FILE, not just the terminal uvicorn was launched in. An
    # intermittent freeze was reported three times and investigated with
    # nothing to go on, because the only record died with the window. Like
    # the breadcrumb below: only the real entry point does this, so tests
    # that build apps in a loop never touch the user's log.
    from .diagnostics import setup_file_logging
    log_path = setup_file_logging(DATA_ROOT)
    if log_path is not None:
        logger.info("logging to %s", log_path)

    # Phase 88: leave the discovery breadcrumb (~/.config/manifold) so an
    # agent probing the filesystem finds the running product in seconds
    # instead of a lost session. Best-effort by contract; only the REAL
    # entry point writes it - create_app stays side-effect-free for tests.
    from .breadcrumb import write_breadcrumb
    write_breadcrumb(f"http://127.0.0.1:{own_port()}")

    from .updates import latest_release
    return create_app(mock=mock, lambda_client=lambda_client,
                      mock_seed_days=seed_days if mock else 0,
                      policy=policy, latest_release=latest_release)
