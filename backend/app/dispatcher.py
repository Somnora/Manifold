"""Dispatcher: pushes queued tasks to a connected instance over SSH.

Flow per task:
1. Wait until a queued task AND a connected instance exist (poll loop).
2. Resolve the template; validate + coerce the stored parameter values.
3. Render the docker invocation: substitute {{parameters}} in the command,
   replace {persistent} in mounts with /lambda/nfs/<filesystem>, publish
   declared ports on 127.0.0.1 only, add --gpus all.
4. Run it over the managed SSH connection, streaming stdout/stderr lines
   into task_logs as they arrive (visible live via GET /tasks/{id}/logs).
   A persistent copy is written on the instance too (docker logs also
   retains them until the container is pruned).
5. Record exit code + output paths (the template's persistent mounts).

Idle auto-termination lives here as a second loop: if no task is running
and no terminal has been active for idle.timeout_seconds, request the
STANDARD termination flow — the Phase 3 safety hook still applies.

The capacity watcher is a third loop: polls the instance-type catalog and
flips watches to "available" (or auto-launches through the guarded path
when enabled and configured on the watch).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import secrets as secrets_module
import shlex
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import NamedTuple

import asyncssh
from asyncssh.constants import OPEN_REQUEST_SESSION_FAILED

from .auth import current_principal
from .autowake import create_unconfirmed
from .config import Settings
from .counted import counted
from .connections import ConnectionState, ManagedConnection, link_is_gone
from .db import LIVE_LAUNCH_STATUSES, NOT_FINITE, Database, not_finite, utcnow
from .data_safety import describe_size
from .disk import disk_is_full
from .image_checker import ImageChecker
from .lambda_api import LambdaAPIError, LambdaClient
from .model_client import ModelClientError, engine_hint, served_models, window_of
from .job_errors import LOOK_AT, what_the_log_says
from .job_files import JobFiles, earlier_name, sha256_of_the_first
from .job_results import JobResults
from .model_compiler import (cannot_load, has_to_start_with, least_on_gpu_gb,
                             longest_text, starts_with_driver, too_much_context)
from . import own_machine
from .orchestrator import (CLUSTER_NODE_GONE_OUTCOMES, LaunchRejected, launch_progress,
                           Orchestrator, TerminationBlocked, TerminationRefused,
                           TurnedOff, launch_gone, nodes_are_separate_machines,
                           nothing_came_of, why_not_ready)
from .places import with_place
from .providers.base import ProviderError, cloud_name
from . import detached as det
from .hf_lookup import least_download_gb, split_model_ref
from .hub_links import not_a_name
from . import (awake, engine_options, instance_disks, needs_files, needs_models, serving,
               training_config, uploads)
from .subagent_engine import engine as subagent_engine
from .task_queue import TaskQueue
from .templates import (EPHEMERAL_ROOT, JobTemplate, PERSISTENT_TOKEN,
                        ParameterError, effective_parameters, gpu_memory_needed, model_port,
                        resolve_ports,
                        runs_without_filesystem, NO_FILESYSTEM)
from . import volumes
from .templates import (PLAIN_VALUE_HINT, is_plain_value, mount_escape,
                        parameter_value_problems, quoted_placeholders,
                        read_value, substitute_parameters)

logger = logging.getLogger("manifold.dispatcher")


class JobShellEnded(ConnectionError):
    """A signal ended the shell that waits for a job on the instance, a
    `pkill` for example. How the job itself is, only the instance can say."""

    def __init__(self):
        super().__init__("a signal ended the job's shell")


# What a cancelled job says of itself.
CANCELLED_BY_USER = "cancelled by user"


# While a file of a job is on its way, its log says so this often.
FILE_SAYS_SECONDS = 30.0
# The archive of a folder that came with a job, in the folder it is unpacked in.
FOLDER_ARCHIVE = ".manifold-upload.tar"


class StoppedMeanwhile(Exception):
    """The job was cancelled while its files were on their way."""


class NothingSent(ConnectionError):
    """The connection was gone, or the machine took no more, before a job's
    command was sent: nothing of it runs (Phase 290)."""


def _places(regions: list[str], most: int = 4) -> str:
    """Regions by their names, as the pages call them."""
    named = [with_place(code) for code in regions[:most]]
    if len(regions) > most:
        named.append(f"{len(regions) - most} more")
    return " and ".join(filter(None, [", ".join(named[:-1]), named[-1]]))


def _what_it_said(exc: Exception) -> str:
    """A cloud's own words. Any other error's text may quote a request."""
    if isinstance(exc, LambdaAPIError):
        return exc.said
    return str(exc) if isinstance(exc, ProviderError) else type(exc).__name__


# GPU-readiness probe, run on the instance before its FIRST job. `nvidia-smi
# -q` is the one host-side signal that exposes the A100-SXM trap: the fabric
# manager still initializing, during which nvidia-smi looks healthy but any
# CUDA init inside a container fails with "No CUDA GPUs are available".
# Host CUDA readiness (fabric manager) AND container-runtime readiness in one
# probe: the field pass showed a second race where host nvidia-smi is fine
# but the NVIDIA container toolkit isn't serving GPUs yet, so a job dies with
# "No CUDA GPUs are available" despite --gpus all. nvidia-container-cli talks
# to the same library docker's --gpus path uses; probed only when installed
# so a box without the toolkit stays fail-open.
#
# THE LAST STAGE WALKS THROUGH THE JOB'S OWN DOOR. The 2026-08-14 mini-gate
# proved the two host-side checks are not sufficient: a job dispatched
# seconds after connect died with "DP adjusted local rank 0 is out of bounds
# for 0 devices" while both host probes read healthy. The only probe that
# cannot be fooled is the exact path the job takes - `docker run --gpus all`
# - so the final stage runs a real (tiny) container and asks the GPU to show
# itself from inside. The NVIDIA runtime injects nvidia-smi into any image,
# so plain ubuntu works; the image is fetched once and cached, and boxes
# without docker skip the stage (fail-open, same rule as the toolkit stage).
GPU_PROBE_COMMAND = (
    "nvidia-smi -q && "
    "{ ! command -v nvidia-container-cli >/dev/null || nvidia-container-cli info; } && "
    "{ ! command -v docker >/dev/null || "
    "docker run --rm --gpus all ubuntu:24.04 nvidia-smi -L; }"
)

# Container stderr signatures of that same race, for the last-resort retry.
CUDA_RACE_SIGNATURES = (
    "No CUDA GPUs are available",
    "could not select device driver",
    "nvidia-container-cli: initialization error",
    # torch's DataParallel wording for the same race - the exact line the
    # 2026-08-14 mini-gate died with while every signature above missed it.
    "out of bounds for 0 devices",
)

# Fabric states that mean CUDA is (or will trivially be) initializable.
# Anything else - "In Progress" above all - means wait.
_FABRIC_READY_STATES = ("completed", "n/a", "not supported", "none", "")


# -- agent readiness (Phase 115) ---------------------------------------------------

AGENT_PROBE_FIELDS = ("agent_ready", "tool_calling_verified",
                      "reasoning_detected", "reasoning_inline",
                      "context_window_reported", "gives_embeddings", "probe_error")
# What a probe that RAN starts from: not agent-ready until a real tool call
# proves otherwise. A probe that got no answer keeps this false.
AGENT_PROBE_DEFAULTS = {"agent_ready": False, "tool_calling_verified": None,
                        "reasoning_detected": None, "reasoning_inline": None,
                        "context_window_reported": None, "gives_embeddings": None,
                        "probe_error": None}
# The engine that a bundled template starts. A copy under another name can have
# another image, so what that one loads is not judged here (Phase 401).
SERVER_ENGINES = {"vllm-serve": "vllm", "vllm-cluster": "vllm", "sglang-serve": "sglang",
                  "sglang-cluster": "sglang", "llamacpp-serve": "llamacpp"}
# Whoever waits for agent_ready would wait forever (Phase 398).
EMBEDDINGS_ONLY = ("this is an embedding model: it answers at /v1/embeddings and cannot "
                   "chat, so it never becomes agent ready")
# What a reader sees while NO probe has finished (waiting for the server,
# running, or never asked for). Every field is null, agent_ready included:
# "not tested yet" is not "failed the test", and an agent that reads false
# here tears down a server that is still being verified.
AGENT_PROBE_PENDING = {**AGENT_PROBE_DEFAULTS, "agent_ready": None}

PROBE_TOOL_NAME = "get_current_time"
PROBE_TOOL = {
    "type": "function",
    "function": {
        "name": PROBE_TOOL_NAME,
        "description": "Returns the current time in the given timezone.",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {
                "type": "string",
                "description": "IANA timezone name, e.g. UTC"}},
            "required": ["timezone"],
        },
    },
}


async def _gives_only_embeddings(client, port: int, model: str, timeout: float) -> bool:
    """Whether a server that refused the tool call refuses any chat and gives a
    vector instead. Its own list of models does not say: llama.cpp writes
    "completion" beside an embedding model."""
    try:
        await asyncio.wait_for(client.chat_completion(port, {
            "model": model, "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1}), timeout)
        return False
    except ModelClientError as exc:
        if exc.status is None:
            return False                    # it did not answer: nothing is known
    except Exception:   # noqa: BLE001 - a probe reports, never raises
        return False
    return await _gives_a_vector(client, port, model, timeout)


async def _gives_a_vector(client, port: int, model: str, timeout: float) -> bool:
    try:
        answer = await asyncio.wait_for(
            client.embeddings(port, {"model": model, "input": "Hi"}), timeout)
        return bool(answer["data"][0]["embedding"])
    except Exception:   # noqa: BLE001
        return False


async def agent_readiness_probe(client, port: int, model_info: dict | None,
                                *, timeout: float, max_tokens: int,
                                embeddings: bool = False) -> dict:
    """One tiny tool-call round trip against a served model.

    embeddings: Manifold started the server for them. It is asked for one
    vector and no chat: llama.cpp lets a model like Qwen3-Embedding answer
    a chat too, with text that means nothing (Phase 398).

    Verified means: the server returned a tool call to the probe tool
    with JSON-object arguments, extracted by its own tool-call parser.
    Everything else - a timeout, an HTTP error, a text answer, a call
    left inside the text, a token budget spent reasoning - is NOT
    verified, and probe_error says which. tool_choice is "auto" on
    purpose: that is the path agent frameworks use and the path the
    parser serves; "required" would be satisfied by constrained decoding
    without ever exercising the parser.

    context_window_reported is what the server itself states in
    /v1/models, or None when it says nothing."""
    out = dict(AGENT_PROBE_DEFAULTS)
    entries = (model_info or {}).get("data") or []
    first = entries[0] if entries and isinstance(entries[0], dict) else {}
    out["context_window_reported"] = window_of(first)
    model_name = first.get("id")
    if not model_name:
        out["probe_error"] = ("GET /v1/models listed no model, so there "
                              "was nothing to probe")
        return out
    if embeddings:
        if await _gives_a_vector(client, port, model_name, timeout):
            out["gives_embeddings"], out["probe_error"] = True, EMBEDDINGS_ONLY
        else:
            out["probe_error"] = ("the server was started for embeddings, and it "
                                  "gave none when it was asked for one")
        return out
    payload = {
        "model": model_name,
        "messages": [{
            "role": "user",
            "content": (f"What time is it in UTC? Call the "
                        f"{PROBE_TOOL_NAME} tool; do not answer in text."),
        }],
        "tools": [PROBE_TOOL],
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": 0,
        # Hybrid thinkers (Qwen3, GLM-4.5) skip the think block when asked,
        # so the budget goes to the call. Templates without the switch
        # ignore it.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = await asyncio.wait_for(
            client.chat_completion(port, payload), timeout)
    # No answer at all: tool calling is UNDETERMINED (null), and the
    # model is not agent-ready - nothing has shown that it is.
    except asyncio.TimeoutError:
        out["probe_error"] = (f"the tool-call probe timed out after "
                              f"{timeout:.0f}s")
        return out
    except Exception as exc:   # noqa: BLE001 - a probe reports, never raises
        out["probe_error"] = f"the tool-call probe failed: {exc}"[:300]
        if getattr(exc, "status", None) and await _gives_only_embeddings(
                client, port, model_name, timeout):
            out["gives_embeddings"], out["probe_error"] = True, EMBEDDINGS_ONLY
        return out
    choices = response.get("choices") if isinstance(response, dict) else None
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(
        choice.get("message"), dict) else {}
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = str(content)
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    # Reasoning is only ever reported when SEEN. The probe asks hybrid
    # thinkers to skip thinking, so a reply without any proves nothing
    # about the model: both fields stay null rather than say "no".
    if reasoning:
        out["reasoning_detected"], out["reasoning_inline"] = True, False
    elif "</think>" in content or "<think>" in content:     # some write only the closing tag
        # In the CONTENT: no reasoning parser is splitting it, so an agent
        # would read the model's thinking as its answer.
        out["reasoning_detected"], out["reasoning_inline"] = True, True
    verified = False
    calls = message.get("tool_calls") or []
    for call in calls if isinstance(calls, list) else []:
        function = (call or {}).get("function") or {}
        if function.get("name") != PROBE_TOOL_NAME:
            continue
        try:
            args = json.loads(function.get("arguments") or "{}")
        except (TypeError, ValueError):
            continue
        if isinstance(args, dict):
            verified = True
            break
    out["tool_calling_verified"] = verified
    out["agent_ready"] = verified
    if not verified:
        if calls:
            out["probe_error"] = (f"the model returned a tool call, but not "
                                  f"{PROBE_TOOL_NAME} with JSON-object "
                                  f"arguments")
        elif choice.get("finish_reason") == "length":
            out["probe_error"] = (f"the {max_tokens}-token probe ran out "
                                  f"before any tool call (the model may "
                                  f"still have been reasoning); tool "
                                  f"calling is not verified")
        elif PROBE_TOOL_NAME in content or "<tool_call>" in content:
            out["probe_error"] = ("a tool call appeared in the text, but "
                                  "the server's tool-call parser did not "
                                  "extract it (check tool_call_parser)")
        else:
            out["probe_error"] = ("the model answered in text instead of "
                                  "calling the tool")
    return out


def gpu_driver(output: str) -> tuple[int, float, str] | None:
    """(570, 12.8, "NVIDIA A10") from `nvidia-smi -q`: the driver, its CUDA and the
    card. None when it does not say all of them."""
    said = [re.search(rf"^\s*{name}\s*: (\S.*)", output, re.M) for name in (
        "Driver Version", r"CUDA (?:\w+ )?Version", "Product Name")]
    try:
        driver, cuda, card = (found[1].strip() for found in said)
        return int(driver.split(".")[0]), float(cuda), card
    except (TypeError, ValueError):
        return None


def gpu_readiness(exit_code: int, output: str) -> tuple[bool, str]:
    """Interpret a GPU_PROBE_COMMAND run: (ready, human reason).

    Pure, so the parsing is testable against captured nvidia-smi output.
    Three cases:
    - probe failed: driver isn't up yet (or nvidia-smi missing) -> not ready
    - a Fabric section reports a non-settled State -> not ready (SXM boxes)
    - no Fabric section (PCIe boxes) or a settled state -> ready
    """
    if exit_code != 0:
        # Any stage can be the one that failed (driver, toolkit, or the
        # container-level check), so the reason names the probe, not one
        # stage - a message blaming nvidia-smi when docker was the failure
        # sends the reader to the wrong log.
        return False, ("GPU not servable yet (driver, container toolkit, or "
                       "docker --gpus still coming up)")
    in_fabric = False
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("Fabric"):
            in_fabric = True
            continue
        if in_fabric and stripped.startswith("State"):
            state = stripped.split(":", 1)[-1].strip().lower()
            if state in _FABRIC_READY_STATES:
                return True, f"fabric state: {state or 'settled'}"
            return False, f"fabric manager still initializing (state: {state})"
    return True, "GPU driver up (no fabric manager on this box)"


# A flag's value: version tags, model ids, dtypes, decimals, paths. NO
# quotes, NO whitespace, NO shell metacharacters - not because a shell is
# in the path (the serve bootstrap builds argv in python and execvp's it;
# there is no shell), but because a value that needs anything outside this
# set is not a tuning value.
_ARG_VALUE_RE = re.compile(r"^[A-Za-z0-9._:/=-]+$")


def _validate_arg_string(param_name: str, raw: str,
                         allowlist: tuple[str, ...]) -> str | None:
    """One problem string, or None if `raw` is an acceptable flag string.

    Grammar: tokens are `--flag`, `--flag=value`, or a bare value directly
    after an allowlisted flag. Every flag must be NAMED in the allowlist -
    the allowlist matters more than the passthrough (--max-num-seqs is a
    tuning knob, --trust-remote-code is supply-chain surface), and the
    refusal carries the full list so the wall is discoverable without
    hitting it twice.

    What this CANNOT know is which flags take no value: `--enforce-eager
    some/repo` passes here, because the allowlist is a list of names.
    engine_options.py knows it for the two bundled servers, and their
    bootstraps glue every bare value to the flag
    before it (`--max-num-seqs 8` reaches the engine as `--max-num-seqs=8`),
    so an accepted bare value can only ever be that flag's value and never
    a positional argument (vLLM's positional is the MODEL). A custom
    template that passes an allowlisted string to its own program should
    do the same.
    """
    # shlex, exactly as the template bootstraps split it (Phase 115): the
    # validator must see the same tokens the server will. An unbalanced
    # quote is refused rather than guessed at.
    try:
        tokens = shlex.split(str(raw))
    except ValueError as exc:
        return f"parameter '{param_name}': cannot be split ({exc})"
    expecting_value = False
    for tok in tokens:
        if tok.startswith("-"):
            flag = tok.split("=", 1)[0]
            if flag not in allowlist:
                return (f"parameter '{param_name}': flag '{flag}' is not in "
                        f"the allowlist ({', '.join(allowlist)})")
            value = tok.split("=", 1)[1] if "=" in tok else None
            if value is not None and not _ARG_VALUE_RE.match(value):
                return (f"parameter '{param_name}': value {value!r} for "
                        f"{flag} contains characters outside "
                        f"[A-Za-z0-9._:/=-]")
            expecting_value = value is None
        else:
            if not expecting_value:
                return (f"parameter '{param_name}': bare value {tok!r} "
                        f"follows no flag")
            if not _ARG_VALUE_RE.match(tok):
                return (f"parameter '{param_name}': value {tok!r} contains "
                        f"characters outside [A-Za-z0-9._:/=-]")
            expecting_value = False
    return None


def coerce_parameters(template: JobTemplate, values: dict) -> dict:
    """Validate user values against the template schema; apply defaults.

    Returns the complete parameter dict. Raises ParameterError with a
    message naming every problem at once (nicer than one-at-a-time).
    """
    problems = []
    declared = {p.name for p in template.parameters}
    for extra in sorted(set(values) - declared):
        problems.append(f"unknown parameter '{extra}'")

    result: dict = {}
    for p in template.parameters:
        if p.name in values or not p.required:
            raw = values.get(p.name, p.default)
            # Whatever the declared type: callers store the RAW values (the
            # task row, the run capsule), so a NaN given for a string
            # parameter would be stored as the float it is. JSON cannot
            # write it back, and the task list then failed for everyone
            # (review round 5). Refused before anything is queued.
            if not_finite(raw):
                problems.append(f"parameter '{p.name}' holds {NOT_FINITE}")
                continue
            try:
                result[p.name] = read_value(p.type, raw)
                # The template's own default is its author's to choose.
                if p.name in values and p.arg_allowlist and result[p.name].strip():
                    problem = _validate_arg_string(
                        p.name, result[p.name], p.arg_allowlist)
                    if problem:
                        problems.append(problem)
            except (TypeError, ValueError, OverflowError):
                # OverflowError: int(float("inf")), or float() of an
                # integer too large to be one.
                problems.append(
                    f"parameter '{p.name}' must be {p.type}, got {raw!r}"
                )
        else:
            problems.append(f"missing required parameter '{p.name}'")
    if not problems:
        # Rules on the VALUES that a type check cannot see (templates.py):
        # no flag riding in through a plain value, no ".." in a value used
        # in a mount path, nothing that needs shell quoting in a
        # placeholder the template wrote inside a quoted string.
        problems.extend(parameter_value_problems(template, result))
    if not problems and template.ports:
        # Phase 114: published ports follow parameters, so a bad value is a
        # PARAMETER problem - refused at enqueue with the rest, not
        # discovered when docker fails to bind on the instance.
        try:
            resolve_ports(template, result)
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        raise ParameterError("; ".join(problems))
    return result


# Where a task's secret env-file lives on the instance for the seconds
# between upload and `docker run` reading it. /tmp, not the persistent
# filesystem: it must never be synced, rescued, browsed or archived, and it
# must die with the box even if every cleanup path below fails.
def secret_env_path(task_id: str) -> str:
    return f"/tmp/manifold-secret-{task_id}.env"


# Template secret name -> the Settings attribute holding its value. The
# template allowlist (templates.SECRET_ENV_ALLOWLIST) decides what may be
# ASKED for; this decides where the answer comes from.
_SECRET_SETTINGS = {"HF_TOKEN": "hf_token"}

# Secrets the dispatcher MAKES rather than reads (Phase 118). RAY_AUTH_TOKEN
# is a fresh random token per run, shared by every member of a cluster
# group: Ray 2.61 refuses `ray start --head` without one, every node must
# present the same one, and Ray's docs say never to pass it on a command
# line. It lives in the dispatcher's memory and in the members' 0600
# env-files, nowhere else: not .env, SQLite, a capsule, a log or a reply.
GENERATED_SECRETS = ("RAY_AUTH_TOKEN",)


def secret_env_payload(template: JobTemplate, settings,
                       generated: dict[str, str] | None = None
                       ) -> tuple[bytes | None, str]:
    """(env-file bytes, note) for the secrets a template asked for.

    bytes None = nothing to inject. The note is safe to log: it names keys,
    never values. Refuses (ValueError) a value docker's env-file format
    cannot carry verbatim - a newline would split it into a second, forged
    variable - and says so without echoing it. `generated` holds the
    values of GENERATED_SECRETS the dispatcher made for this run.
    """
    lines, missing = [], []
    keys = []
    for key in template.secret_env:
        attr = _SECRET_SETTINGS.get(key)
        if key in GENERATED_SECRETS:
            value = (generated or {}).get(key, "")
        else:
            value = getattr(settings, attr, "") if attr else ""
        if not isinstance(value, str) or not value:
            missing.append(key)
            continue
        if any(ch.isspace() for ch in value) or not value.isprintable():
            raise ValueError(
                f"{key} in the backend's .env contains whitespace or control "
                f"characters, so it cannot be passed to the container safely; "
                f"fix it in Settings (the value is not shown here)")
        lines.append(f"{key}={value}")
        keys.append(key)
    note_parts = []
    if keys:
        note_parts.append(
            "injected " + ", ".join(keys)
            + " via a private env-file (value never logged)")
    missing_settings = [k for k in missing if k not in GENERATED_SECRETS]
    if missing_settings:
        note_parts.append(
            ", ".join(missing_settings) + " not configured in .env; gated "
            "models will fail to download")
    if any(k in GENERATED_SECRETS for k in missing):
        note_parts.append(
            ", ".join(k for k in missing if k in GENERATED_SECRETS)
            + " was not made for this run")
    payload = ("\n".join(lines) + "\n").encode() if lines else None
    return payload, "; ".join(note_parts)


def storage_plan(template: JobTemplate, filesystem: str | None) -> tuple[str, str | None]:
    """How a task's {persistent} mounts land on this instance.

    Returns (storage_mode, refusal). refusal is None when it may run:
      persistent       a filesystem is attached; every mount goes there and
                       the mountpoint guard must pass (unchanged)
      ephemeral_cache  no filesystem; at least one cache mount fell back to
                       /workspace/ephemeral (weights die with the box)
      scratch          no filesystem and nothing persistent was asked for
    The refusal completes the sentence "instance <id> is ...".
    """
    if filesystem:
        return "persistent", None
    if not runs_without_filesystem(template):
        return "scratch", NO_FILESYSTEM
    if any(v.fallback_ephemeral for v in template.volumes):
        return "ephemeral_cache", None
    return "scratch", None


# How long a cluster group whose pre-start mesh re-check failed is left
# alone before it may be picked again (Phase 118). The re-check marks the
# mesh degraded, so the group normally waits for the mesh stage to prove it
# ready; this only keeps a check that fails without changing any state
# from running every second.
GROUP_HOLD_SECONDS = 30.0
# How often a job without its log stream is asked about on its box.
LOOK_AGAIN_SECONDS = 5.0
STOP_AGAIN_SECONDS = 60.0       # after a server was to be stopped and still runs
LOOK_AT_GPUS_SECONDS = 60.0     # how often a waiting job has a machine asked, and
LOOK_AT_GPUS_TIMEOUT = 10.0     # how long all others wait for the answer

# How long a job stays in the queue whose machine took no command although it
# is connected: it has too many open, or its connection broke this moment.
NOT_TAKEN_SECONDS = 30.0
# How long a job is kept whose machine its cloud no longer lists (Phase 172).
# A list can lack a machine that runs on, and the next one has it again.
NOT_LISTED_SECONDS = 300.0

# How long a job waits for the filesystem of its machine to be mounted (Phase
# 296). After a restart that comes after the connection, and Manifold itself
# mounts a Google volume, at its next look at the machine.
MOUNT_WAIT_SECONDS = 600.0
# How long a watch whose launch got no machine waits before it launches again,
# if the catalog says "free" all the while (Phase 274).
WATCH_PAUSE_SECONDS = 600.0
# How long a job's cloud gives no answer before the bell says so (Phase 275).
CLOUD_SILENT_SECONDS = 600.0
# A job whose launches got no answer that often is given up (Phase 298).
LOST_ANSWERS = 3
# How the detail of a job begins that no job behind it can pass (Phase 276).
NO_FREE_SLOT = "waiting for a free machine slot"
# And of one that a smaller job can pass: what it needs is held by other
# machines, the spend limit or its volume (Phase 304).
NO_ROOM = "waiting until another machine is ended"
# How often a machine is asked how full its disks are (Phase 173).
DISK_LOOK_SECONDS = 120.0
# A sleep of this computer (awake.py) is told when it was this long, once we
# have been up again for this long.
TELL_SLEPT_SECONDS = 600.0
UP_AGAIN_SECONDS = 60.0
# How long a running machine does not answer before the bell says so, and how
# long it then keeps quiet about one that comes and goes.
OUT_OF_REACH_SECONDS = 600.0
OUT_OF_REACH_AGAIN_SECONDS = 6 * 3600.0

# Shared memory for every job container. NCCL and PyTorch move tensors between
# the processes of one machine through /dev/shm, and docker's default is 64 MB.
# vLLM on more than one GPU asks for 240 MB and does not start with less; a
# data loader with pictures is killed with "bus error". Only mesh containers had
# it until Phase 283. vLLM's own multi-node script uses 10.24g, LeRobot's docs
# 16g and SGLang's 32g; it is a ceiling on a tmpfs, not memory taken up front.
# --shm-size rather than --ipc host, which would share the HOST's IPC namespace
# with the container.
SHM_SIZE = "32g"


def mesh_environment(mesh: dict, *, role: str) -> list[tuple[str, str]]:
    """The variables every mesh container gets (Phase 118), in order.

    Set by the dispatcher for any network: mesh template, so no template
    can forget one: the runtimes fall back to the default-route (PUBLIC)
    address or to auto-selecting an interface when these are missing.
      VLLM_HOST_IP / SGLANG_HOST_IP  this node's mesh address: vLLM's and
          SGLang's message queues bind it (else the public default route)
      NCCL_SOCKET_IFNAME =<iface>    '=' is NCCL's exact-name match
      GLOO_SOCKET_IFNAME <iface>     Gloo takes the plain name, no '='
      NCCL_SOCKET_FAMILY AF_INET     tailscale0 also carries IPv6
      NCCL_IB_DISABLE 1              unless the run allowed a fabric: an
          active InfiniBand/RoCE port would carry NCCL's bulk traffic off
          the encrypted mesh
    MANIFOLD_NETWORK / MANIFOLD_ROLE tell the bootstrap how it was started
    (and the mock server which kind of job this is)."""
    iface = mesh["interface"]
    env = [("MANIFOLD_NETWORK", "mesh"), ("MANIFOLD_ROLE", role),
           ("MANIFOLD_MESH_IP", mesh["mesh_ip"]),
           ("VLLM_HOST_IP", mesh["mesh_ip"]),
           ("SGLANG_HOST_IP", mesh["mesh_ip"]),
           ("NCCL_SOCKET_IFNAME", f"={iface}"),
           ("GLOO_SOCKET_IFNAME", iface),
           ("NCCL_SOCKET_FAMILY", "AF_INET")]
    if not mesh.get("allow_rdma"):
        env.append(("NCCL_IB_DISABLE", "1"))
    return env


def render_docker_command(
    template: JobTemplate, parameters: dict, *, filesystem: str | None,
    task_id: str, env_file: str | None = None, mesh: dict | None = None,
) -> str:
    """Build the docker run invocation for a task.

    Every substituted value is shell-quoted, and substituted exactly once
    (substitute_parameters: a value that itself contains another
    parameter's {{name}} is text, never a second substitution). Quoting
    protects a placeholder that stands OUTSIDE quotes in the template's
    command. One written inside a quoted string (`bash -c "... {{x}} ..."`)
    cannot be quoted, so only a value that needs no quoting is rendered
    there (quoted_placeholders); anything else raises. Every
    mount is checked again AFTER its parameters are filled in
    (mount_escape): the template's text was checked at load, but a value
    can carry the ".." the text does not. Ports are ALWAYS published on
    127.0.0.1 — a template cannot open a public listener no matter what it
    declares (see CLAUDE.md hard rules), and the port numbers come from the
    task's own parameters (resolve_ports), never from a template default.

    filesystem None = a scratch-only instance (storage_plan said it may
    run): fallback_ephemeral mounts go under /workspace/ephemeral and
    optional_persistent mounts are left out. env_file is a PATH, never a
    value - secrets reach the container through it and nowhere else.

    mesh (Phase 118) is given only for a cluster group member of a
    network: mesh template, dispatched onto a node of a mesh-ready cluster
    ({mesh_ip, interface, allow_rdma}). The container then shares the
    node's network namespace (the node's host firewall confines it to the
    mesh), gets unlimited locked memory for NCCL, and the mesh_environment variables; its ports are NOT
    published, because there is nothing to publish under host networking:
    the server binds 127.0.0.1 itself. A network: mesh template rendered
    WITHOUT mesh runs exactly as before, bridged, ports published on
    127.0.0.1, and is told so (MANIFOLD_NETWORK=bridge).
    """
    if mesh is not None and not template.is_mesh:
        raise ValueError(f"{template.name} is not a network: mesh template")
    persistent_root = f"/lambda/nfs/{filesystem}" if filesystem else None

    # coerce_parameters already refuses these, so reaching this is a caller
    # that skipped it; rendering the value anyway would hand it to the
    # instance's own shell, outside the container.
    for name in sorted(quoted_placeholders(template.command)):
        if name in parameters and not is_plain_value(parameters[name]):
            raise ValueError(
                f"parameter '{name}' sits inside a quoted string in "
                f"{template.name}'s command, where a value cannot be "
                f"shell-quoted; it may hold only {PLAIN_VALUE_HINT}")
    command = substitute_parameters(template.command, parameters,
                                    quote=shlex.quote)

    parts = [
        "docker run --rm",
        f"--name manifold-task-{task_id}",
        "--gpus all",
        f"--shm-size {SHM_SIZE}",
    ]
    if template.user:
        # Restores docker's root default for images that drop privileges
        # (validated to "root" at template load; see templates.py).
        parts.append("--user 0:0")
    if template.entrypoint:
        # Overrides an image's opinionated ENTRYPOINT, which would
        # otherwise consume the command below as its own arguments.
        parts.append(f"--entrypoint {shlex.quote(template.entrypoint)}")
    if template.network == "host":
        # Loopback-consumer jobs (llm-synthesize) dial servers other jobs
        # publish on the host's 127.0.0.1. Mutually exclusive with ports
        # (enforced at template load).
        parts.append("--network host")
    if mesh is not None:
        parts.append("--network host")
        parts.append("--ulimit memlock=-1")
    for volume in template.volumes:
        if volume.host.startswith(PERSISTENT_TOKEN) and persistent_root is None:
            if volume.optional_persistent:
                continue
            if not volume.fallback_ephemeral:
                # storage_plan refuses these before rendering; reaching here
                # is a caller bug, and guessing a path would be worse.
                raise ValueError(
                    f"volume {volume.host} needs a persistent filesystem")
            host = volume.host.replace(PERSISTENT_TOKEN, EPHEMERAL_ROOT)
        elif persistent_root is not None:
            host = volume.host.replace(PERSISTENT_TOKEN, persistent_root)
        else:
            host = volume.host
        # Parameters may appear inside mount paths too (e.g. input_dir).
        host = substitute_parameters(host, parameters)
        # The mount jail, on the path docker will actually be given.
        # coerce_parameters already refuses ".." in such a value, so
        # reaching this is a caller that skipped it; mounting the path
        # anyway would be worse than failing the task.
        if volume.host.startswith(PERSISTENT_TOKEN):
            root = persistent_root or EPHEMERAL_ROOT
        else:
            root = EPHEMERAL_ROOT
        escape = mount_escape(host, root)
        if escape is not None:
            raise ValueError(
                f"volume {volume.host} resolves to {host!r}, which {escape}; "
                f"nothing outside the persistent filesystem or "
                f"{EPHEMERAL_ROOT} may be mounted into a job container")
        suffix = ":ro" if volume.read_only else ""
        parts.append(f"-v {shlex.quote(host)}:{shlex.quote(volume.container)}{suffix}")
    if mesh is None:
        for host_port, container_port in resolve_ports(template, parameters):
            parts.append(f"-p 127.0.0.1:{host_port}:{container_port}")
    # Python keeps what it prints until it has 8 KB when nobody sits at a
    # terminal, so a script's progress came in the log late, and after a kill
    # not at all. Before the template's own env, which may say otherwise.
    parts.append("-e PYTHONUNBUFFERED=1")
    # vLLM, axolotl and Hugging Face's libraries tell their makers what was run,
    # each one unless it is told not to. All of them read this one (Phase 332).
    parts.append("-e DO_NOT_TRACK=1")
    for key, value in template.env.items():
        parts.append(f"-e {shlex.quote(f'{key}={value}')}")
    # After the template's own env, so the mesh's values are the ones that
    # stand (docker keeps the last of a repeated -e).
    if mesh is not None:
        for key, value in mesh_environment(
                mesh, role="server" if template.is_server else "batch"):
            parts.append(f"-e {shlex.quote(f'{key}={value}')}")
    elif template.is_mesh:
        parts.append("-e MANIFOLD_NETWORK=bridge")
    if env_file:
        parts.append(f"--env-file {shlex.quote(env_file)}")
    parts.append(template.image)
    parts.append(command)
    return " ".join(parts)


# The wrapper could not make the job's log, so it did not start the job. Said on
# its stderr, where no container can write: one may exit with this number too.
CANNOT_LOG_EXIT = 73
CANNOT_LOG = "manifold: the log of this job cannot be written; nothing ran"


# What Docker knows about a container's end and its exit code does not say. The
# job's own log ends with one of them, and so does its error.
MEMORY_FULL = ("the main memory of the machine was full (not the GPU's), and "
               "Linux ended a program of this job")
STOPPED_THERE = ("something on the machine stopped it, such as docker stop, "
                 "docker rm or pkill")
DOCKER_RESTARTED = "Docker was restarted on the machine, which ends the jobs there"


def docker_events(name: str, since: str, *events: str) -> str:
    """Shell that prints what Docker saw happen to the container `name`, one
    line each: `oom`, `kill`, or `die` and the exit code. Docker keeps its
    last 256 events, also of containers that are removed. It leaves out those
    of the second that has begun, so this waits for the next one to begin."""
    wanted = " ".join(f"--filter event={e}" for e in events)
    return (f"docker events --since {since} --until $(($(date +%s)+1)) "
            f"--filter container={name} {wanted} "
            "--format '{{.Action}} {{.Actor.Attributes.exitCode}}' 2>/dev/null")


def _model_folders(template: JobTemplate, filesystem: str | None) -> list[str]:
    """Where a job's containers keep what they download, on the machine."""
    root = volumes.mount_path(filesystem) if filesystem else EPHEMERAL_ROOT
    return [f"{root}/{folder}" for folder in needs_models.kept_in(template)]


def after_docker_run(name: str, log_q: str) -> str:
    """Shell for right after a `docker run` that failed: the container's own
    exit code, and in the log why it ended, when Docker knows (Phase 230).

    `docker run` only waits for the container. Killed itself (`killall -9
    docker`), it ends with 137 while the container runs on: the job read
    "failed", its machine counted as idle, and the GPU was still in use. So
    as long as the container runs, its output is followed another way.

    A Docker that was restarted has forgotten what it saw, and the code is 125
    or 137. Then its program is younger than the job (Phase 293).

    The trap: a stop (stop_task_command) sends TERM to this shell as well,
    and the code of a job that had just ended by itself would be lost."""
    said = docker_events(name, "$began", "oom", "kill", "die")
    return (
        "code=$?; if [ $code != 0 ]; then trap : TERM; "
        "ran=${at:-$began}; at=${at:-$(date +%s)}; "
        "while [ \"$(docker inspect -f '{{.State.Running}}' "
        f"{name} 2>/dev/null)\" = true ]; do "
        f"docker logs -f --since $at {name} >> {log_q} 2>&1; "
        "at=$(date +%s); sleep 1; done; "
        f"said=$({said}); "
        "died=$(echo \"$said\" | sed -n 's/^die //p' | tail -n 1); "
        "code=${died:-$code}; case \"$said\" in "
        f"*oom*) echo {shlex.quote(f'[manifold] {MEMORY_FULL}')};; "
        f"*kill*) echo {shlex.quote(f'[manifold] {STOPPED_THERE}')};; "
        '"") [ "$(ps -o etimes= -C dockerd 2>/dev/null | head -n 1)" -lt '
        '$(($(date +%s) - ran)) ] 2>/dev/null && '
        f"echo {shlex.quote(f'[manifold] {DOCKER_RESTARTED}')};; "
        f"esac >> {log_q}; fi; (exit $code)")


# How long a job waits before its container image is asked for again, in seconds.
# The machine costs money meanwhile, so this is about seven minutes in all.
IMAGE_PAUSES = (15, 30, 60, 120, 180)
# What Docker says when asking again does not help.
IMAGE_REFUSED = ("manifest unknown|not found|does not exist|no matching manifest|"
                 "no space left|denied|unauthorized")
NO_IMAGE = ("Docker did not get the image, and says why just before the end "
            "of the log")


def docker_run_again(docker_cmd: str, image: str, log_q: str) -> str:
    """Shell that starts a job's container, and tries it again when Docker does
    not get the image (Phase 278): the registry is busy, or the connection broke
    off. That was the end of the job, and of the machine that it had started.

    125 is the code of `docker run` itself, but a container can end with it too.
    When the image is there, it was not the download."""
    there = f"docker image inspect {shlex.quote(image)} >/dev/null 2>&1"
    refused = f"tail -n 5 {log_q} | grep -qiE {shlex.quote(IMAGE_REFUSED)}"
    pauses = " ".join(str(seconds) for seconds in IMAGE_PAUSES)
    return (f"for pause in {pauses} 0; do ({docker_cmd}) >> {log_q} 2>&1; code=$?; "
            f"if [ $code != 125 ] || {there}; then break; fi; "
            f"if [ $pause = 0 ] || {refused}; then "
            f"echo {shlex.quote(f'[manifold] {NO_IMAGE}')} >> {log_q}; break; fi; "
            f'echo "[manifold] Docker did not get the image, trying it again '
            f'in $pause s" >> {log_q}; sleep $pause; done; (exit $code)')


def follow_again_command(name: str, remote_log: str) -> str:
    """The remote command that puts a new shell beside a container that runs
    on although its own was killed, when no docker program follows it any
    more. The log goes on from the second of its last line."""
    log_q = shlex.quote(remote_log)
    base = remote_log.rsplit(".", 1)[0]
    kept = det.keep_code(shlex.quote(base + ".code"), shlex.quote(base + ".exit"))
    runner = (f"began=1; at=$(date -r {log_q} +%s); (exit 137); "
              f"{after_docker_run(name, log_q)}; {kept}")
    return (f"[ \"$(docker inspect -f '{{{{.State.Running}}}}' {name} "
            "2>/dev/null)\" = true ] && "
            f"! pgrep -f '^([^ ]*/)?docker (run|logs) .*{name}' >/dev/null && "
            f"{{ nohup bash -c {shlex.quote(runner)} "
            "< /dev/null > /dev/null 2>&1 & }; true")


def wrap_remote_command(docker_cmd: str, remote_log: str, *,
                        ensure_dirs: list[str],
                        require_mount: str | None,
                        secret_file: str | None = None,
                        container_name: str | None = None,
                        image: str | None = None) -> str:
    """Wrap a docker command for remote dispatch: prove the persistent home
    is really mounted, create the dirs it needs, tee all output to a
    persistent log, and — critically — propagate the CONTAINER's exit code
    through the pipe.

    Without `set -o pipefail` a pipeline's exit code is the LAST command's
    (tee, which always exits 0), so every job would report "succeeded" no
    matter what the container did. Found on real hardware at the Phase 15
    gate: two crashed vllm-serve jobs showed green.

    `require_mount` is the filesystem/volume name whose mount this command
    depends on, and it has NO DEFAULT on purpose: every caller has to
    decide, out loud, whether it is about to write to persistent storage.
    Pass None only for a command that touches none.

    The guard matters because `mkdir -p /lambda/nfs/<name>/task-logs` on an
    UNMOUNTED path silently makes an ordinary directory on the instance's
    auto-delete boot disk. The job then runs, writes its outputs and its
    log there, reports success - and all of it dies with the box. On GCP a
    volume is mounted by Manifold after the instance is already CONNECTED,
    so there is a real window in which that is the state; on Lambda the
    same thing happens if the NFS mount ever falls off. Both refuse here
    instead, with exit code volumes.NOT_A_MOUNT_EXIT and a message saying
    which path was not a mount.
    """
    mkdirs = " ".join(shlex.quote(d) for d in ensure_dirs)
    # The job must SURVIVE the streaming SSH session. A backend restart (or
    # network blip) kills the session; when the docker client was the
    # session's child piping into the channel, the container died with it
    # (observed live: exit 141, SIGPIPE, 2026-07-16). So the container runs
    # detached under nohup with its output going to the persistent LOG FILE
    # (never the SSH pipe), then writes its exit code to <task>.exit. The
    # session merely follows the log and waits for the exit file: if the
    # session dies, only the tail dies, and a restarted backend re-adopts
    # the task by polling for the exit file (_readopt_running_tasks).
    # nohup over setsid: same immunity for this shape, and it exists on
    # macOS too, so the wrapper tests can execute it in a real shell.
    log_q = shlex.quote(remote_log)
    exit_q = shlex.quote(remote_log.rsplit(".", 1)[0] + ".exit")
    code_q = shlex.quote(remote_log.rsplit(".", 1)[0] + ".code")
    runner = (f"{docker_run_again(docker_cmd, image, log_q)}; " if image else
              f"({docker_cmd}) > {log_q} 2>&1; ")
    if container_name:
        # The name at the beginning is for job_state_command.
        runner = (f": {container_name}; began=$(date +%s); at=; {runner}"
                  f"{after_docker_run(shlex.quote(container_name), log_q)}; ")
    runner += f"{det.keep_code(code_q, exit_q)}; exit $code"
    if secret_file:
        # The env-file must outlive the last `docker run` reading it and
        # nothing more. It is gone within seconds of the container existing:
        # a watcher removes it as soon as `docker inspect` sees the
        # container, and an EXIT trap removes it if docker never got that
        # far (pull failure, bad flag). The backend's own finally is a
        # third path; /tmp dying with the box is the fourth.
        sq = shlex.quote(secret_file)
        name_q = shlex.quote(container_name or "")
        # It also stops once the exit file exists: a docker run that dies
        # before creating the container (bad flag, pull failure) would
        # otherwise leave this loop polling for an hour after the trap
        # has already removed the file.
        watcher = (f"( i=0; while [ $i -lt 3600 ]; do "
                   f"docker inspect {name_q} >/dev/null 2>&1 && break; "
                   f"[ -f {exit_q} ] && break; "
                   f"i=$((i+1)); sleep 1; done; rm -f {sq} ) &")
        runner = f"trap 'rm -f {sq}' EXIT; {watcher} {runner}"
    # The guard is its OWN list, ended with `;` and never joined with `&&`,
    # and so is what makes the folder and the log. `&` binds a whole list: with
    # `guard && mkdir ... && nohup ... &` their `exit` left only the background
    # subshell, and the outer shell waited for an exit file that nothing would
    # ever write. The job was "running", and its machine billed, for as long as
    # nobody looked. For the guard the real-shell test caught that; for a
    # folder that cannot be written it was found on a real Linux (Phase 188).
    guard = f"{volumes.mount_guard(require_mount)}; " if require_mount else ""
    prepare = (f"{{ mkdir -p {mkdirs} && rm -f {exit_q} && : > {log_q} && "
               f"{det.ROOM_FOR_CODE}{code_q}; }} || "
               f"{{ echo '{CANNOT_LOG}' >&2; exit {CANNOT_LOG_EXIT}; }}; ")
    # The tail holds the SSH session's stdout, and sshd keeps a session's
    # channel open until every holder of that stdout has closed it. This
    # shell kills its tail at its normal end, but a stop (stop_task_command)
    # SIGTERMs this shell too: its pkill pattern matches the container
    # name in this shell's own command line. Killed outright, the shell
    # never reached `kill $TAILPID`, the tail ran on, the stream never
    # ended, and the stopped task stayed 'running' for as long as the
    # backend ran (Phase 118 review, round two). So the shell traps TERM:
    # it takes its tail with it and exits 143 (128 + SIGTERM), which ends
    # the stream. The trap runs once the current `sleep 2` returns. It is
    # set before the tail starts; the tail and the runner do not inherit it.
    #
    # The trap reads the exit file first (round three). The container may
    # have ended ON ITS OWN in the seconds this shell still waits after the
    # exit file appears (the rest of a `sleep 2`, then the `sleep 1`). A
    # stop landing there (a cancel, or a cluster group's stop because a
    # sibling failed at the same moment) used to replace the container's
    # real code, say 3, with 143. So the code the runner wrote stands
    # whenever there is one, as it does for the restart poller
    # (_readopt_one). 143 is left for a stop that got there before the
    # runner wrote anything.
    on_term = (f"exitf={exit_q}; "
               "trap 'kill $TAILPID 2>/dev/null; "
               "[ -s \"$exitf\" ] && exit \"$(cat \"$exitf\")\"; "
               "exit 143' TERM; ")
    # The runner's own exit code is the container's too. It is asked for when
    # there is no exit file although the runner has ended (the disk took not
    # even the renamed file): an empty answer would be `exit`, which is 0.
    return (
        f"{guard}{prepare}"
        f"nohup bash -c {shlex.quote(runner)} < /dev/null > /dev/null 2>&1 & "
        f"JOBPID=$!; {on_term}"
        f"tail -n +1 -F {log_q} 2>/dev/null & TAILPID=$!; "
        f"while [ ! -f {exit_q} ] && kill -0 $JOBPID 2>/dev/null; do sleep 2; done; "
        f"sleep 1; kill $TAILPID 2>/dev/null; rc=$(cat {exit_q} 2>/dev/null); "
        f"[ \"$rc\" ] || {{ wait $JOBPID; rc=$?; }}; exit $rc"
    )


def job_state_command(task_id: str, exit_file: str, remote_log: str = "",
                      filesystem: str | None = None) -> str:
    """The remote command that says how a job is: its exit code once there is
    one, else docker's word for the state of its container, else `starting`,
    `unmounted`, `restarted` or `gone`.

    `unmounted`: the filesystem that has the exit code is not there, so nobody
    can say yet. `restarted`: the machine began anew after the last line of the
    log (Phase 296).

    `starting`: `docker run` is at work and has not made the container yet.
    It downloads the image first, which takes minutes, and a job was recorded
    as failed when the link broke in that time. The pattern is the beginning
    of docker's own command line, or of the job's shell, which waits before it
    tries the download again. So no other shell that has the same words in its
    command line matches, this one included.

    -s: the exit file must exist AND be non-empty. The wrapper's
    `echo $? > file` creates-then-writes, so a bare `cat` racing that write
    succeeds with empty output - which read as "gone" and failed a task whose
    container had just finished fine. It is looked at again at the end, for a
    job that ended between the questions: for some seconds, because its shell
    asks Docker first how it ended (after_docker_run). Without that shell,
    Docker's own record of the end has the code."""
    name = f"manifold-task-{task_id}"
    code = f"[ -s {shlex.quote(exit_file)} ] && cat {shlex.quote(exit_file)}"
    there = volumes.mounted_probe(filesystem) if filesystem else "true"
    return (f"{{ {code}; }} || "
            f"docker inspect -f '{{{{.State.Status}}}}' {name} 2>/dev/null || "
            f"{{ pgrep -f '^(docker run --rm --name {name} |bash -c (trap .*)?: {name};)' "
            f">/dev/null && echo starting; }} || "
            f"{{ for i in 1 2 3 4; do sleep 1; {code} && break; done; }} || "
            f"{{ {docker_events(name, '1', 'die')} | sed -n 's/^die //p' | "
            f"tail -n 1 | grep .; }} || "
            f"if ! {there}; then echo unmounted; "
            f"elif [ \"$(date -r {shlex.quote(remote_log)} +%s)\" -lt "
            "\"$(awk '/^btime/ {print $2}' /proc/stat)\" ] 2>/dev/null; "
            "then echo restarted; else echo gone; fi")


def read_log_command(remote_log: str, after: int, *, follow: bool) -> str:
    """The remote command that prints a job's log on the box after line
    number `after`. With `follow` it goes on with what is added, until its
    stdin closes: that is when nobody reads it any more, on purpose or
    because the link is gone. Without that it would stay on the box."""
    tail = f"tail -n +{after + 1}"
    if not follow:
        return f"{tail} {shlex.quote(remote_log)} 2>/dev/null"
    script = f'{tail} -F "$1" 2>/dev/null & t=$!; read -r _; kill $t'
    return f"bash -c {shlex.quote(script)} _ {shlex.quote(remote_log)}"


async def copy_lines(process, queue, task_id: str, after: int) -> list[str]:
    """Put what a job prints into its log as it comes, from line number
    `after` + 1. Only whole lines are counted: one that a broken link cut
    short comes again, whole."""
    lines = []
    async for line in process.stdout:
        if not line:
            break       # asyncssh gives one of these at the end, not a line
        after += line.endswith("\n")
        lines.append(line.rstrip("\n"))
        queue.append_log(task_id, lines[-1], after)
        if len(lines) % 100 == 0:
            await asyncio.sleep(0)      # a long log is not all there is to do
    return lines


class LogCopy:
    """Goes on copying a running job's log from the box, after the stream
    that brought it has ended with the link or with the backend."""

    # A job whose log cannot be read has a result all the same.
    TRIES = 5

    def __init__(self, queue, db, task_id: str, remote_log: str):
        self._queue = queue
        self._db = db
        self._task_id = task_id
        self.remote_log = remote_log
        self._reader: asyncio.Task | None = None
        self._failed = 0
        self.known = db.last_box_line(task_id) is not None

    def follow(self, conn: ManagedConnection) -> None:
        """Called again and again while the job runs: reads on after a break."""
        if self._reader is None or self._reader.done():
            self._reader = asyncio.create_task(self._follow(conn))

    async def _follow(self, conn: ManagedConnection) -> None:
        try:
            await self._read(conn, follow=True)
        except Exception:   # noqa: BLE001 - the link; the next look reads on
            logger.debug("following the log of %s", self._task_id, exc_info=True)

    async def _read(self, conn: ManagedConnection, *, follow: bool) -> None:
        after = self._db.last_box_line(self._task_id)
        # The simple stand-ins for a connection have no log to read.
        create = getattr(conn.ssh_connection(), "create_process", None)
        if after is None or create is None:
            return
        process = await create(
            read_log_command(self.remote_log, after, follow=follow))
        try:
            await copy_lines(process, self._queue, self._task_id, after)
            await process.wait()
            if process.exit_status is None:
                raise ConnectionError("the link broke before the log's end")
        finally:
            process.close()

    async def finish(self, conn: ManagedConnection) -> bool:
        """The job has ended: read what is left. False: try again."""
        await self.stop()
        try:
            await self._read(conn, follow=False)
        except Exception as exc:   # noqa: BLE001
            if disk_is_full(exc):
                return False        # this computer's, not the log's fault
            self._failed += 1
            if self._failed < self.TRIES:
                return False
            self._queue.append_log(self._task_id, (
                f"[manifold] the rest of this log could not be read "
                f"({type(exc).__name__}); it is in {self.remote_log}"))
        return True

    async def stop(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)


def stop_task_command(task_id: str) -> str:
    """The remote command that stops a running task, for cancel_task and
    for a cluster group's stop alike.

    `docker rm -f` ends a running container (SIGKILL, then removed). The
    pkill covers a job still pulling its image, where no container exists
    yet and the docker CLIENT is the thing to stop. Its pattern also
    matches the job's wrapper shell and runner, whose command lines carry
    the container name, which stops a job whose `docker run` has not been
    reached yet. The wrapper traps that TERM and takes its log tail with
    it, so the job's stream ends and the task settles (wrap_remote_command).

    The [m] bracket keeps the pattern from matching pkill's own command
    line. On Linux it still matches this command's own shell (the `docker
    rm` part names the container), which is harmless: nothing is left for
    that shell to do."""
    return (f"docker rm -f manifold-task-{task_id} >/dev/null 2>&1; "
            f"pkill -f '[m]anifold-task-{task_id}' 2>/dev/null; true")


def task_log_dir(filesystem: str | None) -> str:
    """Where the wrapper keeps a task's log and exit file on the instance:
    the persistent filesystem when there is one, scratch when there is not
    (and then the log dies with the box, like everything else it ran)."""
    if filesystem:
        return f"/lambda/nfs/{filesystem}/task-logs"
    return f"{EPHEMERAL_ROOT}/task-logs"


def output_paths_for(template: JobTemplate, parameters: dict,
                     filesystem: str | None) -> list[str]:
    """The persistent host paths a task writes to (its writable mounts).
    None on a scratch-only instance: nothing it writes is persistent, and
    listing a /workspace/ephemeral path as an "output" would promise a file
    that dies with the box."""
    if not filesystem:
        return []
    persistent_root = f"/lambda/nfs/{filesystem}"
    paths = []
    for volume in template.volumes:
        if volume.read_only or not volume.host.startswith(PERSISTENT_TOKEN):
            continue
        host = volume.host.replace(PERSISTENT_TOKEN, persistent_root)
        paths.append(substitute_parameters(host, parameters))
    return paths


class IdleHold(NamedTuple):
    """One node of a cluster judged idle that is not idle any more: found
    by Dispatcher._idle_verdict_changed just before the teardown.

    `why` names the node and what changed ("n1 shows GPU work: ..."); the
    cluster's reason joins every hold's. `state` and `busy` are that
    node's own, as the per-node pass would note them, so the node is not
    reported idle while it is a reason the cluster stays up (Phase 118
    review, rounds five and six)."""
    instance_id: str
    state: str
    busy: bool | None
    why: str


def _job(task: dict) -> str:
    return f"job {task['id']} ({task['template']})"


def _some(things: list[str], named: int = 3) -> str:
    """The first few, and how many more there are."""
    more = len(things) - named
    return "; ".join(things[:named]) + (f"; and {more} more" if more > 0 else "")


def _ssh_never_answered(launch: dict) -> bool:
    """Is this launch KNOWN never to have answered SSH? Only on evidence:

    - it is still being created (launching, retrying), or still booting
      with no connected_at: nothing has answered yet;
    - Manifold closed it knowing its SSH had never answered and nothing has
      answered since (ssh_unanswered_at, see db.py). The orphan repair may
      have made such a row 'active' (its provider lists the box), so the
      status alone cannot say.

    Everything else is False, including "cannot tell": a row from before
    the column existed, or a machine bound to its row after its connection
    was already up (Phase 117's unconfirmed create settled after a restart,
    review round seven). Round six read a missing connected_at as "never
    answered", and such a node was destroyed unreachable with nothing
    rescued."""
    status = launch.get("status")
    if status in ("launching", "retrying"):
        return True
    if status == "booting":
        return not launch.get("connected_at")
    return bool(launch.get("ssh_unanswered_at")) and \
        not launch.get("connected_at")


def _jobs(ids: list[str]) -> str:
    return "1 job" if len(ids) == 1 else f"{len(ids)} jobs"


class Dispatcher:
    """Owns the three background loops: tasks, idle, capacity watches."""

    def __init__(
        self,
        settings: Settings,
        orchestrator: Orchestrator,
        queue: TaskQueue,
        templates: dict[str, JobTemplate],
        db: Database,
        lambda_client: LambdaClient,
        *,
        image_checker: ImageChecker | None = None,
        notifier=None,
        worklog=None,
        prefs=None,
        model_lookup=None,
        job_files: JobFiles | None = None,
        clock=time.monotonic,
    ):
        self.settings = settings
        self.orchestrator = orchestrator
        self.queue = queue
        self.templates = templates
        self.db = db
        self.client = lambda_client
        # The rescue that runs before every termination asks which scratch
        # directories are caches a template declared re-downloadable. That
        # is task and template knowledge, which lives here; the decision
        # (what may be left behind) stays in the orchestrator's rescue.
        orchestrator.declared_cache_dirs = self.declared_cache_dirs
        # Pre-launch image preflight (None = skip, images assumed fine).
        self.image_checker = image_checker
        # What came with the jobs, until they are over (Phase 491).
        self.job_files = job_files
        # NotificationCenter (optional): pings when a job settles. Batch jobs
        # run for hours unattended - the point of Manifold is that you are not
        # sitting there watching the log.
        self.notifier = notifier
        # Worklog (optional): every settled job becomes one markdown entry
        # other agents can read (see worklog.py).
        self.worklog = worklog
        # PreferenceStore (optional): only the monthly budget is read here,
        # and only to decide whether a threshold ping is due. The guards
        # themselves stay in the orchestrator (hard rule) - this loop never
        # refuses anything, it only tells you where you are.
        self.prefs = prefs
        self._clock = clock
        # What jobs wrote comes to this computer (Phase 492).
        self.results = JobResults(db, settings.tasks, orchestrator, clock=clock,
                                  touch=self.touch_activity, notifier=notifier)
        self._model_lookup = model_lookup
        self._cloud_silent_since: dict[str, float] = {}     # by job id
        self._lost_answers: Counter = Counter()             # by job id
        self._loops: list[asyncio.Task] = []
        # In-flight dispatched jobs: task id -> the asyncio task running it.
        # Guards the queued->running gap against double-dispatch and lets
        # stop() cancel work in progress.
        self._dispatching: dict[str, asyncio.Task] = {}
        # Tasks inside _remove_secret_file right now. stop() lets them
        # finish that step instead of cancelling it (see stop()).
        self._cleaning_up: set[asyncio.Task] = set()
        # The instance each of those was picked for. A picked task stays
        # 'queued' in the database until its dispatch reaches mark_running
        # (the image preflight is awaited first), and for that stretch this
        # is the only record of the slot it already owns on its box.
        self._dispatching_on: dict[str, str] = {}
        # Jobs that were put back (_put_back): until when, and why.
        self._not_taken: dict[str, tuple[float, str]] = {}
        # Jobs that were not sent yet when Manifold was closed (Phase 307).
        self._not_sent: set[str] = set()
        # Jobs whose filesystem was not mounted: since when.
        self._unmounted_since: dict[str, float] = {}
        # Terminal activity is reported by the terminal WS handler (Phase 5);
        # jobs update it too, so "idle" means neither jobs nor shells.
        self.last_activity: dict[str, float] = {}
        # Instance id -> cluster id, as the last idle pass read it (Phase
        # 118), so idle_status counts a cluster node down on the same
        # cluster-wide clock the sweep judges it by.
        self._idle_cluster_of: dict[str, str] = {}
        # The idle sweep's own verdict per instance, kept so READERS can see
        # the reasoning the sweep already does (Phase 94). The sweep knows
        # the difference between a model that is still loading and a box
        # nobody wants, and used to spend that knowledge on one decision and
        # throw it away; an agent looking at the same instance got
        # idle_seconds and had to guess. It guessed wrong and terminated a
        # vLLM box six minutes into its warmup.
        #
        # A CACHE, deliberately: answering "is it loading?" live means
        # probing the instance, and this feeds a list the dashboard polls
        # every few seconds. Each entry carries the sweep tick that wrote
        # it so a stale verdict can be recognised rather than trusted.
        self._activity: dict[str, dict] = {}
        # Last "spared because the GPU was working" reason audited per
        # instance, so a long job writes ONE row instead of one per poll,
        # and writes a fresh one when the reason changes. Cleared when the
        # box goes quiet, so a second busy spell is reported again.
        self._gpu_busy_noted: dict[str, str] = {}
        # What the last detached-command probe saw per instance (Phase 95):
        # (checked_at monotonic, handles confirmed ALIVE). The probe rides
        # the 30s telemetry loop; the 15s idle sweep reads this instead of
        # probing again, and treats it as evidence only while FRESH - stale
        # confirmation is no confirmation (see _check_idle).
        self._detached_alive: dict[str, tuple[float, list[str]]] = {}
        # Programs that work without the GPU (Phase 170): when they were last
        # seen, how many looks in a row, and which.
        self._cpu_work: dict[str, tuple[float, int, str]] = {}
        # When each machine was last asked about its disks, and which were
        # nearly full then.
        self._low_disks: dict[str, tuple[float, list[dict]]] = {}
        # Since when a machine does not answer over SSH (None: it does), and
        # when the bell said so last (_say_if_out_of_reach).
        self._out_of_reach: dict[str, float | None] = {}
        self._told_out_of_reach: dict[str, float] = {}
        self.awake = orchestrator.awake
        # Last telemetry prune (Phase 98), monotonic. Hourly cadence riding
        # the telemetry loop - retention needs no loop of its own.
        self._last_prune = 0.0
        # Instances whose idle auto-termination the user switched off; also
        # persisted on the launch row (see keep_alive_enabled).
        self._keep_alive_mem: set[str] = set()
        # Instance ids already given the external-instance keep-alive
        # default, so a user switching it OFF is not overridden next sweep.
        self._external_defaulted: set[str] = set()
        self.on_capacity_available = None   # hook for notifications (set by app)
        # The agent harness's answer to "are you using this instance right
        # now?" (review round 19, conf6): instance id -> the reason in words,
        # or None. Set by the app to the harness runtime's own check, and
        # asked at every idle verdict (see _harness_use). The idle clock
        # alone cannot see a harness command that runs longer than the
        # window, or a session waiting on an approval to act on the box:
        # nothing touches activity while either lasts. None: no harness.
        self.harness_in_use = None
        # Catalog snapshot for the auto-manage capacity pre-check, refreshed
        # at most every watches.poll_seconds so parked jobs never hammer the
        # rate-limited catalog on the fast auto-manage tick. _capacity_denied
        # holds (gpu_type, region) pairs whose LAUNCH failed on capacity
        # after the snapshot said yes (the catalog lags reality); a denial
        # stands until the next snapshot refresh.
        # Phase 114: all three are PER PROVIDER, because an auto-managed job
        # or a watch now names its cloud and each cloud has its own catalog.
        self._capacity_types: dict[str, dict | None] = {}
        self._capacity_checked_at: dict[str, float] = {}
        self._capacity_denied: set[tuple[str, str, str]] = set()
        # Model-readiness cache: task_id -> {ready, error, checked_at}. A
        # served model's task goes 'running' the instant its container is
        # launched, but vLLM needs minutes to pull the image, download
        # weights, and load the GPU before its API answers. This tracks
        # "actually answering", probed via GET /v1/models with a TTL.
        self._readiness: dict[str, dict] = {}
        # {task: (when, GB)}: what a server that takes all GPU memory has left on its
        # machine, None while it is loading (_look_at_the_gpus).
        self._gpu_left: dict[str, tuple[float, float | None]] = {}
        # Servers that leave no memory for a job that may stop them: {server: job},
        # and {server: (when it was tried, why it did not work)}.
        self._in_the_way: dict[str, dict] = {}
        self._stops: dict[str, tuple[float, str]] = {}
        # Jobs that start only when somebody stops a server: {job: the servers}.
        self._waits_for_you: dict[str, list[dict]] = {}
        # Agent-readiness probe results (Phase 115): task_id -> the probe's
        # verdict, and the probe tasks still in flight. Dropped when the
        # model stops answering (a restarted server is re-verified) and when
        # the task settles.
        self._agent_probe: dict[str, dict] = {}
        self._agent_probe_tasks: dict[str, asyncio.Task] = {}
        # Instances whose GPU passed (or timed out of) the first-job CUDA
        # preflight; later jobs skip the probe. In-memory on purpose: a
        # backend restart re-probes once, which costs seconds and re-covers
        # any instance that was mid-boot during the restart.
        self._gpu_ready: set[str] = set()
        # The GPU driver of each, as that preflight read it (gpu_driver).
        self._drivers: dict[str, tuple[int, float, str]] = {}
        # Task ids the user asked to stop: their completion is labeled
        # "cancelled by user" instead of a raw container exit code.
        self._cancel_requested: set[str] = set()
        # Auto-managed jobs whose cancel is ending their machine right now.
        # Only it settles them: to the loops the machine would just be gone.
        self._cancelling: set[str] = set()
        # The auto-managed job whose launch is being checked and recorded now.
        self._launching_for: str | None = None
        # F7b: blocked-termination retry backoff, instance id ->
        # (next attempt at, last delay). See _terminate_for.
        self._blocked_retry: dict[str, tuple[float, float]] = {}
        # Max-lifetime ceiling bookkeeping (Phase 76b), all in memory on
        # purpose. The idle loop runs every 15s, so an audit row or a
        # notification per pass would be 5,760 rows a day per instance: a
        # flood that buries the rows that matter. Losing this state on a
        # restart costs at most one repeated note.
        #   _ceiling_notes    instance id -> the audit note we last recorded
        #   _ceiling_pings    instance id -> the notification we last sent
        #   _ceiling_deferred instance id -> why the ceiling did NOT fire
        #                     (read straight back out by ceiling_status)
        self._ceiling_notes: dict[str, str] = {}
        self._ceiling_pings: dict[str, str] = {}
        self._ceiling_deferred: dict[str, str] = {}
        # Cluster groups (Phase 118, stage 2b), all in memory:
        #   _group_of      task id -> its group id, while it is dispatching
        #   _group_gates   group id -> the one mesh re-check its members
        #                  wait on before any of them starts
        #   _group_hold    group id -> monotonic time before which it is
        #                  not picked again (a gate that held it back)
        #   _group_tokens  group id -> the Ray token its members share, kept
        #                  until every member has built its env-file
        #   _group_stopping groups whose members are being stopped because
        #                  one of them ended (so the cascade runs once)
        #   _group_cancel  member task id -> why it is being stopped (the
        #                  label its own settlement carries)
        self._group_of: dict[str, str] = {}
        self._group_gates: dict[str, asyncio.Task] = {}
        self._group_hold: dict[str, float] = {}
        # {task id: why the last pick left it in the queue} (waiting_reason).
        self._waiting: dict[str, str | None] = {}
        # Machines that jobs wait for and that no cloud lists, since when.
        self._unlisted: dict[str, float] = {}
        self._group_tokens: dict[str, list] = {}
        self._group_stopping: set[str] = set()
        self._group_cancel: dict[str, str] = {}
        self._background: set[asyncio.Task] = set()
        # Set by main: why an agent session may not start another machine.
        self.over_spend_limit = lambda session_id: None

    # -- lifecycle ---------------------------------------------------------------

    def start(self) -> None:
        # Startup adoption (main's lifespan) ran just before this, so any
        # externally-launched instance it connected gets its keep-alive
        # default before the idle loop takes its first look.
        self._protect_external_instances()
        self._loops = [
            asyncio.create_task(self._readopt_running_tasks()),
            asyncio.create_task(self._task_loop()),
            asyncio.create_task(self._idle_loop()),
            asyncio.create_task(self._awake_loop()),
            asyncio.create_task(self._watch_loop()),
            asyncio.create_task(self._telemetry_loop()),
            asyncio.create_task(self._auto_manage_loop()),
        ]
        if self.settings.launch.adopt_poll_seconds > 0:
            self._loops.append(asyncio.create_task(self._adopt_loop()))

    async def stop(self) -> None:
        for gate in list(self._group_gates.values()):
            gate.cancel()
        for loop in self._loops:
            loop.cancel()
        for fut in self._dispatching.values():
            if fut not in self._cleaning_up:
                fut.cancel()
        for fut in list(self._loops) + list(self._dispatching.values()):
            # Cancelled again until it is done. Python 3.11's
            # asyncio.wait_for (which ManagedConnection.run uses) returns
            # the result and DROPS a cancel that lands just as the command
            # it wraps finishes (fixed in 3.12). A dispatched task then
            # carried on: the GPU preflight slept its whole poll interval
            # and held the backend's shutdown for 5 seconds, which failed
            # the test harness's lifespan timeout about one run in four.
            #
            # EXCEPT while the task is removing a job's secret env-file
            # from the box (review, round three). The first cancel is what
            # sends it into that `finally`; cancelling again would abort
            # the `rm` and leave the 0600 file holding the job's secrets
            # on the instance. The step is bounded by the SSH command
            # timeout, which is how long stop() waited for it before.
            while not fut.done():
                if fut not in self._cleaning_up:
                    fut.cancel()
                await asyncio.wait({fut}, timeout=0.1)
            try:
                await fut
            except asyncio.CancelledError:
                pass
        for fut in list(self._group_gates.values()) + list(self._background):
            fut.cancel()
            await asyncio.gather(fut, return_exceptions=True)
        await self.results.stop()
        self._loops = []
        self._dispatching = {}
        self._dispatching_on = {}
        self._group_of = {}
        self._group_gates = {}
        self._group_tokens = {}

    def touch_activity(self, instance_id: str) -> None:
        """Record activity (job start/end, terminal traffic) on an instance."""
        self.last_activity[instance_id] = self._clock()

    def declared_cache_dirs(self, instance_id: str) -> list[str]:
        """Directories on this instance's SCRATCH disk that a template
        declared a re-downloadable cache, for the termination rescue.

        Read from the scratch_caches table, which _declare_scratch_caches
        writes when a task is dispatched. It used to be worked out here
        from the task rows on the instance, and those are the user's to
        delete: "stop the server, clear finished jobs, walk away" removed
        the only record, the weights counted as unsaved data again, and
        the idle sweep was refused forever on a box with no filesystem to
        save them to. The declaration now belongs to the instance and
        lasts as long as it does.

        The rescue treats everything outside these directories exactly as
        before.
        """
        return self.db.scratch_caches(instance_id)

    def _declare_scratch_caches(self, task_id: str, template: JobTemplate,
                                instance_id: str) -> None:
        """Record the cache directories a task in storage_mode
        'ephemeral_cache' puts on this instance's scratch disk.

        Only what the template itself declared: its mounts marked
        fallback_ephemeral, which the template loader allows on
        {persistent}/cache/... and nowhere else. A serve template's
        HuggingFace cache is the case this exists for. A mount whose path
        takes a {{parameter}} is left out: it is not resolved here, and an
        unresolved guess must never widen what a termination may delete.
        """
        for volume in template.volumes:
            if not volume.fallback_ephemeral or "{{" in volume.host:
                continue
            self.db.declare_scratch_cache(
                instance_id,
                volume.host.replace(PERSISTENT_TOKEN, EPHEMERAL_ROOT),
                task_id)

    async def _probe_detached(self, instance_id: str, conn) -> None:
        """One SSH round trip that settles finished detached commands and
        records which are still alive. No open handles, no SSH cost."""
        from . import bootstrap as boot
        open_rows = self.db.open_detached(instance_id, every=True)
        if not open_rows:
            self._detached_alive.pop(instance_id, None)
            return
        pid_by_handle = {r["handle"]: r["pid"] for r in open_rows}
        notes = {r["handle"]: r["note"] for r in open_rows}
        _code, stdout, _err = await conn.run(
            det.pids_alive_line(pid_by_handle), timeout=20.0)
        alive, settled = det.parse_pids_alive(stdout)
        for handle, exit_code in settled.items():
            self.db.finish_detached(
                handle, exit_code, await det.why_it_failed(conn, handle, exit_code))
            self.db.record_audit(
                "backend", "detached_finished",
                f"{instance_id}: {handle} "
                + (f"exit {exit_code}" if exit_code is not None
                   # None is VANISHED: it ended, and how is not knowable.
                   # Never written as an exit code.
                   else "vanished (no exit recorded - reboot or external kill)"))
            # A bootstrap that failed is worth interrupting someone for, and
            # this is one of TWO places that can be the first to see it (the
            # status-poll route is the other). Both call the same helper;
            # notify_once on the handle makes the loser a no-op.
            boot.announce_exit(self.notifier, machine=self.db.machine_name(instance_id),
                               handle=handle, note=notes.get(handle),
                               exit_code=exit_code)
        alive &= {r["handle"] for r in open_rows if r["keeps_awake"]}
        if alive:
            self.touch_activity(instance_id)
            self._detached_alive[instance_id] = (self._clock(), sorted(alive))
        else:
            self._detached_alive.pop(instance_id, None)

    async def _sweep_bootstrap(self, instance_id: str, conn) -> None:
        """Start this instance's launch bootstrap, if it has one and it has
        not been started yet. A RECONCILER, not an event handler.

        WHY IT IS SHAPED THIS WAY. The obvious design - fire the bootstrap
        at the moment the launch flips to active - does not work here.
        Three separate code paths make a launch active (the normal
        pipeline's _establish_connection, the resume-after-downtime path,
        and orphan repair), so a hook is either duplicated three times or
        misses two of them. Worse, at every one of those points the SSH
        supervisor is still CONNECTING, and conn.run/conn.sftp_write raise
        until it is CONNECTED - so the hook would have to sleep-and-retry
        inside the launch path, where a crash loses the start with nothing
        recording that it was owed.

        So nothing fires at the transition. This asks five questions on
        every telemetry tick and starts the bootstrap when all five hold:

          1. the launch row is active,
          2. it carries bootstrap text,
          3. this connection is CONNECTED (the caller has already
             established that - it is why we are in this loop at all),
          4. no detached row carries this launch's bootstrap note,
          5. the box says its own setup finished (Phase 110).

        (4) is the exactly-once guarantee, and it is a row in SQLite rather
        than a flag in memory, so a backend restart cannot forget it and a
        repeated sweep cannot double it. (3) is satisfied by waiting rather
        than by retrying: a tick that finds the box down does nothing and
        the next tick asks again. An adopted box has no launch row and no-
        ops at question 1; an auto-manage launch carries no script and
        no-ops at question 2.

        (5) is asked HERE and not left to the gate, even though the gate
        makes it true for every launch it promotes. Orphan repair flips a
        FAILED row to active whenever the instance is alive, which is right
        for cost accounting and mints an active row that passed no gate. A
        GCE box that ran out of provisioning budget would otherwise be
        repaired to active and burn its one bootstrap start on a machine
        with no /workspace/ephemeral - which is exactly what happened on
        2026-08-17: the script exited 1 with three "No such file or
        directory" errors, and (4) then correctly prevented the retry that
        would have saved it. The guarantee is this function's, so the
        question is this function's.
        """
        from . import bootstrap as boot
        launch = self.db.find_launch_by_instance(instance_id)
        if launch is None or launch.get("status") != "active":
            return
        script = launch.get("bootstrap")
        if not script:
            return
        if conn.state != ConnectionState.CONNECTED:
            # Re-asked here and not left to the caller, so the guarantee
            # belongs to this function. Not an error and not a retry: the
            # next tick asks again, which is exactly what a hook at the
            # active transition could not do.
            return
        note = boot.note_for(launch["id"])
        if self.db.find_detached_by_note(note) is not None:
            return                      # already started; never start twice
        # Asked last, so a launch that has already run its bootstrap never
        # pays for it again. "incomplete" counts as go: cloud-init has
        # stopped, the marker is never going to appear, and refusing to run
        # the user's setup script forever on a box that is otherwise up
        # would lose it as surely as running it too early did.
        if await self.orchestrator.provisioning_signal(
                conn, cloud_init_fallback=self.orchestrator
                .boot_script_via_cloud_init(launch)) not in (
                "ready", "incomplete"):
            return
        started = await det.start_detached(
            conn, self.db, instance_id=instance_id, command=script,
            note=note, created_by=launch.get("created_by"),
            handle=boot.handle_for(launch["id"]))
        self.touch_activity(instance_id)
        # Its OWN audit action, and deliberately not the run-detached
        # route's line: that one logs the note-or-command, which for a
        # bootstrap would put the script's contents - tokens included -
        # into a table every viewer can read. Size and hash only.
        self.db.record_audit(
            "backend", "bootstrap_started",
            boot.audit_detail(instance_id=instance_id, launch_id=launch["id"],
                              handle=started["handle"], pid=started["pid"],
                              script=script))

    def _detached_evidence(self, instance_id: str) -> str | None:
        """The reason to spare this box, if a detached command was confirmed
        alive RECENTLY. Stale confirmation is no confirmation: past two
        telemetry intervals with no sighting, this returns None and the
        sweep judges by its other signals - an evidence gate that outlives
        its evidence would be keep-alive wearing a lab coat."""
        seen = self._detached_alive.get(instance_id)
        if seen is None:
            return None
        checked_at, handles = seen
        if self._clock() - checked_at > self._evidence_max_age():
            return None
        rows = {r["handle"]: r for r in self.db.open_detached(instance_id)}
        names = ", ".join(
            f"{h} ({(rows.get(h) or {}).get('note') or (rows.get(h) or {}).get('command', '')[:40]})"
            for h in handles[:3])
        more = f" and {len(handles) - 3} more" if len(handles) > 3 else ""
        return (f"{counted(len(handles), 'detached command')} confirmed running here: "
                f"{names}{more} - "
                f"work started through Manifold protects its own box")

    async def _look_for_cpu_work(self, instance_id: str, sidecar) -> None:
        """Is somebody's program working here without the GPU (Phase 170)?

        A compile, a download, data being prepared: started over the user's
        own SSH, or with nohup, no other signal shows it, and the machine
        used to be ended in the middle of it. It counts from the second look
        in a row: one look can catch a moment's work of nobody's. A look that
        got no answer changes nothing, and what was seen goes stale."""
        if not self.settings.idle.busy_util_pct:
            return                      # judged by Manifold's own traffic only
        try:
            said = await sidecar.programs()
        except Exception:   # noqa: BLE001 - no answer is no evidence
            return
        if not said["programs"]:
            self._cpu_work.pop(instance_id, None)
            return
        now = self._clock()
        at, looks, _ = self._cpu_work.get(instance_id, (now, 0, ""))
        if now - at > self._evidence_max_age():
            looks = 0
        doing = []
        for program in said["programs"][:3]:
            writes = program["written_per_second"] or 0
            doing.append(f"{program['name']} ({program['cpu_cores']:g} CPU cores"
                         + (f", writes {writes / 1e6:.0f} MB/s" if writes >= 1e6 else "")
                         + ")")
        more = said["count"] - len(doing)
        self._cpu_work[instance_id] = (
            now, looks + 1, ", ".join(doing) + (f" and {more} more" if more else ""))
        if looks:
            self.touch_activity(instance_id)

    def _cpu_work_evidence(self, instance_id: str) -> str | None:
        """The reason to spare this box, if programs were seen at work on the
        last looks. As with detached commands, an old sighting is none."""
        at, looks, doing = self._cpu_work.get(instance_id, (0.0, 0, ""))
        if looks < 2 or self._clock() - at > self._evidence_max_age():
            return None
        return (f"working without the GPU: {doing}. Not started through "
                f"Manifold as a job, but it counts as use")

    async def _look_at_the_disks(self, instance_id: str, sidecar) -> None:
        """Say it once when a disk there is nearly full, in the bell and in
        the log of each job on that machine. Frees and stops nothing."""
        now = self._clock()
        at, before = self._low_disks.get(instance_id, (None, []))
        if at is not None and now - at < DISK_LOOK_SECONDS:
            return
        try:
            disks = (await sidecar.disks())["disks"]
            self.orchestrator.note_volume_use(instance_id, disks)
            low = [d for d in disks if instance_disks.is_nearly_full(d)]
        except Exception:   # noqa: BLE001 - not known; asked again next time
            return
        self._low_disks[instance_id] = (now, low)
        for disk in low:
            if disk["path"] in [d["path"] for d in before]:
                continue
            said = instance_disks.in_words(disk)
            for task in self.db.running_tasks():
                if task.get("instance_id") == instance_id:
                    self.queue.append_log(
                        task["id"], f"[manifold] nearly full: {said}")
            if self.notifier is not None:
                self.notifier.notify_once(
                    "disk_nearly_full",
                    f"A disk of {self.db.machine_name(instance_id)} is nearly full",
                    f"{said}. A job that cannot write fails, for example when "
                    f"it saves a checkpoint. Files on the machine's card "
                    f"shows what is large.",
                    # Once a day for each disk, also after a restart.
                    ref=f"disk:{instance_id}:{disk['path']}:{utcnow()[:10]}")

    def low_disks(self, instance_id: str) -> list[dict]:
        """The disks that were nearly full on the last look. Empty when none
        was, or when the last look is too long ago to say."""
        at, low = self._low_disks.get(instance_id, (0.0, []))
        return low if self._clock() - at < 3 * DISK_LOOK_SECONDS else []

    def _evidence_max_age(self) -> float:
        return max(90.0, self.settings.telemetry.sample_seconds * 2 + 10)

    def _harness_use(self, instance_id: str) -> tuple[bool | None, str] | None:
        """(busy, reason) when the agent harness is using this instance, or
        could not say whether it is; None when it said it is not (or there
        is no harness). Asked at the moment of the verdict, from the
        harness's own state, never from a cache.

        A harness that raises gives busy None: "we cannot tell" is not
        "idle", so the box is not reaped on that pass."""
        ask = self.harness_in_use
        if ask is None:
            return None
        try:
            reason = ask(instance_id)
        except Exception:   # noqa: BLE001 - one bad answer must not stop the sweep
            logger.exception("harness_in_use(%s) failed", instance_id)
            return (None, "the agent harness could not say whether it is using this "
                          "instance, so it is not judged idle on this pass")
        if reason is None:
            return None
        return (True, str(reason) or "the agent harness is using this instance")

    def _spared_for_harness(self, instance_id: str) -> bool:
        """True when the idle sweep must leave this instance alone because
        the agent harness is using it (or could not say), with the reading
        recorded. Like other evidence of work, "using" restarts the idle
        window; "cannot tell" does not, so the box is judged as soon as the
        harness can answer again."""
        use = self._harness_use(instance_id)
        if use is None:
            return False
        busy, reason = use
        self._note_activity(instance_id, "harness_running" if busy else "unknown",
                            busy, reason)
        if busy:
            self.touch_activity(instance_id)
        return True

    def _telemetry_says_busy(self, instance_id: str,
                             window_seconds: float) -> str | None:
        """Did this GPU do real work during the window we are calling idle?

        Returns the reason to spare it, or None to let the sweep proceed.

        WHY A WINDOW AND NOT THE LATEST SAMPLE. Utilization is instantaneous
        and spiky: the box that provoked this read 100, 100, 0, 100, 100, 0
        across six consecutive samples while serving. A single reading is
        unreliable in BOTH directions, so the question is "did any sample in
        this window show work", over exactly the period the sweep is about
        to call idle.

        WHY PEAK AND NOT MEAN. One busy card out of eight is a working box.
        A mean would let seven idle cards vote a real job to death.

        WHY VRAM IS NOT CONSULTED. A loaded model sitting at 0% is precisely
        the abandoned server Phase 90 was written to reap - it holds 30GB
        forever and answers nobody. Protecting on VRAM would undo that and
        recreate the hour-long bill. Utilization is work; VRAM is only
        residency.

        WHAT THIS DOES NOT COVER, stated so nobody trusts it further than it
        goes: a CPU-bound phase - CUDA extension builds, weights streaming
        off NFS - shows little or no GPU utilization, so a long setup is NOT
        protected by this (_look_for_cpu_work is for that). Neither is a box that gives no readings, where
        there are no samples at all. In both cases the sweep behaves exactly
        as it did before. This only ever ADDS protection on positive evidence
        of work; it never removes any, and it is not a substitute for keep-alive or an idle timeout
        that matches the job.
        """
        threshold = getattr(self.settings.idle, "busy_util_pct", 0)
        if not threshold:
            return None                      # switched off in config
        since = self._iso_seconds_ago(window_seconds)
        seen = self.db.peak_util_since(instance_id, since)
        if not seen["samples"]:
            # No evidence either way. Deliberately NOT treated as "idle":
            # it is treated as unchanged, which is what the old behaviour
            # already was. Saying so here so the silence is a decision.
            return None
        peak = seen["peak"] or 0
        if peak < threshold:
            return None
        return (f"GPU reached {peak}% utilization in the last "
                f"{window_seconds:.0f}s ({counted(seen['samples'], 'sample')}), so "
                f"work is running here that Manifold cannot see the traffic "
                f"for")

    def _telemetry_note(self, instance_id: str, window_seconds: float) -> str:
        """The GPU evidence behind a reap, in words, for the audit row.

        The sparing branch already records WHY it spared a box. The killing
        branch recorded only the clock - so a terminated instance left
        "idle 1811s (limit 1800s)" and nothing about what its GPU had been
        doing. Reconstructing the 2026-08-16 reap meant joining audit_log
        against telemetry_samples by hand, which only happens if someone
        already suspects the sweep was wrong. Naming the evidence at the
        moment of the decision makes it auditable instead of merely
        recoverable.

        One extra query, on the rarest event in the loop (a box dies once).
        """
        try:
            seen = self.db.peak_util_since(
                instance_id, self._iso_seconds_ago(window_seconds))
        except Exception:   # noqa: BLE001 - never block a reap on a lookup
            return "GPU telemetry unavailable"
        if not seen["samples"]:
            return ("no GPU telemetry in that window, so no evidence of work "
                    "either way")
        return (f"GPU peaked at {seen['peak']}% over "
                f"{counted(seen['samples'], 'sample')}, under the {self.settings.idle.busy_util_pct}% "
                f"bar for work")

    def _iso_seconds_ago(self, seconds: float) -> str:
        """The wall-clock ISO timestamp `seconds` before now.

        Uses real time, not self._clock: _clock is a monotonic test seam,
        while telemetry rows are stamped with utcnow(). Comparing the two
        would silently select nothing.

        timespec="seconds" to MATCH db.utcnow() exactly. These are compared as
        strings by SQLite, and a bound carrying microseconds sorts after a
        stored value in the same second ('.' > '+'), which quietly drops the
        boundary second from the window. One second, but the kind of thing
        that is invisible until it matters.
        """
        return (datetime.now(timezone.utc) - timedelta(seconds=seconds)
                ).isoformat(timespec="seconds")

    def _note_activity(self, instance_id: str, state: str, busy: bool | None,
                       reason: str) -> None:
        """Record why the sweep judged this instance the way it did."""
        self._activity[instance_id] = {
            "state": state, "busy": busy, "reason": reason,
            "checked_at": self._clock(),
        }

    def activity_status(self, instance_id: str,
                        launch: dict | None = None) -> dict:
        """What the idle sweep last concluded about this instance, for any
        reader deciding whether the box is doing something.

        `busy` is the FACTUAL question - is work loaded and running here -
        and is None when the sweep could not tell. It is deliberately not
        the same question as "may Manifold reap this": a server answering
        requests is busy, and is still subject to the idle timeout if it
        goes quiet for the whole window (Phase 90). Policy stays in
        idle_seconds/timeout_seconds where a reader can see the arithmetic.

        Never guesses. An instance the sweep has not judged yet comes back
        state "unknown" with busy None, because "we have not looked" and
        "there is nothing here" are different answers and only one of them
        is safe to act on.

        `launch` is the instance's launch row when the caller already holds
        it, and answers the one question the sweep structurally cannot: a
        box still BOOTING has no SSH connection, so the sweep has never
        seen it and "unknown" is all it could otherwise say. A booting box
        is the most misleading thing on the list - nothing is running on it
        yet, by design, and it is thirty seconds from being someone's job.
        The first instance destroyed in the 2026-08-17 incident was in
        exactly this state.
        """
        seen = self._activity.get(instance_id)
        status = (launch or {}).get("status")
        starts = status in ("launching", "retrying", "booting")
        if seen and seen["state"] == "booting" and launch and not starts:
            # It was ready before the sweep came round again (Phase 532).
            return {"state": "unknown", "busy": None,
                    "reason": "its setup is done, and no idle sweep has judged "
                              "it since",
                    "age_seconds": None}
        if seen is None:
            if starts:
                return {"state": "booting", "busy": True,
                        "reason": f"still coming up (launch status "
                                  f"{status!r}); nothing runs on a box that "
                                  f"has not finished booting, and this one "
                                  f"is about to be someone's work",
                        "age_seconds": None}
            return {"state": "unknown", "busy": None,
                    "reason": "no idle sweep has judged this instance yet",
                    "age_seconds": None}
        return {**{k: v for k, v in seen.items() if k != "checked_at"},
                "age_seconds": round(self._clock() - seen["checked_at"], 1)}

    # -- job completion (the single funnel) ----------------------------------------

    def _finish_task(self, task_id: str, *, exit_code: int,
                     output_paths: list[str], error: str = "",
                     notify: bool = True) -> None:
        """Settle a task and ping once.

        EVERY completion path in this file goes through here - dispatch
        errors, bad parameters, a missing image, a lost connection, the
        container's own exit code, an auto-manage failure. One funnel means
        a job can never finish silently, which is the whole point when the
        job is running unattended on a GPU that costs money.
        """
        # A settling server task's model is no longer being served (the task
        # finished, or its instance was torn down and every path funnels here):
        # drop it from the subagent registry so a dead model is not advertised.
        settling = self.queue.get(task_id)
        if settling is not None:
            served = self._served_endpoint(settling)
            if served is not None:
                model_id, remote_port = served
                iid = settling.get("instance_id") or ""
                subagent_engine.deregister_endpoint(
                    model_id, key=self._served_key(iid, remote_port))
        # A settled task's "ready" verdict must not outlive it: a later
        # task reusing the id space never does, but the cache is also what
        # /v1/models reads, and a dead server must drop off it now.
        self._readiness.pop(task_id, None)
        self._gpu_left.clear()      # more may be free now: ask again (Phase 409)
        self._stops.pop(task_id, None)
        self._drop_agent_probe(task_id)

        if task_id in self._cancel_requested:
            # The user asked for this stop: label it so the record says
            # "cancelled by user", not a baffling "container exited 137",
            # and skip the failure ping (they are standing right there).
            self._cancel_requested.discard(task_id)
            # Its group may have asked for the same stop; that request is
            # answered too, so it must not outlive the task.
            self._group_cancel.pop(task_id, None)
            error = "cancelled by user"
            notify = False
            self.db.record_task_event(task_id, "interrupted", detail=error)
        elif task_id in self._group_cancel:
            # Stopped because another member of its cluster group ended
            # (Phase 118): said so, and not pinged on its own; the member
            # that ended first carries the notification.
            # The container's own exit code stands; the error (set here)
            # is what makes it not a success.
            error = f"stopped: {self._group_cancel.pop(task_id)}"
            notify = False
            self.db.record_task_event(task_id, "interrupted", detail=error)
        elif exit_code == 0 and not error:
            self.db.record_task_event(task_id, "finished", detail=f"exit {exit_code}")
        else:
            self.db.record_task_event(task_id, "failed", detail=error or f"exit {exit_code}")

        self.queue.mark_finished(task_id, exit_code=exit_code,
                                 output_paths=output_paths, error=error)
        self._worklog_task(task_id)
        task = self.queue.get(task_id) or {}
        succeeded = task.get("status") == "succeeded"
        # A task that will never succeed takes its queued dependents with it
        # - cancelled included, and whether or not anyone gets pinged. The
        # cascade must not depend on the notification path.
        downstream = [] if succeeded else self._skip_dependents(task_id)
        # A cluster group member that ended takes its siblings with it
        # (Phase 118): a head without workers, or a worker without its
        # head, holds GPUs for nothing (and NCCL ranks hang, not exit).
        stopped = self._cascade_group(task, succeeded) \
            if task.get("group_id") else []
        if not notify or self.notifier is None:
            return
        name = task.get("template", "job")
        where = (f"On {self.db.machine_name(task['instance_id'])}. "
                 if task.get("instance_id") else "")
        if succeeded:
            outputs = task.get("output_paths") or []
            self.notifier.notify(
                "job_succeeded", f"Job succeeded: {name}",
                where + (f"What it wrote is in {', '.join(outputs[:3])}." if outputs else
                         "The Jobs page has its log."),
                ref=task_id,
            )
        else:
            # 500: the sentence from its log is the end of it (Phase 405).
            body = where + (error or f"It ended with exit code {exit_code}.")[:500]
            if downstream:
                body += f"\n{_jobs(downstream)} that waited for it: skipped."
            if stopped:
                body += f"\n{_jobs(stopped)} on the other machines: stopped with it."
            self.notifier.notify(
                "job_failed", f"Job failed: {name}", body, ref=task_id,
            )

    def _worklog_task(self, task_id: str) -> None:
        """One worklog entry per settled job: what ran, where, what it cost,
        and where the outputs are - written where other agents can read it."""
        if self.worklog is None:
            return
        try:
            task = self.queue.get(task_id)
            if task is None:
                return
            lines = [f"task {task_id}"]
            iid = task.get("instance_id")
            launch = self.db.find_launch_by_instance(iid) if iid else None
            if launch:
                lines.append(
                    f"{launch['launched_type'] or launch['requested_type']} "
                    f"in {launch['region']}, instance {iid}")
            elif iid:
                lines.append(f"instance {iid}")
            cost = self.db.task_costs().get(task_id)
            if cost:
                mins = cost["runtime_seconds"] / 60.0
                line = f"runtime {mins:.1f} min"
                if cost["actual_cost_cents"] is not None:
                    line += f", cost ${cost['actual_cost_cents'] / 100:.2f}"
                lines.append(line)
            if task.get("exit_code") is not None:
                lines.append(f"exit code {task['exit_code']}")
            if task.get("output_paths"):
                lines.append("outputs: " + ", ".join(task["output_paths"]))
            if task.get("error"):
                lines.append(f"error: {task['error'][:200]}")
            if task.get("status") != "succeeded":
                # The last output lines are the crash signature: they let the
                # next agent session judge the failure without an instance to
                # inspect (the full log may be gone with the box).
                tail = self.queue.get_logs(task_id, tail=3)
                if tail:
                    joined = " / ".join(r["line"].strip() for r in tail)
                    lines.append(f"last output: {joined[:300]}")
            model = (task.get("parameters") or {}).get("model_id")
            if model:
                lines.append(f"model: {model}")
            self.worklog.record(
                f"job {task['template']} {task['status']}", lines)
        except Exception:   # a log entry must never break the funnel
            logger.exception("worklog entry for task %s failed", task_id)

    # -- task dependencies (Phase 77) --------------------------------------------------

    def _dep_state(self, task: dict) -> tuple[bool, str]:
        """Resolve a task's depends_on against the live task table.

        Returns (met, blocked). met means every dependency succeeded and the
        task may dispatch (or, for auto-manage, launch). blocked is non-empty
        when a dependency can never succeed anymore - failed, skipped, or its
        row is gone - so the task should settle as skipped rather than sit
        queued forever."""
        met = True
        for dep_id in task.get("depends_on") or []:
            dep = self.queue.get(dep_id)
            if dep is None:
                return False, f"dependency {dep_id} no longer exists"
            if dep["status"] in ("failed", "skipped"):
                return False, (f"dependency {dep_id} ({dep['template']}) "
                               f"{dep['status']}")
            if dep["status"] != "succeeded":
                met = False
        return met, ""

    def _skip_task(self, task: dict, reason: str) -> None:
        """Settle a queued task as skipped: it never ran and never will.

        Mirrors _finish_task's bookkeeping (event, audit, worklog) but never
        pings per task - the root failure's own notification carries the list
        of everything it took down, so a dead pipeline is one ping, not N."""
        reason = f"skipped: {reason}"
        self.db.record_task_event(task["id"], "skipped", detail=reason)
        self.queue.mark_skipped(task["id"], reason)
        if task.get("auto_manage"):
            # Terminal lifecycle too, or the pending scan would keep offering
            # this job the launch slot forever.
            self.db.set_task_lifecycle(task["id"], "skipped", detail=reason)
        self.db.record_audit("backend", "task_skipped",
                             f"{task['id']}: {reason}")
        self._worklog_task(task["id"])

    def _skip_dependents(self, root_id: str) -> list[str]:
        """Cascade a non-success: every queued task depending on root,
        transitively, settles as skipped. Returns the skipped ids."""
        skipped: list[str] = []
        frontier = [root_id]
        while frontier:
            parent_id = frontier.pop(0)
            parent = self.queue.get(parent_id)
            label = (f"{parent_id} ({parent['template']})"
                     if parent else parent_id)
            for t in self.db.queued_dependents(parent_id):
                self._skip_task(t, f"dependency {label} did not succeed")
                skipped.append(t["id"])
                frontier.append(t["id"])
        return skipped

    # -- cluster groups (Phase 118, stage 2b) ------------------------------------------

    def _cascade_group(self, task: dict, succeeded: bool) -> list[str]:
        """A group member settled: stop the rest of its group. Returns the
        ids of the siblings it settled or stopped.

        Runs when a member did not succeed (failed at the image check,
        secret delivery, GPU preflight, the mesh guard, or its container
        exited non-zero, or it was cancelled), and when ANY member of a
        server group ends at all: a server never finishes its work, so a
        head or worker that exits has left the others serving nothing. A
        batch member that succeeded (one rank of a training run finishing)
        is left alone: the other ranks finish on their own.

        Queued siblings settle now; one still in its pre-start checks has
        its dispatch cancelled first (nothing has started on its node
        before mark_running). Running siblings are stopped on their node
        with the stop cancel_task uses (stop_task_command), and settle
        through this funnel with the reason once their stream ends. Once
        per group."""
        group_id = task["group_id"]
        if group_id in self._group_stopping:
            if all(t["status"] not in ("queued", "running")
                   for t in self.db.group_tasks(group_id)):
                self._group_stopping.discard(group_id)
            return []
        if succeeded and not self._is_server(task):
            return []
        self._group_stopping.add(group_id)
        how = ("was cancelled" if task.get("error") == "cancelled by user"
               else "ended" if succeeded else "failed")
        cause = (f"cluster group {group_id}: member {task['id']} (rank "
                 f"{task.get('group_rank')}) {how}"
                 + (f" ({str(task['error'])[:200]})"
                    if task.get("error") and how != "was cancelled" else ""))
        touched: list[str] = []
        for sibling in self.db.group_tasks(group_id):
            sid = sibling["id"]
            if sid == task["id"]:
                continue
            if sibling["status"] == "queued":
                fut = self._dispatching.get(sid)
                if fut is not None and not fut.done():
                    fut.cancel()
                self._finish_task(sid, exit_code=-1, output_paths=[],
                                  error=f"not started: {cause}",
                                  notify=False)
                touched.append(sid)
            elif sibling["status"] == "running":
                self._group_cancel[sid] = cause
                self._spawn(self._stop_group_member(sibling, cause))
                touched.append(sid)
        self.db.record_audit(
            "backend", "cluster_group_stopped",
            f"{cause}; stopping {', '.join(touched) or 'nothing else'}")
        if all(t["status"] not in ("queued", "running")
               for t in self.db.group_tasks(group_id)):
            self._group_stopping.discard(group_id)
        return touched

    def _spawn(self, coro) -> None:
        """Run a coroutine in the background, kept referenced until done.
        Outside a running loop (a unit test settling a task by hand) there
        is nothing to stop on an instance, so it is closed unrun."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        fut = loop.create_task(coro)
        self._background.add(fut)
        fut.add_done_callback(self._background.discard)

    async def _stop_group_member(self, task: dict, cause: str) -> None:
        """Stop one running member with stop_task_command, as cancel_task
        does. Its stream then ends (the wrapper takes its log tail with it)
        or the restart poller sees the container gone, and it settles,
        labelled with `cause`. A node that cannot be reached keeps the
        member running and says so in its log; the idle sweep and a person
        can still end it."""
        task_id = task["id"]
        iid = task.get("instance_id") or ""
        conn = self.orchestrator.connections.get(iid)
        self.queue.append_log(task_id, f"[manifold] stopping: {cause}")
        if conn is None or conn.state != ConnectionState.CONNECTED:
            self.queue.append_log(
                task_id, f"[manifold] could not stop it: no connection to "
                         f"{iid}")
            return
        try:
            await conn.run(stop_task_command(task_id))
        except asyncio.CancelledError:
            raise
        except Exception as exc:   # noqa: BLE001 - said in the log
            self.queue.append_log(
                task_id, f"[manifold] could not stop it on {iid}: "
                         f"{type(exc).__name__}")
        finally:
            group_id = task.get("group_id")
            if group_id and all(
                    t["status"] not in ("queued", "running")
                    for t in self.db.group_tasks(group_id)):
                self._group_stopping.discard(group_id)

    def _stop_reason(self, task_id: str) -> str | None:
        """Why a task already marked running must not start a container
        now, or None. Set when a stop was asked for it (its cluster group
        was stopped, or its user cancelled it) or its row was settled
        elsewhere. Synchronous: a caller checks it and starts the
        container with nothing awaited in between."""
        if task_id in self._group_cancel:
            return self._group_cancel[task_id]
        if task_id in self._cancel_requested:
            return "cancelled by user"
        row = self.queue.get(task_id)
        if row is None:
            return "its task row is gone"
        if row["status"] in ("succeeded", "failed", "skipped"):
            return f"it is already {row['status']}"
        return None

    def _settle_if_stopped(self, task_id: str, instance_id: str) -> bool:
        """True when the task must not start its container: a stop landed
        after mark_running but before the container existed (during the
        first-job GPU probe, the secret delivery, or the boot-race retry's
        wait). The remote `docker rm -f`/`pkill` that stop sent found
        nothing to stop, so without this the container started anyway,
        after its cluster group had been stopped (Phase 118 review).

        A task still 'running' is settled here through the funnel, which
        labels it from the stop ("stopped: cluster group ..." or
        "cancelled by user"); one already settled is left as it is."""
        why = self._stop_reason(task_id)
        if why is None:
            return False
        row = self.queue.get(task_id)
        if row is not None and row["status"] == "running":
            self.queue.append_log(
                task_id, f"[manifold] not started on {instance_id}: a stop "
                         f"was asked for before its container started "
                         f"({why})")
            self._finish_task(task_id, exit_code=-1, output_paths=[])
        return True

    def _group_record(self, task: dict) -> dict | None:
        """The group block frozen in a member's run capsule: which cluster,
        which rank. The capsule is the record of what was submitted, so it
        is read from there and never inferred from where the task is."""
        try:
            capsule = self.db.get_run_capsule_for_task(task["id"])
        except Exception:   # noqa: BLE001 - None is "not known"
            return None
        group = ((capsule or {}).get("snapshot") or {}).get("group")
        if not isinstance(group, dict) or \
                group.get("group_id") != task.get("group_id"):
            return None
        return group

    async def _group_gate(self, group_id: str, cluster_id: str) -> str | None:
        """Re-check the cluster's mesh once for a group that is about to
        start (Orchestrator.recheck_mesh). None: start. Otherwise the
        reason, written to every member's log; the members stay queued and
        the group is not picked again for 30 s. The note says what the
        re-check did: only one that probed the nodes and found the mesh no
        longer holds marks it degraded (the group then waits until the
        mesh stage has proven it ready again). A cluster that could not be
        re-checked at all (being torn down, a node gone or not connected)
        is named as such, with nothing marked; the next pick settles a
        group that can never start there. Never raises: a member awaiting
        this must not crash."""
        try:
            reasons = await self.orchestrator.recheck_mesh(cluster_id)
        except asyncio.CancelledError:
            raise
        except LaunchRejected as exc:
            note = f"not started yet: {exc.detail}"
        except Exception as exc:   # noqa: BLE001 - held, with the reason
            logger.exception("mesh re-check failed for %s", cluster_id)
            note = (f"not started yet: the mesh could not be re-checked "
                    f"before the start ({type(exc).__name__}); it is tried "
                    f"again when the group is next picked")
        else:
            if not reasons:
                return None
            note = ("not started yet: the cluster's mesh was re-checked "
                    "first and no longer holds, so it is marked degraded "
                    "until the mesh stage proves it again: "
                    + "; ".join(reasons))
        note = note[:1500]
        self._group_hold[group_id] = self._clock() + GROUP_HOLD_SECONDS
        for member in self.db.group_tasks(group_id):
            self.queue.append_log(member["id"], f"[manifold] {note}")
            self.db.record_task_event(member["id"], "held", detail=note)
        self.db.record_audit("backend", "cluster_group_held",
                             f"{group_id} on {cluster_id}: {note[:600]}")
        return note

    def _group_token(self, group_id: str) -> str:
        """The Ray token a group's members share, made on first use and
        dropped once every member has built its env-file."""
        entry = self._group_tokens.get(group_id)
        if entry is None:
            size = len(self.db.group_tasks(group_id)) or 1
            entry = self._group_tokens[group_id] = [
                secrets_module.token_hex(32), size]
        entry[1] -= 1
        token = entry[0]
        if entry[1] <= 0:
            self._group_tokens.pop(group_id, None)
        return token

    # -- idle keep-alive ---------------------------------------------------------------

    def keep_alive_enabled(self, instance_id: str) -> bool:
        """Whether the user has switched idle auto-termination off for this
        instance. Persisted on the launch row when one exists, so it survives
        a backend restart; in-memory otherwise (adopted external instances)."""
        if instance_id in self._keep_alive_mem:
            return True
        launch = self.db.find_launch_by_instance(instance_id)
        return bool(launch and launch.get("keep_alive"))

    def set_keep_alive(self, instance_id: str, enabled: bool) -> dict:
        if enabled:
            self._keep_alive_mem.add(instance_id)
        else:
            self._keep_alive_mem.discard(instance_id)
        launch = self.db.find_launch_by_instance(instance_id)
        if launch:
            self.db.update_launch(launch["id"], keep_alive=1 if enabled else 0)
        # Keep-alive stops the IDLE clock only. Saying "idle auto-termination
        # off" was true until this instance could also carry a max-lifetime
        # ceiling, which keep-alive does not touch — an audit line that
        # over-promises about a destructive control is worse than none.
        detail = f"{instance_id} idle auto-termination {'off' if enabled else 'on'}"
        if enabled and launch and launch.get("max_lifetime_seconds") is not None:
            detail += (f" (its {float(launch['max_lifetime_seconds']):.0f}s "
                       f"max-lifetime ceiling still applies)")
        # current_principal, not "dashboard": any client can flip this
        # switch, and since Phase 79 the audit row says which one did.
        self.db.record_audit(current_principal(), "keep_alive", detail)
        return {"instance_id": instance_id, "keep_alive": enabled}

    def _protect_external_instances(self) -> None:
        """Default keep-alive ON for instances Manifold did not launch.

        An adopted external box's owner works over their own SSH, which the
        idle tracker cannot see, so "no Manifold activity" is not evidence
        it is unused. Without this, adoption (which brings Files/chat/jobs
        to the box) would also put it on the idle termination clock and
        Manifold would kill someone else's running work. Applied once per
        instance id so the user can still switch keep-alive off from the
        card; a backend restart re-applies the default, erring toward
        keeping an externally-owned box alive.
        """
        for iid in list(self.orchestrator.connections):
            if iid in self._external_defaulted:
                continue
            self._external_defaulted.add(iid)
            if self.db.find_launch_by_instance(iid):
                continue
            self._keep_alive_mem.add(iid)
            self.db.record_audit(
                "backend", "keep_alive",
                f"{iid} was launched outside Manifold; idle auto-termination "
                f"defaulted off (switch it on from the instance card)",
            )

    def _effective_timeout(self, instance_id: str) -> float:
        launch = self.db.find_launch_by_instance(instance_id)
        if launch and launch.get("idle_timeout_seconds") is not None:
            return launch["idle_timeout_seconds"]
        return self.settings.idle.timeout_seconds

    def idle_status(self, instance_id: str, silent: float | None = None) -> dict:
        """Idle countdown info for the instance card. idle_seconds counts
        from the last job/terminal activity (0 if none recorded yet).

        Deliberately NOT where the ceiling countdown lives: the instances
        route sets inst["idle"] to None for a box that is not connected, and
        an unreachable box past its ceiling is exactly the one whose limit
        the user most needs to see. See ceiling_status.

        A cluster node counts from its cluster's most recent activity, as
        the sweep judges it: a worker whose head serves requests is not
        "0m left" (Phase 118 review, round six).

        `silent` is never_answered_for: such a machine's time counts from there.
        """
        last = self.last_activity.get(instance_id)
        cluster_id = self._idle_cluster_of.get(instance_id)
        if last is not None and cluster_id is not None:
            last = max([last] + [
                self.last_activity[other]
                for other, cid in self._idle_cluster_of.items()
                if cid == cluster_id and other in self.last_activity])
        idle = max(0.0, self._clock() - last) if last is not None else 0.0
        return {
            "idle_seconds": round(idle if silent is None else silent),
            "timeout_seconds": round(self._effective_timeout(instance_id)),
            "keep_alive": self.keep_alive_enabled(instance_id),
        }

    def ceiling_status(self, instance_id: str,
                       launch: dict | None = None) -> dict:
        """Max-lifetime fields for the instance card.

        `launch` is passed in by callers that already loaded the row, so the
        card costs no extra query at a 2s poll x N instances. All three
        fields are None when no ceiling is set, which is the default.
        """
        if launch is None:
            launch = self.db.find_launch_by_instance(instance_id)
        limit = launch.get("max_lifetime_seconds") if launch else None
        active_limit = launch.get("max_active_seconds") if launch else None
        # The ACTIVE ceiling (Phase 97): anchored at health-check pass, so
        # its countdown is None until the box is active - "no clock yet" is
        # a different fact from "0 seconds left" on a destructive control.
        active_age = (self._anchor_age_seconds(launch, "active_at")
                      if active_limit is not None else None)
        active_fields = {
            "max_active_seconds": (None if active_limit is None
                                   else float(active_limit)),
            "active_seconds_remaining": (
                None if active_limit is None or active_age is None
                else round(float(active_limit) - active_age)),
        }
        if limit is None:
            return {"max_lifetime_seconds": None,
                    "ceiling_seconds_remaining": None,
                    "ceiling_deferred_by": (
                        self._ceiling_deferred.get(instance_id)
                        if active_limit is not None else None),
                    **active_fields}
        age = self._launch_age_seconds(launch)
        return {
            "max_lifetime_seconds": float(limit),
            # None, not 0: an unparsable or missing launched_at means we do
            # not know how old this box is, and a confident "0 seconds left"
            # would be a fabricated countdown on a destructive control.
            "ceiling_seconds_remaining": (
                None if age is None else round(float(limit) - age)),
            "ceiling_deferred_by": self._ceiling_deferred.get(instance_id),
            **active_fields,
        }

    # -- model readiness ---------------------------------------------------------------

    # Re-probe cadence: a model confirmed ready is rechecked rarely; one
    # that's still loading is rechecked often so the UI flips promptly.
    READY_TTL = 30.0
    LOADING_TTL = 3.0

    async def model_ready(self, instance_id: str, task_id: str,
                          port: int, *, agent_probe: bool = False) -> dict:
        """Whether the model served by `task_id` actually answers yet, and
        whether it is verified for agent work.

        Probes GET /v1/models on the instance at most once per TTL and
        caches the verdict: {"ready": bool, "error": str} as before. The
        error carries the probe failure ('connection refused' while vLLM is
        still starting) so callers can show a helpful loading message.

        Phase 115 adds the agent fields. A caller that reports them
        (agent_probe=True: the model-status route) starts ONE small
        tool-call request in the background the first time it sees the
        server ready (agent_probe: "running"); the verdict is cached until
        the model stops answering or the task settles. Chat, the proxy and
        the idle sweep never start it: their traffic is the user's. A
        verdict is never false-positive: agent_ready is true only when the
        request came back with a real call of the probe tool - a timeout,
        an error, a text answer or an unparsed call all leave it false,
        with probe_error saying which. Not-yet-tested is None, never
        false (AGENT_PROBE_PENDING): agent_probe says which kind of
        not-yet it is."""
        now = self._clock()
        cached = self._readiness.get(task_id)
        ttl = self.READY_TTL if (cached and cached["ready"]) else self.LOADING_TTL
        if cached and now - cached["checked_at"] < ttl:
            entry = cached
        else:
            client = self.orchestrator.model_client_for(instance_id)
            info = None
            if client is None:
                result = {"ready": False, "error": "no managed connection"}
            else:
                try:
                    info = await client.model_info(port)
                    result = {"ready": True, "error": ""}
                except ModelClientError as exc:
                    result = {"ready": False, "error": str(exc)}
                except Exception as exc:   # never let a probe raise into a caller
                    result = {"ready": False, "error": str(exc)}
            # Every name the server answers to (base models AND LoRA
            # adapters), from its own listing: the /v1 gateway routes by
            # these (Phase 116). None when the listing was not readable.
            served = served_models(info) if result["ready"] else None
            entry = {**result, "checked_at": now, "info": info,
                     "served": served, "engine": engine_hint(info),
                     "served_ids": [model for model, _ in served]
                     if served is not None else None}
            self._readiness[task_id] = entry
        if not entry["ready"]:
            # A server that stopped answering is re-verified when it comes
            # back: the old verdict described a process that is gone.
            self._drop_agent_probe(task_id)
        elif (agent_probe and task_id not in self._agent_probe
              and task_id not in self._agent_probe_tasks):
            self._start_agent_probe(instance_id, task_id, port,
                                    entry.get("info"))
        return self._readiness_view(task_id, entry)

    # The agent-readiness probe (Phase 115). One request per ready
    # transition, never on a timer; 64 tokens is enough for a tool call
    # and too few for an essay.
    AGENT_PROBE_TIMEOUT = 60.0
    AGENT_PROBE_MAX_TOKENS = 64

    def served_models(self, task_id: str) -> list[tuple[str, str | None]] | None:
        """(served id, parent) pairs from the last readiness probe of this
        task's server, or None when it is not known (never probed, not
        ready, or its listing was unreadable)."""
        entry = self._readiness.get(task_id)
        return entry.get("served") if entry else None

    def gives_embeddings(self, task_id: str) -> bool:
        """Whether this task's server was found to give embeddings and no chat."""
        return bool((self._agent_probe.get(task_id) or {}).get("gives_embeddings"))

    def served_engine(self, task_id: str) -> str | None:
        """"vllm" / "sglang" when the server's own model list says which
        engine it is, else None."""
        entry = self._readiness.get(task_id)
        return entry.get("engine") if entry else None

    def invalidate_readiness(self, task_id: str) -> None:
        """Forget the cached probe, so the next caller asks the server
        again. Used when the set of served names just changed (a LoRA
        adapter was loaded or unloaded)."""
        self._readiness.pop(task_id, None)

    def _readiness_view(self, task_id: str, entry: dict) -> dict:
        view = {"ready": entry["ready"], "error": entry["error"],
                "served_ids": entry.get("served_ids")}
        probe = self._agent_probe.get(task_id)
        if entry["ready"] and probe is not None:
            view.update({k: probe[k] for k in AGENT_PROBE_FIELDS})
            view["agent_probe"] = "done"
            view["agent_probed_at"] = probe["probed_at"]
        else:
            view.update(AGENT_PROBE_PENDING)
            # What is actually happening, never a reassuring guess:
            # waiting_for_ready | running | not_started (ready, but no
            # caller has asked for the agent verdict yet).
            if not entry["ready"]:
                view["agent_probe"] = "waiting_for_ready"
            elif task_id in self._agent_probe_tasks:
                view["agent_probe"] = "running"
            else:
                view["agent_probe"] = "not_started"
        return view

    def _start_agent_probe(self, instance_id: str, task_id: str, port: int,
                           info: dict | None) -> None:
        async def run() -> None:
            client = self.orchestrator.model_client_for(instance_id)
            if client is None:
                verdict = {**AGENT_PROBE_DEFAULTS,
                           "probe_error": "no managed connection"}
            else:
                verdict = await agent_readiness_probe(
                    client, port, info, timeout=self.AGENT_PROBE_TIMEOUT,
                    max_tokens=self.AGENT_PROBE_MAX_TOKENS,
                    embeddings=str(((self.queue.get(task_id) or {}).get("parameters")
                                    or {}).get("embeddings")).lower() == "true")
            if self._agent_probe_tasks.get(task_id) is task:
                self._agent_probe[task_id] = {
                    **verdict, "probed_at": utcnow()}
                self.db.record_task_event(
                    task_id, "agent_probe",
                    detail=("agent ready: tool calling verified"
                            if verdict["agent_ready"] else
                            f"not agent ready: {verdict['probe_error']}"))

        task = asyncio.create_task(run())
        self._agent_probe_tasks[task_id] = task

        def done(t: asyncio.Task) -> None:
            if self._agent_probe_tasks.get(task_id) is t:
                self._agent_probe_tasks.pop(task_id, None)
            if not t.cancelled() and t.exception() is not None:
                logger.warning("agent probe for %s errored: %s", task_id,
                               t.exception())
        task.add_done_callback(done)

    def _drop_agent_probe(self, task_id: str) -> None:
        self._agent_probe.pop(task_id, None)
        task = self._agent_probe_tasks.pop(task_id, None)
        if task is not None and not task.done():
            task.cancel()

    def endpoint_registration_changed(self, instance_id: str,
                                      port: int) -> None:
        """A registration on this loopback port was added, replaced or
        removed: forget what was known about the server behind it.

        The readiness cache and the agent verdict are keyed by instance and
        port, and they describe a PROCESS. Re-registering a port is how a
        user says "a different server answers here now"; a verdict kept
        across that reports the old model's `agent_ready: true` under the
        new model's name, and the new server is never probed. Waiting for a
        status call to see the port go down is not enough, because nobody
        polls a deregistered port, so that gap is never observed. The next
        status call probes afresh.
        """
        key = serving.registered_task_id(instance_id, port)
        self._readiness.pop(key, None)
        self._drop_agent_probe(key)

    async def agent_probe_settled(self, task_id: str) -> None:
        """Wait for an in-flight agent probe (tests, and callers that want
        the verdict rather than "running")."""
        task = self._agent_probe_tasks.get(task_id)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    # -- image preflight ---------------------------------------------------------------

    async def _image_preflight(self, template: JobTemplate, *,
                               new_machine: bool = False) -> str | None:
        """Verify the template's image exists in its registry BEFORE spending
        anything on it. Returns an error message when the image is
        DEFINITIVELY missing; None to proceed. `new_machine`: one is about to
        be launched for this job, and nobody has logged in to a registry there.

        Fail-open on anything undetermined (network blip, gated registry):
        a flaky check must never become a wall in front of every launch. The
        job then fails on the instance at `docker pull` — exactly what
        happened before this preflight existed, no worse.
        """
        if self.image_checker is None:
            return None
        try:
            check = await self.image_checker.image_exists(template.image)
        except Exception:   # noqa: BLE001 - preflight must never crash a loop
            logger.exception("image preflight errored for %s", template.image)
            return None
        if check.definitely_missing:
            return (f"image not found: {template.image} ({check.detail}) — "
                    f"fix the template's image before re-queueing")
        if new_machine and check.needs_login:
            return (f"image cannot be pulled: {template.image} ({check.detail}). "
                    f"No machine was launched. Correct the name in the template. "
                    f"A private image runs on a machine that is up already, once "
                    f"you have logged in there with `docker login`.")
        if check.exists is None:
            logger.warning("image preflight undetermined for %s: %s "
                           "(proceeding)", template.image, check.detail)
        return None

    # -- task loop -----------------------------------------------------------------

    def _is_server(self, task_or_name: dict | str) -> bool:
        """Is this a SERVER (runs until stopped) rather than a batch job?

        Keyed on the template's declared role (Phase 114), not on whether
        it publishes ports: ray-cluster blocks forever and publishes
        nothing, and judging it by `ports` made it a batch job - which pins
        its instance against idle termination and defers the ceiling,
        permanently. Pass the task when you have it, so a capsule-backed
        task is judged by the template it was SUBMITTED with.
        """
        if isinstance(task_or_name, dict):
            template = self._template_for_task(task_or_name)
        else:
            template = self.templates.get(task_or_name)
        return bool(template is not None and template.is_server)

    @staticmethod
    def _endpoint_label(ep) -> str:
        if ep.registered:
            return f"registered endpoint {ep.model_id!r} (port {ep.port})"
        return f"{ep.template or 'a model server'} ({ep.model_id})"

    def _registered_grace_expired(self, ep) -> bool:
        """A REGISTERED endpoint that never answers is protected as
        "loading" only for a bounded time after registration.

        A template server's loading window is bounded by its container: if
        the process dies, the task settles and the protection goes with it.
        A registration has no such signal - a hand-started server that
        crashed leaves a row that would otherwise read "loading" forever and
        keep a GPU billing with nobody using it, the exact hole Phase 90
        closed for template servers. Past the grace, an unanswering
        registration is judged like any quiet box (activity + telemetry).
        """
        grace = self.settings.idle.registered_endpoint_loading_grace_seconds
        if not ep.registered or not ep.since:
            return False
        try:
            since = datetime.fromisoformat(ep.since)
        except ValueError:
            return False
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - since).total_seconds()
        return age > grace

    async def _probe_endpoints(self, instance_id: str,
                               endpoints: list) -> tuple[object, list]:
        """(loading, answering) for this instance's endpoints.

        loading: the first endpoint that is still coming up (not answering
        /v1/models), or None when none is. A probe that errors counts as
        loading: the wrong answer here destroys a running instance, so
        failure protects.

        answering: the endpoints whose probe came back ready. It is its own
        list, never "every endpoint that is not loading": a registered
        endpoint past its loading grace is neither. Its server does not
        answer and is no longer presumed to be starting, and calling it
        "loaded and answering" told readers a crashed server was healthy
        for a whole idle window. (The list is complete only when loading is
        None, which is the only time the sweep reads it.)

        The probe is model_ready's, cached per endpoint (30s once ready, 3s
        while loading), so a 15s idle poll costs at most one extra HTTP
        round trip over a forward that is already open.
        """
        answering = []
        for ep in endpoints:
            try:
                verdict = await self.model_ready(instance_id, ep.task_id,
                                                 ep.port)
                ready = bool(verdict.get("ready"))
            except Exception:   # noqa: BLE001 - a probe must never terminate a box
                logger.debug("readiness probe failed for %s; treating as busy",
                             instance_id, exc_info=True)
                ready = False
            if ready:
                answering.append(ep)
                continue
            if self._registered_grace_expired(ep):
                continue
            return ep, answering
        return None, answering

    def _served_endpoint(self, task: dict) -> tuple[str, int] | None:
        """The subagent-registry (model_id, remote_port) a server task exposes,
        or None for a batch task or a server with no API port.

        The model key is the task's model_id parameter (falling back to the
        template name), matching how the chat/brains code names served models
        (serving.task_model_id). remote_port is the instance-side loopback
        port THIS TASK publishes, resolved from its own parameters (Phase
        114; it used to be the template's first port, a constant 8080 that
        was wrong for any other `port`). The engine reaches it over the
        managed SSH forward (never a socket off the backend host), so the
        port is handed to the engine WITH the ManagedConnection, not baked
        into a URL string.
        """
        return serving.task_endpoint(task, self._template_for_task(task))

    def _template_for_task(self, task: dict) -> JobTemplate | None:
        """Prefer the task's frozen executable spec; legacy jobs use live files."""
        return serving.template_for_task(task, self.templates, self.db)

    def _server_slots(self, task: dict) -> set[str]:
        """What a server task occupies on its instance, for coexistence.

        Its resolved loopback ports ("port:<n>"), so two servers coexist on
        one multi-GPU box exactly when their ports differ. A server that
        publishes nothing (ray-cluster) takes the "portless" slot: one at a
        time, which is the pre-114 rule for every server. Unresolvable
        parameters occupy nothing here; dispatch then fails the task on
        coerce_parameters with the real reason.
        """
        template = self._template_for_task(task)
        if template is None or not template.ports:
            return {"portless"}
        try:
            return {f"port:{host}" for host, _ in resolve_ports(
                template, effective_parameters(
                    template, task.get("parameters") or {}))}
        except ValueError:
            return set()

    def _model_slot(self, task: dict) -> str | None:
        """The slot ("port:8080") of the server that a batch job asks its
        questions, on its own machine. None: it asks none, or one elsewhere."""
        port = model_port(self._template_for_task(task), task.get("parameters"))
        return None if port is None else f"port:{port}"

    async def _look_at_models(self) -> None:
        """Ask the servers that a queued job needs whether they answer by now,
        for the pick that follows. model_ready keeps each answer for a few
        seconds, and gives up on a server that hangs after ten."""
        needed = {self._model_slot(task)
                  for task in self.db.queued_tasks()} - {None}
        if not needed:
            return
        await asyncio.gather(
            *(self.model_ready(task["instance_id"], task["id"],
                               int(slot.removeprefix("port:")))
              for task in self.db.running_tasks()
              if task.get("instance_id") and self._is_server(task)
              for slot in self._server_slots(task) & needed),
            return_exceptions=True)

    def _gpu_memory(self, task: dict) -> float:
        return gpu_memory_needed(self._template_for_task(task), task.get("parameters"))

    def _takes_the_gpus(self, task: dict, iid: str) -> bool:
        """Whether this task is a server that leaves no memory on any GPU of `iid`."""
        template = self._template_for_task(task)
        if template is None:
            return False
        values = effective_parameters(template, task.get("parameters") or {})
        if not engine_options.takes_all_memory(template.original, values):
            return False
        has = self.orchestrator.gpus_of(iid)
        return has is not None and engine_options.gpus(template.original, values) >= has

    def _who_answers(self, server: dict) -> dict:
        """The task whose port this server's questions go to. Of a server across a
        cluster it is the one on the first machine; the others have none (Phase 614)."""
        group = server.get("group_id")
        return self.db.group_tasks(group)[0] if group else server

    async def _look_at_the_gpus(self) -> None:
        """Ask the machines whose server takes all GPU memory what is left there, once
        a minute while a job needs some (Phase 406). A server that gives embeddings
        keeps little, and one that is still loading has not taken its part yet."""
        if not any(map(self._gpu_memory, self.db.queued_tasks())):
            return

        async def look(task: dict, iid: str, conn: ManagedConnection) -> None:
            left = None
            try:
                head = self._who_answers(task)
                ready = await self.model_ready(
                    head["instance_id"], head["id"], self._server_port(head))
                if ready["ready"]:
                    _, out, _ = await asyncio.wait_for(conn.run(
                        "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits"),
                        LOOK_AT_GPUS_TIMEOUT)
                    left = min(int(line) for line in out.split()) / 1024
            except Exception:       # noqa: BLE001 - nobody can tell
                logger.debug("asking for free GPU memory failed", exc_info=True)
            self._gpu_left[task["id"]] = (self._clock(), left)

        looks = []
        for task in self.db.running_tasks():
            iid = task.get("instance_id")
            conn = self.orchestrator.connections.get(iid)
            asked, _ = self._gpu_left.get(task["id"], (float("-inf"), None))
            if (conn is not None and conn.state == ConnectionState.CONNECTED
                    and self._clock() - asked >= LOOK_AT_GPUS_SECONDS
                    and self._takes_the_gpus(task, iid)):
                looks.append(look(task, iid, conn))
        await asyncio.gather(*looks)

    def _stopped_for(self, task: dict, server: dict, iid: str, queued: list[dict]) -> str:
        """Note that `server` is to be stopped for `task`, which was queued with
        stop_server, and say how far that is. Not while another job asks it
        (Phase 408)."""
        asks = self._who_else_asks(server, task, iid, queued)
        name = self.db.machine_name(iid)
        if asks:
            return f"{name} runs {_job(server)}, which is stopped for it after {_job(asks)}"
        self._in_the_way[server["id"]] = task
        _, why_not = self._stops.get(server["id"], (0.0, ""))
        return (f"{name} runs {_job(server)}, which could not be stopped for it: {why_not}"
                if why_not else f"{_job(server)} on {name} is being stopped for it")

    def _who_else_asks(self, server: dict, task: dict, iid: str,
                       queued: list[dict]) -> dict | None:
        """A job that asks this server, running or queued. Not `task` or one that
        comes after it: that one waits for `task`."""
        after = {task["id"]}
        for _ in queued:
            after |= {job["id"] for job in queued if after & set(job["depends_on"])}
        head = self._who_answers(server)
        slots, iid = self._server_slots(head), head.get("instance_id") or iid
        for job in [*self.db.running_tasks(), *queued]:
            if (job["id"] not in after and self._model_slot(job) in slots
                    and iid == (job.get("instance_id") or job.get("target_instance_id") or iid)):
                return job
        return None

    def _say_who_waits(self) -> None:
        """One notification for a job that starts only when a person stops a server.
        Before Phase 406 it failed, and the bell said that."""
        for task_id in self._waits_for_you:
            task, why = self.queue.get(task_id), self._waiting.get(task_id)
            if self.notifier is not None and task and task["status"] == "queued":
                self.notifier.notify_once(
                    "job_waiting", f"A job waits for you: {task['template']}",
                    f"{task_id}: {why}. The machine costs money meanwhile, and the idle "
                    f"timeout can end it, and this job with it.", ref=task_id)

    def _make_room(self) -> None:
        """Stop the servers that _stopped_for noted, once a minute if need be."""
        for server_id, task in self._in_the_way.items():
            tried, why_not = self._stops.get(server_id, (float("-inf"), ""))
            if self._clock() - tried >= STOP_AGAIN_SECONDS:
                self._stops[server_id] = (self._clock(), why_not)
                self._spawn(self._stop_server(server_id, task))

    async def _stop_server(self, server_id: str, task: dict) -> None:
        why = f"{_job(task)} needs its GPU memory and was queued with stop_server"
        why_not = ""
        try:
            await self.cancel_task(server_id, caller=task.get("created_by"), why=why)
            self.queue.append_log(task["id"], f"[manifold] stopped job {server_id} for "
                                              f"its GPU memory")
        except (LaunchRejected, TerminationRefused) as exc:
            why_not = str(exc)
        if server_id in self._stops:        # it has not ended yet
            self._stops[server_id] = (self._clock(), why_not)

    def _server_port(self, task: dict) -> int:
        slot = next(iter(self._server_slots(task)))
        return int(slot.removeprefix("port:"))

    def _loading_models(self) -> dict[tuple[str, str], str]:
        """{(instance, slot): who} for the servers that run and have not
        answered yet, as far as anybody has looked."""
        return {(task["instance_id"], slot): _job(task)
                for task in self.db.running_tasks()
                if task.get("instance_id") and self._is_server(task)
                and not (self._readiness.get(task["id"]) or {}).get("ready")
                for slot in self._server_slots(task)}

    def _server_to_come(self, slot: str, queued: list[dict]) -> str | None:
        """The queued server that will have this slot once its machine is
        ready. Not one that runs after other jobs: the job that asks may be
        one of those, and the two would wait for each other for ever."""
        for task in queued:
            if (self._is_server(task) and task["id"] not in self._dispatching
                    and not task["auto_manage"] and not task.get("group_id")
                    and slot in self._server_slots(task)
                    and self._dep_state(task)[0]):
                return _job(task)
        return None

    def sync_subagent_endpoints(self) -> None:
        """Make the subagent registry match the serving endpoints that are
        reachable right now: running template servers AND registered
        endpoints, each with its instance's CURRENT connection.

        Called after a backend restart (the in-memory registry starts
        empty while servers keep running on their boxes), after a
        registration changes, and on every idle sweep as a self-heal - a
        reconnect replaces the ManagedConnection object, and an endpoint
        registered against the old one would forward over a dead session.
        Local (url) endpoints are not touched.

        Never raises: it is a registry self-heal, and every caller (a
        restart's re-adoption, the idle sweep, the registration routes) has
        more important work that a failure here must not stop. The next
        sweep retries.
        """
        try:
            desired = {}
            for ep in serving.list_serving_endpoints(
                    self.templates, self.db,
                    connections=self.orchestrator.connections):
                conn = self.orchestrator.connections.get(ep.instance_id)
                desired[ep.key] = (ep.model_id, conn, ep.port)
            subagent_engine.sync_instance_endpoints(
                desired, self.orchestrator.model_client_factory)
        except Exception:   # noqa: BLE001 - see docstring
            logger.exception("subagent registry resync failed; the next "
                             "idle sweep retries")

    @staticmethod
    def _served_key(instance_id: str, remote_port) -> str:
        """Stable identity for a served endpoint, unique per instance+port so
        two boxes serving the same model on the same port never collide (and
        deregistering one never drops the other)."""
        return f"{instance_id}:{remote_port}"

    def _busy_map(self) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
        """Per-instance busy state from RUNNING tasks: (batch, server slots),
        {instance: who} and {instance: {slot: who}}, for waiting_reason.

        The concurrency rule per instance: one batch task at a time (GPU
        contention); servers coexist when their loopback ports differ
        (Phase 114 - a multi-GPU box can serve two models on two ports);
        a server and a batch task COEXIST - that is the documented
        serve+synthesize pipeline. Registered endpoints hold their port
        too: a template server must not try to bind a socket a
        hand-started server already owns. Instances are independent."""
        busy_batch: dict[str, str] = {}
        server_slots: dict[str, dict[str, str]] = {}
        for task in self.db.running_tasks():
            iid = task.get("instance_id")
            if not iid:
                continue
            if self._is_server(task):
                server_slots.setdefault(iid, {}).update(
                    dict.fromkeys(self._server_slots(task), _job(task)))
            else:
                busy_batch[iid] = _job(task)
        for row in self.db.list_registered_endpoints():
            server_slots.setdefault(row["instance_id"], {})[
                f"port:{int(row['port'])}"] = "a server somebody registered"
        return busy_batch, server_slots

    def _still_provisioning(self, instance_id: str) -> bool:
        """Is this box's launch still inside the provisioning window?

        CONNECTED IS NOT READY. On GCE a box answers SSH minutes before
        cloud-init has finished, and a launch carrying a data volume is not
        promoted until that volume is verifiably mounted. Dispatch used to
        key on the connection alone, so queued jobs landed in that window
        and died at the mount guard as a TERMINAL failure with no requeue -
        the error text even had to say "if the box is still coming up,
        requeue in a minute", which was the code describing its own bug.
        Leaving the job QUEUED is what makes it correct: the gate promotes
        the launch a minute later and the next tick dispatches it.

        An ADOPTED box has no launch row and is never gated here - nothing
        in Manifold knows when it provisioned, which is the same rule the
        gate itself follows.
        """
        launch = self.db.find_launch_by_instance(instance_id)
        return bool(launch) and launch.get("status") == "booting"

    def waiting_reason(self, task: dict) -> str | None:
        """Why a queued task has not started, as the last pick found it
        (every tasks.poll_seconds). Of a running one (Phase 265): that its
        machine does not answer, so nobody can see whether it still runs.
        None: neither, or no pick has seen it yet."""
        if task.get("status") == "queued":
            return self._waiting.get(task["id"])
        instance_id = task.get("instance_id")
        if task.get("status") != "running" or not instance_id:
            return None
        conn = self.orchestrator.connections.get(instance_id)
        if conn is None:
            why = self._not_usable(instance_id)
        elif conn.state == ConnectionState.CONNECTED:
            return None
        else:
            since = getattr(conn, "no_answer_since", None)
            minutes = int((time.monotonic() - since) // 60) if since else 0
            why = (f"{self.db.machine_name(instance_id)} has not answered for "
                   f"{f'{minutes} min' if minutes else 'a moment'} "
                   f"({conn.last_error[:200] or 'no answer'})")
        return f"{why}. Whether the job still runs is not known until it answers"

    def stop_to_start(self, task: dict) -> list[dict]:
        """The servers in the way of a queued job that only a person stops: it starts
        when one of them ends (Phase 636). None while it goes on by itself."""
        if task.get("status") != "queued":
            return []
        return [{"id": server["id"], "template": server["template"],
                 "machine": self.db.machine_name(server["instance_id"])}
                for server in self._waits_for_you.get(task["id"], [])]

    def _not_usable(self, instance_id: str) -> str:
        """Why nothing starts on an instance that is not `connected` in the
        sense of _pick_dispatchable."""
        name = self.db.machine_name(instance_id)
        if self._still_provisioning(instance_id):
            return f"{name} is still being set up"
        conn = self.orchestrator.connections.get(instance_id)
        if conn is None:
            if instance_id in self._unlisted:
                return (f"{name} is not in its cloud's list any more; the "
                        f"job ends if that is so for "
                        f"{NOT_LISTED_SECONDS / 60:.0f} minutes")
            return f"Manifold has no connection to {name}"
        return (f"the connection to {name} is {conn.state.value}"
                + (f" ({conn.last_error[:200]})"
                   if getattr(conn, "last_error", "") else ""))

    def _no_instance_free(self, busy: list[str], connected: dict,
                          auto_owned: set, multi_node: dict) -> str:
        """Why a job for any instance has none. `busy`: what the ones it
        could run on are doing."""
        if busy:
            return "no machine is free for it: " + _some(busy)
        if connected:
            return ("no machine takes jobs that name none: " + _some([
                f"{self.db.machine_name(iid)} "
                + ("is there for one job only" if iid in auto_owned else
                   f"is a node of cluster {multi_node[iid]} (jobs run there "
                   f"with target_instance_id)") for iid in connected]))
        coming = [self._not_usable(iid) for iid in self.orchestrator.connections]
        return ("no machine is ready: " + _some(coming) if coming
                else "no machine is connected")

    def _auto_managed_wait(self, task: dict) -> str | None:
        """Why an auto-managed job has no machine yet."""
        first = self.db.active_auto_managed_task()
        if first is None and task["lifecycle"] == "queued":
            first = next((job for job in self.db.pending_auto_managed_tasks()
                          if (job["lifecycle_detail"] or "").startswith(NO_FREE_SLOT)),
                         None)
        if first and first["id"] != task["id"]:
            return (f"jobs on a machine of their own run one at a time, and "
                    f"{_job(first)} is "
                    f"{first['lifecycle']}")
        return task.get("lifecycle_detail") or None

    def _pick_dispatchable(self) -> list[tuple[dict, str, ManagedConnection]]:
        """Every queued task that has an eligible connected instance RIGHT
        NOW, each bound to its instance. One pass can dispatch to several
        instances at once - each GPU runs its own work independently.

        Binding rules:
        - an auto-managed job runs ONLY on the instance its own lifecycle
          launched, once that instance is 'ready' (connected);
        - a manual job with target_instance_id runs only there (and never
          on an auto-owned box); untargeted manual jobs take the first free
          non-auto-owned instance;
        - a job that asks a model on its own machine (needs_model) goes to a
          machine that serves one, if there is any, and stays queued while
          that model is loading. One that names no machine also waits for a
          server that is queued. Where nothing is served it starts, and says
          so itself after a few minutes;
        - a job that names no machine goes to none whose setup is known not to
          have finished, unless that one serves the model it asks;
        - nor to one without a filesystem, when it keeps its files on one and
          another machine has one or is coming up with one (Phase 432);
        - per instance: one batch task at a time; servers coexist when
          their ports differ; server+batch coexist (see _busy_map);
        - and never an instance whose launch is still 'booting' (see
          _still_provisioning).

        Phase 118:
        - an untargeted manual job never lands on a node of a multi-node
          cluster (it would share the GPUs, and could take a port, of a
          distributed run). A job aimed at such a node by id still runs
          there: that was asked for by name;
        - a cluster group is taken whole or not at all, in one tick: every
          member's node connected, free, not auto-owned, its cluster
          active with its mesh ready, and no other group running or
          starting on that cluster. Its members then start together.

        Why each of the others has to wait is kept for waiting_reason: said
        here, where it is decided, or the two would drift apart.
        """
        self._waiting = waiting = {}
        named = self.db.machine_name
        self._in_the_way, self._waits_for_you = {}, {}
        queued = self.db.queued_tasks()
        if not queued:
            return []
        connected = {
            iid: conn
            for iid, conn in self.orchestrator.connections.items()
            if conn.state == ConnectionState.CONNECTED
            and not self._still_provisioning(iid)
        }
        auto_owned = self.db.auto_managed_instance_ids()
        busy_batch, server_slots = self._busy_map()
        loading = self._loading_models()
        # Who takes all GPU memory of an instance, and who needs some of it.
        takes: dict[str, dict] = {}
        needs: dict[str, dict] = {}
        # {job: the servers in its way that only a person stops, one for each instance}
        needs_you: dict[str, list[dict]] = {}

        def on_the_gpus(task: dict, iid: str) -> None:
            if self._takes_the_gpus(task, iid):
                takes[iid] = task
            elif self._gpu_memory(task):
                needs[iid] = task

        def no_room(iid: str, task: dict) -> str | None:
            """Why there is no GPU memory for `task` there (Phase 406)."""
            if iid in needs and self._takes_the_gpus(task, iid):
                return (f"{named(iid)} runs {_job(needs[iid])}, which needs GPU memory, and "
                        f"this server would take all of it")
            needed = self._gpu_memory(task)
            if not needed or iid not in takes:
                return None
            _, left = self._gpu_left.get(takes[iid]["id"], (0.0, None))
            # nvidia-smi shows 22.5 GB on a card that is sold with 24.
            if left is not None and left >= 0.9 * needed:
                return None
            if task["stop_server"] and left is not None:
                said = self._stopped_for(task, takes[iid], iid, queued)
                if self._stops.get(takes[iid]["id"], (0.0, ""))[1]:
                    needs_you.setdefault(task["id"], []).append(takes[iid])
                return said
            if left is not None and not self._who_else_asks(takes[iid], task, iid, queued):
                needs_you.setdefault(task["id"], []).append(takes[iid])
            return (f"{named(iid)} runs {_job(takes[iid])}, which takes all GPU memory "
                    f"there, and this job needs {needed:g} GB. It starts when that server is "
                    f"stopped")

        # The running server that holds a port of an instance.
        holds: dict[tuple[str, str], dict] = {}
        for task in self.db.running_tasks():
            if task.get("instance_id"):
                on_the_gpus(task, task["instance_id"])
                if self._is_server(task):
                    holds.update(((task["instance_id"], slot), task)
                                 for slot in self._server_slots(task))
        picks: list[tuple[dict, str, ManagedConnection]] = []

        def held(iid: str, task: dict, server: bool) -> str | None:
            """What is in the way of `task` on a connected instance."""
            template = self.templates.get(task["template"])
            wrong = (self.orchestrator.wrong_processor(template, instance_id=iid)
                     or self.orchestrator.too_few_gpus(
                         template, task.get("parameters") or {}, iid))
            if wrong := wrong or (None if self._has_its_machine(task)
                                  else self._wrong_driver(iid, template)):
                return wrong
            if not server:
                if iid in busy_batch:
                    return f"{named(iid)} runs {busy_batch[iid]}"
                who = loading.get((iid, self._model_slot(task)))
                return (f"the model it asks is still loading on {named(iid)}: {who}"
                        if who else no_room(iid, task))
            slots = server_slots.get(iid, {})
            for slot in sorted(self._server_slots(task) & slots.keys()):
                what = ("" if slot == "portless" else
                        f" on port {slot.removeprefix('port:')}")
                said = f"{named(iid)} runs {slots[slot]}{what}"
                first = holds.get((iid, slot))
                if first is None:       # it is being started, or not a job of ours
                    return said
                # It never ends by itself (Phase 637).
                if not self._who_else_asks(first, task, iid, queued):
                    needs_you.setdefault(task["id"], []).append(first)
                return f"{said}. This one starts when that is stopped"
            return no_room(iid, task)

        def hold(task: dict, iid: str, server: bool) -> None:
            on_the_gpus(task, iid)
            if server:
                slots = dict.fromkeys(self._server_slots(task), _job(task))
                server_slots.setdefault(iid, {}).update(slots)
                loading.update({(iid, slot): who for slot, who in slots.items()})
            else:
                busy_batch[iid] = _job(task)

        def take(task: dict, iid: str, server: bool) -> None:
            picks.append((task, iid, connected[iid]))
            hold(task, iid, server)

        # A task picked on an earlier tick is still 'queued' here until its
        # dispatch reaches mark_running, and _busy_map only knows RUNNING
        # tasks. Its slot is held first, before anything is picked: without
        # this, the next tick saw the box as free and dispatched a second
        # batch job onto the same GPU (or a second server onto the same
        # port) while the first was still in its image preflight.
        for task in queued:
            iid = self._dispatching_on.get(task["id"])
            if task["id"] in self._dispatching and iid:
                hold(task, iid, self._is_server(task))
                waiting[task["id"]] = f"it is being started on {named(iid)}"

        cluster_of, cluster_nodes = self._cluster_members()
        multi_node = self._multi_node(cluster_of, cluster_nodes)
        unfinished = self.db.unfinished_instance_ids()
        # Machines that a job without a name can wait for, for their filesystem.
        with_files = [launch for launch in self.db.launches_with_filesystem()
                      if launch["lambda_instance_id"] not in {*auto_owned, *multi_node}]
        groups: dict[str, list[dict]] = {}
        for task in queued:
            if task.get("group_id"):
                groups.setdefault(task["group_id"], []).append(task)
        considered: set[str] = set()

        # Servers first: they and batch jobs never compete for a place, and a
        # job that was queued together with its server then finds it here.
        for task in sorted(queued, key=lambda task: not self._is_server(task)):
            if task["id"] in self._dispatching:
                continue   # picked on a previous tick, not yet marked running
            if task["id"] in self._cancelling:
                continue   # its machine is being ended
            until, why = self._not_taken.get(task["id"], (0.0, ""))
            if self._clock() < until:
                waiting[task["id"]] = why
                continue
            self._not_taken.pop(task["id"], None)
            group_id = task.get("group_id")
            if group_id:
                if group_id not in considered:
                    considered.add(group_id)
                    members, why = self._pick_group(
                        group_id, groups[group_id], connected,
                        auto_owned, cluster_of, held)
                    for member, iid in members:
                        take(member, iid, self._is_server(member))
                    if why:
                        waiting.update((m["id"], why) for m in groups[group_id]
                                       if m["id"] not in self._dispatching)
                continue
            met, blocked = self._dep_state(task)
            if blocked:
                # Normally the cascade settles these the moment the parent
                # fails; this catches anything that slipped through (a crash
                # between settle and cascade). Self-healing, never stuck.
                self._skip_task(task, blocked)
                continue
            if not met:
                # Waiting on a parent; younger tasks flow past.
                waiting[task["id"]] = self._parents_left(task)
                continue
            server = self._is_server(task)
            if task["auto_manage"]:
                if task["lifecycle"] != "ready" or not task["launch_id"]:
                    waiting[task["id"]] = self._auto_managed_wait(task)
                    continue
                launch = self.db.get_launch(task["launch_id"])
                iid = launch["lambda_instance_id"] if launch else None
                if not iid:
                    continue
                why = (held(iid, task, server) if iid in connected
                       else self._not_usable(iid))
                if why:
                    waiting[task["id"]] = why
                else:
                    take(task, iid, server)
            else:
                target = task.get("target_instance_id")
                if not target and task.get("target_launch_id"):
                    # Bound to a launch (Phase 115 deploy): runs on that
                    # launch's machine once it is active, never elsewhere.
                    target = self._launch_bound_target(task)
                    if target is None:
                        waiting[task["id"]] = self._machine_to_come(task)
                        continue
                if target and target not in connected:
                    waiting[task["id"]] = self._not_usable(target)
                    continue
                if target and target in auto_owned:
                    waiting[task["id"]] = (
                        f"{named(target)} is there for one job only")
                    continue
                busy = []
                open_to_it = [target] if target else [
                    iid for iid in connected
                    if iid not in auto_owned and iid not in multi_node]
                asks = None if server else self._model_slot(task)
                serving_it = [iid for iid in open_to_it
                              if asks in server_slots.get(iid, {})]
                if asks and not target and not serving_it:
                    to_come = self._server_to_come(asks, queued)
                    if to_come:
                        waiting[task["id"]] = (
                            f"the model it asks has not started yet: {to_come}")
                        continue
                for iid in serving_it or open_to_it:
                    if iid in unfinished and not target and not serving_it:
                        # Docker may be missing there: the job would fail, and
                        # with it the jobs that wait for it (Phase 269).
                        busy.append(f"the setup of {named(iid)} did not finish, so only "
                                    f"jobs that name it run there")
                        continue
                    if with_files and not target and not serving_it and \
                            self.orchestrator.no_place_for_files(
                                self.templates.get(task["template"]), iid):
                        busy.append(f"{named(iid)} has no filesystem, and this job "
                                    f"keeps its files on one")
                        continue
                    why = held(iid, task, server)
                    if why is None:
                        take(task, iid, server)
                        break
                    busy.append(why)
                else:
                    waiting[task["id"]] = (
                        _some(busy) if target or serving_it else
                        self._no_instance_free(busy, connected, auto_owned,
                                               multi_node))
                    if busy and len(needs_you.get(task["id"], [])) == len(busy):
                        self._waits_for_you[task["id"]] = needs_you[task["id"]]
        return picks

    def _parents_left(self, task: dict) -> str:
        """The jobs a task runs after that have not succeeded yet."""
        left = [dep for dep in map(self.queue.get, task["depends_on"])
                if dep and dep["status"] != "succeeded"]
        return "it runs after " + _some(
            [f"{_job(dep)}, which is {dep['status']}" for dep in left])

    def _pick_group(self, group_id: str, queued_members: list[dict],
                    connected: dict, auto_owned: set, cluster_of: dict,
                    held) -> tuple[list[tuple[dict, str]], str | None]:
        """Every member of one cluster group with its node, or [] and why
        when the group cannot start whole right now (it then simply waits;
        one that never can is settled by _settle_unstartable_groups). The
        reason is None where the group is being started or stopped.

        A member that is no longer queued means the group is being
        stopped (the cascade settles the rest); a group held back by a
        failed pre-start re-check waits out its hold; a member already
        mid-dispatch means the group was taken on an earlier tick."""
        if self._clock() < self._group_hold.get(group_id, 0.0):
            return [], ("the check of its cluster's mesh before the start did "
                        "not pass (its log says why); it is tried again within "
                        f"{GROUP_HOLD_SECONDS:g} s")
        members = self.db.group_tasks(group_id)
        if self._stranded_group(group_id, members, connected):
            return [], None
        if not members or len(members) != len(queued_members) or any(
                m["status"] != "queued" or m["id"] in self._dispatching
                for m in members):
            return [], None
        targets = [m.get("target_instance_id") for m in members]
        clusters = {cluster_of.get(t) for t in targets}
        if len(clusters) != 1 or None in clusters:
            return [], "its machines are not nodes of one running cluster"
        cluster_id = clusters.pop()
        cluster = self.db.get_cluster(cluster_id) or {}
        if cluster.get("status") != "active" or \
                cluster.get("mesh_state") != "ready":
            return [], (f"cluster {cluster_id} is {cluster.get('status')} and its "
                        f"mesh is {cluster.get('mesh_state') or 'pending'}")
        # One distributed workload per cluster: no member of another group
        # may be running or starting on any of its nodes.
        nodes = {iid for iid, cid in cluster_of.items() if cid == cluster_id}
        for running in self.db.running_tasks():
            if running.get("group_id") and running.get("group_id") != \
                    group_id and running.get("instance_id") in nodes:
                return [], (f"cluster {cluster_id} runs another group "
                            f"({running['group_id']})")
        for other_id, iid in self._dispatching_on.items():
            other = self._group_of.get(other_id)
            if other and other != group_id and iid in nodes:
                return [], f"cluster {cluster_id} runs another group ({other})"
        picks = []
        for member in members:
            iid = member.get("target_instance_id")
            why = (self._not_usable(iid) if iid not in connected else
                   f"{self.db.machine_name(iid)} is there for one job only" if iid in auto_owned
                   else held(iid, member, self._is_server(member)))
            if why:
                return [], why
            picks.append((member, iid))
        return picks, None

    def _settle_unstartable_groups(self) -> None:
        """Settle every queued cluster group that can never start (see
        _group_never_starts). Runs each tick on its own, like
        _settle_without_machine. A group being started or stopped is left
        to that path."""
        queued: dict[str, int] = {}
        for task in self.db.queued_tasks():
            if task.get("group_id"):
                queued[task["group_id"]] = queued.get(task["group_id"], 0) + 1
        for group_id, count in queued.items():
            if group_id in self._group_stopping:
                continue
            members = self.db.group_tasks(group_id)
            if len(members) != count or any(
                    m["id"] in self._dispatching for m in members):
                continue
            why = self._group_never_starts(members)
            if why is not None:
                self._settle_unstarted_group(group_id, members, why)

    def _group_never_starts(self, members: list[dict]) -> str | None:
        """Why a queued cluster group can never start, or None while it
        still may (its mesh being proven again, a node reconnecting: it
        waits in the queue, as designed).

        A group runs only on the cluster its capsule names, across every
        node of it. A teardown, once asked for, is never withdrawn, and a
        node whose machine is gone never comes back. Either way the pick
        used to pass the group over in silence, every tick, and an agent
        polling its head task waited forever; while a teardown was blocked
        the group was even picked, and its gate held it again every 30 s
        (Phase 118 review, round three).

        A member missing from the queue never comes back either. The pick
        compares the rows that exist, so a group whose member's row was
        removed looked whole and its other members started alone (review
        round six; DELETE /tasks now refuses a queued member, and this is
        the check behind it). The roster frozen in the capsule says who
        belongs. "Cannot tell" (no record, a read that fails) is None."""
        try:
            group = self._group_record(members[0]) or {}
            cluster_id = group.get("cluster_id")
            if not cluster_id:
                return None
            present = {m["id"] for m in members}
            missing = [entry.get("rank") for entry in group.get("members") or []
                       if entry.get("task_id") not in present]
            if missing:
                ranks = ", ".join(f"rank {r}" for r in missing)
                # Not "removed before the group started": a member that
                # ran and finished can be cleared from history while a
                # sibling a restart left queued still waits (review round
                # seven). Only the absence is known.
                return (f"its group's {ranks} no longer exists (its task "
                        f"row was removed), and a group runs only whole")
            cluster = self.db.get_cluster(cluster_id)
            if cluster is None:
                return f"its cluster {cluster_id} no longer exists"
            if cluster.get("status") in ("terminated", "failed"):
                return f"its cluster {cluster_id} is {cluster['status']}"
            if cluster.get("teardown_requested_at"):
                return f"its cluster {cluster_id} is being torn down"
            lost = [n.get("node_index") for n in cluster.get("nodes") or []
                    if launch_gone(self.db.get_launch(n["instance_id"]))]
            # Refused when it is queued, where that was known by then: how many
            # GPUs a machine of Google's has, only the machine says (Phase 609).
            for member in () if lost else members:
                why = self._never_there(member, member.get("target_instance_id") or "")
                if why:
                    return why
        except Exception:   # noqa: BLE001 - "cannot tell" means wait
            logger.exception("could not read the cluster of a queued group")
            return None
        if lost:
            ranks = ", ".join(f"rank {r}" for r in lost)
            return (f"its cluster {cluster_id} lost {ranks} (the machine is "
                    f"gone), and a group runs across every node")
        return None

    def _settle_unstarted_group(self, group_id: str, members: list[dict],
                                why: str) -> None:
        """Settle every member of a queued group that can never start,
        with the reason. The head's settlement is the one notification."""
        self._group_stopping.add(group_id)     # no cascade per member
        for member in members:
            self._finish_task(member["id"], exit_code=-1, output_paths=[],
                              error=f"not started: {why}",
                              notify=member.get("group_rank") == 0)
        self.db.record_audit(
            "backend", "cluster_group_stopped",
            f"cluster group {group_id}: not started, {why}; settled "
            f"{', '.join(m['id'] for m in members)}")

    def _stranded_group(self, group_id: str, members: list[dict],
                        connected: dict) -> bool:
        """Stop a group that can never start whole: a member is RUNNING,
        another is still QUEUED, and no member is dispatching in this
        process. In a running dispatcher every member of a picked group
        holds a dispatch until it settles, so this is a group a backend
        restart (or Dispatcher.stop) cut in half: one member had started
        its container, another had not reached mark_running. The queued
        one is never picked again (the pick wants every member queued) and
        no member has settled, so no cascade would ever stop the running
        one: a headless rank holding its GPUs (a deepspeed rank also pins
        its node against the idle sweep) until its runtime gives up.

        Waits until every running member's node is connected, so the stop
        is not lost to a connection still coming back after the restart.
        Returns True when it stopped the group (or is waiting to)."""
        if group_id in self._group_stopping:
            return False
        running = [m for m in members if m["status"] == "running"]
        queued = [m for m in members if m["status"] == "queued"]
        if not running or not queued or any(
                m["id"] in self._dispatching for m in members):
            return False
        if any(m.get("instance_id") not in connected for m in running):
            return True      # stranded, but its stop could not land yet
        cause = (f"cluster group {group_id}: "
                 + ", ".join(f"member {m['id']} (rank {m.get('group_rank')})"
                             for m in running)
                 + " was left running without the rest of its group (the "
                   "backend stopped while the group was starting)")
        self._group_stopping.add(group_id)
        touched = []
        for member in queued:
            self._finish_task(member["id"], exit_code=-1, output_paths=[],
                              error=f"not started: {cause}", notify=False)
            touched.append(member["id"])
        for member in running:
            self._group_cancel[member["id"]] = cause
            self._spawn(self._stop_group_member(member, cause))
            touched.append(member["id"])
        self.db.record_audit("backend", "cluster_group_stopped",
                             f"{cause}; stopping {', '.join(touched)}")
        return True

    def _never_there(self, task: dict, instance_id: str) -> str | None:
        """Why this machine will never run a job that runs on no other one. It asks
        what `held` asks at every look: a job that is only held there would wait for
        ever, and one that a machine was rented for keeps that machine (Phase 610)."""
        return self.orchestrator.never_there(
            self.templates.get(task["template"]), task.get("parameters") or {}, instance_id)

    def _settle_without_machine(self) -> None:
        """Fail every queued task whose machine is gone: its launch ended,
        or the instance it names was terminated while it waited (Phase 191;
        that one stayed queued for ever). And every one whose machine is there
        and can never run it. A group is settled whole, by
        _settle_unstartable_groups."""
        gone: dict[str, str | None] = {}
        unlisted, self._unlisted = self._unlisted, {}
        for task in self.db.queued_tasks():
            if task["id"] in self._dispatching:
                # Already picked and on its way to 'running'. Settling it
                # here failed a task that then ran anyway: two settlements,
                # two notifications, and a capsule result that contradicted
                # the final status. Its own dispatch settles it.
                continue
            if task.get("group_id") or task["id"] in self._cancelling:
                continue
            target = task.get("target_instance_id")
            if task.get("auto_manage"):
                # The one launched for it. _auto_check_boot reports a launch
                # that failed, with the reason.
                launch = self.db.get_launch(task["launch_id"] or "") or {}
                target = (launch.get("lambda_instance_id")
                          if launch.get("status") != "failed" else None)
            if task.get("target_launch_id"):
                target = self._launch_bound_target(task)
            if target in self.orchestrator.connections:
                # Until it is "ready", a job's own machine is the lifecycle's.
                why = (None if task.get("auto_manage") and task["lifecycle"] != "ready"
                       else self._never_there(task, target))
                if why:
                    self._finish_task(task["id"], exit_code=-1, output_paths=[],
                                      error=f"not started: {why}")
                    self.db.record_audit("backend", "task_never_there", f"{_job(task)}: {why}")
            elif target and not task.get("target_launch_id"):
                if target not in gone:
                    gone[target] = self._gone_for_good(target, unlisted)
                reason = gone[target]
                if not reason:
                    continue
                self._finish_task(task["id"], exit_code=-1, output_paths=[],
                                  error=f"not started: {reason}")
                self.db.record_audit("backend", "task_instance_gone",
                                     f"{_job(task)}: {reason}")

    def _gone_for_good(self, instance_id: str, unlisted: dict) -> str | None:
        """Why nothing will ever run on a machine that jobs wait for.

        Manifold ended it, or its cloud has not listed it for minutes: one list
        can lack a machine that runs on (Phase 172). A machine that was started
        outside Manifold has no launch row, and its cloud's lists are all there
        is (Phase 196). `unlisted` holds since when, from the last look."""
        launch = self.db.find_launch_by_instance(instance_id)
        if self._machine_of_a_job(launch, instance_id) != "not listed":
            return (f"its instance {instance_id} was terminated before it started"
                    if launch_gone(launch) else None)
        since = self._unlisted[instance_id] = unlisted.get(instance_id, self._clock())
        if (self._clock() - since < NOT_LISTED_SECONDS
                or not self.awake.long_enough(NOT_LISTED_SECONDS)):
            return None
        return (f"its instance {instance_id} has not been in its cloud's list for "
                f"{NOT_LISTED_SECONDS / 60:.0f} minutes")

    def _may_go_on(self, launch: dict | None) -> bool:
        """A launch whose cloud never said whether it started a machine. For
        some minutes Manifold looks for one, and goes on with it (Phase 298).
        Its jobs failed at once, and that machine then ran for nobody."""
        return (create_unconfirmed(launch)
                and self.orchestrator.why_unsettled(launch["id"]) is None)

    def _machine_to_come(self, task: dict) -> str:
        """How far the machine is that a launch-bound task waits for."""
        launch = launch_progress(
            self.db.get_launch(task["target_launch_id"]) or {},
            self.settings.launch.boot_timeout_seconds, utcnow(),
            self.settings.launch.provisioning_timeout_seconds)
        return f"its machine is not ready yet. {launch['phase_detail'] or launch['phase']}"

    def _launch_bound_target(self, task: dict) -> str | None:
        """The instance a launch-bound task runs on, or None while its
        launch is still coming up. A launch that ENDED without an instance
        (failed, terminated) settles the task as failed with the reason:
        waiting on it would queue the job forever."""
        launch_id = task["target_launch_id"]
        launch = self.db.get_launch(launch_id)
        status = (launch or {}).get("status")
        if launch is not None and status in LIVE_LAUNCH_STATUSES:
            return (launch.get("lambda_instance_id")
                    if status == "active" else None)
        if self._may_go_on(launch):
            return None
        reason = (f"its launch {launch_id} no longer exists" if launch is None
                  else f"its launch {launch_id} ended as '{status}' before "
                       f"the job could run"
                       + (f": {launch['error']}" if launch.get("error")
                          else ""))
        self._finish_task(task["id"], exit_code=-1, output_paths=[],
                          error=reason)
        self.db.record_audit("backend", "task_launch_ended",
                             f"{task['id']} ({task['template']}): {reason}")
        return None

    async def _task_loop(self) -> None:
        while True:
            try:
                await self._look_at_models()
                await self._look_at_the_gpus()
                self._dispatch_once()
                self.results.look()
                self._make_room()
                self._say_who_waits()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("task loop iteration failed")
            await asyncio.sleep(self.settings.tasks.poll_seconds)

    def _dispatch_once(self) -> None:
        """Spawn every dispatchable task as its own asyncio task.

        Dispatch must NOT await a job inline: a server job (vllm-serve)
        streams for hours, and awaiting it would freeze every other
        instance's queue - the exact bug found at the Phase 35 test pass."""
        for task_id in [t for t, fut in self._dispatching.items() if fut.done()]:
            self._dispatching.pop(task_id)
            self._dispatching_on.pop(task_id, None)
            self._group_of.pop(task_id, None)
        # A group's pre-start gate (and any token it did not hand out) is
        # dropped once none of its members is dispatching any more.
        live_groups = set(self._group_of.values())
        for group_id in [g for g in self._group_gates if g not in live_groups]:
            gate = self._group_gates.pop(group_id)
            if not gate.done():
                gate.cancel()
            self._group_tokens.pop(group_id, None)
        # A hold that has run out holds nothing; drop it, or one entry per
        # held group stays for the life of the process.
        now = self._clock()
        for group_id in [g for g, until in self._group_hold.items()
                         if until <= now]:
            del self._group_hold[group_id]
        self._settle_without_machine()
        self._settle_unstartable_groups()
        for task, instance_id, conn in self._pick_dispatchable():
            group_id = task.get("group_id")
            if group_id:
                self._group_of[task["id"]] = group_id
                group = self._group_record(task) or {}
                # No record, no gate: the member fails on that in _run_task.
                if group_id not in self._group_gates and \
                        group.get("cluster_id"):
                    self._group_gates[group_id] = asyncio.create_task(
                        self._group_gate(group_id, group["cluster_id"]))
            self._dispatching_on[task["id"]] = instance_id
            self._dispatching[task["id"]] = asyncio.create_task(
                self._run_task_guarded(task, instance_id, conn))

    async def _readopt_running_tasks(self) -> None:
        """Re-adopt tasks left 'running' by a backend restart.

        The restart kills the SSH session that was streaming the job, but the
        container keeps running on the instance, so before this the task sat
        'running' forever with frozen logs (found live, 2026-07-16). The
        wrapped command persists the container's exit code to
        task-logs/<id>.exit on the filesystem, so re-adoption is: wait for the
        instance's connection, then poll for that file and finish the task
        with the real exit code. Its log goes on from the line that came
        last, read from task-logs/<id>.log on the box (Phase 144)."""
        running = [t for t in self.queue.list() if t["status"] == "running"]
        # The subagent registry is in memory and starts empty, while the
        # servers it should advertise (template servers AND registered
        # endpoints) are still running on their boxes. Re-register whatever
        # is reachable now; the idle sweep's resync picks up the rest as
        # their connections come back.
        self.sync_subagent_endpoints()
        if not running:
            return
        self._not_sent = {t["id"] for t in running if self._was_not_sent(t["id"])}
        await asyncio.gather(*(self._readopt(t) for t in running))

    def _was_not_sent(self, task_id: str) -> bool:
        """The record says that the job had a machine and its command was not
        on its way yet: "started" is written right before it is sent."""
        kinds = [event["kind"] for event in self.db.get_task_events(task_id)
                 if event["kind"] in ("queued", "launched", "started")]
        return kinds[-1:] == ["launched"]

    async def _readopt(self, task: dict, *,
                       reason: str = "backend restarted") -> None:
        """_readopt_one, begun again for as long as this computer's disk is
        full. How the job ended is on its machine; a job that is given up
        because nothing can be written stays "running" for good, and its
        machine with it."""
        while True:
            try:
                return await self._readopt_one(task, reason=reason)
            except Exception as exc:
                if not disk_is_full(exc):
                    raise
                logger.warning("job %s waits: %s", task["id"], exc)
            await asyncio.sleep(LOOK_AGAIN_SECONDS)

    async def _readopt_one(self, task: dict, *,
                           reason: str = "backend restarted") -> None:
        task_id = task["id"]
        instance_id = task.get("instance_id") or ""
        self.db.record_task_event(task_id, "resumed", instance_id=instance_id, detail=reason)
        launch = self.db.find_launch_by_instance(instance_id)
        filesystem = self.db.filesystem_of(instance_id)
        # Where the wrapper wrote the log and exit file is recorded by the
        # storage mode chosen at dispatch (Phase 114): a scratch-only box
        # keeps them under /workspace/ephemeral. A task with no recorded
        # mode predates that and always used the filesystem.
        scratch = task.get("storage_mode") in ("ephemeral_cache", "scratch")
        # A scratch-mode task needs no launch row to be found again: its
        # log and exit file are on the box's own disk. That matters for an
        # ADOPTED box, which has no row at all and (since Phase 114) can
        # run a scratch-capable server. Failing it here unpolled left the
        # container running and billing behind a task that read "failed".
        # Only a task whose files were on a filesystem we can no longer
        # name is beyond re-adoption.
        if not scratch and not filesystem:
            self._finish_task(task_id, exit_code=-1, output_paths=[],
                              error=f"{reason}; instance or its "
                                    "filesystem is gone")
            return
        log_dir = task_log_dir(None if scratch else filesystem)
        remote_log = f"{log_dir}/{task_id}.log"
        exit_file = f"{log_dir}/{task_id}.exit"
        self.db.record_audit("backend", "task_readopt",
                             f"{task_id} on {instance_id}")
        template = self._template_for_task(task)
        outputs = (output_paths_for(template, task["parameters"],
                                    None if scratch else filesystem)
                   if template else [])
        log = LogCopy(self.queue, self.db, task_id, remote_log)
        try:
            await self._settle_from_box(task, reason, launch, template,
                                        outputs, exit_file, log,
                                        None if scratch else filesystem)
        finally:
            await log.stop()

    def _machine_of_a_job(self, launch: dict | None, instance_id: str) -> str:
        """What is known of a machine that cannot be reached: "ended" (by
        Manifold), "not listed" (its cloud's last list lacks it) or "there".

        An end that was only read from a list is taken back when the machine
        is listed again (_reconcile_launches), and has a resolved_at. An
        adopted box has no row; the cloud sweep is the only witness, and only
        one that was entitled to conclude so counts (instance_known_gone)."""
        if launch is None:
            return ("not listed" if self.orchestrator.instance_known_gone(
                instance_id) else "there")
        row = self.db.get_launch(launch["id"]) or {}
        if row.get("status") != "terminated":
            return "there"
        return "not listed" if row.get("resolved_at") else "ended"

    async def _settle_from_box(self, task: dict, reason: str,
                               launch: dict | None,
                               template: JobTemplate | None,
                               outputs: list[str], exit_file: str,
                               log: LogCopy, filesystem: str | None) -> None:
        """Wait for the job's end by asking the box, and copy its log
        meanwhile. The rest of _readopt_one."""
        task_id = task["id"]
        instance_id = task.get("instance_id") or ""
        resynced = False
        not_listed_since = unmounted_since = None
        stopped = False
        while True:
            conn = self.orchestrator.connections.get(instance_id)
            if conn is None or conn.state != ConnectionState.CONNECTED:
                # Connection manager is (re)dialing; if the instance is truly
                # gone we fail honestly.
                machine = self._machine_of_a_job(launch, instance_id)
                if machine == "ended":
                    self._finish_task(
                        task_id, exit_code=-1, output_paths=[],
                        error=f"{reason}, and the instance was terminated "
                              f"before the task ended")
                    return
                if machine == "there":
                    not_listed_since = None
                elif not_listed_since is None:
                    # Failing it now would skip the jobs that wait for it,
                    # and end the machine of an auto-managed job, although
                    # the job may well run on.
                    not_listed_since = self._clock()
                    resynced = False
                    self.queue.append_log(task_id, (
                        f"[manifold] {reason}, and its cloud does not list "
                        f"{self.db.machine_name(instance_id)} any more; waiting "
                        f"{NOT_LISTED_SECONDS / 60:.0f} minutes in case it is "
                        f"listed again"))
                elif (self._clock() - not_listed_since >= NOT_LISTED_SECONDS
                      and self.awake.long_enough(NOT_LISTED_SECONDS)):
                    self._finish_task(
                        task_id, exit_code=-1, output_paths=[],
                        error=f"{reason}, and instance {instance_id} is no "
                              f"longer running at its provider; the task's "
                              f"result is unknown")
                    return
                await asyncio.sleep(LOOK_AGAIN_SECONDS)
                continue
            not_listed_since = None
            if not resynced:
                # The box is reachable again: put its server (if this is
                # one) back in the subagent registry now, not a sweep later.
                resynced = True
                if task_id not in self._not_sent:
                    self.queue.append_log(task_id, (
                        f"[manifold] {reason}; reattached"
                        + ("" if log.known else
                           " (what it prints from here on is only in its log "
                           "on the box)")))
                self.sync_subagent_endpoints()
                if template and task.get("storage_mode") == "ephemeral_cache":
                    # Restate what the dispatch recorded (a second write
                    # changes nothing). It covers a server that was already
                    # running when the declaration moved off the task row
                    # and onto the instance: without this its box would
                    # have none. Done here, once the box has answered, so
                    # nothing is declared for an instance that is gone.
                    self._declare_scratch_caches(task_id, template,
                                                 instance_id)
            try:
                code, out, _ = await conn.run(
                    job_state_command(task_id, exit_file, log.remote_log,
                                      filesystem))
            except Exception:
                await asyncio.sleep(LOOK_AGAIN_SECONDS)
                continue
            state = out.strip().splitlines()[-1] if out.strip() else "gone"
            if state == "unmounted":
                if unmounted_since is None:
                    unmounted_since = self._clock()
                    self.queue.append_log(task_id, (
                        f"[manifold] how the job ended is written in "
                        f"{volumes.mount_path(filesystem)}, which is not "
                        f"mounted on {instance_id} yet; waiting for it"))
                if not self._waited_for_the_mount(unmounted_since):
                    await asyncio.sleep(LOOK_AGAIN_SECONDS)
                    continue
            if state == "exited" and not stopped:
                # Docker removes the container now, and the job's shell writes
                # down how it ended. Asking the container for its code came too
                # late, and a job that had succeeded was failed with -1.
                stopped = True
                await asyncio.sleep(LOOK_AGAIN_SECONDS)
                continue
            ended = (state in ("gone", "restarted", "unmounted", "exited")
                     or state.lstrip("-").isdigit())
            if ended and not await log.finish(conn):
                await asyncio.sleep(LOOK_AGAIN_SECONDS)
                continue
            if state.lstrip("-").isdigit():
                exit_code = int(state)
                self.queue.append_log(
                    task_id,
                    f"[manifold] exited {exit_code}; log archived at "
                    f"{log.remote_log}")
                self._finish_task(
                    task_id, exit_code=exit_code, output_paths=outputs,
                    error=self._how_it_ended(task_id, exit_code))
                return
            if state == "gone" and task_id in self._not_sent:
                # Both say so, our record and the machine. Once only: a job
                # that fails there again is not sent for ever.
                self._not_sent.discard(task_id)
                self._put_back(task_id, instance_id, conn, NothingSent(
                    "Manifold was closed before it was sent"))
                # Its machine did not turn it away, so it need not wait.
                self._not_taken.pop(task_id, None)
                return
            if state in ("gone", "restarted", "unmounted"):
                # No exit file, no container and no `docker run`: the box was
                # started again, or somebody ended all of it.
                error = (f"{reason} mid-task and the container is "
                         f"gone; result unknown, output log at {log.remote_log}")
                if state == "restarted":
                    error = ("the machine was restarted while the job ran, "
                             "which ended it; what it had printed is in "
                             f"{log.remote_log}")
                if state == "unmounted":
                    error += (f" ({volumes.mount_path(filesystem)} is not "
                              f"mounted on {instance_id})")
                self._finish_task(task_id, exit_code=-1, output_paths=outputs,
                                  error=error)
                return
            if state == "exited":
                # It is still there and its shell wrote nothing (an old wrap,
                # or somebody ended the shell): the container has the code.
                try:
                    _, code_out, _ = await conn.run(
                        f"docker inspect -f '{{{{.State.ExitCode}}}}' "
                        f"manifold-task-{task_id}")
                    exit_code = int(code_out.strip())
                except Exception:   # noqa: BLE001 - no answer is no exit code
                    await asyncio.sleep(LOOK_AGAIN_SECONDS)
                    continue
                self._finish_task(
                    task_id, exit_code=exit_code, output_paths=outputs,
                    error=self._how_it_ended(task_id, exit_code))
                return
            log.follow(conn)
            await asyncio.sleep(LOOK_AGAIN_SECONDS)   # still running; keep waiting

    def _waited_for_the_mount(self, since: float) -> bool:
        return (self._clock() - since >= MOUNT_WAIT_SECONDS
                and self.awake.long_enough(MOUNT_WAIT_SECONDS))

    @staticmethod
    def _has_its_machine(task: dict) -> bool:
        """Whether this job runs on one machine and on no other."""
        return bool(task.get("target_instance_id") or task.get("target_launch_id")
                    or task.get("auto_manage") or task.get("group_id"))

    def _wrong_driver(self, instance_id: str, template: JobTemplate | None) -> str | None:
        """Why Docker would not start the template's image there, once it had been
        downloaded: the GPU driver of the machine (Phase 607). None while nobody
        has read which one it has."""
        driver = self._drivers.get(instance_id)
        if not (template and driver) or starts_with_driver(template.image, *driver):
            return None
        return (f"{self.db.machine_name(instance_id)} has GPU driver {driver[0]}, and the "
                f"image {template.image} does not start with that one")

    def _put_back(self, task_id: str, instance_id: str,
                  conn: ManagedConnection, why: Exception | str) -> None:
        """A job that was marked running and never sent goes back into the
        queue, where it can be cancelled, and is started when its machine
        answers again. It used to fail, and the jobs behind it were skipped."""
        if self._settle_if_stopped(task_id, instance_id):
            return
        said = f"{instance_id} did not take the job ({why}), so nothing ran"
        task = self.queue.get(task_id)
        if task.get("group_id"):
            # The others of its group have started or are about to, and only
            # a whole group is ever started.
            self._finish_task(task_id, exit_code=-1, output_paths=[], error=said)
            return
        self.queue.mark_queued_again(task_id)
        if task["auto_manage"]:
            self.db.set_task_lifecycle(task_id, "ready", detail=said)
        self.queue.append_log(task_id, f"[manifold] {said}; it is queued again")
        self.db.record_task_event(task_id, "queued", instance_id=instance_id,
                                  detail=said)
        self.db.record_audit("backend", "task_put_back", f"{task_id}: {said}")
        self.sync_subagent_endpoints()      # it is no server yet
        if conn.state == ConnectionState.CONNECTED:
            self._not_taken[task_id] = (self._clock() + NOT_TAKEN_SECONDS, said)

    async def _run_task_guarded(self, task: dict, instance_id: str,
                                conn: ManagedConnection) -> None:
        """_run_task with a crash net: a spawned task's exception would
        otherwise vanish, leaving the job stuck 'running' forever."""
        try:
            await self._run_task(task, instance_id, conn)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("dispatched task %s crashed", task["id"])
            current = self.queue.get(task["id"])
            if current and current["status"] == "running":
                # What went wrong here says nothing about the job: it may
                # well run on, and its machine would be ended under it.
                try:
                    return await self._readopt(current, reason=(
                        "this computer's disk was full" if disk_is_full(exc)
                        else f"internal dispatch error: {exc}"))
                except Exception as again:
                    logger.exception("%s cannot be asked for either", task["id"])
                    exc = again
            elif disk_is_full(exc):
                return          # it is queued, and picked again by itself
            current = self.queue.get(task["id"])
            if current and current["status"] in ("queued", "running"):
                self._finish_task(
                    task["id"], exit_code=-1, output_paths=[],
                    error=f"internal dispatch error: {exc}")

    async def _run_task(self, task: dict, instance_id: str,
                        conn: ManagedConnection) -> None:
        task_id = task["id"]
        group_id = task.get("group_id")
        group = None
        if group_id:
            # A cluster group member (Phase 118): its record says which
            # cluster and rank; every member waits for the one mesh
            # re-check before anything of the group starts.
            group = self._group_record(task)
            if group is None:
                self._finish_task(
                    task_id, exit_code=-1, output_paths=[],
                    error=f"its cluster group record ({group_id}) is "
                          f"missing from its run capsule")
                return
            gate = self._group_gates.get(group_id)
            # Shielded: stopping ONE member (a sibling's failure cancels
            # its dispatch) must not cancel the gate the others wait on.
            if gate is not None and await asyncio.shield(gate) is not None:
                return      # held: stays queued, with the reason in its log
        self.db.record_task_event(task_id, "launched", instance_id=instance_id, detail="Assigned to instance")
        template = self._template_for_task(task)
        if template is None:
            self._finish_task(
                task_id, exit_code=-1, output_paths=[],
                error=(f"frozen template for '{task['template']}' is invalid"
                       if task.get("capsule_id") else
                       f"template '{task['template']}' no longer exists"),
            )
            return

        launch = self.db.find_launch_by_instance(instance_id)
        filesystem = self.db.filesystem_of(instance_id) or None
        storage_mode, refusal = storage_plan(template, filesystem)
        if refusal is not None:
            self._finish_task(
                task_id, exit_code=-1, output_paths=[],
                error=f"{self.db.machine_name(instance_id)} {refusal}",
            )
            return

        try:
            parameters = coerce_parameters(template, task["parameters"])
        except ParameterError as exc:
            self._finish_task(
                task_id, exit_code=-1, output_paths=[], error=str(exc)
            )
            return

        # A port another server (template task or registered endpoint)
        # already holds on this box would fail at `docker run` with a bind
        # error after the image pull - minutes and dollars later. The
        # dispatch pick already avoids it; this is the last check, against
        # registrations made between the pick and now. Queued tasks are
        # left out: this task is itself still 'queued' here, and the pick
        # has already decided which queued task gets the port first.
        collisions = serving.port_collisions(
            template, parameters, self.templates, self.db, instance_id,
            include_queued=False)
        if collisions:
            self._finish_task(task_id, exit_code=-1, output_paths=[],
                              error="; ".join(collisions))
            return

        # Remote code (Phase 115), checked again at the last moment: the
        # policy may have changed since enqueue, and a task can reach the
        # queue by a path that never asked. The orchestrator decides and
        # audits; a refusal fails the task before anything runs.
        try:
            self.orchestrator.guard_remote_code(
                template_name=task["template"], parameters=parameters,
                created_by=task.get("created_by"), task_id=task_id,
                stage="dispatch")
        except LaunchRejected as exc:
            self._finish_task(task_id, exit_code=-1, output_paths=[],
                              error=exc.detail)
            return

        # The mesh guard (Phase 118), again at the last moment: a mesh can
        # stop being ready between enqueue and now, and a group member
        # runs only with the mesh parameters the proven mesh recorded. A
        # task on its own of a mesh template must still be one machine's.
        mesh = None
        try:
            self.orchestrator.guard_mesh_task(
                template=template, parameters=parameters,
                target_instance_id=instance_id,
                group=({"cluster_id": group.get("cluster_id"),
                        "rank": task.get("group_rank")}
                       if group is not None else None),
                stage="dispatch", created_by=task.get("created_by"),
                task_id=task_id)
            if group is not None:
                mesh = self.orchestrator.mesh_member(
                    group.get("cluster_id"), task.get("group_rank"))
                rdma = template.cluster.allow_rdma if template.cluster \
                    else ""
                mesh["allow_rdma"] = bool(rdma and parameters.get(rdma))
        except LaunchRejected as exc:
            self._finish_task(task_id, exit_code=-1, output_paths=[],
                              error=exc.detail)
            return

        parameters = await self._as_the_model_needs(
            conn, task, template, parameters)

        # Image preflight: a definitively-missing image fails the job here,
        # before any docker pull ever runs on the instance.
        image_error = await self._image_preflight(template)
        if image_error is not None:
            self._finish_task(
                task_id, exit_code=-1, output_paths=[], error=image_error
            )
            self.db.record_audit(
                "backend", "task_image_missing",
                f"{task_id} ({task['template']}): {image_error}")
            return

        generated = {}
        if "RAY_AUTH_TOKEN" in template.secret_env:
            # One token per run; every member of a group gets the same one
            # (Ray needs that). Made here, in memory, and never written
            # anywhere but this run's 0600 env-file(s).
            generated["RAY_AUTH_TOKEN"] = (
                self._group_token(group_id) if group_id
                else secrets_module.token_hex(32))
        try:
            secret_payload, secret_note = secret_env_payload(
                template, self.settings, generated)
        except ValueError as exc:
            self._finish_task(task_id, exit_code=-1, output_paths=[],
                              error=str(exc))
            return
        finally:
            generated.clear()
        secret_file = secret_env_path(task_id) if secret_payload else None

        docker_cmd = render_docker_command(
            template, parameters, filesystem=filesystem, task_id=task_id,
            env_file=secret_file, mesh=mesh,
        )
        if mesh is not None:
            self.queue.append_log(task_id, (
                f"[manifold] cluster group {group_id}, rank "
                f"{task.get('group_rank')}: host networking on "
                f"{instance_id} behind its host firewall, mesh "
                f"{mesh['mode']} on {mesh['interface']} ({mesh['mesh_ip']})"
                + ("; NCCL may use an RDMA fabric (allowed by this run), "
                   "whose traffic does not cross the encrypted mesh"
                   if mesh.get("allow_rdma") else
                   "; NCCL_IB_DISABLE=1: NCCL stays on the mesh")))
        outputs = output_paths_for(template, parameters, filesystem)

        # Settled while it was being prepared (cancelled by its user, or
        # stopped with its cluster group): it must not start now. Nothing
        # is awaited between this read and mark_running.
        current = self.queue.get(task_id)
        if current is None or current["status"] in ("succeeded", "failed",
                                                     "skipped"):
            return
        self.queue.mark_running(task_id, instance_id)
        self.db.set_task_storage_mode(task_id, storage_mode)
        if storage_mode == "ephemeral_cache":
            # Recorded against the INSTANCE, before the container can
            # download anything: the rescue must still know this directory
            # is a cache after this task's row is cleared from history.
            self._declare_scratch_caches(task_id, template, instance_id)
        # A server task (vllm-serve/sglang-serve) now publishes its model on
        # the instance; advertise it in the subagent registry so
        # /subagents/models and the swarm status reflect it. Register WITH this
        # instance's ManagedConnection + the instance-side port, so the engine
        # reaches the model over the managed SSH forward (per the hard rule),
        # not a bare loopback URL. Deregistered in the completion funnel
        # (_finish_task) when the task settles or its instance is torn down.
        served = self._served_endpoint({**task, "parameters": parameters})
        if served is not None:
            model_id, remote_port = served
            subagent_engine.register_endpoint(
                model_id, connection=conn, remote_port=remote_port,
                key=self._served_key(instance_id, remote_port))
        if task.get("auto_manage"):
            # The lifecycle loop launched this box and will sync+terminate it
            # once the job settles; mark the running phase for the job card.
            self.db.set_task_lifecycle(task_id, "running",
                                       detail=f"running on {self.db.machine_name(instance_id)}")
            self.db.record_audit("backend", "auto_manage_running",
                                 f"job {task_id} instance {instance_id}: dispatched")
        self.touch_activity(instance_id)
        # First job on this instance: hold until CUDA is actually
        # initializable (fabric manager on SXM boxes), instead of burning
        # billed minutes on a container that dies with "No CUDA GPUs".
        await self._ensure_gpu_ready(conn, instance_id, task_id)
        wrong = self._wrong_driver(instance_id, template)
        if wrong and not self._has_its_machine(task):
            self._put_back(task_id, instance_id, conn, wrong)   # for another machine
            return
        try:
            missing = (wrong and f"The job did not run: {wrong}. Run it on another machine."
                       or await self._bring_files(conn, task, instance_id, filesystem)
                       or await self._what_is_missing(
                           conn, task_id, template, parameters, filesystem))
        except NothingSent as exc:
            self._put_back(task_id, instance_id, conn, exc)
            return
        # Stopped while it waited for the GPU (a sibling failed, or its user
        # cancelled it): no secret delivered, no container started.
        if self._settle_if_stopped(task_id, instance_id):
            return
        if missing:
            self._finish_task(task_id, exit_code=-1, output_paths=[], error=missing)
            return
        self.queue.append_log(task_id, f"[manifold] dispatching to {instance_id}")
        if storage_mode != "persistent":
            # Said in the job's own log, where whoever reads it later will
            # look: this run's files are NOT on persistent storage.
            self.queue.append_log(task_id, (
                f"[manifold] storage_mode={storage_mode}: {instance_id} has "
                f"no persistent filesystem"
                + ("; the model cache is on /workspace/ephemeral and "
                   "downloaded weights die with the instance"
                   if storage_mode == "ephemeral_cache" else
                   "; nothing this job writes outlives the instance")))
            self.db.record_task_event(
                task_id, "storage", instance_id=instance_id,
                detail=f"storage_mode={storage_mode}")
        if secret_note:
            self.queue.append_log(task_id, f"[manifold] {secret_note}")
        # 0: the box's own log begins after this.
        self.queue.append_log(task_id, f"[manifold] $ {docker_cmd}", 0)
        self.db.record_audit("backend", "task_dispatch",
                             f"{task_id} ({task['template']}) -> {instance_id}")

        # Also keep a persistent copy of the log (on scratch when the box
        # has no filesystem - the log then dies with it, like the job's files).
        log_dir = task_log_dir(filesystem)
        remote_log = f"{log_dir}/{task_id}.log"
        wrapped = wrap_remote_command(
            docker_cmd, remote_log,
            ensure_dirs=[EPHEMERAL_ROOT, log_dir],
            # Dispatch keys on the CONNECTION being connected, not on the
            # launch being active, so a job can be handed to a box whose
            # volume Manifold has not mounted yet (on GCE that window is
            # minutes long). The guard is what makes that safe: the job
            # refuses instead of writing its outputs to the boot disk.
            # With a filesystem attached the guard ALWAYS runs (Phase 114
            # changes nothing here); only a box launched without one skips
            # it, because there is no mount to prove.
            require_mount=filesystem,
            secret_file=secret_file,
            container_name=f"manifold-task-{task_id}",
            image=template.image,
        )

        redeliver = None
        # ONE try/finally from before the first byte of the secret file is
        # sent until this dispatch is over, so the file is removed whichever
        # way this leaves. Review, round four: the delivery used to sit
        # OUTSIDE it, guarded by `except Exception`, which a cancel is not.
        # A shutdown (Dispatcher.stop, on every --reload save or app quit)
        # that landed while the write's last SFTP round trip was pending
        # left the 0600 file with the token on the box: no `rm` was sent,
        # and the remote trap never ran because the command never started.
        try:
            if secret_payload is not None:
                try:
                    await conn.sftp_write_private(secret_file, secret_payload)
                except Exception as exc:   # noqa: BLE001 - never echo the payload
                    if link_is_gone(exc):
                        raise NothingSent(str(exc)) from None
                    self._finish_task(
                        task_id, exit_code=-1, output_paths=[],
                        error=(f"could not deliver "
                               f"{', '.join(template.secret_env)} to "
                               f"{instance_id} ({type(exc).__name__}); the "
                               f"job did not start"))
                    return

                async def redeliver():
                    # The instance-side watcher deleted the file the moment
                    # the first container existed, so the boot-race retry
                    # below needs a fresh one or `docker run --env-file`
                    # fails.
                    await conn.sftp_write_private(secret_file, secret_payload)

            await self._run_attempts(task, task_id, instance_id, conn, wrapped,
                                     filesystem, remote_log, outputs,
                                     redeliver=redeliver)
        except NothingSent as exc:
            self._put_back(task_id, instance_id, conn, exc)
        finally:
            if secret_file:
                await self._remove_secret_file(conn, secret_file)

    async def _remove_secret_file(self, conn: ManagedConnection,
                                  path: str) -> None:
        """Best effort: the remote trap and /tmp dying with the box are the
        other two paths. Never raises into a dispatch.

        Marked as cleanup while it runs, so a shutdown does not cancel it
        part-way (Dispatcher.stop)."""
        me = asyncio.current_task()
        if me is not None:
            self._cleaning_up.add(me)
        try:
            await conn.run(f"rm -f {shlex.quote(path)}")
        except Exception:   # noqa: BLE001
            logger.debug("secret env-file cleanup on the instance failed; "
                         "the remote trap removes it", exc_info=True)
        finally:
            if me is not None:
                self._cleaning_up.discard(me)

    async def _run_attempts(self, task: dict, task_id: str, instance_id: str,
                            conn: ManagedConnection, wrapped: str,
                            filesystem: str | None, remote_log: str,
                            outputs: list[str], *,
                            redeliver=None) -> None:
        for attempt in (1, 2):
            # The last word before a container starts, with nothing awaited
            # between it and the command being sent: a stop that landed
            # while the secret was delivered or the retry waited is honoured
            # here. A stop sent after this travels on the same SSH
            # connection as the command, behind it, and finds the wrapper
            # (whose command line `pkill` matches, and which then ends the
            # stream: see wrap_remote_command) or the container.
            if self._stop_reason(task_id) is not None:
                if attempt == 2:
                    # The first attempt's own stderr is still worth keeping.
                    for line in stderr.splitlines():
                        self.queue.append_log(task_id, f"[stderr] {line}")
                self._settle_if_stopped(task_id, instance_id)
                return
            try:
                self.db.record_task_event(task_id, "started", instance_id=instance_id, detail="Command execution started")
                exit_code, stdout, stderr = await self._stream_run(
                    conn, wrapped, task_id
                )
            except NothingSent:
                raise                   # nothing of it to look for there
            except (ConnectionError, asyncssh.DisconnectError) as exc:
                # The streaming session died, but the container survives it
                # by design (nohup + log file + exit file, see
                # wrap_remote_command). Failing the task here orphaned a
                # container that was still running - and still billing - so
                # instead hand off to the same exit-file poller a backend
                # restart uses: it waits out the reconnect and settles the
                # task with the container's real result.
                #
                # asyncssh's own ConnectionLost is NOT a builtin
                # ConnectionError, so a drop in the middle of the stream
                # used to miss this branch and end as "internal dispatch
                # error" with the container still running.
                killed = isinstance(exc, JobShellEnded)
                if killed:
                    try:
                        await conn.run(follow_again_command(
                            f"manifold-task-{task_id}", remote_log))
                    except Exception:   # noqa: BLE001 - its end is still seen
                        logger.warning("the log of %s ends here", task_id,
                                       exc_info=True)
                else:
                    self.queue.append_log(
                        task_id, f"[manifold] connection lost: {exc}")
                # The poller needs the task AS RECORDED, not the dict the
                # pick read while it was still queued: that one has no
                # instance_id and no storage_mode (both are written at
                # dispatch), and with those blank the poller could not
                # find the box or the exit file and failed every task
                # unpolled.
                await self._readopt_one(
                    self.queue.get(task_id) or task,
                    reason=str(exc) if killed else "connection lost")
                return
            finally:
                self.touch_activity(instance_id)
            # Boot race, last resort: the container itself reported CUDA
            # missing even though the preflight passed. Wait for readiness
            # again and retry ONCE, instead of confusing the user with a
            # failure that would succeed a minute later (field report).
            if exit_code == 0 or attempt == 2:
                break
            recent = " ".join(
                r["line"] for r in self.queue.get_logs(task_id, tail=40)
            ) + stdout + stderr
            if not any(sig in recent for sig in CUDA_RACE_SIGNATURES):
                break
            self.queue.append_log(
                task_id,
                "[manifold] the GPU was not visible inside the container "
                "(boot race); waiting and retrying once",
                0)      # and here it begins anew
            self._gpu_ready.discard(instance_id)
            await asyncio.sleep(20)
            await self._ensure_gpu_ready(conn, instance_id, task_id)
            if redeliver is not None:
                try:
                    await redeliver()
                except Exception as exc:   # noqa: BLE001 - no payload echo
                    if link_is_gone(exc):
                        raise NothingSent(str(exc)) from None
                    self.queue.append_log(
                        task_id,
                        "[manifold] could not re-deliver the job's secret "
                        f"env-file for the retry ({type(exc).__name__}); "
                        "not retrying")
                    break

        for line in stderr.splitlines():
            self.queue.append_log(task_id, f"[stderr] {line}")
        if exit_code == CANNOT_LOG_EXIT and CANNOT_LOG in stderr:
            why = stderr.strip().splitlines()[0]
            self._finish_task(
                task_id, exit_code=exit_code, output_paths=[],
                error=(f"The job did not run: {remote_log} cannot be written on "
                       f"{instance_id} ({why}). Make room there, or check who "
                       f"owns the folder, and queue it again."))
            return
        if exit_code == volumes.NOT_A_MOUNT_EXIT and volumes.NOT_MOUNTED in stderr:
            # The mount guard refused before the container ever started, so
            # NOTHING ran and nothing was written. Said in the job's own
            # words rather than as "container exited 78", because the
            # difference between "your job crashed" and "Manifold would not
            # let it write to a disk that dies with the box" is the whole
            # reason the guard exists. After a restart the mount comes later
            # than the connection, so it is tried again for a while.
            since = self._unmounted_since.setdefault(task_id, self._clock())
            waited = self._waited_for_the_mount(since)
            if not waited and not task.get("group_id"):
                self._put_back(task_id, instance_id, conn, ConnectionError(
                    f"{volumes.mount_path(filesystem)} is not mounted there yet"))
                return
            self._unmounted_since.pop(task_id, None)
            self.queue.append_log(
                task_id,
                f"[manifold] refused: {volumes.mount_path(filesystem)} is not "
                f"a mounted filesystem on {instance_id}; the job did not run")
            self._finish_task(
                task_id, exit_code=exit_code, output_paths=[],
                error=(
                    f"{volumes.mount_path(filesystem)} is not mounted on "
                    f"{instance_id}, so this job would have written its "
                    f"outputs to the instance's boot disk, which is deleted "
                    f"with the instance. Nothing ran. "
                    + (f"Manifold tried it for {MOUNT_WAIT_SECONDS / 60:.0f} "
                       f"minutes. Check" if waited else
                       "If the machine has just started, start it again in a "
                       "minute; otherwise check")
                    + " the filesystem on the Storage page."))
            return
        self._unmounted_since.pop(task_id, None)
        self.queue.append_log(
            task_id,
            f"[manifold] exited {exit_code}; log archived at {remote_log}",
        )
        self._finish_task(
            task_id,
            exit_code=exit_code,
            output_paths=outputs,
            error=self._how_it_ended(task_id, exit_code),
        )

    def _how_it_ended(self, task_id: str, exit_code: int) -> str:
        """The error of a job whose container ended with this code, with the
        reason when the end of its log names one (after_docker_run), or else what
        the program itself said last (Phase 405)."""
        if exit_code == 0:
            return ""
        lines = [row["line"] for row in self.queue.get_logs(task_id, tail=LOOK_AT)]
        end = set(lines[-20:])
        why = [f": {reason}" for reason in (
            MEMORY_FULL, STOPPED_THERE, DOCKER_RESTARTED, NO_IMAGE)
               if f"[manifold] {reason}" in end]
        template = self.templates.get((self.queue.get(task_id) or {}).get("template", ""))
        return f"container exited {exit_code}" + (
            "".join(why) or what_the_log_says(
                lines, exit_code, template.original if template else ""))

    async def _ensure_gpu_ready(self, conn: ManagedConnection,
                                instance_id: str, task_id: str) -> None:
        """Gate the FIRST job on an instance until its GPU can really run
        CUDA. Field case: an A100 SXM4 job dispatched 2.5 min after cloud-init
        finished died with "No CUDA GPUs are available" - the fabric manager
        was still initializing, invisibly to every nvidia-smi hand-check.

        Fail-open by design: when the window expires (or the probe itself
        errors), dispatch anyway with an honest log line - a wrong probe must
        never brick job dispatch, and the pre-preflight behavior is the floor.
        Either way the instance is marked so later jobs skip the probe."""
        if instance_id in self._gpu_ready:
            return
        timeout = self.settings.tasks.gpu_ready_timeout_seconds
        poll = self.settings.tasks.gpu_ready_poll_seconds
        deadline = self._clock() + timeout
        waiting_logged = False
        while True:
            try:
                exit_code, stdout, _ = await conn.run(GPU_PROBE_COMMAND)
                if driver := gpu_driver(stdout):
                    self._drivers[instance_id] = driver
            except Exception as exc:
                # A dead/flaky connection here will fail the job properly at
                # dispatch; don't let the preflight be the thing that blocks.
                self.queue.append_log(
                    task_id,
                    f"[manifold] GPU preflight skipped (probe error: {exc})")
                if conn.state == ConnectionState.CONNECTED:
                    self._gpu_ready.add(instance_id)
                return
            ready, reason = gpu_readiness(exit_code, stdout)
            if ready:
                self._gpu_ready.add(instance_id)
                if waiting_logged:
                    self.queue.append_log(
                        task_id, f"[manifold] GPU ready ({reason})")
                return
            if self._stop_reason(task_id) is not None:
                # Stopped while it waited (its cluster group, or its user):
                # no reason to hold it for the rest of the window. The
                # caller settles it; the instance is not marked ready.
                return
            if self._clock() >= deadline:
                self.queue.append_log(
                    task_id,
                    f"[manifold] GPU still not ready after {timeout:.0f}s "
                    f"({reason}); dispatching anyway - if this job fails "
                    f"with 'No CUDA GPUs are available', retry it in a few "
                    f"minutes",
                )
                self._gpu_ready.add(instance_id)
                return
            if not waiting_logged:
                self.queue.append_log(
                    task_id,
                    f"[manifold] waiting for the GPU to finish initializing "
                    f"({reason}) - on A100 SXM boxes the fabric manager can "
                    f"take a few minutes after boot",
                )
                waiting_logged = True
            self.touch_activity(instance_id)   # waiting is not idleness
            await asyncio.sleep(poll)

    async def _bring_files(self, conn: ManagedConnection, task: dict,
                           instance_id: str, filesystem: str | None) -> str | None:
        """Put the files that came with the job on its filesystem (Phase 491),
        or say why the job cannot run without them.

        Raises NothingSent when the machine went away meanwhile. The job is
        queued again then, and goes on from what has arrived."""
        files = task.get("files") or []
        if not files:
            return None
        if not filesystem:
            return ("The job did not run: files came with it, and this machine "
                    "was launched without a filesystem to put them on.")
        try:
            code, _, _ = await conn.run(volumes.mount_guard(filesystem), timeout=60.0)
            if code != 0:
                return None     # the job's own guard finds it too, and says it
            for file in files:
                if file.get("placed_on") == filesystem:
                    continue    # the job was put back after it had arrived
                await self._bring(conn, task["id"], instance_id, filesystem, file)
                file["placed_on"] = filesystem
                self.db.update_task(task["id"], files=files)
        except StoppedMeanwhile:
            return None         # its caller asks for that next
        except uploads.UploadRefused as exc:
            return f"The job did not run: {exc.message}"
        except Exception as exc:
            if link_is_gone(exc):
                raise NothingSent(str(exc)) from exc
            return (f"The job did not run: {file['path']} came with it and could not be "
                    f"put on {filesystem}: {str(exc) or type(exc).__name__}")
        return None

    async def _bring(self, conn: ManagedConnection, task_id: str, instance_id: str,
                     filesystem: str, file: dict) -> None:
        """One of them. What has its name on the filesystem already is never
        written over: it gets another one, and the job's log names it."""
        path, size = file["path"], file["bytes"]
        place = f"{volumes.mount_path(filesystem)}/{path}"
        if "id" not in file and file.get("folder"):
            # It arrived as an archive, which is gone: there is nothing to
            # compare it with.
            code, _, _ = await conn.run(f"test -d {shlex.quote(place)}")
            if code != 0:
                raise uploads.UploadRefused(
                    409, f"it is a run that is repeated, and the folder {path} that came "
                         f"with it then is not on {filesystem} any more. Queue it from the "
                         f"form, with the folder.")
            self.queue.append_log(
                task_id, f"[manifold] the folder {path} came with the run that is repeated. "
                         f"It is used as it is on {filesystem} now")
            return
        earlier = earlier_name(place)
        # A folder arrives as an archive, in a folder that is only this job's.
        arrives_in = f"{place}.{task_id}{uploads.PART}"
        remote = f"{arrives_in}/{FOLDER_ARCHIVE}" if file.get("folder") else place
        there = await uploads.arrived(conn, remote, size, checksums=True)
        if there.get("file_sha256") == file["sha256"]:
            self.queue.append_log(task_id, f"[manifold] {path} is on {filesystem} already")
            return
        if "id" not in file:
            raise uploads.UploadRefused(
                409, f"it is a run that is repeated, and {path}, which came with it then, "
                     f"is not on {filesystem} any more or has changed. Queue it from the "
                     f"form, with the file.")
        kept = self.job_files.find(file["id"]) if self.job_files else None
        if kept is None:
            raise uploads.UploadRefused(
                409, f"{path} came with it and is not kept on this computer any "
                     f"more. Queue it again with the file.")
        begin = there["arrived_bytes"]
        if begin and there["arrived_sha256"] != await asyncio.to_thread(
                sha256_of_the_first, kept, begin):
            begin = 0
        self.queue.append_log(
            task_id, f"[manifold] sending {path} ({describe_size(size)}) from this "
                     f"computer to {filesystem}"
                     + (f"; {describe_size(begin)} of it are there already" if begin else ""))

        async def pieces():
            sent, said = begin, self._clock()
            with open(kept, "rb") as handle:
                handle.seek(begin)
                while piece := await asyncio.to_thread(handle.read, uploads.WRITE_BYTES):
                    if self._stop_reason(task_id) is not None:
                        raise StoppedMeanwhile
                    if self._clock() - said >= FILE_SAYS_SECONDS:
                        said = self._clock()
                        self.queue.append_log(
                            task_id, f"[manifold] {path}: {describe_size(sent)} of "
                                     f"{describe_size(size)} sent")
                    yield piece
                    sent += len(piece)

        def made_ours(folder: str) -> None:
            self.db.record_audit("backend", "folder_made_writable", (
                f"{instance_id}:{folder} was made the login user's, for the files of "
                f"job {task_id}"))

        try:
            result = await uploads.receive(
                conn, remote, pieces(), offset=begin, total=size, sha256=file["sha256"],
                unpack=bool(file.get("folder")), earlier=earlier,
                on_write=lambda: self.touch_activity(instance_id), on_made_ours=made_ours)
        except StoppedMeanwhile:
            await uploads.discard(conn, remote)
            if file.get("folder"):
                await conn.run(f"rmdir -- {shlex.quote(arrives_in)}")
            raise
        moved = (await uploads.name_folder(conn, arrives_in, place, earlier)
                 if file.get("folder") else "earlier" in result)
        self.queue.append_log(
            task_id, f"[manifold] {path} is on {filesystem}" + (
                f". What had that name before is called "
                f"{earlier.rpartition('/')[2]} now" if moved else ""))
        self.db.record_audit("backend", "file_upload", (
            f"{path} -> {instance_id}:{place} ({size} bytes), for job {task_id}"))

    def _clear_job_files(self) -> None:
        """Delete what came with jobs that are over."""
        if self.job_files is not None and self.job_files.any():
            self.job_files.clear_away(*self.db.job_file_ids())

    async def _what_is_missing(self, conn: ManagedConnection, task_id: str,
                               template: JobTemplate, parameters: dict,
                               filesystem: str | None) -> str | None:
        """Why the job could only fail: a file or a model that it needs, or
        that its config names, is not there for it."""
        said = await self._missing_file(
            conn, task_id, needs_files.wanted(template, parameters), filesystem)
        refs = needs_models.named(template, parameters)
        said = (said or await self._refused_model(conn, template, refs, filesystem)
                or await self._no_model_for_it(template, parameters)
                or await self._no_room_for(conn, template, refs, filesystem,
                                           parameters.get("revision"))
                or await self._larger_than_its_gpus(conn, template, parameters))
        for path in needs_files.configs(template, parameters) if filesystem else ():
            if said or self._stop_reason(task_id) is not None:
                break
            try:
                code, text, _ = await conn.run(needs_files.read_command(path, filesystem))
            except Exception:       # noqa: BLE001 - sending the job says it better
                break
            text = text if code == 0 else None
            files, model = needs_files.named_in(text or "", template)
            if wrong := training_config.wrong(path, text, template):
                return f"{needs_files.DID_NOT_RUN}{wrong}"
            link = not_a_name(model)        # a field of the form is asked before (Phase 511)
            said = (link and f"The job did not run: base_model {link}"
                    or await self._missing_file(conn, task_id, files, filesystem)
                    or await self._refused_model(conn, template, [model], filesystem)
                    or await self._no_room_for(conn, template, [model], filesystem))
            if said:
                return f"{said.rstrip('.')}. It is named in {path}."
            said = await training_config.misfit(
                path, text, template, lambda file: self._first_rows(conn, file, filesystem))
            said = said and f"{needs_files.DID_NOT_RUN}{said}"
        return said

    async def _first_rows(self, conn: ManagedConnection, path: str, filesystem: str
                          ) -> str | None:
        """Of a dataset. None when it cannot be read."""
        try:
            code, text, _ = await conn.run(needs_files.rows_command(
                path, filesystem, training_config.ROWS + 1))
        except Exception:           # noqa: BLE001 - the training reads it itself
            logger.debug("reading the rows of a dataset failed", exc_info=True)
            return None
        return text or None if code == 0 else None

    async def _missing_file(self, conn: ManagedConnection, task_id: str,
                            paths: list[str], filesystem: str | None) -> str | None:
        """Why the job cannot run: a file that it needs is not there (Phase
        313). None also when nobody can tell; its program looks as well.

        One that was uploaded from elsewhere a moment ago can still be unknown
        on a network disk, so it is looked for again for some seconds."""
        if not paths:
            return None
        if not filesystem:
            return (f"The job did not run: it needs {paths[0]} from a filesystem, "
                    f"and this machine was launched without one.")
        said = None
        for wait in (*needs_files.LOOK_AGAIN, None):
            try:
                code, out, _ = await conn.run(needs_files.look_command(paths, filesystem))
            except Exception:       # noqa: BLE001 - sending the job says it better
                return None
            said = needs_files.what_is_missing(out, filesystem) if (
                code == needs_files.NOT_THERE_EXIT) else None
            if said is None or wait is None or self._stop_reason(task_id) is not None:
                break
            await asyncio.sleep(wait)
        return said

    async def _refused_model(self, conn: ManagedConnection, template: JobTemplate,
                             refs: list, filesystem: str | None) -> str | None:
        """Why the job cannot load one of these models (Phase 314). It ended there
        after its image had been downloaded."""
        if self._model_lookup is None:
            return None
        folders = _model_folders(template, filesystem)
        for ref in refs:
            try:
                refused = await needs_models.why_refused(
                    self._model_lookup, template, str(ref or ""), self.settings.hf_token)
                if refused and not (await conn.run(needs_files.cached_command(
                        split_model_ref(str(ref))[0], folders)))[1].strip():
                    return f"The job did not run: {refused}"
            except Exception:       # noqa: BLE001 - nobody can tell; the server will
                logger.debug("model lookup before a job failed", exc_info=True)
        return None

    async def _no_model_for_it(self, template: JobTemplate, parameters: dict
                               ) -> str | None:
        """Why this server cannot load its model on any machine, as a plan says it
        (Phase 401). With the Python from the model's repo nobody can tell."""
        engine = SERVER_ENGINES.get(template.original)
        ref = serving.task_source_model({"parameters": parameters})
        if (engine is None or self._model_lookup is None or not ref
                or str(ref).startswith("/") or parameters.get("allow_remote_code")):
            return None
        try:
            why = cannot_load(await self._model_lookup(str(ref), self.settings.hf_token),
                              engine)
        except Exception:           # noqa: BLE001 - nobody can tell; the server will
            logger.debug("model lookup before a server failed", exc_info=True)
            return None
        return why and f"The job did not run: {why}"

    async def _no_room_for(self, conn: ManagedConnection, template: JobTemplate,
                           refs: list, filesystem: str | None,
                           revision: str | None = None) -> str | None:
        """Why the job cannot download one of these models: it is larger than
        what is free on its disk (Phase 316). It ended there when the disk was
        full, after most of the model had been downloaded."""
        folders = [f for f in _model_folders(template, filesystem)
                   if f.endswith((needs_models.HUGGINGFACE_CACHE, "/cache/llama.cpp"))]
        if self._model_lookup is None or len(folders) != 1:
            return None
        for ref in refs:
            if not ref or str(ref).startswith("/"):
                continue
            try:
                meta = await self._model_lookup(str(ref), self.settings.hf_token)
                needed = least_download_gb(meta, str(ref))
                if needed is None or revision not in (None, "", meta["hf_commit_sha"]):
                    continue            # another revision can be smaller
                _, said, _ = await conn.run(needs_files.room_command(
                    split_model_ref(str(ref))[0], folders[0], filesystem))
                room = needs_files.room_gb(said)
                if room and needed > sum(room):
                    free, there = room
                    return (f"The job did not run: {ref} is {needed:.1f} GB to download"
                            + (f", {there:.1f} GB of it are there," if there >= 0.1 else "")
                            + f" and {free:.1f} GB are free on "
                            + (filesystem or "the machine's own disk"))
            except Exception:       # noqa: BLE001 - nobody can tell; the job will
                logger.debug("looking for a model's room failed", exc_info=True)
        return None

    async def _cards_gb(self, conn: ManagedConnection) -> list[float]:
        """The memory of each GPU of this machine."""
        _, out, _ = await conn.run("nvidia-smi --query-gpu=memory.total "
                                   "--format=csv,noheader,nounits")
        return [int(line) * 1048576 / 1e9 for line in out.split("\n") if line.strip()]

    async def _as_the_model_needs(self, conn: ManagedConnection, task: dict,
                                  template: JobTemplate, parameters: dict) -> dict:
        """The parameters that this server is started with: what was asked for, with
        no more context than its model reads (Phase 403), and on vLLM as much as fits
        when that much does not fit on the GPUs (Phase 404)."""
        ref = str(parameters.get("model_id") or "")
        if (template.original not in ("vllm-serve", "sglang-serve") or not ref
                or ref.startswith("/") or self._model_lookup is None):
            return parameters
        before = effective_parameters(template, parameters)
        try:
            model = await self._model_lookup(ref, self.settings.hf_token)
            other = has_to_start_with(model, SERVER_ENGINES[template.original], before)
        except Exception:           # noqa: BLE001 - nobody can tell; the server will
            logger.debug("model lookup before a server failed", exc_info=True)
            return parameters
        why = ("is an embedding or scoring model"
               if model.get("gives") in ("embeddings", "scores") else
               f"reads at most {longest_text(model)} tokens")
        try:
            values = {**before, **other}
            if (template.original == "vllm-serve" and model.get("weights_gb")
                    and engine_options.loads_less(template.original, values) is False
                    and (cards := await self._cards_gb(conn))
                    and too_much_context(model, values, max(cards))):
                why = (f"leaves too little GPU memory for {values['max_context']} tokens "
                       "by our arithmetic, so vLLM takes as many as fit")
                other["max_context"] = -1
        except Exception:           # noqa: BLE001 - nobody can tell; the server will
            logger.debug("comparing a context with the GPUs failed", exc_info=True)
        if other:
            self.queue.append_log(task["id"], f"[manifold] {ref} {why}: started with "
                                  + " and ".join(f"{name}={value} instead of {before[name]}"
                                                 for name, value in other.items()))
            self.db.set_task_parameters(task["id"], {**task["parameters"], **other})
        return {**parameters, **other}

    async def _larger_than_its_gpus(self, conn: ManagedConnection, template: JobTemplate,
                                    parameters: dict) -> str | None:
        """Why this server would end while it loads its model: the weights alone take
        more than the memory of the GPUs that it uses (Phase 402). It ended there
        after all of them had been downloaded."""
        values = effective_parameters(template, parameters)
        ref = str(values.get("model_id") or "")
        if (self._model_lookup is None or not ref or ref.startswith("/")
                or engine_options.loads_less(template.original, values) is not False):
            return None
        try:
            least = least_on_gpu_gb(await self._model_lookup(ref, self.settings.hf_token),
                                    SERVER_ENGINES[template.original])
            if least is None:
                return None
            cards = await self._cards_gb(conn)
        except Exception:           # noqa: BLE001 - nobody can tell; the server will
            logger.debug("comparing a model with the GPUs failed", exc_info=True)
            return None
        # With several copies of the model each has its own share of the GPUs.
        used = engine_options.gpus(template.original, {
            "tensor_parallel": values.get("tensor_parallel")})
        copies = engine_options.gpus(template.original, values) // used
        if not cards or least <= max(cards) * used:
            return None
        more = next((n for n in (2, 4, 8) if n * copies <= len(cards)
                     and least <= 0.8 * max(cards) * n), None)
        return (f"The job did not run: the weights of {ref} take at least {least:.0f} GB "
                f"of GPU memory, and it was to use {used} GPU{'s' * (used != 1)} with "
                f"{max(cards):.0f} GB" + (" each" if used != 1 else "") + ". " + (
                    f"This machine has {len(cards)} of them: queue it again with "
                    f"tensor_parallel={more}." if more else
                    "It needs a machine with more GPU memory, or a smaller or quantized "
                    "version of the model."))

    async def _stream_run(self, conn: ManagedConnection, command: str,
                          task_id: str) -> tuple[int, str, str]:
        """Run a command, streaming stdout lines into the task log.

        Uses the connection's streaming API when available (real asyncssh:
        create_process); falls back to run() for simple mocks.
        """
        ssh = conn.ssh_connection()
        if ssh is None:
            raise NothingSent(f"no SSH connection (state: {conn.state.value})")
        create_process = getattr(ssh, "create_process", None)
        if create_process is None:
            exit_code, stdout, stderr = await conn.run(command)
            for line in stdout.splitlines():
                self.queue.append_log(task_id, line)
            return exit_code, stdout, stderr

        try:
            process = await create_process(command)
        except asyncssh.ChannelOpenError as exc:
            if exc.code == OPEN_REQUEST_SESSION_FAILED:
                # It was sent, and the link broke before the answer.
                raise ConnectionError(str(exc)) from None
            raise NothingSent(str(exc)) from None
        copying = asyncio.create_task(
            copy_lines(process, self.queue, task_id, 0))
        try:
            while not (await asyncio.wait({copying}, timeout=2))[0]:
                if process.exit_status == -1:       # asyncssh: by a signal
                    # The shell could not take its `tail` along, and that
                    # holds the stream open. It would never end: the job
                    # stayed "running", and its machine billed, for good.
                    process.close()
                    raise JobShellEnded()
            stdout_lines = copying.result()
        finally:
            copying.cancel()
        stderr = await process.stderr.read()
        await process.wait()
        if process.exit_status is None:
            # The stream ended and nobody said how the job did: the link is
            # gone and the container runs on. See ManagedConnection.run.
            raise ConnectionError("the log stream ended without an exit code")
        if process.exit_status == -1 or (
                process.exit_status == 143          # its trap: see on_term
                and self._stop_reason(task_id) is None):
            raise JobShellEnded()
        return process.exit_status, "\n".join(stdout_lines), stderr or ""

    # -- idle loop -----------------------------------------------------------------

    async def _awake_loop(self) -> None:
        while True:
            await asyncio.sleep(awake.LOOK_SECONDS)
            try:
                self._tell_what_nobody_watched()
            except Exception:
                logger.exception("could not say what a sleep cost")

    def _what_runs(self, before: datetime | None = None
                   ) -> list[tuple[str | None, str, int | None]]:
        """The machines that cost money, as far as we know (those from before
        `before`): instance id, name, and cents an hour if it has a price."""
        found, known = [], set()
        # A launch can fail and leave its machine running (Phase 272).
        left = {self.db.find_launch_by_instance(i)["id"]
                for i in self.orchestrator.without_a_connection()}
        for launch in self.db.list_launches():
            known.add(launch["lambda_instance_id"])
            since = launch["launched_at"]
            if (launch["status"] not in ("booting", "active")
                    and launch["id"] not in left) or not since:
                continue
            since = datetime.fromisoformat(since)
            if since.tzinfo is None:
                since = since.replace(tzinfo=timezone.utc)
            if before is not None and since > before:
                continue
            found.append((launch["lambda_instance_id"],
                          self.db.machine_name(launch["lambda_instance_id"]),
                          launch["hourly_rate_cents"]))
        # Started outside Manifold: no launch row, and no price.
        return found + [(i, self.db.machine_name(i), None)
                        for i in self.orchestrator.connections if i not in known]

    @staticmethod
    def _in_dollars(machines, hours: float) -> str | None:
        """What they cost together, None when one has no price that we know."""
        rates = [rate for _, _, rate in machines]
        return None if None in rates else f"${sum(rates) * hours / 100:.2f}"

    def say_what_runs_on(self, *, ping: bool) -> None:
        """Manifold stops. Its machines do not, and until it is opened again
        nothing ends them, idle or past their limit (Phase 260)."""
        try:
            ends = self.orchestrator.being_ended()      # say_what_is_not_ended's
            machines = [m for m in self._what_runs() if m[0] not in ends]
            if not machines:
                return
            many = len(machines) > 1
            title = (f"{len(machines)} machines keep running" if many
                     else f"{machines[0][1]} keeps running")
            dollars = self._in_dollars(machines, 1)
            cost = f" {'They cost' if many else 'It costs'} {dollars} an hour." if dollars else ""
            said = (f"Manifold is closed now.{cost} Until you open it again, nothing "
                    f"ends {'them when they are' if many else 'it when it is'} idle or "
                    f"past {'their' if many else 'its'} limit.")
            logger.warning("%s. %s", title, said)
            if ping and self.notifier is not None:
                self.notifier.notify("ran_unwatched", title, said)
        except Exception:   # noqa: BLE001 - never in the way of a stop
            logger.exception("could not say which machines run on")

    def say_what_is_not_ended(self, *, ping: bool) -> None:
        """The stop has waited for these terminations, and not for ever: saving
        many files takes longer. The next start goes on with them (Phase 581)."""
        try:
            ends = self.orchestrator.being_ended()
            machines = [m for m in self._what_runs() if m[0] in ends]
            if not machines:
                return
            many = len(machines) > 1
            title = (f"{len(machines)} machines are not ended yet" if many
                     else f"{machines[0][1]} is not ended yet")
            dollars = self._in_dollars(machines, 1)
            cost = (f" Until then {'they cost' if many else 'it costs'} {dollars} an hour."
                    if dollars else "")
            said = (f"Manifold was closed before it was done with that, and goes on when you "
                    f"open it again.{cost}")
            logger.warning("%s. %s", title, said)
            if ping and self.notifier is not None:
                self.notifier.notify("ran_unwatched", title, said)
        except Exception:   # noqa: BLE001 - never in the way of a stop
            logger.exception("could not say which machines are not ended")

    def _tell_what_nobody_watched(self) -> None:
        """Nobody ends an idle machine while this computer sleeps or Manifold
        is closed, and it costs money all the same. Told when we are really up
        again: a closed laptop wakes for some seconds many times a night."""
        up, gone = self.awake.seconds(), self.awake.untold
        if up < UP_AGAIN_SECONDS or gone < TELL_SLEPT_SECONDS:
            return
        machines = self._what_runs(
            datetime.now(timezone.utc) - timedelta(seconds=up + gone))
        seen = {**self.orchestrator.connections,
                **self.orchestrator.without_a_connection()}
        if any(i not in seen for i, _, _ in machines):
            return      # its cloud has not said yet whether it is still there
        self.awake.untold = 0.0
        if not machines:
            return
        minutes = int(gone // 60)
        span = f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"
        dollars = self._in_dollars(machines, gone / 3600)
        cost = f", about {dollars}" if dollars else ""
        names = ", ".join(name for _, name, _ in machines)
        self.db.note("backend", "nobody_watched",
                     f"{gone:.0f}s with {counted(len(machines), 'machine')} running{cost}")
        if self.notifier is not None:
            self.notifier.notify(
                "ran_unwatched", f"Manifold saw nothing for {span}",
                f"It was closed, or this computer was asleep. Meanwhile {names} "
                f"kept running{cost}. Idle machines are ended only while this "
                f"computer is awake and Manifold is open.")

    async def _idle_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.idle.poll_seconds)
            try:
                self._clear_job_files()
                await self._check_idle()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("idle loop iteration failed")

    async def _check_idle(self) -> None:
        """Terminate instances past a limit, via the STANDARD flow.

        Two independent verdicts, in this order:

        CEILING (opt-in, off by default). The launch's max_lifetime_seconds
        measured from launched_at: a wall-clock bound that no session,
        terminal, output stream, or backend restart can push out. It is the
        backstop for "I forgot it was running", so it overrides keep-alive
        and it fires THROUGH a served model — a vllm-serve task never leaves
        'running', so a ceiling that deferred to it would be permanently
        unreachable on the most expensive workload Manifold runs.

        Neither ends a machine out of reach, whose files could not be saved,
        unless it has never answered at all: then there are none (Phase 270,
        never_answered_for).

        IDLE (on by default). Connected, no running BATCH task, no agent
        harness session using it (asked live, see _harness_use), no activity
        (job, terminal, or a request to a served model) for
        idle.timeout_seconds. The clock starts when the connection comes up,
        so a freshly booted instance gets a full quiet period before it is
        eligible.

        A SERVER task no longer makes its box immune (Phase 90). It used to,
        and the consequence was a hole shaped exactly like the bill this
        product exists to prevent: a vllm-serve task never leaves 'running',
        so an abandoned model server was never idle, and with no ceiling set
        it billed until a human noticed. One did, an hour and $1.29 later.

        What protects a server instead is what "idle" actually means for one:
        - STILL LOADING (serving but not answering /v1/models yet) counts as
          activity. Weights for a large model take longer than the idle
          window, and reaping a box seconds before it becomes useful is the
          worst possible moment.
        - IN USE resets the clock on its own: /v1/chat/completions, the chat
          panel, and run all call touch_activity already.
        - READY AND SILENT for the whole window is the real definition of an
          abandoned server, and is now terminated like any other idle box.

        A BATCH job still pins its instance absolutely. A fine-tune has a
        90%, and destroying one to save a billing hour is the trade this
        project refuses to make - the same reasoning the ceiling uses.
        auto_owned and keep-alive are untouched escape hatches.
        """
        self.orchestrator.write_what_is_left()
        now = self._clock()
        # Instances an auto-managed job owns are governed by that job's
        # lifecycle, which owns teardown (sync -> terminate). The idle loop
        # must not race it: skip them entirely, keep-alive or not. If the
        # lifecycle is ever lost (its job reached a terminal state), the
        # instance drops out of this set and the idle loop resumes as backstop.
        auto_owned = self.db.auto_managed_instance_ids()
        running = self.db.running_tasks()
        # A running task pins ITS OWN instance only (Phase 35): with several
        # GPUs up, a job on box A must not keep an idle box B billing. Both
        # verdicts now use the BATCH set below - Phase 90 removed the last
        # reader of the all-tasks set rather than leave a name that reads
        # like a live protection but guards nothing.
        #
        # The ceiling defers to a BATCH job only. A batch job has a 90% — a
        # fine-tune destroyed at 90% is the failure this project refuses to
        # cause. A server daemon has no 90%: it streams until something stops
        # it, so deferring to one would make the ceiling a feature that never
        # does anything, which is worse than not shipping it.
        #
        # "Server" is the template's declared role (Phase 114), so a Ray
        # head - which never exits and publishes no port - is a server here,
        # not a batch job pinning its box forever.
        pinned_batch = {t["instance_id"] for t in running
                        if t.get("instance_id") and not self._is_server(t)}
        # Every model endpoint per instance - template servers AND
        # registered (hand-started) ones, from the one shared registry - so
        # the idle verdict can ask the question that separates "loading"
        # from "abandoned": is it ANSWERING yet? A box serving two models is
        # protected while EITHER is still coming up, the safe direction.
        endpoints_by_iid: dict[str, list] = {}
        for ep in serving.list_serving_endpoints(
                self.templates, self.db, running_tasks=running):
            endpoints_by_iid.setdefault(ep.instance_id, []).append(ep)
        # Self-heal the subagent registry on the same cadence (see
        # sync_subagent_endpoints for why a reconnect needs it; never raises).
        self.sync_subagent_endpoints()
        # Phase 118: a cluster is judged as ONE unit. Its nodes go through
        # the per-instance checks below exactly like any box, but a verdict
        # that would destroy one is only recorded here, and the whole
        # cluster is judged after the loop (_judge_clusters). Instances
        # that belong to no cluster never touch these maps.
        cluster_of, cluster_nodes = self._cluster_members()
        self._idle_cluster_of = cluster_of
        cluster_verdicts: dict[str, dict[str, tuple[str, str]]] = {}
        # Those that have no connection at all as well: they cost as much.
        machines = {**self.orchestrator.without_a_connection(),
                    **self.orchestrator.connections}
        for known in (self._out_of_reach, self._told_out_of_reach):
            for ended in known.keys() - machines.keys():
                del known[ended]
        for instance_id, conn in machines.items():
            # One poison instance must not disable termination for every box
            # behind it in this iteration. Only TerminationBlocked used to be
            # caught, so a ProviderError out of terminate() escaped to the
            # loop's blanket handler and abandoned the rest of the sweep —
            # every cycle, silently, for as long as the bad box stayed up.
            try:
                connected = conn.state == ConnectionState.CONNECTED
                launch = self.db.find_launch_by_instance(instance_id)
                self._say_if_out_of_reach(instance_id, conn, launch)
                over = self._ceiling_breach(launch)
                over_kind = "max_lifetime"
                if over is None:
                    active_over = self._active_breach(launch)
                    if active_over is not None:
                        over, over_kind = active_over, "max_active"

                silent = self.never_answered_for(instance_id, launch)
                if over is not None:
                    # -- ceiling verdict. At most ONE terminate per instance
                    # per pass: two independent blocks would let the same box
                    # be terminated twice, and the second call re-enters
                    # rescue() against an already-popped connection, gets an
                    # empty report back, and fires a second provider destroy.
                    if not connected and silent is None:
                        # We cannot rescue what we cannot reach: rescue()
                        # returns an empty report over a dead connection, so
                        # terminating here would destroy data behind a rescue
                        # that did nothing. The box outlives its ceiling; the
                        # user is told, not left to discover the bill.
                        self._note_ceiling_unreachable(instance_id)
                        self.last_activity.pop(instance_id, None)
                    elif instance_id in auto_owned:
                        self._defer_ceiling_to_auto_managed(
                            instance_id, auto_owned)
                    elif instance_id in pinned_batch:
                        self._note_ceiling_deferred(
                            instance_id, "a job is running")
                    else:
                        if instance_id not in cluster_of:
                            # A cluster node's deferral is the cluster's
                            # to clear (_judge_clusters): clearing it here
                            # every pass would re-audit it every pass.
                            self._clear_ceiling_deferral(instance_id)
                        await self._reap(
                            instance_id, "ceiling",
                            f"{over:.0f}s past {over_kind}",
                            cluster_of, cluster_verdicts)
                    continue

                self._clear_ceiling_deferral(instance_id)
                self._maybe_warn_ceiling(instance_id, launch)

                # -- idle verdict. Pinned by a BATCH task only (Phase 90); a
                # server is judged by whether anyone is using it, below.
                if (launch or {}).get("status") == "booting":
                    # Still provisioning (Phase 110). SSH answers minutes
                    # before cloud-init finishes on a stock-Ubuntu image, so
                    # this box is CONNECTED and doing nothing Manifold can
                    # see - and the per-launch idle floor is 300s, shorter
                    # than a ~7 minute GCE provision. Judging it here would
                    # reap a machine mid-setup. The boot and
                    # provisioning budgets own this window; the idle clock
                    # starts when the box becomes usable.
                    self._note_activity(
                        instance_id, "booting", True,
                        "its setup still runs; the idle timeout starts "
                        "when it is ready")
                    continue
                if instance_id in auto_owned:
                    self._note_activity(
                        instance_id, "auto_managed", True,
                        "this machine is there for one job only and is ended "
                        "after it")
                    continue
                if instance_id in pinned_batch:
                    self._note_activity(
                        instance_id, "batch_running", True,
                        "a batch job is running here; it pins the instance "
                        "until it completes")
                    continue
                if silent is not None:
                    self.last_activity.pop(instance_id, None)
                    timeout = self._effective_timeout(instance_id)
                    left = timeout - silent
                    if self.keep_alive_enabled(instance_id):
                        ends = "the idle timeout is switched off for it"
                    elif left > 0 or not self.awake.long_enough(timeout):
                        ends = (f"the idle timeout ends it in "
                                f"{max(1, round(left / 60))} min unless it answers"
                                if instance_id not in cluster_of else
                                "it ends with its cluster, when that is idle")
                    else:
                        await self._reap(
                            instance_id, "idle",
                            f"has never answered over SSH ({silent:.0f}s)",
                            cluster_of, cluster_verdicts)
                        continue
                    self._note_activity(
                        instance_id, "never_answered", None,
                        f"it has never answered over SSH, so nothing was put on "
                        f"it; {ends}")
                    continue
                if not connected:
                    # Not reachable: don't count unreachable time as idle.
                    self._note_activity(
                        instance_id, "unreachable", None,
                        "not reachable over SSH, so nothing can be "
                        "concluded about what is running on it, and the idle "
                        "timeout does not end it")
                    self.last_activity.pop(instance_id, None)
                    continue
                # The agent harness (review round 19, conf6): a session
                # running on this box (a command, or a wait for an approval
                # to act on it) is work the idle clock cannot see. Asked
                # before keep-alive so the reading says busy, not "kept
                # alive, busy false"; asked again right before terminating.
                if self._spared_for_harness(instance_id):
                    continue
                if self.keep_alive_enabled(instance_id):
                    self._note_activity(
                        instance_id, "keep_alive", False,
                        "idle auto-termination is switched off for this "
                        "instance; it will not be reaped")
                    continue
                # Detached work (Phase 95): a pid the telemetry probe
                # confirmed alive within the last couple of intervals is
                # evidence of work - the case the GPU gate below cannot see
                # (an rsync or a compile is 0% GPU from start to finish).
                # Fresh evidence only; _detached_evidence returns None once
                # the sighting goes stale.
                evidence = self._detached_evidence(instance_id)
                if evidence is not None:
                    self._note_activity(
                        instance_id, "detached_running", True, evidence)
                    self.touch_activity(instance_id)
                    continue
                endpoints = endpoints_by_iid.get(instance_id, [])
                loading, answering = await self._probe_endpoints(
                    instance_id, endpoints)
                if loading is not None:
                    # Coming up (or unprobeable): treat as activity so the
                    # window restarts from readiness, not from dispatch. A
                    # 70B that downloads for 40 minutes must never be reaped
                    # at minute 30 for the crime of not being loaded yet.
                    self._note_activity(
                        instance_id, "loading", True,
                        f"{self._endpoint_label(loading)} is starting up and "
                        f"not answering yet - loading weights can take far "
                        f"longer than the idle window")
                    self.touch_activity(instance_id)
                    continue
                work = self._cpu_work_evidence(instance_id)
                if work is not None:
                    self._note_activity(instance_id, "cpu_busy", True, work)
                    self.touch_activity(instance_id)
                    continue
                timeout = self._effective_timeout(instance_id)
                last = self.last_activity.setdefault(instance_id, now)
                cluster_id = cluster_of.get(instance_id)
                if cluster_id is not None:
                    # A cluster node is as recently active as the most
                    # recently active node of its cluster: traffic to the
                    # head (the gateway, a terminal, a job) is traffic the
                    # workers serve.
                    last = max([last] + [
                        self.last_activity[other]
                        for other, cid in cluster_of.items()
                        if cid == cluster_id and other in self.last_activity])
                # Registrations past their loading grace whose server does
                # not answer. Named in each verdict below: "a registration
                # is here and nothing answers behind it" is a fact a reader
                # needs, and it must never be folded into "answering".
                silent_note = "".join(
                    f"; {self._endpoint_label(e)} is not answering"
                    for e in endpoints if e not in answering)
                if now - last < timeout:
                    quiet = now - last
                    if answering:
                        self._note_activity(
                            instance_id, "serving", True,
                            f"{', '.join(self._endpoint_label(e) for e in answering)} "
                            f"{'is' if len(answering) == 1 else 'are'} "
                            f"loaded and answering; last request "
                            f"{quiet:.0f}s ago" + silent_note)
                        continue
                    # The telemetry question is asked HERE too, not only at
                    # the reap gate below. The gate protects the box from
                    # Manifold; this protects it from the reader. A box
                    # 30 seconds into a 7200s window is nowhere near being
                    # reaped, so the gate never runs - and an agent looking
                    # at the list would be told busy=false about a GPU at
                    # 100%, which is precisely the reading that destroyed
                    # someone's model server. Verified against a live box
                    # immediately after shipping the gate alone.
                    busy = self._telemetry_says_busy(instance_id, timeout)
                    if busy is not None:
                        self._note_activity(
                            instance_id, "gpu_busy", True, busy + silent_note)
                    else:
                        self._note_activity(
                            instance_id, "idle_countdown", False,
                            f"no jobs or terminal traffic for {quiet:.0f}s "
                            f"of a {timeout:.0f}s window, and no GPU work "
                            f"in that window either" + silent_note)
                    continue
                # LAST GATE. Manifold has seen no traffic for a full window,
                # which is not the same as the box having done nothing - it
                # only ever counted the traffic that came through Manifold.
                # A model served over the user's own SSH tunnel, or a
                # detached training run, drives a GPU flat out and touches
                # nothing here. Ask the telemetry we are already collecting.
                busy = self._telemetry_says_busy(instance_id, timeout)
                if busy is not None:
                    self._note_activity(
                        instance_id, "gpu_busy", True, busy)
                    # Restart the window from now: the box is working, and
                    # the next pass should judge the NEXT quiet period, not
                    # re-run this arithmetic on the same stale timestamp.
                    self.touch_activity(instance_id)
                    if self._gpu_busy_noted.get(instance_id) != busy:
                        self._gpu_busy_noted[instance_id] = busy
                        self.db.note(
                            "backend", "idle_deferred_gpu_busy",
                            f"{instance_id}: {busy}")
                    continue
                # There are no readings from a sleep. Without this, the
                # window above was empty right after one, and a machine at
                # 100% since the evening was ended as idle (Phase 258).
                if not self.awake.long_enough(timeout):
                    self._note_activity(
                        instance_id, "unknown", None,
                        f"Manifold watches again since {self.awake.seconds():.0f}s "
                        f"(this computer was asleep), and what the machine did "
                        f"meanwhile is not known; it is watched for "
                        f"{min(timeout, awake.WATCH_FIRST_SECONDS):.0f}s before "
                        f"it can count as idle")
                    continue
                # Asked again with no await before the terminate call: the
                # endpoint probe above awaits, and a harness session may
                # have started a command on this box meanwhile.
                if self._spared_for_harness(instance_id):
                    continue
                self._gpu_busy_noted.pop(instance_id, None)
                await self._reap(
                    instance_id, "idle",
                    f"idle {now - last:.0f}s (limit {timeout:.0f}s); "
                    f"{self._telemetry_note(instance_id, timeout)}",
                    cluster_of, cluster_verdicts)
            except Exception:   # noqa: BLE001 - see the comment above
                logger.exception("idle check failed for %s", instance_id)
                continue
        await self._judge_clusters(cluster_verdicts, cluster_of,
                                   cluster_nodes, auto_owned, pinned_batch,
                                   pass_started=now)

    # -- clusters as one unit (Phase 118) ---------------------------------------

    def _cluster_members(self) -> tuple[dict[str, str], dict[str, list]]:
        """(instance id -> cluster id, cluster id -> its node rows).

        Only nodes whose machine may still be running are members: a node
        whose launch is gone (terminated, or failed with no machine) is no
        reason to treat an instance as part of a cluster, and on GCP its
        instance id (a name) may since belong to someone else's box.

        A cluster from before Phase 118 whose nodes are separate machines
        (nodes_are_separate_machines: more than one node, no mesh) has no
        members here at all. Its nodes were launched as ordinary boxes
        with nothing between them, main dispatched to and reaped each on
        its own, and they still are: untargeted work may land on them, and
        one node kept alive does not keep an idle other billing (review
        round four).

        Never raises: a read that fails leaves every instance judged on
        its own, which is today's behaviour, never a skipped sweep.
        """
        try:
            rows = self.db.live_cluster_members()
        except Exception:   # noqa: BLE001 - see the docstring
            logger.exception("could not read cluster membership")
            return {}, {}
        cluster_of: dict[str, str] = {}
        nodes: dict[str, list] = {}
        for row in rows:
            if nodes_are_separate_machines(row):
                continue
            nodes.setdefault(row["cluster_id"], []).append(row)
            iid = row.get("lambda_instance_id")
            if iid and not launch_gone(self._member_launch(row)):
                cluster_of[iid] = row["cluster_id"]
        return cluster_of, nodes

    @staticmethod
    def _multi_node(cluster_of: dict[str, str],
                    cluster_nodes: dict[str, list]) -> dict[str, str]:
        """The part of cluster_of whose cluster has more than one node."""
        return {iid: cid for iid, cid in cluster_of.items()
                if len(cluster_nodes.get(cid) or []) > 1}

    def multi_node_cluster_of(self) -> dict[str, str]:
        """Instance id -> cluster id, for every instance that is a node of
        a multi-node cluster (Phase 118). Such a node takes only work aimed
        at it by name: the pick above keeps an untargeted task off it, and
        the serving planner (POST /models/plan, /models/deploy) does not
        choose it for a caller who named no machine."""
        return self._multi_node(*self._cluster_members())

    @staticmethod
    def _member_launch(row: dict) -> dict:
        """A live_cluster_members row in the shape launch_gone reads."""
        return {"status": row.get("launch_status"),
                "lambda_instance_id": row.get("lambda_instance_id"),
                "terminated_at": row.get("terminated_at"),
                "resolved_at": row.get("resolved_at"),
                "create_unconfirmed_at": row.get("create_unconfirmed_at")}

    async def _reap(self, instance_id: str, kind: str, detail: str,
                    cluster_of: dict[str, str],
                    verdicts: dict[str, dict[str, tuple[str, str]]]) -> None:
        """Act on a destroy verdict for one instance: terminate it, or, for
        a cluster node, record the verdict for _judge_clusters. A cluster
        never loses one node to a verdict about that node alone."""
        cluster_id = cluster_of.get(instance_id)
        if cluster_id is None:
            await self._terminate_for(instance_id, kind, detail)
            return
        verdicts.setdefault(cluster_id, {})[instance_id] = (kind, detail)

    def _node_hold_reason(self, node: dict) -> str:
        """'n1 is serving' for a node that keeps its cluster up."""
        iid = node.get("lambda_instance_id")
        if not iid:
            # No machine yet: the create has not answered.
            state = node.get("launch_status") or "unknown"
        elif iid not in self.orchestrator.connections:
            # Checked before the stored verdict, which may be from before
            # the connection went away.
            state = (f"{node.get('launch_status') or 'unknown'} with no "
                     f"managed connection")
        else:
            seen = self._activity.get(iid)
            state = (seen or {}).get("state") or "not judged yet"
        return f"n{node.get('node_index')} is {state}"

    def _cluster_ceiling_blockers(self, live: list[dict], auto_owned,
                                  pinned_batch) -> list[str]:
        """Why a cluster past a ceiling may NOT go down yet, per node: the
        same three things that defer a single instance's ceiling, asked of
        every node, because the teardown takes every node.

        - not reachable, unless the node is KNOWN never to have answered
          SSH: its files cannot be rescued, and the single-instance ceiling
          never destroys what it cannot rescue. A node whose SSH never
          answered ran nothing and holds nothing; its machine may still
          exist and bill, so its launch is not gone and it is still a
          member. It used to count as "not reachable" here, and one such
          worker held a healthy head past the user's ceiling for good
          (review round five). "Known never to have answered" needs
          evidence (_ssh_never_answered); anything Manifold cannot tell is
          treated as reached, so the doubt always falls on the side of the
          node's files (review round seven). The row is read again here,
          not taken from the rows read when the pass began: a node that
          first answered while the pass waited has lost its mark since;
        - a batch job running on it (a fine-tune's 90%);
        - an auto-managed job owning it.
        """
        blockers = []
        for node in live:
            iid = node.get("lambda_instance_id")
            rank = node.get("node_index")
            launch = self.db.get_launch(node.get("launch_id")) or node
            never_connected = _ssh_never_answered(launch)
            conn = self.orchestrator.connections.get(iid) if iid else None
            if iid and not never_connected and (
                    conn is None or conn.state != ConnectionState.CONNECTED):
                blockers.append(f"n{rank} is not reachable, so its files "
                                f"cannot be saved")
            elif iid in pinned_batch:
                blockers.append(f"a batch job is running on n{rank}")
            elif iid in auto_owned:
                blockers.append(f"n{rank} is there for one job only")
        return blockers

    async def _judge_clusters(self, verdicts, cluster_of: dict[str, str],
                              cluster_nodes: dict[str, list], auto_owned,
                              pinned_batch, *, pass_started: float) -> None:
        """The cluster half of the idle sweep (Phase 118).

        CEILING: one node past max_lifetime/max_active takes the cluster
        down, through terminate_cluster(force=False), unless a node cannot
        be rescued or is running a batch job (then nothing goes down and
        the deferral is noted on the node that hit the ceiling).

        IDLE: the cluster goes down only when EVERY node whose machine may
        still be running reached the idle verdict in this same pass. One
        node serving, loading, busy, booting, pinned by a batch job, kept
        alive, unreachable or without a connection keeps all of them up,
        and the nodes that would have been idle say so. Those verdicts are
        read again just before the teardown (_idle_verdict_changed): the
        pass has awaited other boxes' rescues since they were reached.

        Never force, never one node: a cluster with a node gone is a
        cluster billing for nothing, and a node destroyed by force is data
        nobody chose to lose.
        """
        for cluster_id, judged in verdicts.items():
            try:
                nodes = cluster_nodes.get(cluster_id, [])
                live = [n for n in nodes
                        if not launch_gone(self._member_launch(n))]
                members = [iid for iid, cid in cluster_of.items()
                           if cid == cluster_id]
                over = {iid: detail for iid, (kind, detail) in judged.items()
                        if kind == "ceiling"}
                if over:
                    blockers = self._cluster_ceiling_blockers(
                        live, auto_owned, pinned_batch)
                    if blockers:
                        why = "; ".join(blockers)
                        for iid in over:
                            self._note_ceiling_deferred(
                                iid, f"its cluster {cluster_id} cannot go "
                                     f"down as one yet ({why})")
                        continue
                    for iid in over:
                        self._clear_ceiling_deferral(iid)
                    detail = "; ".join(f"{iid} {d}" for iid, d in over.items())
                    await self._terminate_cluster_for(
                        cluster_id, "ceiling", detail, members)
                    continue
                holding = [n for n in live
                           if judged.get(n.get("lambda_instance_id"),
                                         ("", ""))[0] != "idle"]
                changed = [] if holding else \
                    self._idle_verdict_changed(live, pass_started)
                if not holding and not changed:
                    detail = "; ".join(f"{iid} {d}"
                                       for iid, (_, d) in judged.items())
                    await self._terminate_cluster_for(
                        cluster_id, "idle", f"every node idle: {detail}",
                        members)
                    continue
                why = "; ".join(h.why for h in changed) if changed else \
                    ", ".join(self._node_hold_reason(n) for n in holding)
                held = {h.instance_id: h for h in changed}
                for iid in judged:
                    # busy is this node's OWN work, and the per-node checks
                    # found it idle: false, like keep_alive. Whatever keeps
                    # the cluster up is in the state and the reason.
                    state, busy = "cluster_active", False
                    hold = held.get(iid)
                    if hold is not None:
                        # Except a node the re-check just found no longer
                        # idle (busy, unreachable, kept alive or used
                        # since): it gets its own state and busy (review
                        # rounds five and six).
                        state, busy = hold.state, hold.busy
                        if state == "unreachable":
                            # And, like the per-node pass, its idle clock
                            # is dropped: time it could not be reached is
                            # not idle time, so after a reconnect it starts
                            # a fresh window (review round six).
                            self.last_activity.pop(iid, None)
                    self._note_activity(
                        iid, state, busy,
                        f"part of cluster {cluster_id}, which is only ever "
                        f"reaped as one unit, and {why}")
            except Exception:   # noqa: BLE001 - one cluster's failure must
                # not stop the others from being judged.
                logger.exception("idle check failed for cluster %s",
                                 cluster_id)

    def _idle_verdict_changed(self, live: list[dict],
                              pass_started: float) -> list[IdleHold]:
        """Every node that keeps a cluster whose every node was judged idle
        in this pass from going down after all; an empty list when nothing
        has changed.

        A box on its own is judged and terminated at its turn in the pass,
        with nothing awaited in between. A cluster is torn down only after
        the whole pass, and in the meantime the pass awaited the rescue of
        every ordinary box behind it and the teardown of every cluster
        judged before it (minutes, with a long rsync). A request to the
        head, a dropped SSH connection or a batch job started in that time
        was not seen, so the cluster was torn down mid-request, or a node
        it could no longer reach was destroyed with no rescue attempted
        (Phase 118 review, round three). So every hold of the per-node pass
        that can change while the pass waits is read again here, just
        before the teardown, in the order the per-node pass asks them:

        - no batch job is running on a node now (batch_running, busy
          true);
        - every node is still connected, or has never answered at all: the
          single-box path never destroys a box it cannot reach, because the
          rescue of an unreachable box reports nothing found and the destroy
          would go ahead (unreachable, busy null: nothing can be concluded
          about it);
        - no node was switched to keep-alive. set_keep_alive touches
          nothing, so the clock below cannot see it (review round four;
          keep_alive, busy false, as the per-node pass says);
        - no node's GPU shows work in its window. Telemetry samples arrive
          from their own loop and touch nothing either; this is the same
          question the per-node LAST GATE asks (review round four;
          gpu_busy, busy true);
        - no node was touched since the pass began (touch_activity stamps
          the clock; an idle verdict needs every node quiet for a whole
          window before the pass began). A request, a job starting, a
          detached command seen alive, a terminal and a file transfer all
          touch it. Which of them it was, and whether work is running
          there now, is not known here (the per-node pass would have to
          probe its endpoints), so its busy is null: "could not tell",
          never false.

        Each node found is returned with the state and busy above (its
        first hold, in that order), so the caller does not report it idle
        (review round five). Every node is read, not only up to the first
        hold: in multi-node serving one request touches the head and
        drives the GPUs of every node, and a node read no further would be
        reported idle beside its own 95% (review round six). Two holds are
        not read again because they cannot appear on a node judged idle: a
        launch never goes back to booting, and an auto-managed job owns
        only the launch it made itself. The next pass judges the cluster
        afresh either way."""
        batch = {t["instance_id"] for t in self.db.running_tasks()
                 if t.get("instance_id") and not self._is_server(t)}
        holds: list[IdleHold] = []
        for node in live:
            hold = self._node_idle_hold(node, batch, pass_started)
            if hold is not None:
                holds.append(hold)
        return holds

    def _node_idle_hold(self, node: dict, batch: set,
                        pass_started: float) -> IdleHold | None:
        """The first hold _idle_verdict_changed finds on one node, or None
        when that node is still idle."""
        iid = node.get("lambda_instance_id")
        rank = node.get("node_index")
        conn = self.orchestrator.connections.get(iid) if iid else None
        if iid in batch:
            return IdleHold(iid, "batch_running", True,
                            f"a batch job started on n{rank}")
        if self.never_answered_for(iid, self.db.find_launch_by_instance(iid)
                                    if iid else None) is not None \
                and not self.keep_alive_enabled(iid):
            return None
        if conn is None or conn.state != ConnectionState.CONNECTED:
            return IdleHold(iid, "unreachable", None,
                            f"n{rank} is no longer reachable, so its "
                            f"files cannot be saved")
        if self.keep_alive_enabled(iid):
            return IdleHold(iid, "keep_alive", False,
                            f"n{rank} was switched to keep-alive after "
                            f"it was judged idle")
        busy = self._telemetry_says_busy(iid, self._effective_timeout(iid))
        if busy is not None:
            return IdleHold(iid, "gpu_busy", True,
                            f"n{rank} shows GPU work: {busy}")
        touched = self.last_activity.get(iid)
        if touched is None:       # dropped since: cannot tell, so hold
            return IdleHold(iid, "cluster_active", None,
                            f"n{rank} has no activity record any more")
        if touched >= pass_started:
            return IdleHold(iid, "cluster_active", None,
                            f"n{rank} saw activity after it was judged idle")
        return None

    async def _terminate_cluster_for(self, cluster_id: str, kind: str,
                                     detail: str,
                                     members: list[str]) -> None:
        """The cluster twin of _terminate_for: the same single destructive
        call per verdict, force=False, the same blocked-retry backoff
        (keyed by the cluster), and the same bookkeeping for every node."""
        key = f"cluster:{cluster_id}"
        retry_at, last_delay = self._blocked_retry.get(key, (0.0, 0.0))
        if self._clock() < retry_at:
            return
        logger.info("cluster %s: %s termination requested (%s)",
                    cluster_id, kind, detail)
        self.db.note("backend", f"{kind}_termination",
                     f"cluster {cluster_id}: {detail}")
        try:
            res = await self.orchestrator.terminate_cluster(
                cluster_id, force=False, reason=f"{kind}: {detail}",
                withdraw_if_all_blocked=True)
        except Exception as exc:   # noqa: BLE001 - recorded, retried
            logger.exception("%s termination of cluster %s failed",
                             kind, cluster_id)
            res = {"terminated": False, "reports": [],
                   "error": f"{type(exc).__name__}: {exc}"}
        if res.get("terminated"):
            self._blocked_retry.pop(key, None)
        else:
            delay = min(self.BLOCKED_RETRY_MAX_SECONDS,
                        max(self.BLOCKED_RETRY_BASE_SECONDS, last_delay * 2))
            self._blocked_retry[key] = (self._clock() + delay, delay)
            left = [f"n{r.get('node_rank')} {r.get('outcome')}"
                    for r in res.get("reports", [])
                    if r.get("outcome") not in CLUSTER_NODE_GONE_OUTCOMES]
            self.db.note(
                "backend", f"{kind}_termination_blocked",
                f"cluster {cluster_id}: not every node could be taken down "
                f"({', '.join(left) or res.get('error') or 'unknown'}); "
                f"those nodes are left running and stay tracked")
        for iid in members:
            self.last_activity.pop(iid, None)
            self._activity.pop(iid, None)
            self._gpu_busy_noted.pop(iid, None)

    # -- the ceiling ---------------------------------------------------------------

    @staticmethod
    def _anchor_age_seconds(launch: dict | None, field: str) -> float | None:
        """Wall-clock seconds since the given timestamp column, or None.

        None (never an exception) when there is no row, no stamp, or an
        unparsable one: an unreadable anchor must be a no-op, not a crash
        and certainly not a termination.
        """
        stamp = (launch or {}).get(field)
        if not stamp:
            return None
        try:
            started = datetime.fromisoformat(str(stamp))
        except (TypeError, ValueError):
            return None
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - started).total_seconds()

    @classmethod
    def _launch_age_seconds(cls, launch: dict | None) -> float | None:
        """Wall-clock seconds since the provider ACCEPTED this launch."""
        return cls._anchor_age_seconds(launch, "launched_at")

    def _ceiling_breach(self, launch: dict | None) -> float | None:
        """Seconds this launch is PAST its max lifetime, or None.

        WALL clock, never self._clock(). _clock defaults to time.monotonic,
        and launched_at is a UTC ISO timestamp in SQLite: subtracting one
        from the other yields a number with no meaning whatsoever, and that
        number decides whether a paid instance is destroyed. Wall clock is
        also the only anchor that survives a backend restart, which is the
        entire reason the ceiling lives in the database.
        """
        if not launch:
            return None
        limit = launch.get("max_lifetime_seconds")
        if limit is None:
            return None                       # the default: no ceiling at all
        age = self._launch_age_seconds(launch)
        if age is None:
            return None
        over = age - float(limit)
        return over if over >= 0 else None

    def _active_breach(self, launch: dict | None) -> float | None:
        """Seconds this launch is PAST its max ACTIVE time, or None.

        Anchored at active_at - the moment the instance passed health checks
        - so boot, driver reboots and retries never come out of this budget.
        The bound on the part the user actually controls (Phase 97); the
        absolute max_lifetime ceiling remains the outer bound. A box that
        has not reached active yet has no active clock: None, never 0.
        """
        if not launch:
            return None
        limit = launch.get("max_active_seconds")
        if limit is None:
            return None
        age = self._anchor_age_seconds(launch, "active_at")
        if age is None:
            return None                       # not active yet: no clock
        over = age - float(limit)
        return over if over >= 0 else None

    def _auto_owned_active(self, auto_owned: set[str]) -> set[str]:
        """Auto-managed instances whose job is still doing something.

        Excludes 'terminating'. A blocked auto-managed teardown parks in that
        state and retries forever, so treating it as "the lifecycle has this
        covered" would make the ceiling unreachable in the one state where
        money burns without bound. v1 auto-manage is sequential: at most one
        job is in flight, which is the same assumption _auto_manage_once
        makes.
        """
        job = self.db.active_auto_managed_task()
        if job is None or job.get("lifecycle") != "terminating":
            return set(auto_owned)
        stuck = self._job_instance_id(job)
        return {i for i in auto_owned if i != stuck}

    def _defer_ceiling_to_auto_managed(self, instance_id: str,
                                       auto_owned: set[str]) -> None:
        """The ceiling fired on a box an auto-managed job owns.

        Either way we issue no terminate of our own — the job's lifecycle is
        the only thing allowed to tear its own instance down, and racing it
        double-rescues and double-destroys. What differs is how loud we are:
        a live job will finish and clean up, while one parked in 'terminating'
        is blocked on files nobody has saved and will sit there billing until
        a human acts.
        """
        if instance_id in self._auto_owned_active(auto_owned):
            self._note_ceiling_deferred(
                instance_id, "its own job is not done")
            return
        self._note_ceiling_deferred(
            instance_id, "files on it could not be saved")
        detail = ""
        job = self.db.active_auto_managed_task()
        if job is not None:
            detail = job.get("lifecycle_detail") or ""
        self._notify_ceiling_once(
            instance_id, "blocked-teardown",
            f"{self.db.machine_name(instance_id)} is past its time limit",
            (f"Its job is done, and the machine cannot be ended: "
             f"{detail or 'files on it could not be saved'}. "
             f"Save or delete those files from the machine's card, and it ends "
             f"by itself. Until then it costs money."))

    def _clear_ceiling_deferral(self, instance_id: str) -> None:
        """Forget any recorded deferral for this instance.

        Called on every pass where the ceiling is not deferring, which is what
        makes the card's ceiling_deferred_by honest the moment the blocking
        job finishes — and what re-arms the audit note if it comes back.
        """
        self._ceiling_deferred.pop(instance_id, None)
        self._ceiling_notes.pop(instance_id, None)

    def _note_ceiling_deferred(self, instance_id: str, why: str) -> None:
        """Record (once) that the ceiling fired and we did NOT terminate."""
        self._ceiling_deferred[instance_id] = why
        if self._ceiling_notes.get(instance_id) == why:
            return                      # already recorded; do not re-flood
        self._ceiling_notes[instance_id] = why
        self.db.note(
            "backend", "ceiling_deferred",
            f"{instance_id} is past its max lifetime but {why}; "
            f"not terminating")

    def never_answered_for(self, instance_id: str | None,
                            launch: dict | None) -> float | None:
        """How long Manifold has tried in vain to reach a machine that has
        never answered it. None for every other machine (Phase 270).

        Such a machine holds nothing: every job, file and terminal comes over
        that connection. So there is nothing to save, which is why a machine
        out of reach is otherwise left alone. Its launch has to say so
        (_ssh_never_answered), and a script that it was launched with could
        have written something, so one with a script does not count. As for
        the bell, its cloud has to list it as running: when no cloud answers,
        it is this computer that has no network."""
        since = self._out_of_reach.get(instance_id)
        running, _ = self.orchestrator.last_cloud_snapshot()
        if (since is None or not launch or launch.get("bootstrap")
                or launch["status"] in ("launching", "retrying", "booting")
                or not _ssh_never_answered(launch)
                or instance_id not in (running or ())):
            return None
        return self._clock() - since

    def _say_if_out_of_reach(self, instance_id: str, conn,
                             launch: dict | None) -> None:
        """Ring for a machine that runs and does not answer (Phase 263).

        Nothing ends it then, unless it has never answered, because its files
        could not be saved, and nobody was told: it billed until somebody
        happened to look. Said only while
        its cloud lists it as running. When the cloud does not answer either,
        it is this computer that has no network."""
        if conn.state == ConnectionState.CONNECTED:
            self._out_of_reach[instance_id] = None
            return
        if (launch or {}).get("status") == "booting":
            return                  # a boot has time limits of its own
        if launch is None and instance_id not in self._out_of_reach:
            return                  # not ours, and maybe with another SSH key
        now = self._clock()
        if instance_id in self.orchestrator.restarted:
            # It has ten minutes to come back, and then it is said again.
            self.orchestrator.restarted.discard(instance_id)
            self._told_out_of_reach.pop(instance_id, None)
            self._out_of_reach[instance_id] = now
        since = self._out_of_reach.get(instance_id)
        if since is None:
            since = self._out_of_reach[instance_id] = now
        told = self._told_out_of_reach.get(instance_id)
        running, _ = self.orchestrator.last_cloud_snapshot()
        if (now - since < OUT_OF_REACH_SECONDS
                or not self.awake.long_enough(OUT_OF_REACH_SECONDS)
                or instance_id not in (running or ())
                or (told is not None and now - told < OUT_OF_REACH_AGAIN_SECONDS)):
            return
        self._told_out_of_reach[instance_id] = now
        why = conn.last_error[:200] or "no answer"
        minutes = int((now - since) // 60)
        self.db.note("backend", "instance_unreachable",
                     f"{instance_id}: no SSH connection for {minutes} min ({why})")
        if self.notifier is None:
            return
        launch = launch or {}
        name = self.db.machine_name(instance_id)
        cents = launch.get("hourly_rate_cents")
        cost = f" and costs ${cents / 100:.2f} an hour" if cents else ""
        silent = self.never_answered_for(instance_id, launch)
        if silent is not None and not self.keep_alive_enabled(instance_id) \
                and instance_id not in self._idle_cluster_of:
            left = max(1, round((self._effective_timeout(instance_id) - silent) / 60))
            self.notifier.notify(
                "instance_unreachable", f"{name} has never answered",
                f"It runs{cost}, but Manifold has had no SSH connection to it "
                f"since it was started ({why}). Nothing was put on it, so Manifold "
                f"ends it in {left} minutes unless it answers. To keep it, press "
                f"Keep alive on its card.", ref=instance_id)
            return
        self.notifier.notify(
            "instance_unreachable", f"{name} cannot be reached",
            f"It runs{cost}, but Manifold has had no SSH connection to it for "
            f"{minutes} minutes ({why}). The idle timeout does not end it "
            f"meanwhile, because its files could not be saved. If it hangs, try "
            f"Restart on its card first: ending it deletes its files. Manifold "
            f"connects again by itself.", ref=instance_id)

    def _note_ceiling_unreachable(self, instance_id: str) -> None:
        """Past its ceiling and off SSH: state the limit, do not hide it."""
        self._ceiling_deferred[instance_id] = "instance unreachable"
        if self._ceiling_notes.get(instance_id) != "unreachable":
            self._ceiling_notes[instance_id] = "unreachable"
            self.db.note(
                "backend", "ceiling_unreachable",
                f"{instance_id} is past its max lifetime but is not "
                f"reachable over SSH; its files cannot be saved, so it was "
                f"NOT terminated")
        self._notify_ceiling_once(
            instance_id, "unreachable",
            f"{self.db.machine_name(instance_id)} is past its time limit and "
            f"unreachable",
            "Manifold only terminates a box it can reach and save the files "
            "off first, so this one is still billing. If it hangs, try "
            "Restart on its card: once it answers, it is saved and ended.")

    def _maybe_warn_ceiling(self, instance_id: str,
                            launch: dict | None) -> None:
        """One heads-up per instance, on a FIXED lead before the ceiling.

        Fixed, not a percentage: 90% of a 30-day ceiling is three days of
        nagging, and 90% of a 70-minute one is seven minutes of notice. A
        ceiling shorter than twice the lead gets no warning at all, because
        that warning would land at (or before) launch and mean nothing.
        """
        # Whichever ceiling lands sooner gets the warning (Phase 97 added
        # the active-anchored one). Same fixed lead, same "too short to
        # warn" rule, per bound.
        candidates = []
        limit = (launch or {}).get("max_lifetime_seconds")
        if limit is not None:
            age = self._launch_age_seconds(launch)
            if age is not None:
                candidates.append((float(limit), age, "its launch"))
        active_limit = (launch or {}).get("max_active_seconds")
        if active_limit is not None:
            active_age = self._anchor_age_seconds(launch, "active_at")
            if active_age is not None:
                candidates.append(
                    (float(active_limit), active_age, "when it was ready"))
        lead = self.settings.idle.ceiling_warning_seconds
        candidates = [(lim, a, start) for lim, a, start in candidates
                      if lead > 0 and lim >= 2 * lead]
        if not candidates:
            return
        limit, age, start = min(candidates, key=lambda c: c[0] - c[1])
        remaining = float(limit) - age
        if remaining > lead:
            return
        self._notify_ceiling_once(
            instance_id, "warning",
            f"{self.db.machine_name(instance_id)} reaches its time limit in "
            f"{remaining / 60:.0f} min",
            (f"It has had {age / 3600:.1f} of {limit / 3600:.1f} hours, counted "
             f"from {start}. Then Manifold ends it, if it can reach it and save "
             f"its files first."
             + (" If you still need it, raise the limit on its card."
                if start == "its launch" else "")))

    def _notify_ceiling_once(self, instance_id: str, key: str, title: str,
                             body: str) -> None:
        """One ceiling ping per (instance, kind of news). In memory: the idle
        loop runs every 15s and this is a bell, not a log."""
        if self.notifier is None:
            return
        if self._ceiling_pings.get(instance_id) == key:
            return
        self._ceiling_pings[instance_id] = key
        self.notifier.notify("instance_ceiling", title, body, ref=instance_id)

    # F7b: a blocked termination is retried by this loop forever, and every
    # retry re-runs the FULL rescue (a look, whole-scratch rsync,
    # per-file SSH downloads) against files that have not moved. At the 15s
    # idle poll that is four full rescues a minute, indefinitely. Back off
    # per instance instead: 15s -> 30s -> 60s -> ... -> 15 minutes.
    BLOCKED_RETRY_BASE_SECONDS = 15.0
    BLOCKED_RETRY_MAX_SECONDS = 900.0

    async def _terminate_for(self, instance_id: str, kind: str,
                             detail: str) -> None:
        """The single destructive call in this loop. `force=True` is the
        user's explicit "burn it" (CLAUDE.md); no unattended loop may issue
        it. If you are adding a `force` parameter here, you are adding an
        automatic destroy path — that needs its own phase and its own gate.

        force=False means terminate() rescues the instance's data first (sync
        to the persistent volume and/or download here, per the data-safety
        policy) and refuses only if something could NOT be saved. No
        sync-then-force dance lives here: that belonged to this loop back when
        terminate() did not rescue, and it meant every OTHER caller had to
        reimplement the same dance.

        `kind` names the verdict that sent us here ("idle", "ceiling"). It is
        the audit action's prefix and nothing more — it never reaches
        terminate() and never changes what is destroyed or how.
        """
        retry_at, last_delay = self._blocked_retry.get(instance_id, (0.0, 0.0))
        if self._clock() < retry_at:
            return                          # still backing off from a block
        logger.info("instance %s: %s termination requested (%s)",
                    instance_id, kind, detail)
        self.db.note("backend", f"{kind}_termination",
                     f"{instance_id} {detail}")
        try:
            await self.orchestrator.terminate(
                instance_id, force=False, reason=f"{kind}: {detail}")
            self._blocked_retry.pop(instance_id, None)
        except TurnedOff as exc:
            # Nothing runs there any more, which is what was wanted. Its files
            # are on its disk, and the Instances page names it.
            self.db.note("backend", f"{kind}_termination_blocked", str(exc))
        except TerminationBlocked as exc:
            # The rescue could not save everything. Leave the box up with the
            # data intact rather than destroying it; the orchestrator has
            # already pinged the user (once, until the file set changes).
            delay = min(self.BLOCKED_RETRY_MAX_SECONDS,
                        max(self.BLOCKED_RETRY_BASE_SECONDS, last_delay * 2))
            self._blocked_retry[instance_id] = (self._clock() + delay, delay)
            logger.warning(
                "%s termination of %s refused: %d file(s) unsaveable; "
                "retrying in %.0fs", kind, instance_id, len(exc.files), delay)
            self.db.note(
                "backend", f"{kind}_termination_blocked",
                f"{instance_id}: {counted(len(exc.files), 'file')} could not be "
                f"saved; instance left running",
            )
        # Both outcomes settle this instance's idle clock: on success the box
        # is gone (a stale clock would be reported for a dead instance); on a
        # block the countdown has already fired and re-arming it would hide
        # the fact that this box is over its limit and still billing.
        self.last_activity.pop(instance_id, None)
        # The stored verdict goes with it: a terminated box that still
        # answers "serving" would be a lie, and a blocked one is about to be
        # re-judged on the next pass anyway.
        self._activity.pop(instance_id, None)
        self._gpu_busy_noted.pop(instance_id, None)

    # -- auto-manage lifecycle loop -----------------------------------------------------

    async def _auto_manage_loop(self) -> None:
        """Drive auto-managed jobs through their whole instance lifecycle:

            waiting -> launching -> ready -> running -> syncing -> terminating -> done

        Sequential (v1): at most one auto-managed job holds the single-instance
        slot at a time; the next waits its turn. One that only waits, for a GPU
        or for its cloud, holds none, and is passed (Phase 276). Every guarded step routes
        through the SAME orchestrator functions the dashboard uses
        (request_launch, sync_ephemeral, terminate) — no guard is duplicated
        or bypassed. The loop is stateless across ticks (it reads the job's
        lifecycle from the DB each time), so a backend restart resumes wherever
        the job left off.
        """
        while True:
            await asyncio.sleep(self.settings.auto_manage.poll_seconds)
            try:
                await self._auto_manage_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("auto-manage loop iteration failed")

    async def _end_unwanted_machines(self) -> None:
        """A job was cancelled while nobody knew whether its cloud had started a
        machine. It had, so the machine is ended: it was for that job alone
        (Phase 306). It ran until the idle timeout.

        How it went is written on the job, and that settles it, also after a
        restart: a machine that was kept once may be in use by then."""
        for task_id, iid in self.db.found_for_cancelled_jobs(CANCELLED_BY_USER):
            try:
                await self.orchestrator.terminate(iid, force=False)
                went = "was ended"
            except (TerminationBlocked, TurnedOff) as exc:
                went = f"was kept: {exc}"
            except Exception as exc:    # noqa: BLE001 - at the next look again
                logger.warning("could not end %s, whose job was cancelled: %s",
                               iid, exc)
                continue
            said = f"its machine {iid} was found after that and {went}"
            self.db.set_task_lifecycle(task_id, "cancelled",
                                       detail=f"{CANCELLED_BY_USER}; {said}")
            self.db.record_audit("backend", "auto_manage_cancelled",
                                 f"job {task_id}: {said}")

    async def _auto_manage_once(self) -> None:
        await self._end_unwanted_machines()
        # One in-flight job at a time; only promote the next pending job when
        # the slot is free (the current one reached a terminal state).
        job = self.db.active_auto_managed_task()
        if job is None:
            await self._launch_for_the_next()
            return
        if job["id"] in self._cancelling:
            return
        lc = job["lifecycle"]
        if lc == "launching":
            self._auto_check_boot(job)
        elif lc in ("ready", "running"):
            # 'ready' normally just waits for the task loop to dispatch, but a
            # dispatch-time failure (image missing, bad parameters) finishes
            # the task WITHOUT ever reaching 'running' — the settled-check
            # must still advance to syncing/terminating or the box would sit
            # launched forever (the idle loop deliberately skips it).
            self._auto_check_run_done(job)
        elif lc == "syncing":
            await self._auto_sync(job)
        elif lc == "terminating":
            await self._auto_terminate(job)

    def _ready_auto_jobs(self):
        """The auto-managed jobs that a machine may be launched for, oldest first.

        Promotion LAUNCHES a GPU, so a child whose parent is still running
        must not be promoted - a box booted early bills for the whole wait.
        The child waits on its parent, not on the slot, so a younger
        independent job may take the slot meanwhile and nothing starves.
        Doomed jobs (a parent that can never succeed) settle as skipped here
        rather than clogging the pending scan. Each is read when its turn
        comes: a person may have cancelled it while a cloud was asked for the
        one before."""
        for listed in self.db.pending_auto_managed_tasks():
            job = self.db.get_task(listed["id"])
            if (job is None or job["lifecycle"] not in ("queued", "waiting")
                    or job["id"] in self._cancelling):
                continue
            met, blocked = self._dep_state(job)
            if blocked:
                self._skip_task(job, blocked)
            elif met:
                yield job

    async def _launch_for_the_next(self) -> None:
        """A launch for the first of them that can have one (Phase 276). A job
        that waited for a rare GPU used to keep every other one waiting."""
        silent: dict[str, str] = {}     # what clouds said that cannot be asked
        no_room: dict[tuple, str] = {}  # for which machines there is none now
        for job in self._ready_auto_jobs():
            cloud = self._job_provider(job)
            if cloud in silent:         # it can take half a minute to say nothing
                self._transition(job, "waiting", detail=silent[cloud],
                                 audit_action="auto_manage_waiting_cloud")
                continue
            alike = (cloud, job["gpu_type"], job["region"], job["filesystem"],
                     job.get("created_by"))
            if alike in no_room:
                self._transition(job, "waiting", detail=no_room[alike],
                                 audit_action="auto_manage_waiting")
                continue
            self._launching_for = job["id"]
            try:
                if await self._auto_launch(job):
                    return
            finally:
                self._launching_for = None
            said = (self.db.get_task(job["id"]) or {}).get("lifecycle_detail") or ""
            if job["id"] in self._cloud_silent_since:
                silent[cloud] = said
            elif said.startswith(NO_ROOM):
                no_room[alike] = said

    def _job_instance_id(self, job: dict,
                         launch_id: str | None = None) -> str | None:
        lid = launch_id or job.get("launch_id")
        if not lid:
            return None
        launch = self.db.get_launch(lid)
        return launch["lambda_instance_id"] if launch else None

    def _transition(self, job: dict, lifecycle: str, detail: str = "", *,
                    launch_id: str | None = None,
                    instance_id: str | None = None,
                    audit_action: str | None = None) -> None:
        """Move a job to a new lifecycle state and audit the change once.

        Every transition writes an audit row carrying the job id and (when the
        instance exists) the instance id, per the spec. Re-entering the same
        state (e.g. staying in 'waiting') does not re-audit."""
        changed = job.get("lifecycle") != lifecycle
        self.db.set_task_lifecycle(job["id"], lifecycle, detail=detail or None,
                                   launch_id=launch_id, stamp=changed)
        if changed:
            iid = instance_id or self._job_instance_id(job, launch_id)
            loc = f"job {job['id']}" + (f" instance {iid}" if iid else "")
            self.db.record_audit(
                "backend", audit_action or f"auto_manage_{lifecycle}",
                loc + (f": {detail}" if detail else ""))

    def _fail(self, job: dict, reason: str) -> None:
        task = self.queue.get(job["id"])
        if task and task["status"] == "queued":
            # Never dispatched (guard rejection or boot failure): close it out
            # so it leaves the active list with the reason attached.
            self._finish_task(job["id"], exit_code=-1, output_paths=[],
                                     error=reason)
        self._transition(job, "failed", detail=reason,
                         audit_action="auto_manage_failed")

    async def _provider_catalog(self, provider: str) -> dict:
        """{type name: CloudInstanceTypeSpec} for one cloud, through the
        provider registry - the same catalog the guarded launch path reads,
        so a capacity verdict and the launch it gates never disagree about
        which cloud they mean."""
        specs = await self.orchestrator.providers.get_provider(
            provider).list_instance_types()
        self.db.note_machine_types(provider, {s.name: s.description for s in specs})
        return {spec.name: spec for spec in specs}

    async def _capacity_status(self, gpu_type: str, region: str,
                               provider: str = "lambda") -> bool | None:
        """Does `provider`'s catalog report capacity for gpu_type in region
        right now?

        None means UNKNOWN (catalog unreachable, a type the catalog does
        not list, or a cloud whose catalog does not report capacity at
        all): callers fail open and let the launch path find out for real,
        so a flaky catalog can never park a job forever.

        Only a cloud that REPORTS capacity can answer False from its
        catalog (spec.capacity_in). GCP's catalog lists the zones a type is
        sold in, and reading "not in that list" as "no capacity" parked a
        GCP job forever, under a reason nobody had observed, whenever its
        region was not one of those zone strings. Such a job now goes to
        the guarded launch path, which either launches it or refuses with
        the real reason. A launch the cloud itself turned away for capacity
        still answers False here until the next catalog refresh
        (_capacity_denied): that one is evidence."""
        now = self._clock()
        if (provider not in self._capacity_types
                or now - self._capacity_checked_at.get(provider, 0.0)
                >= self.settings.watches.poll_seconds):
            try:
                self._capacity_types[provider] = \
                    await self._provider_catalog(provider)
                self._capacity_denied = {
                    d for d in self._capacity_denied if d[0] != provider}
            except Exception:
                self._capacity_types[provider] = None
            self._capacity_checked_at[provider] = now
        catalog = self._capacity_types.get(provider)
        if catalog is None:
            return None
        info = catalog.get(gpu_type)
        if info is None:
            return None
        if (provider, gpu_type, region) in self._capacity_denied:
            return False
        return info.capacity_in(region)

    @staticmethod
    def _job_provider(job: dict) -> str:
        """The cloud an auto-managed job was queued against. Frozen at
        submission (tasks.provider); NULL on rows older than Phase 114,
        which could only ever have meant Lambda."""
        return job.get("provider") or "lambda"

    def _park_for_capacity(self, job: dict, *, quiet: bool = False) -> None:
        """Hold the job in 'waiting' until its GPU has capacity again.

        This is the fire-and-forget promise: a job queued against a full
        region does not fail, it waits, and launches the moment the catalog
        shows capacity. Notified once (capacity_available kind, same toggle
        as capacity watches); re-parking after a lost launch race passes
        quiet=True."""
        first_park = not quiet and job["lifecycle"] != "waiting"
        what = (f"{self.db.gpu_words(job.get('provider'), job['gpu_type'])} is free "
                f"in {_places([job['region']])}")
        self._transition(
            job, "waiting", detail=f"no {what}; it launches as soon as one is",
            audit_action="auto_manage_waiting_capacity")
        if first_park and self.notifier is not None:
            self.notifier.notify(
                "capacity_available",
                f"A job waits for a GPU: {job['template']}",
                f"No {what}. As soon as one is, Manifold launches it, runs the "
                f"job and ends the machine.",
                ref=job["id"],
            )

    def _wait_for_cloud(self, job: dict, said: str, since: float | None) -> None:
        """Its cloud gives no answer, or refuses the key, which says nothing
        about the job (Phase 275). It used to fail for good, and five seconds
        later the job behind it did: a computer that wakes up has no network for
        a moment."""
        said = said.rstrip(".") + "."
        self._transition(
            job, "waiting", audit_action="auto_manage_waiting_cloud",
            detail=f"its cloud cannot be asked for a GPU right now: {said}")
        now = self._clock()
        since = self._cloud_silent_since[job["id"]] = now if since is None else since
        if (now - since >= CLOUD_SILENT_SECONDS and self.notifier is not None
                and self.awake.long_enough(CLOUD_SILENT_SECONDS)):
            self.notifier.notify_once(
                "capacity_available", "A job waits: its cloud cannot be asked",
                f"{_job(job)} wants a "
                f"{self.db.gpu_words(job.get('provider'), job['gpu_type'])}. {said} The "
                f"job starts by itself once that works again.", ref=f"{job['id']}:cloud")

    async def _auto_launch(self, job: dict) -> bool:
        """queued/waiting -> launching, through the guarded launch path. False:
        nothing came of it, and that says nothing about the job behind it."""
        silent_since = self._cloud_silent_since.pop(job["id"], None)
        # Image preflight FIRST: never boot (and bill) a GPU to discover at
        # docker-pull time that the template's image does not exist.
        template = self._template_for_task(job)
        if template is not None:
            image_error = await self._image_preflight(template, new_machine=True)
            if image_error is not None:
                self._fail(job, image_error)
                return False
        # Capacity pre-check: a full region parks the job instead of burning
        # launch attempts into a wall (the old behavior failed the job after
        # the retries ran out). Unknown fails open.
        provider = self._job_provider(job)
        # An agent session's limit was asked when it queued the job, and the
        # jobs before this one have cost money since (Phase 325).
        session = job.get("for_session")
        why = self.over_spend_limit(session) if session else None
        if why:
            self._fail(job, why)
            return False
        if await self._capacity_status(job["gpu_type"], job["region"],
                                       provider) is False:
            self._park_for_capacity(job)
            return False
        try:
            launch = await self.orchestrator.request_launch(
                instance_type=job["gpu_type"], region=job["region"],
                filesystem=job["filesystem"],
                # Named, never resolved from the account default at LAUNCH
                # time (Phase 102): the job's gpu_type, region and
                # filesystem belong to the cloud it was queued against, and
                # a default flipped since would send it to one where none of
                # them exist. Phase 114 records that cloud on the task at
                # submission instead of assuming Lambda, which is what lets
                # GCP jobs auto-manage at all.
                provider=provider,
                # The first word finds what a session spent.
                purpose=(f"harness:{session} " if session else "")
                + f"only for {_job(job)}",
                allow_fallback_types=not job.get("exact_type"),
                suits=lambda spec: own_machine.suits(
                    self.orchestrator, template, job["parameters"] or {}, spec, provider),
                # Chain attribution (Phase 79): the loop launches, but the
                # PERSON is whoever enqueued the job.
                created_by=job.get("created_by"))
        except LaunchRejected as exc:
            if exc.status_code == 503:
                self._wait_for_cloud(job, exc.detail, silent_since)
                return False
            if exc.reason_code == "concurrency":
                # The single slot is busy (a manual/external instance is up).
                # Wait and retry next tick; do NOT fail the job.
                self._transition(
                    job, "waiting",
                    detail=f"{NO_FREE_SLOT} ({exc.detail})",
                    audit_action="auto_manage_waiting")
                return True         # and none is free for the next one either
            if exc.room_later:
                self._transition(job, "waiting", detail=f"{NO_ROOM} ({exc.detail})",
                                 audit_action="auto_manage_waiting")
                return False
            # budget / validation / mode: can never admit -> fail with reason.
            self._fail(job, exc.detail)
            return False
        except Exception as exc:    # noqa: BLE001 - nothing was admitted
            if silent_since is None:
                logger.warning("job %s: its launch could not be asked for",
                               job["id"], exc_info=True)
            self._wait_for_cloud(job, _what_it_said(exc), silent_since)
            return False
        self._transition(job, "launching", launch_id=launch["id"],
                         detail=f"launching {self.db.gpu_words(provider, job['gpu_type'])} "
                                f"in {_places([job['region']])}")
        return True

    def _auto_check_boot(self, job: dict) -> None:
        """launching -> ready once the launch is active and connected."""
        launch = self.db.get_launch(job["launch_id"]) if job["launch_id"] else None
        if launch is None:
            self._fail(job, "launch record missing")
            return
        if self._may_go_on(launch):
            self._transition(job, "launching", detail=(
                "the cloud did not say whether it started a machine; Manifold "
                "looks for it"))
            return
        if launch["status"] == "failed":
            error = launch["error"] or "launch failed"
            if "No capacity" in error:
                # The pre-check's snapshot said yes but the launch lost the
                # race (the catalog lags reality). Deny this pair until the
                # next snapshot refresh and park again - capacity scarcity
                # is a reason to wait, never a reason to fail the job.
                self._capacity_denied.add(
                    (self._job_provider(job), job["gpu_type"], job["region"]))
                self._park_for_capacity(job, quiet=True)
                return
            why = nothing_came_of(launch)
            if why and launch["create_unconfirmed_at"]:
                # A request that its cloud can never answer ends somewhere.
                self._lost_answers[job["id"]] += 1
                if self._lost_answers[job["id"]] >= LOST_ANSWERS:
                    why = None
            if why:
                self._transition(job, "waiting", audit_action="auto_manage_waiting",
                                 detail=f"{why}; a GPU is asked for again")
                return
            if launch["lambda_instance_id"] and not launch["terminated_at"]:
                self._fail_and_end_its_machine(job, launch, error)
                return
            self._fail(job, error)
            return
        if launch["status"] == "active":
            iid = launch["lambda_instance_id"]
            conn = self.orchestrator.connections.get(iid) if iid else None
            if iid and conn and conn.state == ConnectionState.CONNECTED:
                self._transition(job, "ready", instance_id=iid,
                                 detail="the machine is connected, the job is next")
        elif launch["status"] == "terminated":
            # Its machine was ended while it started. Whether for good is
            # decided where every queued job is (_settle_without_machine);
            # until Phase 246 nobody did, and every later job of this kind
            # waited behind this one for ever.
            task = self.queue.get(job["id"])
            if not launch["lambda_instance_id"]:
                self._fail(job, "its launch was stopped before a machine was started")
            elif task and task["status"] != "queued":
                self._fail(job, task["error"] or "its instance was terminated")
        # else still booting/retrying: wait for the next tick

    def _fail_and_end_its_machine(self, job: dict, launch: dict,
                                  error: str) -> None:
        """The machine was started and did not get ready in time. It was
        rented for this job alone, and nothing ran there, so it is ended as
        after a run (Phase 268). It used to be left to whoever read the error,
        and one that never answers over SSH is ended by nothing else."""
        # The launch says who has to end the machine, which is over here.
        error = why_not_ready(error)
        iid = launch["lambda_instance_id"]
        task = self.queue.get(job["id"])
        if task and task["status"] == "queued":
            self._finish_task(job["id"], exit_code=-1, output_paths=[],
                              error=f"{error}. Manifold ends that machine")
        self._transition(job, "terminating", instance_id=iid,
                         detail=f"{error}; ending the machine",
                         audit_action="auto_manage_failed")

    def _auto_check_run_done(self, job: dict) -> None:
        """running -> syncing once the dispatched task settles."""
        task = self.queue.get(job["id"])
        if task and task["status"] in ("succeeded", "failed", "skipped"):
            self._transition(
                job, "syncing", instance_id=self._job_instance_id(job),
                detail=f"job {task['status']}, its files are being saved")

    async def _auto_sync(self, job: dict) -> None:
        """syncing -> terminating. Always sync ephemeral scratch first."""
        iid = self._job_instance_id(job)
        if self.results.goes_on(job):
            said = "what it wrote is being copied to this computer"
            if job["lifecycle_detail"] != said:
                self.db.set_task_lifecycle(job["id"], "syncing", detail=said, stamp=False)
            return
        self.db.record_task_event(job["id"], "synced", instance_id=iid, detail="Syncing outputs")
        said = "its files are saved, the machine is being ended"
        if iid:
            try:
                await self.orchestrator.sync_ephemeral(iid)
            except LaunchRejected as exc:
                said = ("its files could not be copied; the machine is ended only "
                        "if none would be lost")
                # Sync could not run (no connection, rsync error). Record it and
                # still attempt the guarded terminate; the safety hook blocks
                # below if data is genuinely at risk.
                self.db.record_audit(
                    "backend", "auto_manage_sync_failed",
                    f"job {job['id']} instance {iid}: {exc.detail}")
        self._transition(job, "terminating", instance_id=iid,
                         detail=said)

    async def _auto_terminate(self, job: dict) -> None:
        """terminating -> done, via the guarded terminate. Never force."""
        iid = self._job_instance_id(job)
        launch = self.db.get_launch(job["launch_id"]) if job["launch_id"] else None
        if not iid or (launch and launch["status"] == "terminated"):
            # Already gone (user resolved a block, or reconcile closed it).
            self._transition(job, "done", instance_id=iid,
                             detail="the machine has ended")
            return
        try:
            await self.orchestrator.terminate(iid, force=False)
            self._transition(job, "done", instance_id=iid, detail=(
                "the machine was ended; it had not become ready"
                if launch and not launch["active_at"]
                else "files saved, machine ended"))
        except TurnedOff:
            self._transition(job, "done", instance_id=iid,
                             detail="the machine was turned off; its disk "
                                    "is kept until it is deleted")
        except TerminationBlocked as exc:
            # The rescue could not save every file, and the data-safety policy
            # says data beats billing. Do NOT force. Surface it exactly like
            # the manual flow and leave the box up for review; the loop keeps
            # retrying force=False, so the moment the user resolves the files
            # (or terminates manually) the job completes on its own.
            msg = (f"termination blocked: {counted(len(exc.files), 'file')} could not "
                   f"be saved; instance {iid} left running for review")
            if job.get("lifecycle_detail") != msg:
                self.db.set_task_lifecycle(job["id"], "terminating",
                                           detail=msg, stamp=False)
                self.db.record_audit(
                    "backend", "auto_manage_terminate_blocked",
                    f"job {job['id']} instance {iid}: {msg}")

    def why_not_removed(self, task: dict) -> str | None:
        """What still goes on for a job that is not running. Its row is what
        leads to that, so it may not be removed yet (Phase 249). None: nothing."""
        task_id = task["id"]
        instead = f"Cancel it instead (POST /tasks/{task_id}/cancel)"
        if self._launching_for == task_id or task_id in self._cancelling or (
                self.db.owns_a_machine(task)):
            if task["status"] == "queued":
                return f"Manifold is starting a machine for it. {instead}"
            return "its machine is not ended yet. Remove it after that"
        if task["status"] != "queued":
            return ("what it wrote is being copied to this computer. Remove it after that"
                    if self.results.goes_on(task) else None)
        start = self._dispatching.get(task_id)
        if start is not None and not start.done():
            return f"it is just being started. {instead}"
        if self._live_launch_for(task) is not None:
            return f"a machine was launched for it, and that goes on. {instead}"
        return None

    def _stop_start(self, task_id: str) -> None:
        """A task picked on an earlier tick is still 'queued' while its
        pre-start checks run. Its dispatch is stopped too, so it cannot go on
        to start a container after a cancel (Phase 118: a cancelled cluster
        group member would otherwise still start)."""
        start = self._dispatching.get(task_id)
        if start is not None and not start.done():
            start.cancel()

    def _live_launch_for(self, task: dict) -> dict | None:
        """The launch that a deploy started for this job, while it goes on."""
        launch = self.db.get_launch(task.get("target_launch_id") or "")
        return launch if launch and launch["status"] in LIVE_LAUNCH_STATUSES else None

    async def cancel_task(self, task_id: str, *, caller: str | None = None,
                          confirm_owner: str = "", why: str = "") -> dict:
        """Cancel any job, in any pre-terminal state. One that somebody else
        started only for a `caller` who names them, as with a machine
        (Orchestrator.terminate; Phase 252).

        Field gap: the old endpoint only cancelled auto-managed jobs, so a
        vllm-serve started from the Jobs page could not be stopped through
        Manifold at all (the distill guide's own serve-then-train flow needs
        exactly that). Routing:

        - auto-managed and not yet running -> cancel_auto_managed (tears
          down any box its lifecycle already launched, guarded);
        - queued -> finished as cancelled, nothing ever ran;
        - running -> stop the container on the instance; the normal
          completion funnel then settles it, labeled "cancelled by user".
          An auto-managed job's lifecycle sees the settle and proceeds to
          sync + terminate on its own.
        """
        task = self.queue.get(task_id)
        if task is None:
            raise LaunchRejected(404, f"task {task_id} not found")
        actor, owner = caller or "backend", task.get("created_by") or ""
        if caller is not None and owner and owner != caller and confirm_owner != owner:
            self.db.record_audit(
                caller, "task_cancel_refused",
                f"{task_id}: started by {owner}, not {caller}; refused (pass "
                f"confirm_owner to override)")
            raise TerminationRefused(task_id, owner, task["template"], caller,
                                     kind="Job")
        if task["auto_manage"] and task["status"] != "running":
            return await self.cancel_auto_managed(task_id, actor=actor)
        if task["status"] == "queued":
            self._stop_start(task_id)
            self._finish_task(task_id, exit_code=-1, output_paths=[],
                              error="cancelled by user", notify=False)
            self.db.record_audit(actor, "task_cancelled",
                                 f"{task_id}: cancelled while queued")
            launch = self._live_launch_for(task)
            if launch is None:
                return {"cancelled": task_id}
            # A deploy launched a machine for this job, and that goes on. It is
            # said and not ended here: other work may have been sent there.
            return {"cancelled": task_id, "launch": {
                "id": launch["id"], "status": launch["status"],
                "instance_id": launch["lambda_instance_id"]}}
        if task["status"] != "running":
            raise LaunchRejected(409, f"job is already {task['status']}")

        instance_id = task.get("instance_id") or ""
        conn = self.orchestrator.connections.get(instance_id)
        if conn is None or conn.state != ConnectionState.CONNECTED:
            raise LaunchRejected(
                409, f"Manifold has no connection to "
                     f"{self.db.machine_name(instance_id)}, so it cannot stop the "
                     f"job. If the machine is gone, the job ends by itself")
        # Label FIRST so however the stop lands (rm -f, or the client dying
        # mid-pull), the completion funnel records a cancel, not a crash.
        self._cancel_requested.add(task_id)
        try:
            # What it stops and why it ends the job's stream: see
            # stop_task_command and wrap_remote_command.
            await conn.run(stop_task_command(task_id))
        except Exception as exc:
            self._cancel_requested.discard(task_id)
            raise LaunchRejected(
                502, f"could not stop the container on {instance_id}: {exc}")
        self.queue.append_log(task_id, f"[manifold] {why or 'stop requested by user'}")
        self.db.record_audit(
            actor, "task_cancelled",
            f"{task_id} on {instance_id}: container stopped"
            + (f": {why}" if why else " by user"))
        return {"cancelled": task_id}

    async def cancel_auto_managed(self, task_id: str, *,
                                  actor: str = "backend") -> dict:
        """Cancel an auto-managed job that has not started running.

        Allowed while queued/waiting/launching/ready. If a box was already
        launched, tear it down through the guarded path (nothing ran, so the
        hook passes; if it somehow blocks, surface rather than force). Running
        or tearing-down jobs are left to finish."""
        while self._launching_for == task_id:
            # In a moment the job either has a launch, which can be stopped, or
            # none. Cancelled before that, it was given one all the same.
            await asyncio.sleep(0.1)
        task = self.queue.get(task_id)
        if task is None:
            raise LaunchRejected(404, f"task {task_id} not found")
        if not task["auto_manage"]:
            raise LaunchRejected(400, f"job {task_id} has no machine of its own")
        lc = task["lifecycle"]
        if lc in ("done", "failed", "cancelled", "skipped"):
            raise LaunchRejected(409, f"job is already {lc}")
        if lc in ("running", "syncing", "terminating"):
            raise LaunchRejected(
                409, f"cannot cancel a job that is {lc}; let it finish or "
                f"terminate the instance from the instance card")
        if task_id in self._cancelling:
            raise LaunchRejected(409, "the job is being cancelled already")
        self._cancelling.add(task_id)
        try:
            if task["status"] == "queued":
                self._stop_start(task_id)
            # No machine yet: stop asking for one. Left alone, the launch went
            # on, and its machine came up for nobody (Phase 246).
            iid = self._job_instance_id(task) or (
                await self.orchestrator.stop_launch(task["launch_id"])
                if task.get("launch_id") else None)
            if iid:
                try:
                    await self.orchestrator.terminate(iid, force=False)
                except TurnedOff:
                    pass            # it does not run, and its disk is kept
                except TerminationBlocked as exc:
                    raise LaunchRejected(
                        409, f"{self.db.machine_name(iid)} has "
                        f"{counted(len(exc.files), 'file')} not saved: save what is there, or end the "
                        f"machine yourself, before cancelling")
            self.db.set_task_lifecycle(task_id, "cancelled",
                                       detail=CANCELLED_BY_USER)
            # Asked again: a job that was just starting settled meanwhile.
            if (self.queue.get(task_id) or {}).get("status") == "queued":
                # notify=False: the user is standing right there having just
                # clicked Cancel. Pinging them about it would be noise.
                self._finish_task(task_id, exit_code=-1, output_paths=[],
                                  error="cancelled by user", notify=False)
        finally:
            self._cancelling.discard(task_id)
        self.db.record_audit(
            actor, "auto_manage_cancelled",
            f"job {task_id}" + (f" instance {iid}" if iid else "")
            + ": cancelled by user")
        return {"cancelled": task_id}

    def _maybe_prune_telemetry(self) -> None:
        """Hourly: drop samples older than telemetry.retain_days.

        The table grows forever otherwise, and since Phase 96 it has a
        reader on the hottest route (latest_telemetry on every /instances
        poll). 30-day default so no live launch can outlive its telemetry
        (the ceiling max is 30 days, and idle-spend accounting reads
        samples across a launch's whole window). 0 disables. One audit row
        per prune that deleted anything - never one per pass, and NEVER
        audit_log itself: that is the forensic record.
        """
        retain = getattr(self.settings.telemetry, "retain_days", 0)
        if not retain:
            return
        now = self._clock()
        if now - self._last_prune < 3600.0:
            return
        self._last_prune = now
        try:
            from datetime import datetime, timedelta, timezone
            cutoff = (datetime.now(timezone.utc)
                      - timedelta(days=float(retain))).isoformat(
                          timespec="seconds")
            deleted = self.db.prune_telemetry(cutoff)
            if deleted:
                self.db.record_audit(
                    "backend", "telemetry_pruned",
                    f"{counted(deleted, 'sample')} older than {retain:.0f}d removed")
        except Exception:   # noqa: BLE001 - retention must never break
            # sampling; try again next hour.
            logger.exception("telemetry prune failed")

    # -- telemetry sampling loop -------------------------------------------------------

    async def _telemetry_loop(self) -> None:
        """Record one GPU telemetry sample per connected instance on a slow
        cadence, so a post-run utilization verdict and right-size hint can be
        computed from real data. Best-effort and fully off the launch path:
        a probe failure just skips that tick."""
        while True:
            await asyncio.sleep(self.settings.telemetry.sample_seconds)
            try:
                await self._sample_telemetry_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("telemetry loop iteration failed")
            try:
                self._check_budget_once()
            except Exception:
                logger.exception("budget check failed")

    def _check_budget_once(self) -> None:
        """Ping when month-to-date crosses a share of the monthly budget.

        Rides the telemetry cadence rather than a loop of its own: a budget
        is a slow number and this is a whole-table read. It runs here, not
        lazily inside GET /spend/summary, because a user with no dashboard
        open is exactly the one who needs telling.

        Advisory only. This never refuses a launch - see GuardrailPrefs for
        why a lower-bound number must not gate spend.
        """
        if self.prefs is None or self.notifier is None:
            return
        budget = self.prefs.get().guardrails.monthly_budget_usd
        if budget <= 0:
            return                              # no wallet set: nothing to cross

        from . import spend
        now = utcnow()
        # The month of this computer's clock, as on the Spend page (Phase 635).
        here = datetime.fromisoformat(now).astimezone()
        summary = spend.summarize(
            self.db.list_launches(), now_iso=now,
            tz_offset_minutes=round(here.utcoffset().total_seconds() / 60),
            monthly_budget_usd=budget,
        )
        status = summary["budget"]
        used = (status["used_pct"] or 0.0) / 100.0
        crossed = [t for t in spend.BUDGET_THRESHOLDS if used >= t]
        if not crossed:
            return
        highest = max(crossed)

        spent = status["month_to_date_usd"]
        if highest >= 1.0:
            title = f"Monthly budget spent: ${spent:.2f} of ${budget:.2f}"
        else:
            title = (f"{int(highest * 100)}% of the monthly budget: "
                     f"${spent:.2f} of ${budget:.2f}")
        body = ("Manifold does not block launches on this figure, and it "
                "only counts instances Manifold started.")
        if status["exhausted_on"]:
            day = datetime.fromisoformat(status["exhausted_on"]).astimezone()
            body = f"At the current burn it runs out on {day:%Y-%m-%d}. " + body
        # Once for each share of this budget in this month. It was remembered in
        # memory, so it was said again after every start of the app.
        self.notifier.notify_once(
            "budget_threshold", title, body,
            ref=f"budget:{here:%Y-%m}:{highest:g}:{budget:g}")

    @staticmethod
    def _reported(gpus: list[dict], key: str) -> list[float]:
        """Every GPU's value for `key`, skipping the ones that did not
        report it.

        ABSENT IS NOT ZERO, and that is why this exists rather than an inline
        `.get(key, 0)`. Some drivers do not know a reading; defaulting that
        to 0 would record "the GPUs were doing nothing" for a box we know
        nothing about, and idle-spend accounting would then bill its
        whole lifetime as idle. An empty list becomes a NULL column, which
        every reader treats as "not measured".
        """
        out = []
        for gpu in gpus:
            raw = gpu.get(key)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                continue
            # A reading that is not a number was not measured.
            if math.isfinite(value):
                out.append(value)
        return out

    async def _sample_telemetry_once(self) -> None:
        self._maybe_prune_telemetry()
        for instance_id, conn in list(self.orchestrator.connections.items()):
            # The provisioning gate (Phase 110) goes first: it is what turns
            # a still-'booting' launch into an active one, and the bootstrap
            # sweep below only fires on an active launch. Same shape and the
            # same reason - three paths open a connection and none of them
            # is a moment at which readiness could be decided, so this asks
            # the row and the box on every tick instead.
            #
            # BEFORE the connected check, unlike everything below it: a box
            # that answered SSH once and then dropped has a launch whose
            # provisioning budget is running, and skipping it here is what
            # let such a row sit in 'booting' forever while the supervisor
            # reconnected and the instance billed. The gate reads the row,
            # so it can age that launch out with no session at all.
            try:
                await self.orchestrator.sweep_provisioning(instance_id, conn)
            except Exception:   # noqa: BLE001 - a gate that could not run
                # must never break telemetry. The launch stays 'booting',
                # which is the truth, and the next tick asks again.
                logger.exception("provisioning sweep failed for %s",
                                 instance_id)
            if conn.state != ConnectionState.CONNECTED:
                continue
            # The volume mount-heal (Phase 112), between the two: the gate
            # above only looks at 'booting' rows, and orphan repair mints
            # ACTIVE rows that never passed it. Runs the mount half only -
            # never mkfs - and no-ops on every box that is not a GCP launch
            # carrying a volume, which is almost all of them.
            try:
                await self.orchestrator.sweep_volume_mount(instance_id, conn)
            except Exception:   # noqa: BLE001 - a heal that could not run
                # must never break telemetry. An unmounted volume is not
                # silent damage: every writer refuses at the mount guard.
                logger.exception("volume mount sweep failed for %s",
                                 instance_id)
            # The launch bootstrap (Phase 104), before the probe rather
            # than after it, so a script started on this tick is confirmed
            # alive on this tick and protects its box immediately. Nothing
            # fires at the active transition; this reconciles instead, and
            # the detached row it creates is what stops it firing twice.
            try:
                await self._sweep_bootstrap(instance_id, conn)
            except Exception:   # noqa: BLE001 - a bootstrap that could not
                # start must never break telemetry: the box keeps sampling,
                # and the next tick tries again under the same handle, which
                # the box starts once (boot.handle_for).
                logger.exception("bootstrap sweep failed for %s", instance_id)
            # Detached commands first (Phase 95): work started through
            # Manifold asserts its own liveness. One probe covers every
            # open handle on the box; a live pid is evidence of work, and
            # evidence - not an agent's memory of having started something -
            # is what keeps the idle sweep's hands off a busy box.
            try:
                await self._probe_detached(instance_id, conn)
            except Exception:   # noqa: BLE001 - a probe failure must never
                # break telemetry sampling; the sweep just sees stale (i.e.
                # no) confirmation and judges by its other signals.
                logger.exception("detached probe failed for %s", instance_id)
            gpus = None
            sidecar = self.orchestrator.sidecar_for(instance_id)
            if sidecar is not None:
                try:
                    metrics = await sidecar.metrics()
                    gpus = (metrics.get("gpus")
                            if metrics.get("available") else None)
                    if metrics.get("active_ide_processes"):
                        self.touch_activity(instance_id)
                    await self._look_for_cpu_work(instance_id, sidecar)
                    await self._look_at_the_disks(instance_id, sidecar)
                except Exception:
                    gpus = None   # no answer
            if not gpus:
                # nvidia-smi alone, should the program give no answer.
                payload = await self.orchestrator.gpu_metrics_via_ssh(
                    instance_id)
                gpus = (payload or {}).get("gpus")
            if not gpus:
                continue

            # ONE ROW PER BOX, NOT PER CARD. This used to record gpus[0] and
            # nothing else, which made peak VRAM a GPU-0 figure on a
            # multi-GPU instance - so a run that filled GPU 3 looked like it
            # had room to spare, and the right-size hint could tell you to
            # downsize into an OOM. MAX across the cards is the OOM-relevant
            # number and tightens the hint, which is the safe direction.
            used = self._reported(gpus, "vram_used_mib")
            total = self._reported(gpus, "vram_total_mib")
            util = self._reported(gpus, "utilization_pct")
            self.db.record_telemetry_sample(
                instance_id,
                gpu_name=gpus[0].get("name", ""),
                vram_used_mib=int(max(used)) if used else None,
                vram_total_mib=int(max(total)) if total else None,
                util_pct=int(max(util)) if util else None,
                # The mean is what idle-spend accounting reads: with the max,
                # one busy GPU out of eight would hide seven idle ones and
                # idle spend would be under-reported. See spend.idle_spend.
                util_pct_mean=(sum(util) / len(util)) if util else None,
                gpu_count=len(gpus),
            )
            self._maybe_notify_idle(instance_id)
        # After every box's provisioning gate has had its say this tick, so
        # a node promoted just now is seen as active in the same tick.
        await self._sweep_clusters()

    async def _sweep_clusters(self) -> None:
        """The cluster reconciler (Phase 118), on the telemetry tick like
        the provisioning and bootstrap sweeps: for every cluster still
        open, derive its status from its nodes' launch rows and write it
        (Orchestrator.sweep_cluster, serialized per cluster). Anchored in
        the database, so a restart loses nothing. It never terminates
        anything: a node that failed to boot or provision makes its
        cluster degraded, with the reason, and teardown stays a decision
        for a person or the idle sweep's guarded path."""
        try:
            cluster_ids = self.db.live_cluster_ids()
        except Exception:   # noqa: BLE001 - telemetry must keep running
            logger.exception("could not list clusters for the sweep")
            return
        for cluster_id in cluster_ids:
            try:
                await self.orchestrator.sweep_cluster(cluster_id)
            except Exception:   # noqa: BLE001 - one cluster, not the rest
                logger.exception("cluster sweep failed for %s", cluster_id)

    def _maybe_notify_idle(self, instance_id: str) -> None:
        """Ping ONCE when an instance has been idle long enough to matter, in
        money. Never raises, and never terminates anything.

        This is the point of idle-spend accounting: an instance nobody
        noticed is exactly the one still billing. It reports and stops there
        - the phase rule is that GPU utilization may report but must never
        gate a destructive decision, so this raises a notification and leaves
        the decision with the person reading it.

        Deduped on (kind, ref) in the notifications table rather than in
        memory, so neither the next telemetry tick nor a backend restart can
        re-ping a condition you have already seen.
        """
        if self.notifier is None:
            return
        # Imported here rather than at module scope: this is the only use of
        # the accounting module in the dispatcher, and a report-only helper
        # has no business appearing among the dispatch path's dependencies.
        from . import spend
        try:
            # notify_once() would catch this anyway; checking first is what
            # keeps an already-pinged instance from re-loading its whole
            # sample window on every tick for the rest of its life.
            if self.db.notification_exists("instance_idle",
                                           f"idle:{instance_id}"):
                return
            policy = self.settings.idle_spend
            launch = self.db.find_launch_by_instance(instance_id)
            if launch is None:
                return
            now = utcnow()
            window = spend.idle_window(launch, now_iso=now)
            if window is None:
                return
            report = spend.idle_spend(
                launch,
                self.db.telemetry_samples_between(
                    instance_id, window["start_iso"], window["end_iso"]),
                now_iso=now, util_pct=policy.util_pct,
                sample_interval_seconds=self.settings.telemetry.sample_seconds,
                min_window_seconds=policy.min_window_seconds,
            )
            idle_seconds, idle_usd = report["idle_seconds"], report["idle_usd"]
            # BOTH gates, and an unknown cost fails them: "idle for a while,
            # value unknown" is not worth interrupting someone for, and the
            # message would have no number in it.
            if idle_seconds is None or idle_usd is None:
                return
            if (idle_seconds < policy.notify_after_seconds
                    or idle_usd < policy.notify_usd):
                return
            # Two machines of one type are told apart by their names. And the
            # minutes are added up since the launch: they need not be in a row.
            minutes = round(idle_seconds / 60)
            self.notifier.notify_once(
                "instance_idle",
                f"{self.db.machine_name(instance_id)} has been idle for {minutes} "
                f"minutes in all",
                f"Of the time since its launch its GPUs did next to nothing for "
                f"{minutes} minutes ({policy.util_pct:g}% in use or less), and that cost "
                f"${idle_usd:.2f}. A model that waits for requests can look like "
                f"this. Otherwise give the machine work, or end it.",
                ref=f"idle:{instance_id}",
            )
        except Exception:   # noqa: BLE001 - reporting must never break sampling
            logger.exception("idle-spend notification check failed for %s",
                             instance_id)

    # -- adoption sweep ----------------------------------------------------------------

    async def _adopt_loop(self) -> None:
        # An instance launched outside Manifold (Lambda console, raw API
        # script) used to get a managed connection only at backend startup,
        # leaving Files/chat/jobs dead for it until a restart. This sweep
        # connects to any active-but-untracked instance within a poll
        # interval. adopt_running_instances skips ids it already tracks,
        # so the steady-state cost is one list_instances call per tick.
        while True:
            await asyncio.sleep(self.settings.launch.adopt_poll_seconds)
            try:
                await self._adopt_tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("adoption sweep iteration failed")

    async def _adopt_tick(self) -> None:
        """One sweep: reconcile first, then adopt.

        Phase 101: instances_with_state() is ALSO the reconcile point -
        it closes the launch rows of externally-terminated instances and
        reaps their SSH supervisors. Until now it ran only when an authed
        client polled /instances, so with no dashboard open and no agent
        looking, a box terminated out-of-band left its row open and its
        supervisor reconnect-looping indefinitely (observed 2026-08-18:
        a row went unreconciled for as long as nobody polled). Riding the
        existing adoption tick fixes that without a new poller - the
        phase-93 lesson - and the client's list cache makes the paired
        calls one network request.

        Reconcile BEFORE adopt: close what is gone before connecting what
        is new, so a recycled IP is forgotten before anything dials it.
        """
        await self.orchestrator.instances_with_state()
        await self.orchestrator.adopt_running_instances(startup=False)
        self._protect_external_instances()

    # -- capacity watch loop ----------------------------------------------------------

    async def _watch_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.watches.poll_seconds)
            try:
                await self._check_watches()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("watch loop iteration failed")

    def _mark_watch_unanswerable(self, watch: dict, provider: str) -> None:
        """Move a watch its cloud's catalog cannot answer out of
        'watching' and into its own state, 'unanswerable', and say why.

        A watch used to match as soon as its region appeared in the
        catalog's list. On a cloud that lists where a type is sold (GCP),
        that is every poll: the watch reported "available" at once, wrote a
        capacity_available audit row for a reading nobody had made, and
        with auto-launch on it spent on that and stopped watching.

        Leaving it 'watching' was the opposite untruth: a row that read as
        a live watch on every GET /watches while the checker had already
        decided it could never fire. "We cannot tell" is a state of its
        own. The row is the record; the audit row and the notification
        (which the user may have switched off) only announce it. The
        checker reads 'watching' rows only, so this runs once per watch.
        """
        self.db.update_watch(watch["id"], status="unanswerable")
        what = self._watched(watch)
        self.db.record_audit(
            "backend", "capacity_watch_unanswerable",
            f"watch {watch['id']}: the {provider} catalog lists where "
            f"{watch['instance_type']} is sold, not whether "
            f"{watch['region'] or 'a region'} has capacity; the watch will not fire")
        if self.notifier is not None:
            # Sent under capacity_available because that is the capacity
            # watches' own toggle (the "Job parked" notice shares it too).
            self.notifier.notify_once(
                "capacity_available",
                f"Watch cannot see {cloud_name(provider)} capacity",
                f"{what}: the {cloud_name(provider)} catalog lists where a type is "
                f"sold, not whether it is in stock, so this watch has "
                f"nothing to match and will not fire"
                + (" or auto-launch" if watch["auto_launch"] else "")
                + ". Launch it directly to find out; a launch retries a "
                  "capacity refusal on its own.",
                ref=f"watch-unanswerable:{watch['id']}")

    def _watched(self, watch: dict, got: str | None = None) -> str:
        """What it looks for, in words: "1x A10 (24 GB PCIe) in Virginia, USA (us-east-1)"."""
        gpu = self.db.gpu_words(watch.get("provider"), got or watch["instance_type"])
        return (f"{gpu} in "
                f"{_places([watch['region']]) if watch['region'] else 'any region'}")

    def _ring_watch(self, watch: dict, title: str, body: str) -> None:
        if self.notifier is not None:
            self.notifier.notify("capacity_available", title, body,
                                 ref=f"watch:{watch['id']}")

    def _watch_cancelled(self, watch: dict) -> bool:
        """Asked again after every wait: a person can cancel it meanwhile."""
        row = self.db.get_watch(watch["id"])
        return row is None or row["status"] == "cancelled"

    def _watch_on(self, watch: dict, why: str) -> None:
        """Its launch got no machine, so the watch goes on (Phase 274). Not at
        once: a catalog that says "free" for minutes after the last one is gone
        would fail a launch every other minute."""
        if self._watch_cancelled(watch):
            return
        self.db.update_watch(watch["id"], status="watching", triggered_at=utcnow(),
                             launch_id=None, detail=why)
        self.db.record_audit("backend", "watch_goes_on",
                             f"watch {watch['id']}: {why}")

    def _settle_watch_launches(self) -> None:
        """What came of the launches that watches asked for. It used to end the
        watch that a launch was admitted, and most of the time somebody else
        is faster."""
        for watch in self.db.active_watches("launching"):
            launch = self.db.get_launch(watch["launch_id"] or "") or {}
            status = launch.get("status")
            if launch.get("lambda_instance_id"):
                self.db.update_watch(watch["id"], status="launched", detail=None)
                if status not in ("booting", "active"):
                    continue        # and it is over already, which others say
                got = self._watched(watch, launch.get("launched_type"))
                self._ring_watch(
                    watch, f"Your watch got a {got}",
                    f"It is starting, and costs "
                    f"${launch['hourly_rate_cents'] / 100:.2f} an hour until it "
                    f"is ended.")
            elif status == "terminated":
                self.db.update_watch(watch["id"], status="cancelled")   # by a person
            elif status == "failed" and create_unconfirmed(launch):
                continue        # there may be a machine; it is being looked for
            elif why := nothing_came_of(launch):
                self._watch_on(watch, why)
            elif status == "failed" or not launch:
                why = launch.get("error") or "its launch is no longer on record"
                self.db.update_watch(watch["id"], status="failed", detail=why)
                self._ring_watch(
                    watch, f"{self._watched(watch)} was free, and its launch failed",
                    f"{why} The watch is over.")

    async def _launch_for_watch(self, watch: dict, provider: str) -> None:
        try:
            # Straight through the guarded pipeline: budget,
            # concurrency, and region-match all still apply.
            launch = await self.orchestrator.request_launch(
                instance_type=watch["instance_type"],
                region=watch["region"],
                filesystem=watch["filesystem"],
                purpose="launched by a capacity watch",
                # The cloud whose catalog fired this watch, never
                # the account default (Phase 102): launching
                # anywhere else would answer evidence about one
                # cloud by spending on another. Recorded on the
                # watch at creation since Phase 114.
                provider=provider,
                # Phase 79: the watch fires, but the launch belongs
                # to whoever set the watch.
                created_by=watch.get("created_by"),
            )
        except LaunchRejected as exc:
            if exc.status_code == 503:      # its cloud did not answer just now
                self._watch_on(watch, exc.detail)
                return
            if self._watch_cancelled(watch):
                return
            # Guards said no. The watch stays "available" so the
            # user sees capacity exists and why we did not launch.
            self.db.update_watch(watch["id"], detail=exc.detail)
            self.db.record_audit(
                "backend", "watch_auto_launch_rejected",
                f"watch {watch['id']}: {exc.detail}",
            )
            self._ring_watch(
                watch, f"{self._watched(watch)} was free, and was not launched",
                f"{exc.detail} The watch is over: launch it on the Machines page, or "
                f"set the watch again.")
            return
        except Exception as exc:    # noqa: BLE001 - nothing was admitted
            logger.warning("watch %s: its launch could not be asked for",
                           watch["id"], exc_info=True)
            self._watch_on(watch, f"the launch could not be asked for "
                                  f"({_what_it_said(exc)})")
            return
        if self._watch_cancelled(watch):
            self._ring_watch(
                watch, f"{self._watched(watch)} is being launched all the same",
                "The watch was cancelled when its launch had already begun. Cancel "
                "the launch on the Machines page if you do not want it.")
        else:
            self.db.update_watch(watch["id"], status="launching",
                                 launch_id=launch["id"], detail=None)
        self.db.record_audit(
            "backend", "watch_auto_launch",
            f"watch {watch['id']}: launch {launch['id']} of {watch['instance_type']}",
        )

    async def _check_watches(self) -> None:
        self._settle_watch_launches()
        watches = self.db.active_watches()
        if not watches:
            return
        # One catalog read per cloud the watches name (Phase 114). A cloud
        # that cannot be read this tick is skipped - its watches keep
        # watching - instead of taking every other cloud's watches down
        # with it (a raise here used to abort the whole pass).
        catalogs: dict[str, dict | None] = {}
        for provider in {w.get("provider") or "lambda" for w in watches}:
            try:
                catalogs[provider] = await self._provider_catalog(provider)
            except Exception:   # noqa: BLE001
                logger.warning("capacity watch: %s catalog unavailable; "
                               "its watches wait for the next poll",
                               provider, exc_info=True)
                catalogs[provider] = None
        now = utcnow()
        for watch in watches:
            provider = watch.get("provider") or "lambda"
            types = catalogs.get(provider)
            if types is None:
                continue
            info = types.get(watch["instance_type"])
            free_in = info.regions_with_capacity if info is not None else []
            if free_in is None:
                # This cloud's catalog lists where the type is SOLD, not
                # where it is in stock. There is no reading to match, so
                # the watch neither fires nor launches, and last_checked
                # stays unset: nothing was checked. It also stops reading
                # as a live watch: its status becomes 'unanswerable'.
                self._mark_watch_unanswerable(watch, provider)
                continue
            self.db.update_watch(watch["id"], last_checked=now)
            lost = watch["triggered_at"]        # its last launch got no machine
            if watch["region"]:
                free_in = [region for region in free_in if region == watch["region"]]
            if not free_in:
                if lost:        # the catalog knows it now: the next one is new
                    self.db.update_watch(watch["id"], triggered_at=None)
                continue
            if lost and (datetime.now(timezone.utc) - datetime.fromisoformat(lost)
                         ).total_seconds() < WATCH_PAUSE_SECONDS:
                continue
            if self._watch_cancelled(watch):
                continue
            # Capacity found.
            self.db.update_watch(watch["id"], status="available", triggered_at=now,
                                 free_in=free_in)
            self.db.record_audit(
                "backend", "capacity_available",
                f"{watch['instance_type']} in {', '.join(free_in)} (watch {watch['id']})",
            )
            launches = (watch["auto_launch"] and watch["filesystem"]
                        and self.settings.watches.auto_launch_enabled)
            # A watch WITHOUT auto-launch is only this notification; it was
            # silent before (found in field QA: the hook was never wired).
            # One with it says what came of the launch.
            if not launches:
                self._ring_watch(
                    watch, f"{info.description} is free",
                    f"In {_places(free_in)}. Launch it on the Machines page while it "
                    f"lasts.")
            if self.on_capacity_available:
                try:
                    self.on_capacity_available(watch)
                except Exception:
                    logger.exception("capacity notification hook failed")
            if launches:
                await self._launch_for_watch(watch, provider)
