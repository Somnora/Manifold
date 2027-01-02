"""Manifold MCP server — stdio bridge from any MCP client to the backend.

HARD RULE (enforced by a test that scans this file's imports): this module
talks to the backend over HTTP only. It imports nothing from the rest of
the application — no orchestrator, no database, no Lambda client — so there
is structurally no path around the backend's guards. An agent calling
launch_gpu hits the exact same budget/concurrency/region walls as the
dashboard's Launch button.

Every tool accepts an optional `note` (why the agent is doing this); each
call is recorded in the backend audit log (tool, args, note, result) and
shown on the dashboard's Agent Activity page.

What an agent is sent here is paid for twice, in money and in room in its
context, so this module keeps it small (Phase 135): definitions without
filler, answers on one line, and the newest or the first part of anything
that can grow, with a count of what was left out and the way to get it.

Run: `uv run manifold-mcp` from backend/ (stdio transport).
Config: MANIFOLD_API_URL (default http://localhost:8000),
MANIFOLD_API_TOKEN when the backend enforces its API token (real mode
does; see docs/mcp-setup.md), and MANIFOLD_MCP_TOOLS to show only some of
the tools (see TOOL_GROUPS).
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import shutil
import sys
import tarfile
import time
import zlib
from datetime import datetime
from typing import Annotated, Any, Callable
from urllib.parse import quote

import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import Field

API_URL = os.environ.get("MANIFOLD_API_URL", "http://localhost:8000")
# The backend's API token (Phase 78). Empty is fine against a mock or
# open backend; against a real one every call would come back 401 with
# the .env path to copy it from.
API_TOKEN = os.environ.get("MANIFOLD_API_TOKEN", "")

# What an agent should DO about an unreachable backend. On 2026-08-16 a
# peer session got ECONNREFUSED on every call, could not tell "quit" from
# "crashed" from "wedged" from "misconfigured", and waited - blocked, with
# a $1.99/hr GPU it could not reach - until it gave up and asked a human.
# The bridge cannot classify (it is HTTP-only by construction), but it can
# say where the answer lives. Deliberately mentions that INSTANCES SURVIVE:
# the wrong reaction to a dead backend is to assume the work died with it.
# And it says HOW to start the app when it can (Phase 202): after "Relaunch
# Manifold" two sessions did nothing until their user came back.
def _unreachable_hint(program: str = "") -> str:
    program = program or (sys.executable if getattr(sys, "frozen", False) else "")
    app = program[:program.find(".app/") + 4] if ".app/" in program else ""
    here = httpx.URL(API_URL).host in ("localhost", "127.0.0.1", "::1")
    start = f'Start it with: open -g "{app}"' if app and here else "Start the Manifold app"
    doctor = f'`"{program}" --doctor`' if program else "`manifold-doctor`"
    return ("The Manifold app is probably not running - the backend goes down "
            "with it by design. Any GPU instances are UNAFFECTED and still "
            "billing; they outlive the backend and will be re-adopted when it "
            f"returns. {start}, then make this call again: it waits a few "
            f"seconds for the app to come up. If there is still no answer, "
            f"{doctor} says what is wrong.")

# The groups MANIFOLD_MCP_TOOLS can name. Every tool is in exactly one of
# them (a test checks it), apart from `everyday`, which picks what most work
# needs out of several: the calls that make up nearly all of this project's
# own audit log, and what they depend on.
TOOL_GROUPS: dict[str, tuple[str, ...]] = {
    "everyday": (
        "get_skill", "get_work_log", "list_launch_options", "launch_gpu",
        "wait_for_launch", "cancel_launch", "list_instances",
        "terminate_instance", "restart_instance", "set_keep_alive", "sync_outputs",
        "get_spend", "run_command",
        "run_detached", "detached_status", "upload_file", "download_file",
        "list_persistent_files", "list_filesystems", "list_templates",
        "run_job", "get_job_status", "get_job_logs", "stream_job_logs", "cancel_job",
        "plan_model_deployment", "deploy_model", "get_model_status",
        "get_pending_approvals", "list_research_keys", "get_research_key",
        "set_research_key"),
    "instances": (
        "list_launch_options", "launch_gpu", "get_launch_status",
        "wait_for_launch", "cancel_launch", "list_instances", "terminate_instance",
        "restart_instance", "set_keep_alive", "sync_outputs", "get_spend",
        "get_spend_breakdown",
        "run_command", "run_detached", "detached_status"),
    "files": (
        "upload_file", "download_file", "list_persistent_files",
        "list_filesystems", "create_filesystem", "list_volumes"),
    "jobs": (
        "list_templates", "run_job", "get_job_status", "get_job_logs",
        "stream_job_logs", "stream_task_events", "cancel_job", "save_template",
        "delete_template", "generate_training_config", "list_run_capsules",
        "get_run_capsule", "replay_run_capsule", "export_run_capsule"),
    "models": (
        "plan_model_deployment", "deploy_model", "get_model_status",
        "load_lora_adapter", "unload_lora_adapter", "register_endpoint",
        "deregister_endpoint", "get_gateway_metrics"),
    "clusters": (
        "launch_cluster", "list_clusters", "get_cluster_details",
        "get_cluster_mesh_status", "serve_on_cluster", "run_on_cluster",
        "terminate_cluster"),
    "harness": (
        "harness_start_session", "harness_list_sessions",
        "harness_get_session", "harness_send_message", "harness_wait_events",
        "harness_interrupt", "harness_resume", "harness_set_model", "harness_fork",
        "harness_rollback", "harness_list_mcp_servers",
        "spawn_harness_subagent", "get_harness_swarm",
        "integrate_subagent_diff", "cancel_harness_subagent",
        "set_harness_tier_policy", "seal_agent_capsule",
        "list_agent_capsules", "export_capsules_to_dataset",
        "run_model_shootout", "get_model_shootout"),
    "local": (
        "list_local_runners", "start_local_runner", "stop_local_runner",
        "list_model_pulls", "delete_local_model", "dispatch_local_subagent",
        "list_local_subagent_models", "get_swarm_status"),
    "shared": (
        "get_skill", "get_work_log", "get_pending_approvals",
        "decide_approval", "list_research_keys", "get_research_key",
        "set_research_key", "agent_handshake", "get_agent_context",
        "update_agent_context"),
}


def _plain_schema(schema: dict) -> dict:
    """The schema of a tool's arguments as an agent is shown it: without the
    titles pydantic adds (each is the parameter's name again) and without
    "or null, and null when left out" around every optional parameter, which
    `required` already says. Only the words change: a null sent anyway is
    accepted as before. Where leaving a parameter out is not the same as
    null (its default is something else), null stays in the schema."""
    plain = {k: v for k, v in schema.items() if k != "title"}
    if plain.get("default", "given") in (None, ""):
        if plain.pop("default") is None:
            options = [o for o in plain.pop("anyOf", []) if o != {"type": "null"}]
            plain.update(options[0] if len(options) == 1 else
                         {"anyOf": options} if options else {})
    if "properties" in plain:
        plain["properties"] = {name: _plain_schema(value)
                               for name, value in plain["properties"].items()}
    return plain


def _on_one_line(block: Any) -> Any:
    """An answer's JSON without the indentation the library adds, which is
    about a fifth of what an agent would read and says nothing."""
    try:
        value = json.loads(block.text)
    except (AttributeError, ValueError, RecursionError):
        return block                    # plain text, or not text at all
    if isinstance(value, (dict, list)):
        block.text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return block


class _Bridge(FastMCP):
    """The library's server, sending less of what says nothing, and able to
    show only some of its tools."""

    # The tools this connection shows. None: all of them.
    shown: frozenset[str] | None = None

    def show_only(self, setting: str) -> None:
        """Take MANIFOLD_MCP_TOOLS: names of groups or tools, with commas in
        between. Empty shows every tool. get_skill is always there: it is
        where an agent learns how the rest is used."""
        wanted = {w for w in setting.replace(",", " ").split()}
        if not wanted:
            return
        every = {name for group in TOOL_GROUPS.values() for name in group}
        unknown = sorted(wanted - set(TOOL_GROUPS) - every)
        if unknown:
            raise ValueError(f"MANIFOLD_MCP_TOOLS names no group or tool called "
                             f"{', '.join(unknown)}. The groups are "
                             f"{', '.join(TOOL_GROUPS)}.")
        self.shown = frozenset({"get_skill"}.union(
            *(TOOL_GROUPS.get(w, (w,)) for w in wanted)))
        # The library reads it from here when a client connects.
        self._mcp_server.instructions = (
            f"{_INSTRUCTIONS} This connection shows {len(self.shown)} of Manifold's "
            f"{len(every)} tools, as the user set it up; get_skill names the others.")

    def not_shown(self) -> str:
        """For the agent, so that it does not take a tool it cannot see for
        one that does not exist."""
        groups = []
        for group, names in TOOL_GROUPS.items():
            left = [name for name in names if name not in self.shown]
            if left and group != "everyday":
                groups.append(f"{group}: {', '.join(left)}")
        return ("NOT EVERY TOOL IS SHOWN IN THIS SESSION: the user chose which ones "
                "(MANIFOLD_MCP_TOOLS). If you need one of these, ask the user to add it "
                "or its group to that setting and to restart this session. Do not work "
                f"around it. {'; '.join(groups)}.\n")

    async def list_tools(self):
        tools = [t for t in await super().list_tools()
                 if self.shown is None or t.name in self.shown]
        for tool in tools:
            tool.description = inspect.cleandoc(tool.description or "")
            tool.inputSchema = _plain_schema(tool.inputSchema)
        return tools

    async def call_tool(self, name: str, arguments: dict[str, Any]):
        if self.shown is not None and name not in self.shown:
            raise ValueError(f"{name}: the user has not turned this tool on for this "
                             f"session (MANIFOLD_MCP_TOOLS in the MCP settings).")
        tool = self._tool_manager.get_tool(name)
        takes = list(tool.parameters["properties"]) if tool else arguments
        unknown = [given for given in arguments if given not in takes]
        if unknown:
            # The library drops what a tool does not have and calls it all the
            # same: an agent that named a machine for its job, or asked for a
            # dry run, was told "ok" (Phase 191).
            raise ValueError(f"{name} has no argument {', '.join(unknown)}, so nothing "
                             f"was done. It takes: {', '.join(takes)}.")
        try:
            blocks = await super().call_tool(name, arguments)
        except Exception as exc:
            if hint := _after_an_update():
                raise ValueError(f"{str(exc).rstrip('.')}.{hint}") from exc
            raise
        return [_on_one_line(block) for block in blocks]


_INSTRUCTIONS = (
    "Manifold orchestrates Lambda Cloud GPU instances through a guarded "
    "local backend. FIRST call get_skill once per session: it returns "
    "the rules that keep work safe, how to launch, run commands and clean "
    "up, and the names of its recipes (serving models, batch jobs, "
    "fine-tuning, clusters, harness sessions) to read when you need one. "
    "Core rules: go through Manifold, never around it (no raw Lambda "
    "API calls, no hand-rolled SSH for long work). Launches are "
    "asynchronous: launch_gpu returns a launch id within seconds; then "
    "call wait_for_launch to block until it is 'active' or 'failed' "
    "(one call, not a poll loop - large GPU instances can take 15-40 "
    "min to boot). Termination may be blocked by a safety hook if "
    "unsaved files exist on the instance; sync_outputs saves them. "
    "Pass a short `note` with each call saying why - it lands in the "
    "audit log the user reviews. If list_instances, list_filesystems, "
    "or list_launch_options responses carry \"mock\": true, the backend "
    "is in demo mode: everything is fixture data, no real GPUs or spend "
    "- say so instead of acting on it as production state."
)

mcp = _Bridge("manifold", instructions=_INSTRUCTIONS)

# Injectable for tests: tests replace this with an ASGI-transport client
# aimed at an in-process app instance.
_client: httpx.AsyncClient | None = None

# Version drift (Phase 95): this bridge is a child of the AGENT'S session,
# not of the app, so an upgrade behind it leaves it running an older tool
# schema until the session restarts. Twice, a tool shipped that a running
# agent provably needed and could not call - and nothing told it a newer
# surface existed. Checked against /health, then appended to every result
# while drift exists. Asked again every few minutes (Phase 194): one look at
# the start never sees the update that comes while the session is open, and
# that is what this is for. stdlib only: this module may import nothing from
# the rest of the application (AST-enforced).
DRIFT_SECONDS = 300.0

# Where the app answers now, and its token. The packaged program puts a
# function here (desktop.py), and it is asked before each call: the app takes
# another port when 8000 is somebody else's (Phase 216), and there is no token
# before its first start, which may come after ours.
the_app: Callable[[], tuple[str, str]] | None = None


class _TokenForManifold(httpx.Auth):
    """Sends the token to Manifold and to nobody else. When the app is not
    running, another program may have its port, and got every call together
    with the token. So who answers is asked first, without it, and again when
    nothing was heard for a while."""
    QUIET_SECONDS = 10.0
    ANSWER_SECONDS = 10.0       # the longest stall ever measured was 4.4

    def __init__(self, api_url: str, token: str):
        self._health = f"{api_url.rstrip('/')}/health"
        self._token = token
        self._heard = -self.QUIET_SECONDS

    async def async_auth_flow(self, request):
        if time.monotonic() - self._heard >= self.QUIET_SECONDS:
            limits = request.extensions.get("timeout") or {}
            limits = {**limits, "read": min(limits.get("read") or self.ANSWER_SECONDS,
                                            self.ANSWER_SECONDS)}
            answer = yield httpx.Request("GET", self._health,
                                         extensions={"timeout": limits})
            await answer.aread()
            try:
                known = "mock" in answer.json()
            except (ValueError, TypeError):
                known = False
            if not known:
                # As when nobody answers: the app may be about to start.
                raise httpx.ConnectError("another program answers there")
        if self._token:
            request.headers["Authorization"] = f"Bearer {self._token}"
        yield request
        self._heard = time.monotonic()
_drift_note: str | None = None
_drift_asked = 0.0
# Which program this is: its version, and the file it was started from. Both are
# read at the start (load_now), because after an update of the app the new one
# is there, and the old bridge took itself for the new one.
_my_version = ""
_my_file: tuple[int, int, int] | None = None


def _program_file() -> tuple[int, int, int] | None:
    try:
        at = os.stat(sys.executable)
    except OSError:
        return None
    return at.st_dev, at.st_ino, at.st_mtime_ns


def load_now() -> None:
    """Called by the packed program before it answers anybody (desktop.py)."""
    global _my_version, _my_file
    _my_version, _my_file = _bridge_version(), _program_file()
    httpx.AsyncClient()                 # loads what it connects with
    if the_app is not None:
        try:
            the_app()
        except Exception:   # noqa: BLE001 - the first call says what is wrong
            pass


def _after_an_update() -> str:
    """For an error in a session that was open while the app was updated."""
    if _my_file is None or _program_file() == _my_file:
        return ""
    return (" The Manifold app was updated or moved while this session was open, and "
            "this connection is still the program from before. If this error makes no "
            "sense, ask the user to reconnect Manifold: in Claude Code with /mcp, "
            "elsewhere by starting the session again.")


def _bridge_version() -> str:
    if _my_version:
        return _my_version
    try:
        from importlib.metadata import version
        return version("manifold-backend")
    except Exception:   # noqa: BLE001
        return "unknown"


def _drift_between(mine: str, backend: str) -> str:
    if "unknown" in (mine, backend) or mine == backend:
        return ""
    first, second = ([int(n) for n in v.split(".") if n.isdigit()] for v in (mine, backend))
    if first > second:
        return (f"your MCP bridge is v{mine} and the running Manifold app is "
                f"older, v{backend}: a tool or argument that needs the newer "
                f"app is refused. The user can update the app, or restart it "
                f"if it was updated already.")
    return (f"your MCP bridge is v{mine} but the backend is v{backend}: tools "
            f"added since your session started are invisible to you. Restart "
            f"your session to refresh the tool schema; in Claude Code it is "
            f"enough that the user reconnects Manifold with /mcp.")


async def _version_drift() -> str:
    global _drift_note, _drift_asked
    if _drift_note is None or time.monotonic() - _drift_asked > DRIFT_SECONDS:
        try:
            resp = await _http().get("/health", timeout=5.0)
            _drift_note = _drift_between(
                _bridge_version(), str(resp.json().get("version", "unknown")))
            _drift_asked = time.monotonic()
        except Exception:   # noqa: BLE001 - drift detection must never
            # break a real call; try again next call.
            return _drift_note or ""
    return _drift_note


# A refused connection means that the app restarts, or that it is not running.
# The first is waited out, because work on the instances goes on meanwhile: an
# update took 24 to 41 seconds, and a client ends a call at about 60. The second
# used to take as long, for every call (Phase 202). So once a restart was waited
# for in vain, and until the app answers, a call waits only as long as the app
# takes to start.
RESTART_SECONDS = 40.0
START_SECONDS = 9.0
_late_rows: set[asyncio.Task] = set()
REFUSED_AGAIN_SECONDS = 3.0
_app_answered = False


async def _ask(method: str, path: str, *, wait_at_most: float | None = None,
               timeout: float | None = None, **options) -> httpx.Response:
    """One request to the backend, with an answer within `timeout` seconds or
    none. A REFUSED CONNECTION IS TRIED AGAIN: the
    request never arrived, so repeating anything - including a launch - cannot
    double an effect. TIMEOUTS ARE NEVER RETRIED: a timed-out request may have
    landed, and replaying it could launch twice."""
    global _app_answered
    usual = RESTART_SECONDS if _app_answered else START_SECONDS
    patience = usual if wait_at_most is None else min(usual, wait_at_most)
    timeout = timeout or _in_time(60.0)
    waited = 0.0
    while True:
        try:
            resp = await _http().request(
                method, path, timeout=max(timeout - waited, min(timeout, 5.0)), **options)
            _app_answered = True
            return resp
        except httpx.ConnectError:
            if waited >= patience:
                if patience == usual:
                    _app_answered = False
                raise
            pause = min(REFUSED_AGAIN_SECONDS, patience - waited)
            await asyncio.sleep(pause)
            waited += pause


def _http() -> httpx.AsyncClient:
    global _client, API_URL, API_TOKEN
    if the_app is not None and (now := the_app()) != (API_URL, API_TOKEN):
        (API_URL, API_TOKEN), _client = now, None
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=API_URL, timeout=60.0, auth=_TokenForManifold(API_URL, API_TOKEN))
    return _client


# How long one call may take. Most clients give up on a call after about 60
# seconds (Codex by default, the Claude desktop app), so an answer has to come
# before that, and an agent that waits for something longer calls again. Claude
# Code does not: its documentation gives a call about 28 hours, ends one that
# is silent for 30 minutes, and moves one that takes over 2 minutes to the
# background, from where it reports the result. There one call can last as
# long as what it waits for.
CALL_SECONDS = 50.0
PATIENT_CLIENTS = {"claude-code": 1500.0}


def _call_seconds() -> float:
    """How long the client of this session lets one call take."""
    try:
        name = mcp.get_context().session.client_params.clientInfo.name
    except (AttributeError, ValueError):
        return CALL_SECONDS             # no session: called by a test
    allowed = PATIENT_CLIENTS.get(name, CALL_SECONDS)
    try:                                # Claude Code's own setting, in ms
        limit = float(os.environ.get("MCP_TOOL_TIMEOUT") or "inf") / 1000 - 10
    except ValueError:
        return allowed
    return max(min(allowed, limit), 1.0)


def _in_time(seconds: float) -> float:
    """`seconds`, or less, so that the client still hears what we have to say
    when no answer comes: "the request may have landed" keeps an agent from
    launching a second machine, and after 60 seconds nobody read it."""
    return min(seconds, _call_seconds() + 5.0)


def _seconds(asked: float | None, least: float = 0.0) -> float:
    """How long to wait when an agent asked for `asked` seconds, or did not
    say: as long as its client lets it."""
    longest = _call_seconds()
    if asked is None or asked != asked:
        return longest
    return max(least, min(float(asked), longest))


# One request of a longer wait. The backend holds it up to 300 seconds.
PARK_SECONDS = 240.0
# How long launch_gpu waits to hear whether the cloud gave it a machine.
FIRST_ANSWER_SECONDS = 10.0


async def _wait(tool: str, path: str, over, *, note: str, args: dict,
                seconds: float, params: dict | None = None,
                called: str = "wait_seconds") -> dict:
    """Ask the backend for `path` until over(answer), or until `seconds` have
    passed, and return the last answer. The backend holds each request as long
    as `called` says. A backend that restarts meanwhile is waited for; one that
    is not running ends the wait. One audit row, however many requests it
    takes."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    said: list[str] = []
    while True:
        asked_at = loop.time()
        part = min(max(deadline - asked_at, 0.0), PARK_SECONDS)
        answer = await _call(
            tool, "GET", path, note=note, args=args, audit_to=said,
            params={**(params or {}), called: part},
            # Room past that, so that a wait is not taken for a dead backend.
            request_timeout=_in_time(part + 15.0), refused_at_most=part)
        left = deadline - loop.time()
        # Not `"error" in answer`: a launch has a field of that name.
        done = (not _app_answered if answer.get("unreachable")
                else said[-1] != "ok" or over(answer))
        if done or left <= 0:
            await _audit(tool, args, note, said[-1])
            return answer
        # An answer that came early although nothing is over (an app from
        # before Phase 140 does not wait here) must not be asked for at once.
        await asyncio.sleep(max(0.0, min(asked_at + 2.0 - loop.time(), left)))


def _writable(value: Any) -> Any:
    """A copy of `value` that strict JSON can carry: a NaN or infinite
    float becomes its repr ("nan", "inf"). JSON-RPC lets an agent send
    them (1e400 reads as infinity); the audit row must still be written."""
    if isinstance(value, float) and (value != value or abs(value) == float("inf")):
        return repr(value)
    if isinstance(value, dict):
        return {k: _writable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_writable(v) for v in value]
    return value


def _unsendable(body: Any) -> bool:
    """True when `body` holds a number strict JSON cannot write."""
    try:
        json.dumps(body, allow_nan=False)
    except ValueError:
        return True
    except TypeError:
        return False          # not ours to judge here; httpx reports it
    return False


async def _audit(tool: str, args: dict, note: str, result: str) -> None:
    """Best-effort audit post; an unreachable backend already failed the
    real call, so audit failures must not mask the original error. Its own
    timeout is short: a wedged backend must not stack a second 60s wait on
    top of the failed call's (the MCP client kills the request at ~60s)."""
    try:
        await _http().post("/audit/agent", json={
            "tool": tool, "args": _writable(args), "note": note,
            "result": result[:500],
        }, timeout=5.0)
    except httpx.HTTPError:
        pass


def _was_sent(exc: httpx.HTTPError) -> bool:
    """Whether Manifold may have got the request that ended in `exc`. Not when
    nobody took the connection, nor when it ended at the question who is
    there, which comes first (_TokenForManifold)."""
    asked = getattr(exc, "_request", None)
    if asked is not None and asked.url.path.endswith("/health"):
        return False
    return isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError,
                            httpx.WriteError, httpx.CloseError,
                            httpx.RemoteProtocolError))


# These start something new each time they are asked. When the answer to one got
# lost and the agent asks for the same again within this time, it is sent under
# the same name, and the backend does not do it twice (once.py).
STARTS_SOMETHING = frozenset({
    "launch_gpu", "launch_cluster", "deploy_model", "run_job", "replay_run_capsule",
    "serve_on_cluster", "run_on_cluster", "run_detached", "harness_start_session",
    "harness_send_message"})
SAME_REQUEST_SECONDS = 15 * 60.0
_unanswered: dict[str, tuple[str, float]] = {}      # the request -> its name, and when


def _same_request(tool: str, path: str, body: dict | None) -> str:
    """What makes two requests the same for the agent that sends them. The
    words it finds for its purpose are often others the second time."""
    said = {k: v for k, v in (body or {}).items() if k not in ("name", "purpose")}
    return json.dumps([tool, path, said], sort_keys=True, default=str)


def _name_of_request(request: str) -> str:
    """The name that the same request had when it got no answer, or a new one.
    Taken out of the list: two that are sent at once are meant to be two."""
    name, at = _unanswered.pop(request, ("", 0.0))
    if not name or time.monotonic() - at > SAME_REQUEST_SECONDS:
        name = os.urandom(16).hex()
    return name


async def _call(
    tool: str,
    method: str,
    path: str,
    *,
    note: str,
    args: dict[str, Any] | None = None,
    body: dict | None = None,
    params: dict | None = None,
    request_timeout: float | None = None,
    text_response: bool = False,
    audit_refusal_text: bool = True,
    audit_to: list[str] | None = None,
    refused_at_most: float | None = None,
) -> dict:
    """One guarded backend call + its audit entry. Backend rejections come
    back as {"error": <the backend's own message>} so the agent sees the
    same truth a human sees in the dashboard. Transport failures (backend
    down or restarting) additionally carry `unreachable: true`, so a caller
    can tell "the backend said no" from "the backend didn't answer".

    `audit_refusal_text=False` keeps the backend's refusal sentence out of
    the audit row (it says "rejected (HTTP <status>)" instead), for calls
    whose refusals can name things viewers may not see: a LOCAL harness
    session's folder and the allowed folders (DESIGN 20.6). The
    agent still gets the whole sentence as `error`.

    `audit_to` gets the text of the audit row, which is then not written:
    _wait writes one for all its requests.

    `request_timeout` overrides the usual limit (_in_time) for calls
    that legitimately hold the socket longer (the wait_for_launch long-poll
    parks server-side for up to 300s).

    A refused connection is tried again for a while (_ask), for no longer
    than `refused_at_most` when it is given. A sub-minute backend restart
    therefore looks like one slow call instead of an error."""
    args = args or {}

    async def record(result: str) -> None:
        if audit_to is None:
            await _audit(tool, args, note, result)
        else:
            audit_to.append(result)

    if body is not None and _unsendable(body):
        # NaN or Infinity (Phase 119 review round 4): JSON cannot carry
        # it, so nothing is sent, and the agent is told so plainly.
        result = {"error": f"{tool}: an argument is NaN or infinite, which "
                           f"cannot be sent as JSON; nothing was sent. Give a "
                           f"finite number, or leave the argument out."}
        await record(result["error"])
        return result
    named: dict[str, Any] = {}
    request = _same_request(tool, path, body) if tool in STARTS_SOMETHING else ""
    if request:
        name = _name_of_request(request)
        named["headers"] = {"Idempotency-Key": name}
    try:
        resp = await _ask(
            method, path, json=body, params=params, wait_at_most=refused_at_most,
            timeout=request_timeout, **named)
        # A healthy backend answers JSON. A 500 that escaped the route,
        # though, is a Starlette plain-text "Internal Server Error" page —
        # calling .json() on that raises a cryptic "Expecting value" decode
        # error that would surface to the agent instead of the real status.
        # Fall back to the body text so the status-code branch below can
        # report something actionable.
        # text_response is for a SUCCESSFUL text body (a capsule export).
        # A refusal is JSON with a `detail` like every other route's, and
        # is read as one, so the agent gets the backend's own sentence and
        # not a bare "HTTP 404".
        try:
            payload = ({"content": resp.text,
                        "media_type": resp.headers.get("content-type", "")}
                       if text_response and resp.status_code < 400 else
                       (resp.json() if resp.content else {}))
        except ValueError:
            payload = {"detail": (resp.text or "").strip()[:300]
                       or f"HTTP {resp.status_code} (non-JSON response)"}
    except asyncio.CancelledError:      # the client gave up on this call
        if request:
            _unanswered[request] = (name, time.monotonic())
        raise
    except httpx.HTTPError as exc:
        no_answer = isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout))
        sent = _was_sent(exc)
        if sent and request:
            _unanswered[request] = (name, time.monotonic())
        if no_answer and not sent:
            # It hung at the question who is there (_TokenForManifold), so the
            # call itself was never sent. Nor would its audit row arrive.
            if audit_to is not None:
                audit_to.append("not sent: the backend does not answer")
            return {
                "error": f"The Manifold backend at {API_URL} is there but does "
                         f"not answer. {tool} was NOT sent, so nothing happened: "
                         f"wait a minute, then make this call again. Do not "
                         f"start a second Manifold. GPU instances are unaffected "
                         f"and still billing. If it goes on, tell the user that "
                         f"Manifold hangs and has to be quit and opened again.",
                "unreachable": True,
            }
        if not no_answer and not (sent and method != "GET"):
            # Never sent, or only a question: it can be asked again.
            result = {
                "error": f"Manifold backend unreachable at {API_URL}: {exc}. "
                         f"{_unreachable_hint()}",
                "unreachable": True,
            }
            await record(result["error"])
            return result
        # The request was SENT and no answer came back, in time or before
        # the connection broke (the app was updated just then). That is
        # not "the app is not running": the backend may still be working
        # on it, and a launch or deploy may already exist. Saying
        # "relaunch Manifold" here invited the retry that buys a second
        # GPU. `unreachable` stays true (no answer was read, and the
        # wait_for_launch loop keys on it); `timed_out` says which kind.
        # A CONNECT timeout is not this case: nothing was sent, and it
        # falls through to the plain "unreachable" below.
        result = {
            "error": f"Manifold backend at {API_URL} "
                     + (f"did not answer {tool} in time. " if no_answer else
                        f"was gone before it answered {tool}, as when the "
                        f"app is quit or updated. ") +
                     f"The request MAY HAVE LANDED: before "
                     f"repeating anything that launches, deploys, queues "
                     f"or terminates, look for it first (list_instances, "
                     f"get_launch_status, get_job_status). Do not assume "
                     f"it failed, and do not assume it worked.",
            "unreachable": True,
            **({"timed_out": True} if no_answer else {}),
        }
        # The row for the audit log is not waited for: the client leaves soon.
        writing = asyncio.create_task(record(result["error"]))
        _late_rows.add(writing)         # or nothing holds it until it is done
        writing.add_done_callback(_late_rows.discard)
        await asyncio.wait({writing}, timeout=1.0)
        return result
    drift = await _version_drift()
    if resp.status_code >= 400:
        result = {"error": _refusal(payload.get("detail", f"HTTP {resp.status_code}"))}
        # Termination safety hook: return the evidence, not just the error.
        if payload.get("blocked"):
            files = payload.get("unpersisted_files", [])
            result["blocked"] = True
            result["unpersisted_files"] = files[:50]
            there_are = (payload.get("home_files") or {}).get("count") or len(files)
            result["unpersisted_files_left_out"] = there_are - len(files[:50])
        if drift:
            result["bridge_version_note"] = drift
        audited = (f"rejected: {result['error']}" if audit_refusal_text
                   else f"rejected (HTTP {resp.status_code})")
        await record(audited)
        return result
    again = "idempotent-replayed" in resp.headers
    await record("ok, the answer to the same call before" if again else "ok")
    if again and isinstance(payload, dict):
        payload["already_asked"] = (
            f"Your earlier {tool} got no answer, but it had arrived. This is the "
            f"answer to it, as things were then; nothing was started a second time. "
            f"If you want another one, call {tool} again.")
    if drift and isinstance(payload, dict):
        payload["bridge_version_note"] = drift
    return payload


def _still_starting(instances: list[dict]) -> str | None:
    """One real agent listed the instances eleven times and sent two commands
    while its machine booted (Phase 568). An agent follows the answer that it
    has just read, so the answer names the one call that waits."""
    waits = [f"{i['name']} is still starting: wait_for_launch(launch_id=\"{i['launch_id']}\")"
             for i in instances if i.get("starting") and i.get("launch_id")]
    if not waits:
        return None
    return (f"{'; '.join(waits)} is ONE call that answers when the machine can be "
            f"used. Asking this again and again does not.")


async def _or_wait(answer: dict, instance_id: str | None) -> dict:
    """`answer`, and with a refusal of a machine that is still starting, the
    call that waits for it. None: the caller named no machine."""
    if "error" not in answer or answer.get("unreachable"):
        return answer
    try:
        resp = await _ask("GET", "/instances", wait_at_most=0.0, timeout=_in_time(5.0))
        there = [i for i in resp.json()["instances"] if instance_id in (None, i["id"])]
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return answer
    hint = _still_starting(there)
    return {**answer, "hint": hint} if hint else answer


def _refusal(detail: Any) -> Any:
    """A refusal as a sentence. For arguments that a route does not take,
    FastAPI's `detail` is a list of {loc, msg, ...}."""
    if not (isinstance(detail, list) and detail
            and all(isinstance(e, dict) and "msg" in e for e in detail)):
        return detail
    return "; ".join(
        ": ".join(filter(None, (
            ".".join(str(part) for part in e.get("loc", ())
                     if part not in ("body", "query", "path")),
            str(e["msg"]))))
        for e in detail)


# A text that is not what was asked for itself (a log line, a model's
# thinking, what a command in a session printed) has at most this much shown.
LONG_TEXT_CHARS = 1_000


def _cut(value: Any, keep: int = LONG_TEXT_CHARS) -> Any:
    """A copy of `value` in which each text has at most `keep` characters of
    its own. Of a longer one both ends stay (a command says at the end how
    it went), with the number of characters missing between them."""
    if isinstance(value, str) and len(value) > keep:
        half = keep // 2
        return (f"{value[:half]}\n[... {len(value) - 2 * half:,} characters left out ...]"
                f"\n{value[-half:]}")
    if isinstance(value, dict):
        return {key: _cut(item, keep) for key, item in value.items()}
    if isinstance(value, list):
        return [_cut(item, keep) for item in value]
    return value


def _log_in_short(lines: list[dict]) -> list[dict]:
    """Log lines without the job's id, which the answer has once already.
    The longest are progress bars: one line with every step in it."""
    return [{"seq": line.get("seq"), "at": line.get("at"), "line": _cut(line.get("line"))}
            for line in lines]


# -- onboarding --------------------------------------------------------------------


def _playbook_parts(playbook: str) -> tuple[str, dict[str, str]]:
    """docs/manifold-skill.md as what every session needs, and its recipes
    by title (the ### sections under its last heading, "## Recipes")."""
    first, _, rest = playbook.partition("\n## Recipes\n")
    recipes = {part.partition("\n")[0].strip(): f"### {part.strip()}\n"
               for part in rest.split("\n### ")[1:]}
    return first.strip() + "\n", recipes


# structured_output=False: otherwise the library sends the text a second
# time, as a JSON string.
@mcp.tool(structured_output=False)
async def get_skill(recipe: str = "", note: str = "") -> str:
    """How to drive Manifold well. Call it once at the START of a session:
    the rules that keep work and money safe, how to launch a GPU, run
    commands, move files and clean up, and the names of the recipes for
    everything else (serving a model, batch jobs, training, clusters,
    harness sessions, research keys). When you need one of those, call this
    again with `recipe`, its name or a word of it."""
    args = {"recipe": recipe} if recipe else {}
    try:
        resp = await _ask("GET", "/skill")
    except httpx.HTTPError as exc:
        return (f"Manifold backend unreachable at {API_URL}: {exc}. "
                f"{_unreachable_hint()}")
    if resp.status_code >= 400:
        return f"skill document unavailable (HTTP {resp.status_code})"
    await _audit("get_skill", args, note, "ok")
    first, recipes = _playbook_parts(resp.text)
    names = "\n".join(f"- {title}" for title in recipes)
    wanted = recipe.strip().lower()
    if wanted:
        found = [text for title, text in recipes.items() if wanted in title.lower()]
        return "\n".join(found) or f"There is no recipe {recipe!r}. They are:\n{names}"
    parts = [first, f"## Recipes\n\nRead one when you need it: get_skill(recipe=\"...\"), "
                    f"with its name or a word of it.\n\n{names}\n"]
    if mcp.shown is not None:
        parts.insert(0, mcp.not_shown())
    return "\n".join(parts)


@mcp.tool()
async def get_work_log(limit: int = 20, note: str = "") -> dict:
    """What Manifold accomplished recently: one markdown entry per settled
    job and autopilot run (template, GPU, runtime, cost, outputs, errors).
    Call this at the start of a session to know what previous sessions -
    including other agents and local models - already did, instead of
    re-deriving or redoing their work."""
    return await _call(
        "get_work_log", "GET", "/worklog",
        note=note, args={"limit": limit}, params={"limit": limit},
    )


# -- instances -------------------------------------------------------------------


# What a refused target says besides its region. Rows that say the same
# become one row with its `regions`.
_BLOCKED_ROW = ("provider", "instance_type", "gpu", "price_usd_per_hour", "blocked")


@mcp.tool()
async def list_launch_options(
    provider: Annotated[str, Field(description=(
        'Empty: the account\'s default cloud. "all" asks every configured cloud '
        "at once and ranks them together; read unavailable_providers {provider: "
        "reason} then. It names every cloud that could NOT be read, which is an "
        'outage or a missing credential and never "no capacity there": report it, '
        "and do not call the listed targets the cheapest that exist."))] = "",
    model_id: Annotated[str, Field(description=(
        "A HuggingFace repo, as in plan_model_deployment: machines the model fits "
        "on come first, and each target carries `fit` {verdict: "
        'fits|tight|unknown|no, context}. A target ranked first is still not a fit '
        'when its verdict says "no". Needs provider="all".'))] = "",
    persistent: Annotated[bool, Field(description=(
        "Targets next to one of your filesystems come before the rest. Every "
        "target says `storage`: persistent, scratch (nothing on that box survives "
        "termination) or unknown (it could not be read; "
        'see storage_notes). Needs provider="all".'))] = False,
    note: str = "",
) -> dict:
    """The {instance_type, region, filesystem} targets that can be launched
    RIGHT NOW, ranked best first. CALL THIS BEFORE launch_gpu and copy one
    target into it, `provider` included if you passed one here. The three have
    to line up (the type needs capacity in that region, and a filesystem works
    only in its own region), so a guess usually fails.

    Ranking: next to a filesystem that already holds files, then next to an
    empty one, then scratch-only (`filesystem` is null: pass "" to launch_gpu,
    and nothing on that box survives it), and cheapest first within each.
    Machines without a GPU (`gpus: 0`) come last.
    `unavailable`: the types with no capacity anywhere now.

    Read these before you act:
    - `unavailable_reason`: that cloud is not set up yet. Report what the
      field says; the empty list does not mean "no capacity".
    - `capacity: "unknown"` (Google Cloud): the type is OFFERED there, and a
      launch can still be turned away for stock. Try another zone then.
    - `filesystems_in_use`: a machine has it, so no target does.
      `filesystems_unknown`: why the storage could not be read.
    - `blocked_targets`: policy.yaml or the hourly spend limit refuses them.
      Never launch one. launch_gpu can still refuse a listed target once what
      already runs is counted.
    - `price_basis` {provider: note}: dated list prices, not live rates.
      `price_basis_region`: the region it is for, if not this."""
    params: dict = {"provider": provider} if provider else {}
    if model_id:
        params["model_id"] = model_id
    if persistent:
        params["persistent"] = "true"
    answer = await _call(
        "list_launch_options", "GET", "/launch-options", note=note,
        args=params, params=params,
    )
    # Said once instead of on every row: what all of a cloud's targets say
    # about their prices, and a type that may not be launched, whatever the
    # number of regions it is offered in. It was two thirds of the answer.
    basis: dict = {}
    for target in answer.get("targets") or []:
        if target["region"].startswith(target.get("price_basis_region") or "-"):
            del target["price_basis_region"]        # its own: nothing to say
        said = target.get("price_basis")
        if said and basis.setdefault(target["provider"], said) == said:
            del target["price_basis"]
    if basis:
        answer["price_basis"] = basis
    refused: dict = {}
    for target in answer.get("blocked_targets") or []:
        kind = tuple(target.get(key) for key in _BLOCKED_ROW)
        refused.setdefault(kind, []).append(target["region"])
    if refused:
        answer["blocked_targets"] = [dict(zip(_BLOCKED_ROW, kind), regions=regions)
                                     for kind, regions in refused.items()]
    return answer


@mcp.tool()
async def launch_gpu(
    instance_type: str,
    region: str,
    filesystem: Annotated[str, Field(description=(
        "Mounted at /lambda/nfs/<name>, where jobs, sync_outputs and relative "
        'paths resolve. "" is none: nothing on the box survives it. On Lambda, a '
        "filesystem from list_filesystems. On Google Cloud, one data volume from "
        "list_volumes, with its own `zone` as `region`; the launch FAILS if it "
        "cannot be mounted."))],
    purpose: Annotated[str, Field(description=(
        'What this box is for, e.g. "Tally extraction and evaluation run".'))],
    name: Annotated[str, Field(description="The label people see.")] = "",
    connection_mode: str | None = None,
    idle_timeout_seconds: float | None = None,
    max_lifetime_seconds: Annotated[float | None, Field(description=(
        "Hard ceiling on the TOTAL lifetime, counted from the moment the provider "
        "accepts the launch, so boot is part of it (15-40 minutes on a big box); a "
        "value that does not cover the boot is refused. Unlike the idle timeout, "
        "nothing on the box can push it out, not even a model it serves."))] = None,
    max_active_seconds: Annotated[float | None, Field(description=(
        "Ceiling on ACTIVE time, counted from the moment the box passes its health "
        "checks: boot, driver reboots and model-load retries do not use it up, so "
        "size it for the run itself."))] = None,
    provider: Annotated[str, Field(description=(
        "Normally empty: the user's default cloud. "
        'Name one (e.g. "gcp") only to override it, with type and region from '
        "list_launch_options for that same cloud."))] = "",
    extra_filesystems: Annotated[list[str] | None, Field(description=(
        "Up to 4 more, in the same region, for your own commands and file access at "
        "/lambda/nfs/<name>; template jobs use only `filesystem`."))] = None,
    bootstrap: Annotated[str, Field(description=(
        "A bash script the box runs ONCE when it comes up: the clone, the pip "
        "install, the model pull. It runs detached and survives a backend restart, "
        "and the box counts as busy meanwhile. A NONZERO EXIT DOES NOT TERMINATE THE "
        "BOX. list_instances and get_launch_status show how it ended and why "
        "(`bootstrap`); detached_status with its handle has the log."))] = "",
    note: str = "",
) -> dict:
    """Launch a GPU instance, through ALL backend guards (budget,
    concurrency, region-filesystem match); a refusal comes back as `error`.
    Returns a launch record. Status 'failed': no machine, `error` says why.
    Else give its `id` to wait_for_launch until 'active' (SSH up) or 'failed'.

    Call list_launch_options FIRST and pass one of its targets: those have
    capacity right now and sit next to your data. A guessed region usually
    fails.

    `purpose` is REQUIRED. You are probably not the only agent on this
    account, and everyone else sees it in list_instances. A box with none gets
    terminated by someone trying to be helpful: that cost a multi-hour run.

    Give a run you will not watch a ceiling: max_active_seconds,
    max_lifetime_seconds, or both. At the ceiling Manifold saves the box's
    files first and then terminates it, if it can reach it. It cannot while
    it is closed or its computer sleeps. Filesystems attach only at launch."""
    if not purpose.strip():
        # Refused HERE, with the reason, rather than launching an
        # unattributed box. Not a guard around the backend - the backend
        # deliberately stays permissive for old bridges - but a requirement
        # of this surface.
        return {"error": "purpose is required: say what this box is for "
                         "(other agents decide whether to leave it alone "
                         "based on it)"}
    body: dict = {
        "instance_type": instance_type,
        "region": region,
        "filesystem": filesystem,
    }
    if extra_filesystems:
        body["extra_filesystems"] = extra_filesystems
    if purpose:
        body["purpose"] = purpose
    if name:
        # The human-visible label, from second zero. A box got hand-renamed
        # in the UI mid-incident because a name was the only ownership
        # signal that existed; now the launcher can set both the label
        # (name) and the meaning (purpose) in the same call.
        body["name"] = name[:64]
    if connection_mode:
        body["connection_mode"] = connection_mode
    if idle_timeout_seconds is not None:
        body["idle_timeout_seconds"] = idle_timeout_seconds
    if max_lifetime_seconds is not None:
        body["max_lifetime_seconds"] = max_lifetime_seconds
    if max_active_seconds is not None:
        body["max_active_seconds"] = max_active_seconds
    if provider:
        # Omitted, not sent as "": the backend reads an absent provider as
        # "use the account default", which is the whole point of leaving
        # this empty. Naming one here overrides that for this launch only.
        body["provider"] = provider
    if bootstrap:
        body["bootstrap"] = bootstrap
    # The audit copy is the body MINUS the script. `args` is written to the
    # audit log verbatim, and a bootstrap is exactly where an agent puts an
    # `export HF_TOKEN=...` line; its length is enough for a reader to know
    # one was sent (the backend records size and hash when it starts).
    args = {k: v for k, v in body.items() if k != "bootstrap"}
    if bootstrap:
        args["bootstrap_bytes"] = len(bootstrap.encode())
    result = await _call(
        "launch_gpu", "POST", "/instances",
        note=note, args=args, body=body,
    )
    launch = result.get("launch")
    if not launch or "error" in result:
        return result
    # The cloud mostly answers within two seconds. What it said belongs to this
    # call: with the id alone an agent went on to other things, and nothing had
    # been started. No row in the audit log, and no harm if it does not come.
    said = await _call(
        "wait_for_launch", "GET", f"/launches/{launch['id']}/wait", note=note,
        params={"timeout": FIRST_ANSWER_SECONDS, "until": "answered"},
        request_timeout=FIRST_ANSWER_SECONDS + 5.0, refused_at_most=1.0, audit_to=[])
    if said.get("id") == launch["id"]:
        result["launch"] = {key: said.get(key, launch[key]) for key in launch}
    return result


@mcp.tool()
async def get_launch_status(launch_id: str, note: str = "") -> dict:
    """Progress of an asynchronous launch: launching -> retrying (capacity)
    -> booting -> active | failed. Returns a stable `phase`
    (requesting_capacity | retrying_capacity | waiting_for_active | ready |
    setup_incomplete | failed | terminated), a human `phase_detail`, and `settled` (true once
    nothing more will change). While it waits for the instance to boot it
    also returns boot_elapsed_seconds / boot_timeout_seconds /
    boot_remaining_seconds; once SSH is up those stop (that deadline is
    past) and phase_detail reports the setup step instead - a box is not
    'active' until its drivers and runtime are installed, so a job started
    before then would fail. For a slow boot, prefer wait_for_launch: one
    blocking call instead of a poll loop."""
    return await _call(
        "get_launch_status", "GET", f"/launches/{launch_id}",
        note=note, args={"launch_id": launch_id},
    )


@mcp.tool()
async def wait_for_launch(launch_id: str, timeout: float | None = None,
                          note: str = "") -> dict:
    """Wait for a launch to settle (active | failed | terminated) and return
    its record; `phase_detail` says where it stands. It answers after 50 s at
    the latest (most MCP clients end a call at 60), in Claude Code after 25
    min. settled=false is NORMAL for big GPUs: call it again. Give a `timeout`
    only to hear earlier. A restart of the backend is waited out."""
    timeout = _seconds(timeout, least=1.0)
    result = await _wait(
        "wait_for_launch", f"/launches/{launch_id}/wait",
        lambda launch: launch.get("settled"), note=note,
        args={"launch_id": launch_id, "timeout": timeout},
        seconds=timeout, called="timeout")
    if result.get("unreachable"):
        # The launch is unharmed: no alarm with a transport error.
        if not _app_answered:
            return {
                "status": "unknown",
                "settled": False,
                "phase": "backend_not_running",
                "phase_detail": (
                    f"The launch itself is not affected, but nobody follows it "
                    f"now. {_unreachable_hint()}"),
            }
        return {
            "status": "unknown",
            "settled": False,
            "phase": "backend_restarting",
            "phase_detail": (
                "The Manifold backend was unreachable for the whole wait "
                "window (it may be restarting). The launch itself is not "
                "affected - the backend resumes in-flight boots on "
                "startup. Call wait_for_launch again."
            ),
        }
    if result.get("settled") is False and timeout < _call_seconds() / 2:
        # One real launch was asked about 14 times, 45 seconds each (Phase 477).
        result["hint"] = (
            f"Leave `timeout` out: one call then waits up to {_call_seconds():.0f} "
            f"seconds and answers the moment the launch is ready or has failed.")
    return result


@mcp.tool()
async def list_instances(note: str = "") -> dict:
    """Running instances with live status, SSH connection state, GPU type,
    region, and hourly rate.

    Also `created_by` (which principal launched it), `purpose` (what they
    said it is for), and `activity` — the idle sweep's own verdict, with a
    `state` (loading | booting | serving | gpu_busy | cpu_busy |
    batch_running | auto_managed | keep_alive | harness_running |
    detached_running | idle_countdown | unreachable | unknown), a `busy`
    flag, and the reason in words. Read those three before acting on anyone's instance but your
    own. busy=null means the sweep could not tell, which is not the same as
    false and must not be treated as one. `low_disks` is there when a disk
    is nearly full: a job that cannot write fails.

    `clouds_not_answering` names a cloud that did not say what it is running.
    Its instances are the ones it listed last (`as_of` says when), and
    `on_record` are launches there that may be running too. While it is not
    empty, an instance missing here has not stopped, and an empty list does
    not mean that nothing bills.

    `turned_off`: shut down, not deleted: the disk still costs money."""
    result = await _call("list_instances", "GET", "/instances", note=note)
    if hint := _still_starting(result.get("instances") or []):
        result["hint"] = hint
    return result


@mcp.tool()
async def terminate_instance(
    instance_id: str, force: bool = False, confirm_owner: str = "",
    lose_home_files: bool = False, save_here: bool = False, note: str = ""
) -> dict:
    """Terminate an instance. With force=false Manifold first saves what lies
    in ephemeral scratch, as the user's data-safety settings say. If results
    (weights, data, images; not logs) could not be saved it returns blocked=true
    with their list INSTEAD of terminating. Fix what it says and retry;
    save_here=true copies them to the user's computer (no filesystem needed).
    force=true saves nothing: only when the user accepts losing the files.
    Saving can take an hour and goes on when this call times out (list_instances:
    saving_files). Asking again joins it.

    THE HOME FOLDER ($HOME) IS NEVER SAVED. While it holds results (checkpoints, data,
    images, JSON) the answer is blocked=true with paths that start with ~/, and
    nothing was done. Move what matters to /workspace/ephemeral and retry, or
    pass lose_home_files=true. Logs, scripts and the like stop nothing
    (home_files.others). A null files_found or home_files.count: nobody could
    look (check_error says why), and it was terminated.

    ONLY TERMINATE BOXES YOU LAUNCHED. Check `created_by` and `purpose` in
    list_instances first. Another principal's is refused (refused=true, with
    its owner); confirm_owner=<that name> overrides. If you think someone
    else's instance should die, ask the human.

    When a box looks idle, read `activity` in list_instances: a model server
    loading its weights looks abandoned for 10+ minutes."""
    params: dict = {"force": str(force).lower()}
    if confirm_owner:
        params["confirm_owner"] = confirm_owner
    if lose_home_files:
        params["lose_home_files"] = "true"
    if save_here:
        params["save_here"] = "true"
    return await _call(
        "terminate_instance", "DELETE", f"/instances/{instance_id}",
        note=note,
        args={"instance_id": instance_id, "force": force, "save_here": save_here,
              "confirm_owner": confirm_owner, "lose_home_files": lose_home_files},
        params=params,
    )


@mcp.tool()
async def restart_instance(instance_id: str, confirm_owner: str = "", note: str = "") -> dict:
    """Have the cloud restart an instance that does not answer over SSH: try it
    before you terminate one, which then deletes its files. What runs there
    stops. Refused while it answers or boots, or did two minutes ago."""
    return await _call(
        "restart_instance", "POST", f"/instances/{instance_id}/restart",
        note=note, args={"instance_id": instance_id, "confirm_owner": confirm_owner},
        params={"confirm_owner": confirm_owner} if confirm_owner else None)


@mcp.tool()
async def cancel_launch(launch_id: str, confirm_owner: str = "", note: str = "") -> dict:
    """Give up a launch that is still waiting for a GPU. Once it has its
    machine this is refused: terminate_instance ends that. For your own
    launches; confirm_owner as in terminate_instance."""
    return await _call(
        "cancel_launch", "POST", f"/launches/{launch_id}/cancel",
        note=note, args={"launch_id": launch_id, "confirm_owner": confirm_owner},
        params={"confirm_owner": confirm_owner} if confirm_owner else None,
    )


@mcp.tool()
async def register_endpoint(instance_id: str, port: int, model_id: str,
                            purpose: str = "", note: str = "") -> dict:
    """Adopt a model server YOU started by hand into the OpenAI proxy.

    Use this when no template can express your serve command: start the
    server yourself (bind it to 127.0.0.1 on the instance - loopback only,
    per the hard rule), then register its port here. From that moment it
    is a first-class citizen: routed at localhost:8000/v1 under
    `model_id`, listed by /v1/models once it answers, and its proxy
    traffic COUNTS AS ACTIVITY, so using it keeps the idle sweep away.

    This closes the gap that cost a real run: a hand-started server used
    to be invisible to the proxy AND the activity tracker in one move -
    the box looked abandoned the entire time it served. Prefer a template
    (vllm-serve takes extra_args for tuning flags); register when the
    template genuinely cannot express what you need. Re-registering the
    same port updates the model id. Registration dies with the instance."""
    return await _call(
        "register_endpoint", "POST", f"/instances/{instance_id}/endpoints",
        note=note,
        args={"instance_id": instance_id, "port": port,
              "model_id": model_id, "purpose": purpose},
        body={"port": port, "model_id": model_id, "note": purpose},
    )


@mcp.tool()
async def deregister_endpoint(instance_id: str, port: int,
                              note: str = "") -> dict:
    """Remove a registered endpoint from the proxy. The server itself is
    untouched - this only stops routing to it. Registrations also clean up
    automatically when the instance terminates."""
    return await _call(
        "deregister_endpoint", "DELETE",
        f"/instances/{instance_id}/endpoints/{port}",
        note=note, args={"instance_id": instance_id, "port": port},
    )


@mcp.tool()
async def list_research_keys(note: str = "") -> dict:
    """The shared research-key vault: names, presence, and length of the
    third-party API keys the user has deposited (YouTube, X, congress.gov,
    and so on). NEVER values - fetch one with get_research_key.

    Check here BEFORE hunting dotfiles or asking the user for a key: on
    this account the vault is the one place research keys live, so every
    agent inherits them the moment it connects."""
    return await _call("list_research_keys", "GET", "/research-keys",
                       note=note)


@mcp.tool()
async def get_research_key(name: str, purpose: str, note: str = "") -> dict:
    """Fetch ONE research-key value from the vault. `purpose` is required
    and lands in the audit log: say what the key is about to be used for.

    HANDLE THE VALUE LIKE THE SECRET IT IS: use it, never re-print it.
    Do not echo it into chat, write it into files or code, or put it on a
    command line that gets logged: pass it to subprocesses via an
    environment variable.

    Only keys that the user deposited are there. Manifold's own credentials
    are not (a 404), so do not try."""
    if not purpose.strip():
        return {"error": "purpose is required: say what this key is for. "
                         "It lands in the audit log the user reviews."}
    return await _call(
        "get_research_key", "POST", f"/research-keys/{name}/value",
        note=note, args={"name": name, "purpose": purpose},
        body={"purpose": purpose},
    )


@mcp.tool()
async def set_research_key(name: str, value: str, purpose: str = "",
                           note: str = "") -> dict:
    """Deposit a research key in the shared vault, so the next agent finds it
    instead of asking the user again. Names are lowercase snake_case
    ("congress_gov"); the same name again replaces the value.

    Only keys the USER gave you for research APIs, never Manifold's own
    credentials or LLM provider keys. Removing one is a human action in
    Settings."""
    return await _call(
        "set_research_key", "PUT", f"/research-keys/{name}",
        note=note,
        # The value is REDACTED from the audit args by construction; only
        # the request body carries it. An audit row is forever.
        args={"name": name, "value": f"<redacted, {len(value)} chars>",
              "purpose": purpose},
        body={"value": value, "note": purpose},
        # A refusal sentence could repeat part of the value (an older
        # backend's 422 did), so it stays out of the audit row too.
        audit_refusal_text=False,
    )


@mcp.tool()
async def set_keep_alive(
    instance_id: str, enabled: bool, note: str = ""
) -> dict:
    """Switch idle auto-termination OFF (enabled=true) or back on for one
    running instance.

    Rarely needed. What is at work keeps a box by itself: jobs,
    run_detached, a GPU in use, and programs that use half a CPU core or
    write 1 MB/s, however they were started. Use this for what does none
    of that for longer than the idle timeout - a program that mostly waits
    for a remote API, a box you want to find as you left it.

    THIS COSTS MONEY IF YOU FORGET IT: the box bills until something else
    stops it. Pass enabled=false the moment the long stretch ends, and give
    the launch a max_lifetime_seconds ceiling as the backstop: it is the only
    guard that still applies with keep-alive on."""
    return await _call(
        "set_keep_alive", "POST", f"/instances/{instance_id}/keep-alive",
        note=note, args={"instance_id": instance_id, "enabled": enabled},
        body={"enabled": enabled},
    )


@mcp.tool()
async def sync_outputs(instance_id: str, note: str = "") -> dict:
    """rsync the instance's ephemeral scratch (/workspace/ephemeral) to
    the persistent filesystem, over the managed SSH connection. Every machine
    has its own folder in ephemeral-backup/ there; the reply's synced_to names
    it. $HOME is NOT in scope - state kept there dies with the box."""
    return await _call(
        "sync_outputs", "POST", f"/instances/{instance_id}/sync",
        note=note, args={"instance_id": instance_id},
    )


@mcp.tool()
async def get_spend_breakdown(by: str = "created_by", days: int = 30,
                              note: str = "") -> dict:
    """Where the money went, biggest group first, over the trailing `days`.

    `by` is one of: created_by (which principal - answers "what did MY
    project cost" on a shared account once per-principal tokens exist),
    purpose (the stated reason for each launch), instance_type, region,
    provider, status. Rows with no attribution group under "unattributed" /
    "no stated purpose" - true group names, never guesses, never folded
    into anything else. Same honest counting as get_spend: every launch is
    counted, only KNOWN costs are summed."""
    return await _call(
        "get_spend_breakdown", "GET", "/spend/breakdown",
        note=note, args={"by": by, "days": days},
        params={"by": by, "days": days},
    )


@mcp.tool()
async def get_spend(note: str = "") -> dict:
    """What Manifold's launches have cost: today, this week, month to date,
    all time, and the rate money is burning at right now ($/hour).

    Call this BEFORE launching anything expensive, and to notice a box that
    is still running.

    Only launches that Manifold started are counted, not an instance created
    in a cloud's console, and storage is not in the totals
    (`storage_estimate`). It is an UPPER BOUND: the clock starts when the
    cloud accepted the launch, and billing starts a little later.

    Costs that cannot be known are `unresolved` (a low/high range, with
    launch ids) and `rate_unknown` (a count), never in a total as $0. Report
    them as unknown too; do not treat them as free. Times are UTC.
    `mock: true` means fixture data, not spend.
    """
    return await _call("get_spend", "GET", "/spend/summary", note=note)


# -- jobs -----------------------------------------------------------------------


@mcp.tool()
async def list_templates(name: str = "", note: str = "") -> dict:
    """Job templates: what each one does and the names of its parameters
    (`required` ones and `optional` ones). Before run_job, call this again
    with `name` for one template in full: types, defaults and what each
    parameter means. Templates run as Docker containers on the instance with
    the GPU attached. The user's favorites come FIRST, each flagged favorite:
    true - when several templates could do the job, prefer a favorite: it is
    the one the user actually reaches for."""
    answer = await _call("list_templates", "GET", "/templates", note=note,
                         args={"name": name} if name else {})
    if "templates" not in answer:
        return answer
    if name:
        found = [t for t in answer["templates"] if t["name"] == name]
        return {"template": found[0]} if found else {
            "error": f"there is no template {name!r}. The templates are "
                     f"{', '.join(t['name'] for t in answer['templates'])}."}
    # In full, 21 templates are 139,000 characters: whole programs, image
    # commands and mounts that no one choosing a template reads.
    answer["templates"] = [_template_in_short(t) for t in answer["templates"]]
    return answer


def _template_in_short(template: dict) -> dict:
    """What somebody needs who chooses a template."""
    return {"name": template["name"], "description": template["description"],
            "required": [p["name"] for p in template["parameters"] if p["required"]],
            "optional": [p["name"] for p in template["parameters"] if not p["required"]],
            **{key: template[key] for key in ("favorite", "custom", "network", "warnings")
               if template.get(key)}}


@mcp.tool()
async def run_job(template: str, parameters: dict, note: str = "",
                  target_instance_id: str = "",
                  depends_on: list[str] | None = None,
                  stop_server: bool = False,
                  code_revision: str = "",
                  input_artifacts: list[dict] | None = None,
                  auto_manage: bool = False, instance_type: str = "",
                  region: str = "", filesystem: str = "",
                  provider: str = "", files: dict[str, str] | None = None,
                  copy_results: bool = False) -> dict:
    """Enqueue a job from a template; its parameters are checked at once. It
    runs on target_instance_id, or else on the first free instance (never a
    cluster's node). get_job_status says why it is still queued.

    auto_manage=true launches a GPU only for this job, saves its files and
    terminates it. Copy instance_type, region, filesystem and provider from
    a target of list_launch_options with a filesystem.

    files: what it reads from THIS machine, as {"scripts/a.py": "/local/a.py"}:
    the place on its filesystem, and a file or folder here. No instance has
    to run for that. copy_results=true copies what it wrote to the computer
    of Manifold when it succeeded (`results` in get_job_status).

    depends_on: ids of earlier jobs. It waits until ALL succeed and is
    'skipped' if one fails. No servers: they never exit; a job that asks
    one runs beside it. stop_server=true stops the one on
    target_instance_id if it leaves this job no GPU memory."""
    body: dict = {"template": template, "parameters": parameters}
    if target_instance_id:
        body["target_instance_id"] = target_instance_id
    if depends_on:
        body["depends_on"] = depends_on
    if stop_server:
        body["stop_server"] = True
    machine = {"auto_manage": auto_manage, "gpu_type": instance_type, "region": region,
               "filesystem": filesystem, "provider": provider}
    body |= {key: value for key, value in machine.items() if value}
    if code_revision:
        body["code_revision"] = code_revision
    if input_artifacts:
        body["input_artifacts"] = input_artifacts
    if copy_results:
        body["copy_results"] = True
    args = {"template": template, "parameters": parameters,
            **{k: body[k] for k in ("target_instance_id", "depends_on", "stop_server",
                                    *machine, "copy_results") if k in body},
            **({"files": files} if files else {})}
    if not files:
        return await _call("run_job", "POST", "/tasks", note=note, args=args, body=body)
    try:
        coming = await asyncio.to_thread(_job_files, files)
    except (OSError, _FileStopped) as exc:
        result = {"error": f"Nothing was queued: {exc}"}
        await _audit("run_job", args, note, result["error"])
        return result
    for again in (False, True):
        kept = await _keep(coming, _call_seconds() - FILE_MARGIN_SECONDS)
        if "ids" not in kept:
            await _audit("run_job", args, note, kept.get("error", "its files are being sent"))
            return kept
        answer = await _call(
            "run_job", "POST", "/tasks", note=note, args=args,
            body={**body, "files": [
                {"id": kept["ids"][file], "path": file,
                 **({"folder": True} if isinstance(source, _Folder) else {})}
                for file, source in coming.items()]})
        # Manifold deletes them with the job that they came for.
        if again or "is not kept here (any more)" not in answer.get("error", ""):
            break
        _forget_kept(coming)
    left_out = [f"{file}/{name}" for file, source in coming.items()
                if isinstance(source, _Folder) for name in source.left_out]
    if left_out and "error" not in answer:
        answer["left_out"] = left_out[:20]
    return answer


# What plan_model_deployment leaves out of each ranked machine, and what it
# says about its memory.
_RUN_DETAILS = ("port", "tensor_parallel", "tensor_parallel_basis", "data_parallel",
                "enable_expert_parallel", "kv_cache_dtype", "online_fp8",
                "parallel_slots", "gpu_memory_utilization")
_MEMORY_COMPARED = ("total_required_gb", "capacity_gb", "max_safe_context",
                    "sequences_at_target")


async def _models_to_start_with(engine: str, note: str) -> dict:
    """The shelf of the Jobs page, in the words that a choice needs."""
    answer = await _call(
        "plan_model_deployment", "GET", "/model-presets", note=note, args={},
        params={"engine": engine if engine in ("vllm", "sglang", "llamacpp") else "auto"})
    if "presets" not in answer:
        return answer
    needs = {size["tier"]: f"{size['gpus']}x {size['gpu_gb']} GB (like {size['like']})"
             for size in answer["sizes"]}
    return {"models": [{"model_id": p["model_id"], "gpus": needs[p["tier"]],
                        "released": p["released"], "license": p["license"],
                        **({"recommended": True} if p.get("recommended") else {}),
                        "about": p["note"]} for p in answer["presets"]],
            "next": "call plan_model_deployment with one model_id: it names the machines "
                    "that fit and what they cost. Any other model on HuggingFace works too."}


@mcp.tool()
async def plan_model_deployment(model_id: str = "", workload: str = "agent",
                                target_context: int | None = None,
                                engine_preference: str = "auto",
                                provider: str = "", instance_id: str = "",
                                enable_lora: bool = False,
                                quant_preference: str = "auto",
                                allow_remote_code: bool = False,
                                prefix_caching: str = "auto",
                                max_num_seqs: int | None = None,
                                persistent: bool = False,
                                note: str = "") -> dict:
    """Plan serving ANY open-weight model - nothing is launched or queued.

    model_id: a HuggingFace repo ("Qwen/Qwen3.5-4B"), a GGUF repo with a
    quant ("ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"), or a local path under
    /data/models. Leave it out for a list of good current models, newer
    than those you know. workload: agent (tool calling, 32K context), chat,
    or swarm (many concurrent agents; prefers SGLang). Returns the engine,
    the parsers for the model family, the memory
    arithmetic (weights + KV cache vs VRAM), and
    ranked machines - connected instances that fit FIRST, then launchable
    types by fit and $/hr. Read `warnings` and `confidence`: a plan is
    arithmetic from published metadata, not a measurement. To deploy what
    you planned, give deploy_model the SAME arguments you gave here
    (engine_preference and quant_preference included), or the returned
    plan itself.

    provider: empty plans new machines on the account's default provider
    (Settings), the cloud a launch with no provider lands on; a name
    restricts the launchable machines to that cloud. provider="all"
    is the explicit cross-cloud plan: the answer then also carries
    `unavailable_providers` {provider: reason} for every cloud that could
    not be read (an outage, not "nothing there"), each launch candidate
    says `storage` (persistent / scratch / unknown), and a candidate the
    hourly spend limit refuses on price alone is `blocked` with the reason
    and never chosen. persistent=true (with provider="all") ranks machines
    that can attach one of your filesystems ahead of scratch-only ones,
    after fit and before price."""
    if not model_id:
        return await _models_to_start_with(engine_preference, note)
    body: dict = {"model_id": model_id, "workload": workload,
                  "engine_preference": engine_preference,
                  "enable_lora": enable_lora,
                  "quant_preference": quant_preference,
                  "allow_remote_code": allow_remote_code,
                  "prefix_caching": prefix_caching}
    # None is "not given". Any other value is sent, so the backend's own
    # refusal of a bad one reaches the agent (see deploy_model).
    if target_context is not None:
        body["target_context"] = target_context
    if max_num_seqs is not None:
        body["max_num_seqs"] = max_num_seqs
    if provider:
        body["provider"] = provider
    if persistent:
        body["persistent"] = True
    if instance_id:
        body["instance_id"] = instance_id
    answer = await _call(
        "plan_model_deployment", "POST", "/models/plan", note=note,
        args={"model_id": model_id, "workload": workload}, body=body,
    )
    # How the chosen machine would run the server is in the plan's own
    # `parameters` and `memory`. The ranked machines keep what they are
    # compared by.
    for machine in answer.get("candidates") or []:
        for detail in _RUN_DETAILS:
            machine.pop(detail, None)
        if machine.get("memory"):
            machine["memory"] = {key: value for key, value in machine["memory"].items()
                                 if key in _MEMORY_COMPARED}
    return answer


@mcp.tool()
async def deploy_model(purpose: str, model_id: str = "",
                       plan: dict | None = None, workload: str = "agent",
                       target_context: int | None = None,
                       target_instance_id: str = "",
                       auto_launch: bool = False,
                       max_active_seconds: float | None = None,
                       instance_type: str = "", region: str = "",
                       provider: str = "", filesystem: str = "",
                       enable_lora: bool = False,
                       allow_remote_code: bool = False,
                       engine_preference: str = "auto",
                       quant_preference: str = "auto",
                       prefix_caching: str = "auto",
                       max_num_seqs: int | None = None,
                       max_lifetime_seconds: float | None = None,
                       idle_timeout_seconds: float | None = None,
                       note: str = "") -> dict:
    """Serve a model for agents: plan it (or take a plan from
    plan_model_deployment) and queue the server.

    What is served: with model_id, the backend plans again from the
    arguments given HERE, so repeat every choice you planned with
    (workload, target_context, engine_preference, quant_preference,
    enable_lora); a choice left out is planned at its default, which can
    be a different engine. Or pass plan= to serve that exact plan on the
    machine it names: a connected one that fits, if there is any, so for a
    NEW GPU use the arguments. A plan is compiled for one machine: name the
    same instance_type to get the same plan. The reply's `plan` and `task`
    say what was queued: read them.

    Where it runs: target_instance_id (a connected box), or
    auto_launch=true (a NEW GPU through the guarded launch path - budget,
    concurrency and policy.yaml all apply; bound its spend with
    max_active_seconds, max_lifetime_seconds or idle_timeout_seconds; with
    no provider it launches on the account's default provider), or
    neither (the best connected box that fits; nothing is ever launched
    without auto_launch). purpose is required and lands in the audit log.
    --trust-remote-code is refused unless policy.yaml permits it. Returns
    the task (and launch); then poll get_job_status and the instance's
    model status until agent_ready is true - that flips only after a real
    tool call came back from the server."""
    body: dict = {"purpose": purpose, "workload": workload,
                  "auto_launch": auto_launch, "enable_lora": enable_lora,
                  "allow_remote_code": allow_remote_code,
                  "engine_preference": engine_preference,
                  "quant_preference": quant_preference,
                  "prefix_caching": prefix_caching}
    # Everything the caller gave is sent, and the backend decides. Only
    # "not given" is left out: None, or "" for the text arguments. A 0 or
    # an empty plan is a value, and the backend's refusal of it must reach
    # the agent (dropping max_active_seconds=0 here launched a GPU with no
    # bound at all).
    for key, value in (("model_id", model_id),
                       ("target_instance_id", target_instance_id),
                       ("instance_type", instance_type), ("region", region),
                       ("provider", provider), ("filesystem", filesystem)):
        if value != "":
            body[key] = value
    for key, value in (("plan", plan), ("target_context", target_context),
                       ("max_num_seqs", max_num_seqs),
                       ("max_active_seconds", max_active_seconds),
                       ("max_lifetime_seconds", max_lifetime_seconds),
                       ("idle_timeout_seconds", idle_timeout_seconds)):
        if value is not None:
            body[key] = value
    return await _call(
        "deploy_model", "POST", "/models/deploy", note=note,
        args={"model_id": model_id or (plan or {}).get("model_id"),
              "target_instance_id": target_instance_id,
              "auto_launch": auto_launch, "purpose": purpose},
        body=body,
    )


@mcp.tool()
async def get_model_status(instance_id: str, model_id: str = "",
                           port: int | None = None, note: str = "") -> dict:
    """Is the model on this instance answering, and verified for agents?
    `ready` = its API answers; `agent_ready` = a real tool call came back
    (false with `probe_error` when it did not, null while `agent_probe`
    is running).
    `gives_embeddings`: it cannot chat, agent_ready stays false.
    `context_window_reported` is what the server says, or null."""
    params: dict = {}
    if model_id:
        params["model_id"] = model_id
    if port:
        params["port"] = port
    return await _call(
        "get_model_status", "GET", f"/instances/{instance_id}/model",
        note=note, args={"instance_id": instance_id, **params},
        params=params or None,
    )


@mcp.tool()
async def load_lora_adapter(instance_id: str, lora_name: str, lora_path: str,
                            port: int | None = None, note: str = "") -> dict:
    """Load a LoRA adapter on a RUNNING vllm-serve or sglang-serve server,
    without restarting it.

    lora_path is a path ON THE INSTANCE and must be inside /data/outputs/
    (where axolotl-finetune writes adapters) or /data/models/. Once loaded
    the adapter is a model name of its own: send requests to the /v1
    gateway with `model` set to lora_name and they run on the adapter,
    while the base model keeps answering to its own name. The server must
    have been started with enable_lora set. `port` picks the server when
    the instance runs more than one."""
    body: dict = {"lora_name": lora_name, "lora_path": lora_path}
    if port is not None:
        body["port"] = port
    return await _call(
        "load_lora_adapter", "POST", f"/instances/{instance_id}/loras/load",
        note=note, args={"instance_id": instance_id, **body}, body=body,
    )


@mcp.tool()
async def unload_lora_adapter(instance_id: str, lora_name: str,
                              port: int | None = None,
                              note: str = "") -> dict:
    """Unload a LoRA adapter from a running model server by name. The base
    model and other adapters are untouched."""
    body: dict = {"lora_name": lora_name}
    if port is not None:
        body["port"] = port
    return await _call(
        "unload_lora_adapter", "POST",
        f"/instances/{instance_id}/loras/unload",
        note=note, args={"instance_id": instance_id, **body}, body=body,
    )


@mcp.tool()
async def get_gateway_metrics(limit: int = 50, protocol: str = "",
                              note: str = "") -> dict:
    """What the /v1 gateway has served: the newest requests (protocol,
    requested and resolved model, instance, status, token counts, time to
    first token, tokens per second, tool calls and repairs), totals per
    protocol and model, and each replica's last-read load.

    A null field means "not measured", never zero: a request that was not
    streamed has no ttft_ms or tokens_per_sec, and a server that reported
    no usage has no token counts. `protocol` filters to one of openai_chat,
    anthropic_messages, openai_responses, embeddings."""
    params: dict = {"limit": limit}
    if protocol:
        params["protocol"] = protocol
    return await _call(
        "get_gateway_metrics", "GET", "/gateway/metrics", note=note,
        args=params, params=params,
    )


@mcp.tool()
async def list_run_capsules(limit: int = 20, group_id: str = "",
                            note: str = "") -> dict:
    """List durable execution records, newest first, including capsules whose
    mutable job history has been cleared. Each entry includes lineage, frozen
    environment intent, terminal status, runtime, and known cost.
    `integrity_verified` here covers the SUBMISSION record only; whether a
    run's result still matches its own hash is checked by get_run_capsule
    (`result_integrity_verified`), because that check reads the whole log.

    group_id (from serve_on_cluster or run_on_cluster) lists only the
    members of that cluster group, one capsule per node."""
    params: dict[str, Any] = {"limit": limit}
    if group_id:
        params["group_id"] = group_id
    return await _call(
        "list_run_capsules", "GET", "/run-capsules", note=note,
        args=dict(params), params=params,
    )


@mcp.tool()
async def get_run_capsule(capsule_id: str, log_tail: int | None = 200,
                          note: str = "") -> dict:
    """Get an immutable run record: frozen template and normalized
    parameters, hashes, inputs, environment, logs, outputs, cost, and
    lineage. `integrity_verified` and `result_integrity_verified` say
    whether the submission and the result still match their hashes (the
    result one is null until the run has settled).

    A long run's log is megabytes, so only its last `log_tail` lines come
    back (default 200) and `logs_omitted` counts the rest;
    `result.log_line_count` and `result.logs_sha256` always describe the
    whole log. Pass log_tail=null for every line, or use
    export_run_capsule.

    An id that starts with ac_ is an Agent Run Capsule (list_agent_capsules):
    it comes with its patch, its metrics and its newest 4 turns, long texts
    cut; `turns_left_out` counts the others. export_run_capsule has all of
    it."""
    if capsule_id.startswith("ac_"):
        answer = await _call("get_run_capsule", "GET", f"/agent-capsules/{capsule_id}",
                             note=note, args={"capsule_id": capsule_id})
        capsule = answer.get("capsule")
        if isinstance(capsule, dict):
            turns = capsule.get("trajectory") or []
            capsule["trajectory"] = [
                _in_short(turn, by_model=turn.get("role") == "assistant")
                for turn in turns[-4:]]
            capsule["turns_left_out"] = max(0, len(turns) - 4)
            capsule["final_git_patch"] = _cut(capsule.get("final_git_patch"), 5_000)
        return answer
    params = {} if log_tail is None else {"log_tail": log_tail}
    answer = await _call(
        "get_run_capsule", "GET", f"/run-capsules/{capsule_id}",
        note=note, args={"capsule_id": capsule_id, **params},
        params=params or None,
    )
    result = (answer.get("capsule") or {}).get("result")
    if log_tail is not None and result and result.get("logs"):
        result["logs"] = [_cut(line) for line in result["logs"]]
    return answer


@mcp.tool()
async def replay_run_capsule(capsule_id: str, note: str = "") -> dict:
    """Create a parent-linked job from a capsule's frozen workload. The old
    dependency wait graph is not reattached; an unavailable pinned instance
    is refused instead of silently moving the run."""
    return await _call(
        "replay_run_capsule", "POST",
        f"/run-capsules/{capsule_id}/replay", note=note,
        args={"capsule_id": capsule_id}, body={},
    )


@mcp.tool()
async def export_run_capsule(capsule_id: str, format: str = "json",
                             note: str = "") -> dict:
    """Export a run capsule, or an Agent Run Capsule (id ac_...), as
    portable JSON or human-readable Markdown. It is the whole record, which
    can be very long."""
    kind = "agent-capsules" if capsule_id.startswith("ac_") else "run-capsules"
    return await _call(
        "export_run_capsule", "GET",
        f"/{kind}/{capsule_id}/export", note=note,
        args={"capsule_id": capsule_id, "format": format},
        params={"format": format}, text_response=True,
    )


@mcp.tool()
async def save_template(yaml_text: str = "", copy_of: str = "",
                        changes: dict[str, str] | None = None, note: str = "") -> dict:
    """Create or update a CUSTOM job template from raw YAML, so a workflow
    you have proven by hand becomes a one-click recipe the user can rerun
    from the Jobs page without any agent involved. Validated exactly like
    bundled templates (image, command with {{param}} placeholders, parameter
    schema; volume mounts only under /workspace/ephemeral or {persistent};
    ports always loopback-bound). Prefer parameterizing over hardcoding: a
    template with good parameters serves the user forever.

    A job that is nearly right: copy_of="whisper-batch" returns its YAML
    under a free name and saves nothing. Then copy_of with changes saves the
    copy, without the whole text sent back: {"text that is in it once":
    "what stands there instead"}."""
    if bool(yaml_text) == bool(copy_of) or (changes and not copy_of):
        return {"error": "Nothing was saved. Give yaml_text, or copy_of (with changes, "
                         "if it is to be saved)."}
    if copy_of:
        copy = await _call(
            "save_template", "POST", f"/templates/{quote(copy_of, safe='')}/copy",
            note=note, args={"copy_of": copy_of, **({"changes": len(changes)} if changes else {})},
            body={"changes": changes or {}})
        if "yaml" not in copy:
            return copy
        if not changes:
            return {**copy, "saved": False}
        yaml_text = copy["yaml"]
    answer = await _call(
        "save_template", "POST", "/templates/custom",
        note=note, args={"yaml": f"({len(yaml_text)} chars)"},
        body={"yaml": yaml_text},
    )
    return {"saved": True, **_template_in_short(answer["template"])} if "template" in answer else answer


@mcp.tool()
async def generate_training_config(spec: str, dataset: str, brain: str,
                                   student_model: str = "",
                                   note: str = "") -> dict:
    """Turn a plain-words distillation goal into an axolotl LoRA training
    config, written by a model and checked by the backend.

    `spec` is what the student should learn, in the user's words, e.g.
    "distill film-shot tagging into a 3B LoRA that fits an A10". `dataset`
    is the bare filename of the curated training set under
    <filesystem>/synthesized (llm-judge writes kept-<name>.jsonl there).
    `brain` is a ref from the backend's brain registry: "cli:claude",
    "cli:codex", "cli:gemini", "api:<name>", "local:<endpoint>/<model>", or
    "instance:<instance_id>" for a model already served on a GPU.
    `student_model` optionally pins the base model; leave it empty and the
    brain picks from Manifold's curated shelf of small open bases.

    REVIEW ONLY: nothing is written to the filesystem and no training
    starts. Show the returned YAML to the user first. When they approve,
    upload it with upload_file to configs/<name>.yaml (the response's
    suggested_path) and then run_job axolotl-finetune. `advisories` lists
    things worth saying out loud before they spend a GPU hour.

    The backend rejects a config that names an unvetted base model, points
    at a path the job does not mount, or asks to run remote code; the error
    says which. That is a real rejection, not a hiccup: fix the spec or the
    brain's answer, do not retry blindly."""
    return await _call(
        "generate_training_config", "POST", "/distill/config",
        note=note,
        args={"dataset": dataset, "brain": brain,
              "student_model": student_model,
              "spec": f"({len(spec)} chars)"},
        body={"spec": spec, "dataset": dataset, "brain": brain,
              "student_model": student_model},
        # A CLI brain is allowed to think for up to 280s server-side, and a
        # slow model of one's own writes longer (Phase 350); the client's
        # default 60s would abandon the call mid-answer.
        request_timeout=900.0,
    )


@mcp.tool()
async def delete_template(name: str, note: str = "") -> dict:
    """Delete a CUSTOM template by name. Bundled templates cannot be
    deleted; if the custom one was overriding a bundled name, the bundled
    version is restored."""
    return await _call(
        "delete_template", "DELETE", f"/templates/custom/{name}",
        note=note, args={"name": name},
    )


@mcp.tool()
async def run_command(instance_id: str, command: str, timeout: float = 45,
                      max_output_chars: int = 20_000, note: str = "") -> dict:
    """Run ONE shell command on the instance over the managed SSH connection
    and return {exit_code, stdout, stderr}. Full shell parity, but audited:
    every command lands in the user's activity log with its exit code, which
    raw SSH would not. `timeout` is at most 50 s. A command that takes longer
    goes on: `still_running` is true, you get what it printed so far, and
    detached_status with the `handle` waits for the rest. From an stdout or
    stderr longer than max_output_chars (at most 65,536) the middle is left
    out, and a line there says how much (`truncated` is true). Use this for
    the quick real commands in between: inspecting files, checking
    nvidia-smi, preparing directories. Anything longer belongs in a job (run_job
    streams logs and survives restarts) or in run_detached: do NOT
    hand-roll `nohup ... &` or `sleep` here. detached_status and
    stream_job_logs do the waiting."""
    timeout = max(1.0, min(float(timeout), 50.0))
    return await _or_wait(await _call(
        "run_command", "POST", f"/instances/{instance_id}/run",
        note=note, args={"instance_id": instance_id, "command": command[:200]},
        body={"command": command, "timeout": timeout,
              "max_output_chars": max(200, min(int(max_output_chars), 65_536))},
        request_timeout=_in_time(timeout + 10.0),
    ), instance_id)


@mcp.tool()
async def run_detached(instance_id: str, command: str, purpose: str = "",
                       note: str = "") -> dict:
    """Start LONG work on the instance - a transfer, a compile, a bootstrap,
    anything that outlasts run_command's 50s cap - and return immediately
    with a handle. The command runs under setsid on the box, so it survives
    the SSH connection, this call, and even a backend restart; its exit
    code is recorded when it finishes.

    THIS ALSO PROTECTS THE BOX. While the command runs it counts as
    activity, so the idle sweep will not reap the instance mid-transfer even
    at 0% GPU. You need neither polling nor set_keep_alive for it.

    `purpose` is what the work IS, in words - it appears in the activity
    verdict every other agent sees, so a good purpose is how your box
    avoids being mistaken for a stray. To wait for the end, call
    detached_status(handle, wait_seconds=...); the full log is at
    ~/.manifold/detached/<handle>.log on the instance."""
    body = {"command": command, "note": purpose}
    return await _or_wait(await _call(
        "run_detached", "POST", f"/instances/{instance_id}/run-detached",
        note=note,
        args={"instance_id": instance_id, "command": command[:200],
              "purpose": purpose},
        body=body,
    ), instance_id)


@mcp.tool()
async def detached_status(instance_id: str, handle: str = "",
                          wait_seconds: float = 0, after: int = 0,
                          note: str = "") -> dict:
    """Where a detached command stands: `state` is running | exited (with
    exit_code) | vanished | unreachable. Without a handle, a list of the
    newest detached commands on the instance: each one's handle, its note
    (your `purpose`; a launch's setup script has bootstrap:<launch id>), and
    when it started and ended. exited_at null means it had not ended when
    Manifold last looked.

    To WAIT for the end, set wait_seconds (at most 50, in Claude Code 1500):
    it answers as soon as the command has ended. `log_tail` is the end of the
    output, with after=next_after of the last answer only what is new.

    Read the states literally. VANISHED means it ended and HOW is not
    knowable (a reboot, an external kill) - it is not a normal exit and not
    an error code. UNREACHABLE is a state of the connection, not the
    command: the work may well still be running; retry rather than
    concluding it stopped."""
    if not handle:
        answer = await _call("detached_status", "GET",
                             f"/instances/{instance_id}/detached",
                             note=note, args={"instance_id": instance_id})
        for row in answer.get("detached") or []:
            _without_command(row)
        return answer
    seconds = _seconds(wait_seconds)
    return _without_command(await _wait(
        "detached_status", f"/instances/{instance_id}/detached/{handle}",
        lambda answer: answer.get("state") not in ("running", "unreachable"),
        note=note, seconds=seconds, params={"after": max(0, int(after))},
        args={"instance_id": instance_id, "handle": handle, "wait_seconds": seconds}))


def _without_command(row: dict) -> dict:
    """A setup script can be 16 KB, and it is where an `export TOKEN=...`
    line gets written."""
    row.pop("command", None)
    return row


@mcp.tool()
async def get_job_status(task_id: str, note: str = "") -> dict:
    """Job state (queued|running|succeeded|failed|skipped), exit code and output
    paths. waiting_reason: why it is still queued, or that its machine does
    not answer. To wait for the end: stream_job_logs."""
    return await _call(
        "get_job_status", "GET", f"/tasks/{task_id}",
        note=note, args={"task_id": task_id},
    )


@mcp.tool()
async def cancel_job(task_id: str, confirm_owner: str = "", note: str = "") -> dict:
    """Stop a job, queued or running; also how a model server is stopped. The
    machine goes on and bills, except an auto-managed job's own. `launch` in
    the answer: a machine being started for this job that goes on too
    (cancel_launch, or terminate_instance). For your own jobs; confirm_owner
    as in terminate_instance."""
    return await _call(
        "cancel_job", "POST", f"/tasks/{task_id}/cancel",
        note=note, args={"task_id": task_id, "confirm_owner": confirm_owner},
        params={"confirm_owner": confirm_owner} if confirm_owner else None,
    )


@mcp.tool()
async def get_job_logs(task_id: str, tail: int = 100, note: str = "") -> dict:
    """The last `tail` log lines of a job (live while it runs). From a line
    over 1,000 characters the middle is left out, and it says so; once the
    job has ended, export_run_capsule has every line whole."""
    answer = await _call(
        "get_job_logs", "GET", f"/tasks/{task_id}/logs",
        note=note, args={"task_id": task_id, "tail": tail},
        params={"tail": tail},
    )
    if "lines" in answer:
        answer["lines"] = _log_in_short(answer["lines"])
    return answer


# -- storage ---------------------------------------------------------------------


@mcp.tool()
async def list_filesystems(note: str = "") -> dict:
    """Persistent filesystems with their regions. Filesystems are
    region-locked: an instance can only mount one in its own region.
    saved_copies: what files of ended machines (ephemeral-backup/) took when
    last measured. They stay, and bill, until deleted."""
    return await _call("list_filesystems", "GET", "/filesystems", note=note)


@mcp.tool()
async def list_volumes(note: str = "") -> dict:
    """GCP data volumes: persistent disks that survive the instance they are
    attached to, mounted at /lambda/nfs/<name> exactly like a Lambda
    filesystem. READ ONLY here - creating and deleting a volume is a
    dashboard action, because a volume bills from the moment it exists (by
    PROVISIONED size, attached or not) and deleting one is unrecoverable.

    Three things a volume is NOT, and they matter when you plan:
      - it is ZONAL. `zone` on each row is the only zone an instance can
        attach it from, so passing it to launch_gpu pins the region too.
        GPU capacity varies by zone, so a volume can end up somewhere the
        GPU you want is unavailable - that is a real trap, not a hint.
      - it attaches to ONE instance at a time. `attached_to` is the
        holder's id; a launch naming a held volume is refused, not queued.
      - it has NO bytes_used: nothing outside the instance can read a
        detached disk. `last_known_contents` is what was last seen on it;
        `size_gb` is what was provisioned, which is also what bills.

    To use one, pass its name as launch_gpu's `filesystem` with
    provider="gcp" and its own `zone` as the region. Manifold formats it on
    first use; a launch whose volume could not be mounted FAILS."""
    return await _call("list_volumes", "GET", "/volumes", note=note)


@mcp.tool()
async def create_filesystem(name: str, region: str, note: str = "") -> dict:
    """Create a persistent filesystem in a region (e.g. before launching in
    a region that has capacity but no filebase yet). Creation is free;
    storage bills by the GB-month actually used. Region must be one of the
    codes from list_launch_options / the regions the account can see."""
    return await _call(
        "create_filesystem", "POST", "/filesystems", note=note,
        args={"name": name, "region": region},
        body={"name": name, "region": region},
    )


async def _connected_instance_for_fs(filesystem: str | None) -> tuple | None:
    """A connected instance that CARRIES `filesystem` (or any, if None), as
    (instance_id, filesystem_name). None when nothing suitable is connected.
    Lets file browsing ride the SSH connection with no S3 keys.

    Carries, not mounts: an instance's `filesystems` list is Lambda's
    registry on Lambda and ATTACHED disks on GCP, and attached is not
    mounted. This client cannot tell the difference and does not pretend to
    - the backend asserts the mount on the browse itself and refuses with a
    409 rather than listing an empty boot-disk directory as if the volume
    were empty."""
    listing = await _call("list_persistent_files", "GET", "/instances", note="")
    for inst in listing.get("instances", []):
        if inst.get("connection_state") != "connected":
            continue
        mounts = inst.get("filesystems") or []
        if filesystem is None:
            if mounts:
                return inst["id"], mounts[0]
        elif filesystem in mounts:
            return inst["id"], filesystem
    return None


def _one_level(stored: dict) -> dict:
    """What GET /storage/folder says, in the form in which an instance lists a folder."""
    entries = []
    for f in stored["folders"]:
        entry = {"name": f["name"], "is_dir": True, "files": f["files"],
                 "size_bytes": f["size_bytes"], "modified": f["last_modified"]}
        if "machine" in f:          # in ephemeral-backup/
            entry["saved_from"] = f["machine"]
        entries.append(entry)
    for f in stored["files"]:
        entries.append({"name": f["key"].rpartition("/")[2], "is_dir": False,
                        "size_bytes": f["size_bytes"], "modified": f["last_modified"]})
    cut = {"only_first": stored["only_first"]} if "only_first" in stored else {}
    return {"path": stored["folder"].rstrip("/"), "entries": entries, **cut}


def _listing_in_short(answer: dict, key: str) -> dict:
    """A directory listing with at most 200 entries, and how many more there
    are: a folder of training images has thousands."""
    entries = answer.get(key) or []
    if len(entries) > 200:
        # `only_first`: the storage has more than the backend read.
        others = len(entries) - 200
        if answer.pop("only_first", None):
            others = f"more than {others}"
        answer.update({key: entries[:200], "left_out": others})
    return answer


@mcp.tool()
async def list_persistent_files(
    prefix: str = "", filesystem: str | None = None, note: str = ""
) -> dict:
    """Browse one directory level of a persistent filesystem: `prefix` is the
    folder, relative to the filesystem, e.g. "outputs/images".

    If a connected instance mounts the filesystem, this browses over its SSH
    connection and needs NO S3 keys. Otherwise it asks Lambda's storage, which
    needs no instance but the S3 keys in Settings, and says how much is in
    each folder. If `filesystem` is omitted and exactly one exists (or one
    instance is connected), it is used.

    At most 200 entries are listed; `left_out` counts the others (find or ls
    with run_command looks for one by name)."""
    # 1) Keyless path: a connected instance that mounts this filesystem.
    hit = await _connected_instance_for_fs(filesystem)
    if hit is not None:
        instance_id, fs_name = hit
        # The persistent root there is /lambda/nfs (the filesystem's
        # PARENT), so its first path segment is the filesystem name; prepend
        # it to keep `prefix` filesystem-relative like the S3 path.
        sub = "/".join(p for p in [fs_name, prefix.strip("/")] if p)
        result = await _call(
            "list_persistent_files", "GET",
            f"/instances/{instance_id}/files/list",
            note=note, args={"filesystem": fs_name, "prefix": prefix},
            params={"root_name": "persistent", "path": sub},
        )
        if "error" not in result:
            result["filesystem"] = fs_name
            result["source"] = f"instance:{instance_id} (ssh, no S3 keys)"
        return _listing_in_short(result, "entries")

    # 2) S3 fallback (needs keys; works with no instance running).
    if filesystem is None:
        listing = await _call(
            "list_persistent_files", "GET", "/filesystems", note="",
        )
        if listing.get("error"):
            # "available: (none)" would say that there are none.
            await _audit("list_persistent_files",
                         {"prefix": prefix}, note, listing["error"])
            return listing
        names = [f["name"] for f in listing.get("filesystems", [])]
        if len(names) != 1:
            result = {
                "error": f"Specify `filesystem`; available: {', '.join(names) or '(none)'}"
            }
            await _audit("list_persistent_files",
                         {"prefix": prefix}, note, result["error"])
            return result
        filesystem = names[0]
    # One level, like the instance's answer. Until Phase 650 these were the first
    # files of everything below, and with a model cache none but that was seen.
    folder = "/".join(p for p in prefix.split("/") if p)
    result = await _call(
        "list_persistent_files", "GET", "/storage/folder",
        note=note, args={"filesystem": filesystem, "prefix": prefix},
        params={"filesystem": filesystem, "folder": folder and f"{folder}/"},
    )
    if "error" not in result:
        result = {"filesystem": filesystem, "source": "Lambda's storage, no instance needed",
                  **_one_level(result)}
        if folder and not result["entries"]:
            result["hint"] = f"No file's name begins with {folder}/, so there is no such folder, or it is empty."
    # No S3 keys AND no connected instance: point at the keyless route.
    if result.get("error") and "credential" in result["error"].lower():
        result["hint"] = (
            "No S3 Files keys configured. Launch or connect an instance that "
            "mounts this filesystem, then this browses it over SSH with no keys."
        )
    return _listing_in_short(result, "entries")


# Stands in the place of an instance's id when none is connected: a filesystem,
# whose files Lambda hands out and takes without a machine (Phase 509).
NO_MACHINE = "filesystem "
# Such a transfer that goes on, by the local_path and remote_path that were asked
# for. A machine that is connected meanwhile does not make another one of it.
_without_machine: dict[tuple[str, str], tuple[str, str]] = {}


def _goes_without_machine(args: dict, place: tuple[str, str], task: asyncio.Task) -> None:
    asked = args["local_path"], args["remote_path"]
    _without_machine[asked] = place
    task.add_done_callback(lambda _task: _without_machine.pop(asked, None))


def _filesystem_of(target: str) -> str | None:
    return target.removeprefix(NO_MACHINE) if target.startswith(NO_MACHINE) else None


async def _pick_place(instance_id: str | None, path: str, tool: str, note: str,
                      args: dict) -> tuple[str, str] | dict:
    """Where a file goes to or comes from: (instance, path there). Without an
    id it is the one connected instance, and with none the filesystem itself."""
    if instance_id:
        return instance_id, path
    if (asked := (args["local_path"], path)) in _without_machine:
        return _without_machine[asked]
    listing = await _call(tool, "GET", "/instances", note="", args={})
    if listing.get("error"):
        # An unreachable backend must surface as exactly that - reporting
        # "connected instances: (none)" here would present a dead backend
        # as a healthy account with nothing running.
        return listing
    connected = [i["id"] for i in listing.get("instances", [])
                 if i.get("connection_state") == "connected"]
    if len(connected) == 1:
        return connected[0], path
    if connected:
        found = f"Specify `instance_id`; connected instances: {', '.join(connected)}"
    else:
        found = await _on_a_filesystem(path, tool)
        if isinstance(found, tuple):
            return found
        others = ", ".join(i["id"] for i in listing.get("instances", []))
        found = (f"No instance is connected"
                 f"{f' (there, but not connected: {others})' if others else ''}. {found}")
    await _audit(tool, args, note, found)
    return {"error": found}


async def _on_a_filesystem(path: str, tool: str) -> tuple[str, str] | str:
    """The place of a path that is not on an instance's own disk, or why it has none."""
    if {".", ".."} & set(path.split("/")):
        # In an address they would lead to another route of Manifold.
        return f"{path} is no place on a filesystem: write it without . and .."
    if path.startswith("/lambda/nfs/"):
        name, _, key = path.removeprefix("/lambda/nfs/").partition("/")
        return NO_MACHINE + name, key.lstrip("/")
    if path.startswith(("/", "~")):
        return f"{path} is on an instance's own disk, so one has to run for it."
    listing = await _call(tool, "GET", "/filesystems", note="")
    if listing.get("error"):
        return listing["error"]
    names = [f["name"] for f in listing.get("filesystems", [])]
    if len(names) == 1:
        return NO_MACHINE + names[0], path
    return (f"Say which filesystem is meant, with remote_path=/lambda/nfs/<name>/{path}: "
            f"{', '.join(names)}" if names else "And there is no filesystem.")


async def _stored(filesystem: str, prefix: str) -> dict:
    """The files of a filesystem whose path begins so, without a machine."""
    try:
        resp = await _http().get(
            "/storage/files", params={"filesystem": filesystem, "prefix": prefix},
            timeout=httpx.Timeout(None, connect=10.0))
    except httpx.HTTPError as exc:
        raise _FileStopped(_broke_off("the files could not be listed", exc), final=True)
    if resp.status_code >= 400:
        raise _FileStopped(
            f"No instance is connected, so this goes through Lambda's S3 file "
            f"access. {_error_text(resp, resp.content)}", final=True)
    return resp.json()


async def _stored_tree(filesystem: str, path: str) -> dict:
    """What `_tree` says, of a filesystem without a machine."""
    key = path.strip("/")
    # Its own name is the first of all that begin with it.
    for file in (await _stored(filesystem, key))["files"][:1] if key else []:
        if file["key"] == key:
            return {"kind": "file", "size": file["size_bytes"],
                    "modified": _seconds_of(file["last_modified"])}
    prefix = f"{key}/" if key else ""
    found = await _stored(filesystem, prefix)
    if not found["files"]:
        raise _FileStopped(f"there is no {key or 'file'} on {filesystem}", final=True)
    if "only_first" in found:
        raise _FileStopped(f"{path} has more than {found['only_first']:,} files. Download "
                           f"the folders in it one by one", final=True)
    return {"kind": "folder", "links": [], "left_out": [], "files": [
        [file["key"].removeprefix(prefix), file["size_bytes"],
         _seconds_of(file["last_modified"])]
        for file in found["files"] if not file["key"].endswith("/")]}


def _seconds_of(moment: str) -> int:
    return int(datetime.fromisoformat(moment).timestamp())


def _stored_url(key: str) -> str:
    return f"/storage/files/{quote(key)}"


# upload_file and download_file answer this long before their client gives up:
# the piece that is on its way has to end first.
FILE_MARGIN_SECONDS = 10.0
# Up to this size there is nothing to go on from: what is sent again after a
# break is as much (uploads.WRITE_BYTES in the backend).
UPLOAD_SMALL_BYTES = 8 * 1024 * 1024
# After a break: how often it is tried without getting further, and how soon.
# Of uploads and downloads.
FILE_TRIES = 20
FILE_RETRY_SECONDS = 10.0
# So long the call that comes to ask is told that a folder has arrived. After
# that the same call sends it again.
ARRIVED_SINCE_SECONDS = 900.0


class _FileStopped(Exception):
    """`final`: trying again changes nothing."""

    def __init__(self, message: str, final: bool = False):
        super().__init__(message)
        self.final = final


def _broke_off(what: str, exc: httpx.HTTPError) -> str:
    said = f"{what}: {str(exc) or type(exc).__name__}"
    return (f"{said.rstrip('.')}. {_unreachable_hint()}"
            if isinstance(exc, httpx.ConnectError) else said)


class _File:
    """What is sent of a local file: its bytes."""

    params: dict[str, Any] = {}           # of the request that carries them

    def __init__(self, local_path: str):
        now = os.stat(local_path)
        self.local_path = local_path
        self.total = now.st_size
        self.version: Any = (now.st_size, now.st_mtime_ns)

    def blocks(self, start: int = 0):
        """Its bytes from `start` on, a piece at a time."""
        with open(self.local_path, "rb") as file:
            file.seek(start)
            while block := file.read(1024 * 1024):
                yield block


class _Folder:
    """What is sent of a local folder: one tar archive (Phase 176). It is made
    while it is sent, so it needs no room on this disk. The same files give
    the same bytes, so what broke off goes on where it stopped."""

    params = {"unpack": True}

    def __init__(self, local_path: str):
        self.local_path = local_path
        self.parts: list[tuple[bytes, str, int]] = []   # header, file, its size
        self.files = self.content = 0
        self.left_out: list[str] = []
        self.version: Any = []
        for root, folders, files in os.walk(local_path, onerror=_raise):
            here = os.path.relpath(root, local_path)
            for name in sorted(folders + files):
                self._add(os.path.normpath(os.path.join(here, name)),
                          name in folders)
            folders[:] = sorted(f for f in folders if not _stays_here(f))
            if len(self.parts) > FOLDER_FILES:
                raise _FileStopped(
                    f"{local_path} has more than {FOLDER_FILES:,} files. Pack "
                    f"it into one archive and upload that")
        # A tar ends with 1024 zeros.
        self.total = 1024 + sum(len(header) + _padded(size)
                                for header, _file, size in self.parts)

    def _add(self, name: str, is_folder: bool) -> None:
        file = os.path.join(self.local_path, name)
        now = os.lstat(file)
        info = tarfile.TarInfo(name.replace(os.sep, "/"))
        info.mode, info.mtime = now.st_mode & 0o777, int(now.st_mtime)
        link = os.path.islink(file)
        if _stays_here(os.path.basename(name)) or not (
                self._stays_inside(file) if link else
                is_folder or os.path.isfile(file)):
            self.left_out.append(name)
            return
        if link:
            info.type = tarfile.SYMTYPE
            info.linkname = os.readlink(file).replace(os.sep, "/")
        elif is_folder:
            # Unpacking the files makes the folders. On the instance one of
            # them may be a link to another disk, and it stays one.
            if os.listdir(file):
                return
            info.type = tarfile.DIRTYPE
        else:
            if not os.access(file, os.R_OK):
                raise _FileStopped(f"cannot read {file}. Nothing was sent")
            info.size = now.st_size
            self.files += 1
            self.content += info.size
        self.version.append((name, now.st_size, now.st_mtime_ns, info.linkname))
        self.parts.append((info.tobuf(), file, info.size))

    def one_by_one(self) -> list[tuple[str, str, int]]:
        """(name, path here, size) of each file, for a place where nobody unpacks
        an archive. Links have no place there and are left out."""
        single = []
        for (name, *_rest, link), (_header, file, size) in zip(self.version, self.parts):
            if link:
                self.left_out.append(name)
            elif not os.path.isdir(file):
                single.append((name, file, size))
        return single

    def _stays_inside(self, link: str) -> bool:
        target = os.readlink(link)
        folder = os.path.realpath(self.local_path)
        there = os.path.realpath(link)
        return not os.path.isabs(target) and there.startswith(folder + os.sep)

    def blocks(self, start: int = 0):
        """The archive's bytes from `start` on, a piece at a time."""
        held = bytearray()
        for block in self._pieces(start):
            held += block
            if len(held) >= 1024 * 1024:
                yield bytes(held)
                held.clear()
        yield bytes(held)

    def _pieces(self, start: int):
        for header, file, size in self.parts:
            length = len(header) + _padded(size)
            if start < length:
                yield header[start:]
                yield from _content(file, size, max(0, start - len(header)))
            start = max(0, start - length)
        yield bytes(1024 - start)


# Of a folder these are not sent: what is made anew on the instance, and the
# files that hold keys. The answer names them.
NOT_SENT = {".git", "node_modules", ".venv", "venv", "__pycache__", ".DS_Store"}
FOLDER_FILES = 100_000


def _stays_here(name: str) -> bool:
    return name in NOT_SENT or name == ".env" or (
        name.startswith(".env.")
        and not name.endswith((".example", ".sample", ".template")))


def _padded(size: int) -> int:
    return -(-size // 512) * 512          # tar works in blocks of 512 bytes


def _content(path: str, size: int, start: int):
    if start < size:
        with open(path, "rb") as file:
            file.seek(start)
            while start < size:
                block = file.read(min(1024 * 1024, size - start))
                if not block:
                    raise _FileStopped(f"{path} got shorter while it was sent")
                start += len(block)
                yield block
    yield bytes(_padded(size) - max(start, size))


def _raise(exc: OSError) -> None:
    raise exc


def _is_a_piece(path: str) -> bool:
    """Is this file one piece of a larger one, as `split` makes them (big.aa,
    big.ab, ... or big.00, big.01, ...)? Only when they lie side by side and
    this one is not larger than the first."""
    stem = path[:-2]
    first, second = (("aa", "ab") if path[-2:].isalpha() else ("00", "01"))
    try:
        size = os.path.getsize(stem + first)
        return (os.path.getsize(path) <= size > 0
                and os.path.getsize(stem + second) <= size)
    except OSError:
        return False


class _OneByOne:
    """What to say to an agent that moves the files of one folder one at a time
    (Phase 478): in one real session 89 of its 105 transfers were that, and 18
    uploads were pieces of files that it had split first. Each thing is said
    once for a folder."""

    WITHIN_SECONDS = 600.0
    FROM_THE_NTH = 3

    def __init__(self):
        self.seen: dict[tuple, dict[str, float]] = {}
        self.said: set[tuple] = set()

    def hint(self, tool: str, target: str, path: str) -> str | None:
        folder, name = os.path.split(path.rstrip("/"))
        key = (tool, target, folder)
        if tool == "upload_file" and _is_a_piece(path):
            if (*key, "pieces") in self.said:
                return None
            self.said.add((*key, "pieces"))
            return (f"{name} looks like one piece of a file that was split. Send "
                    f"the whole file instead: one call takes a file of any size, "
                    f"compares it, and goes on where it stopped after a break.")
        now = time.monotonic()
        lately = {other: at for other, at in self.seen.get(key, {}).items()
                  if now - at < self.WITHIN_SECONDS}
        self.seen[key] = lately | {name: now}
        if len(self.seen[key]) < self.FROM_THE_NTH or key in self.said:
            return None
        self.said.add(key)
        how = ("give it as local_path, or a folder that holds only what is to be "
               "sent" if tool == "upload_file" else
               "give it as remote_path, and only what is new or different comes")
        return (f"These are {len(self.seen[key])} files of {folder or 'one folder'}, "
                f"one at a time. A whole folder is ONE call: {how}.")


_one_by_one = _OneByOne()


def _source(local_path: str) -> "_File | _Folder":
    if os.path.isdir(local_path):
        return _Folder(local_path)
    if os.path.exists(local_path) and not os.path.isfile(local_path):
        raise _FileStopped(f"{local_path} is neither a file nor a folder")
    return _File(local_path)


class _Upload:
    """One file or folder on its way to an instance. It goes on between the
    calls of upload_file, which start it, wait for it and say how far it is."""

    running: dict[tuple[str, str], "_Upload"] = {}
    # Folders that arrived after a call had answered "not yet", for the call
    # that comes to ask. A file is looked at on the instance instead.
    arrived_since: dict[tuple[str, str], "_Upload"] = {}
    files_are_compared = True

    def __init__(self, target: str, path: str, source: "_File | _Folder"):
        self.key = (target, path)
        self.source = source
        self.local_path = source.local_path
        self.total = source.total
        self.asked_again = False          # a call said "ask again"
        self.accepted = False             # the instance said it may come
        self.arrived = self.sent = 0
        self.problem = ""
        self.began = time.monotonic()
        self.running[self.key] = self
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> dict:
        try:
            result = await self._until_there()
            if self.asked_again and not (
                    self.files_are_compared and isinstance(self.source, _File)):
                self.arrived_since[self.key] = self
                self.ended = time.monotonic()
            return result
        finally:
            if self.running.get(self.key) is self:
                del self.running[self.key]

    async def _until_there(self) -> dict:
        furthest = tries = 0
        while True:
            try:
                return await self._send()
            except _FileStopped as exc:
                self.problem = str(exc)
                if exc.final:                   # it could not be unpacked
                    return {"error": f"{self.problem} All of it did arrive and "
                                     f"is kept as {self.key[1]}.part, so the same "
                                     f"call is quick the next time."}
            try:
                now = await asyncio.to_thread(_source, self.local_path)
            except (OSError, _FileStopped):
                return {"error": f"cannot read {self.local_path} any more"}
            if now.version != self.source.version:
                return {"error": f"{self.local_path} changed while it was "
                                 f"being uploaded. Call again to send it "
                                 f"as it is now."}
            tries = 1 if self.arrived > furthest else tries + 1
            furthest = max(furthest, self.arrived)
            if not self.accepted or tries > FILE_TRIES:
                kept = (f" (what arrived is kept, about {self.arrived} of "
                        f"{self.total} bytes; call again to go on)"
                        if self.arrived else "")
                return {"error": self.problem + kept}
            await asyncio.sleep(FILE_RETRY_SECONDS)

    async def _send(self) -> dict:
        there: dict = {}
        if self.total > UPLOAD_SMALL_BYTES:
            there = await self._request("GET", checksums=True)
            self.accepted = True
        self.arrived = there.get("arrived_bytes", 0)
        try:
            start, whole = await asyncio.to_thread(
                _sha256, self.source, self.arrived)
        except OSError as exc:
            raise _FileStopped(f"cannot read {self.local_path}: {exc}")
        if there.get("file_sha256") == whole:
            return {"path": there["path"], "bytes": self.total, "complete": True}
        if there.get("arrived_sha256") != start:
            self.arrived = 0              # the start of another file
        self.sent = self.arrived
        self.began, self.problem = time.monotonic(), ""
        answer = await self._request("PUT", self._bytes(), offset=self.sent,
                                     sha256=whole, **self.source.params)
        if not answer.get("complete"):
            raise _FileStopped("the file got shorter while it was sent")
        if isinstance(self.source, _Folder):
            return self._folder_answer(answer)
        return answer

    def _folder_answer(self, answer: dict) -> dict:
        if not answer.get("unpacked"):
            return {"error": f"the running Manifold app is older than this tool "
                             f"and cannot unpack a folder. The archive is on the "
                             f"instance as {answer['path']}. Restart or update "
                             f"the app"}
        result = {"path": answer["path"], "files": self.source.files,
                  "bytes": self.source.content, "complete": True}
        if self.source.left_out:
            result["left_out"] = self.source.left_out[:20]
            if len(self.source.left_out) > 20:
                result["left_out_count"] = len(self.source.left_out)
        return result

    async def _bytes(self):
        blocks = self.source.blocks(self.sent)
        while block := await asyncio.to_thread(next, blocks, b""):
            yield block
            self.sent += len(block)

    async def _request(self, method: str, content=None, **params) -> dict:
        try:
            return await _upload_request(self.key, method, content,
                                         total=self.total, **params)
        except OSError as exc:
            raise _FileStopped(f"cannot read {self.local_path}: {exc}")

    def progress(self) -> dict:
        result = {"complete": False, "bytes_sent": self.sent,
                  "total_bytes": self.total}
        if self.problem:
            result["problem"] = f"{self.problem}. Trying again."
        result["detail"] = _goes_on("upload_file", self.sent - self.arrived,
                                    self.total - self.sent, self.began)
        return result


class _StoredUpload(_Upload):
    """The same to a filesystem without a machine (Phase 509). Manifold hands
    each file on in parts and tries again by itself when Lambda is away, so a
    failure here is one that stays."""

    files_are_compared = False

    def __init__(self, target: str, path: str, source: "_File | _Folder"):
        super().__init__(target, path, source)
        if isinstance(source, _Folder):
            self.total = source.content

    async def _send(self) -> dict:
        target, path = self.key
        filesystem = _filesystem_of(target)
        single = ([(f"{path}/{name}".lstrip("/"), file, size)
                   for name, file, size in self.source.one_by_one()]
                  if isinstance(self.source, _Folder) else
                  [(path, self.local_path, self.total)])
        # Whatever is wrong with the access is said before anything is sent.
        try:
            await _stored(filesystem, path)
        except _FileStopped as exc:
            raise _FileStopped(str(exc))        # `final` has another meaning here
        for done, (key, file, size) in enumerate(single):
            try:
                resp = await _http().put(
                    _stored_url(key), content=self._blocks_of(file),
                    params={"filesystem": filesystem, "total": size, "replace": True},
                    timeout=httpx.Timeout(None, connect=10.0))
                problem = (_error_text(resp, resp.content)
                           if resp.status_code >= 400 else "")
            except httpx.HTTPError as exc:
                problem = _broke_off("upload failed", exc)
            except OSError as exc:
                problem = f"cannot read {file}: {exc}"
            if problem:
                raise _FileStopped(problem + (
                    f" ({done} of {len(single)} files are there)" if done else ""))
        answer = {"path": f"/lambda/nfs/{filesystem}/{path}", "bytes": self.total,
                  "complete": True, "unpacked": True}
        if isinstance(self.source, _Folder):
            answer = self._folder_answer(answer)
        answer.pop("unpacked", None)
        return answer | {"detail": "Sent without an instance: the size was compared and not "
                                   "the SHA-256, and no file is marked as executable."}

    async def _blocks_of(self, file: str):
        blocks = _File(file).blocks()
        while block := await asyncio.to_thread(next, blocks, b""):
            yield block
            self.sent += len(block)


def _goes_on(tool: str, came: int, left: int, began: float) -> str:
    rate = came / max(time.monotonic() - began, 1)
    how_long = (f"About {max(1, round(left / rate / 60))} min left at this "
                f"speed. " if rate > 0 else "")
    return (f"{how_long}It goes on by itself while this session is open. Call "
            f"{tool} again with the same arguments to wait for it.")


async def _upload_request(key: tuple[str, str], method: str, content=None,
                          **params) -> dict:
    target, path = key
    try:
        # No limit on the answer: it comes when the file is written and
        # compared. The backend notices a dead link by itself.
        resp = await _http().request(
            method, f"/instances/{target}/files/upload", content=content,
            params={"path": path, **params},
            timeout=httpx.Timeout(None, connect=10.0))
    except httpx.HTTPError as exc:
        raise _FileStopped(_broke_off("upload failed", exc))
    try:
        answer = resp.json()
    except ValueError:
        answer = None
    # An app from before Phase 138 knows only POST here. It answers a GET
    # with the 404 page of its website, every other 404 is JSON.
    if resp.status_code == 405 or (resp.status_code == 404 and answer is None):
        raise _FileStopped("the running Manifold app is older than this "
                             "tool; restart or update it")
    if answer is None:
        answer = {"detail": resp.text.strip()[:300]}
    if resp.status_code >= 400:
        raise _FileStopped(str(answer.get("detail")
                                 or f"HTTP {resp.status_code}"),
                           final=resp.status_code == 422)
    return answer


def _sha256(source: "_File | _Folder", first: int) -> tuple[str | None, str]:
    """The SHA-256 of the first `first` bytes (None for none) and of all."""
    digest, start = hashlib.sha256(), None
    for block in source.blocks():
        if 0 < first <= len(block):
            digest.update(block[:first])
            start, block = digest.hexdigest(), block[first:]
            first = 0
        digest.update(block)
        first = max(0, first - len(block))
    return start, digest.hexdigest()


@mcp.tool()
async def upload_file(local_path: str, remote_path: str = "inbox/",
                      instance_id: str | None = None, stop: bool = False,
                      note: str = "") -> dict:
    """Upload a file or a whole folder of any size from THIS machine to an
    instance. remote_path ending in '/' keeps the name; a relative path is on
    the persistent filesystem. Without instance_id: the one connected instance,
    or with none the filesystem itself (needs Lambda's S3 keys).

    A folder is ONE call, not one for each file. It is merged into
    remote_path. `left_out` names what was not sent (.git, node_modules,
    virtual environments, .env files): give one as local_path if needed.

    complete=true: all of it is there and its SHA-256 was compared: do not
    split a file or check it. A large one answers complete=false after 40 s
    (in Claude Code after 25 min) and goes on by itself: call again with the
    SAME arguments to wait. What broke off goes on where it stopped.
    stop=true gives an upload up and removes what had arrived.

    REFUSED (409) while the filesystem is not mounted: wait for the launch to
    go active and retry."""
    args = {"local_path": local_path, "remote_path": remote_path,
            "instance_id": instance_id}
    try:
        source = await asyncio.to_thread(_source, local_path)
        if isinstance(source, _Folder) and not source.parts:
            raise _FileStopped(f"there is nothing to send in {local_path}")
    except (OSError, _FileStopped) as exc:
        result = {"error": f"local file not found: {local_path}"
                  if isinstance(exc, FileNotFoundError) else str(exc)}
        await _audit("upload_file", args, note, result["error"])
        return result
    picked = await _pick_place(instance_id, remote_path, "upload_file", note, args)
    if isinstance(picked, dict):
        return await _or_wait(picked, instance_id)
    target, path = picked
    stored = _filesystem_of(target) is not None
    if remote_path.endswith("/"):
        path += os.path.basename(os.path.abspath(local_path))
    if isinstance(source, _Folder) and not stored:
        path += "/.manifold-upload.tar"
    upload = _Upload.running.get((target, path))
    since = _Upload.arrived_since.pop((target, path), None)
    if (upload is None and since is not None and not stop
            and since.source.version == source.version
            and since.local_path == local_path):
        ago = time.monotonic() - since.ended
        if ago < ARRIVED_SINCE_SECONDS:
            result = {**since.task.result()}
            if "error" not in result:
                result["detail"] = f"It was all there {ago:.0f} seconds ago."
            await _audit("upload_file", args, note, _upload_audit(result))
            return result
    if upload is not None and (stop or upload.source.version != source.version
                               or upload.local_path != local_path):
        upload.task.cancel()
        await asyncio.wait({upload.task})
        if not stop:
            upload = None
    if stop:
        try:
            left = not stored and (
                await _upload_request((target, path), "DELETE"))["removed"]
            result = ({"stopped": True} if upload or left else
                      {"error": f"no upload to {path} is running, and nothing "
                                f"of one is left there"})
        except _FileStopped as exc:
            result = {"error": f"{exc} What had arrived may still be there, "
                               f"as {path}.part."}
        await _audit("upload_file", args, note, result.get("error", "stopped"))
        return result
    upload = upload or (_StoredUpload if stored else _Upload)(target, path, source)
    if stored:
        _goes_without_machine(args, picked, upload.task)
    await asyncio.wait({upload.task}, timeout=_call_seconds() - FILE_MARGIN_SECONDS)
    if not upload.task.done():
        upload.asked_again = True
        await _audit("upload_file", args, note,
                     f"in progress: {upload.sent}/{upload.total} bytes")
        return upload.progress()
    result = upload.task.result()
    await _audit("upload_file", args, note, _upload_audit(result))
    if "error" not in result and not isinstance(source, _Folder) and (
            hint := _one_by_one.hint("upload_file", target,
                                     os.path.abspath(local_path))):
        result = {**result, "hint": hint}
    return await _or_wait(result, target)


class _Kept:
    """A file or folder on its way to Manifold, which keeps it for a job (Phase
    493). It goes on between the calls of run_job, and the same one that is
    asked for again is not sent again."""

    known: dict[str, "_Kept"] = {}

    def __init__(self, source: "_File | _Folder"):
        self.source = source
        self.sent = 0
        self.began = time.monotonic()
        self.task = asyncio.create_task(self._send())

    async def _send(self) -> dict:
        """{"id": ...}, or {"error": ...}"""
        try:
            resp = await _http().request(
                "POST", "/job-files", content=self._bytes(),
                params={"total": self.source.total},
                timeout=httpx.Timeout(None, connect=10.0))
            answer = resp.json()
        except httpx.HTTPError as exc:
            return {"error": _broke_off(f"{self.source.local_path} was not sent", exc)}
        except (OSError, _FileStopped) as exc:
            return {"error": f"cannot read {self.source.local_path}: {exc}"}
        except ValueError:
            answer = {}
        if resp.status_code != 201 or "id" not in answer:
            return {"error": str(answer.get("detail") or (
                "the running Manifold app is older than this tool; restart or "
                "update it" if resp.status_code in (404, 405) else
                f"HTTP {resp.status_code}"))}
        return {"id": answer["id"]}

    async def _bytes(self):
        blocks = self.source.blocks()
        while block := await asyncio.to_thread(next, blocks, b""):
            yield block
            self.sent += len(block)


def _job_files(files: dict[str, str]) -> "dict[str, _File | _Folder]":
    """What goes to which place on the filesystem of a job."""
    coming = {}
    for file, local_path in files.items():
        if file.endswith("/"):          # into that folder, with its own name
            file += os.path.basename(os.path.abspath(local_path))
        source = _source(local_path)
        if isinstance(source, _Folder) and not source.parts:
            raise _FileStopped(f"there is nothing to send in {local_path}")
        if file in coming:
            raise _FileStopped(f"two files are for {file}")
        coming[file] = source
    return coming


async def _keep(coming: "dict[str, _File | _Folder]", seconds: float) -> dict:
    """{"ids": ...} when Manifold has them all. Until then what run_job answers."""
    sending = {}
    for file, source in coming.items():
        path = os.path.abspath(source.local_path)
        one = _Kept.known.get(path)
        if one is None or one.source.version != source.version or (
                one.task.done() and "error" in one.task.result()):
            if one is not None:
                one.task.cancel()
            one = _Kept.known[path] = _Kept(source)
        sending[file] = one
    await asyncio.wait({one.task for one in sending.values()}, timeout=seconds)
    done = {file: one.task.result() for file, one in sending.items() if one.task.done()}
    if problems := [answer["error"] for answer in done.values() if "error" in answer]:
        return {"error": f"Nothing was queued: {problems[0]}"}
    if len(done) == len(sending):
        return {"ids": {file: answer["id"] for file, answer in done.items()}}
    every = list({id(one): one for one in sending.values()}.values())
    sent, total = sum(one.sent for one in every), sum(one.source.total for one in every)
    return {"queued": False, "bytes_sent": sent, "total_bytes": total,
            "detail": "NOTHING IS QUEUED YET: its files are still being sent. "
                      + _goes_on("run_job", sent, total - sent,
                                 min(one.began for one in every))}


def _forget_kept(coming: "dict[str, _File | _Folder]") -> None:
    for source in coming.values():
        _Kept.known.pop(os.path.abspath(source.local_path), None)


def _upload_audit(result: dict) -> str:
    return (f"rejected: {result['error']}" if "error" in result else
            f"ok: {result['bytes']} bytes -> {result['path']}")


# A file that was another one so often when it had come is written to all the
# time.
DOWNLOAD_CHANGES = 3
# What a download leaves free on this computer (app/disk.py has the reason).
KEEP_FREE_BYTES = 500_000_000


class _FileChanged(Exception):
    pass


class _Download:
    """One file on its way from an instance. Like an upload it goes on
    between the calls of its tool. It is `<name>.part` until the instance has
    compared all of it with its own file."""

    running: dict[str, "_Download"] = {}        # by where the file goes

    def __init__(self, target: str, path: str, local_path: str):
        self.source = (target, path)
        self.local_path = local_path
        self.part = local_path + ".part"
        self.total: int | None = None           # not known before it answers
        self.found = self.arrived = 0
        self.problem = ""
        self.began = time.monotonic()
        self.running[local_path] = self
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> dict:
        furthest = tries = changes = 0
        try:
            if await self._is_here():
                return {"local_path": self.local_path,
                        "bytes": self.arrived, "complete": True}
            while True:
                try:
                    await self._get()
                    await self._get(max_bytes=0)      # is it still that file?
                    os.replace(self.part, self.local_path)
                    return {"local_path": self.local_path,
                            "bytes": self.arrived, "complete": True}
                except _FileChanged:
                    os.remove(self.part)
                    changes += 1
                    if changes == DOWNLOAD_CHANGES:
                        return {"error": (
                            f"{self.source[1]} changed on the instance each "
                            f"time it was downloaded. Wait until nothing "
                            f"writes to it, or copy it there and download "
                            f"the copy.")}
                    continue
                except _FileStopped as exc:
                    self.problem, final = str(exc), exc.final
                tries = 1 if self.arrived > furthest else tries + 1
                furthest = max(furthest, self.arrived)
                if final or self.total is None or tries > FILE_TRIES:
                    kept = (f" (what arrived is kept, {self.arrived} bytes; "
                            f"call again to go on)" if self.arrived else "")
                    return {"error": self.problem + kept}
                await asyncio.sleep(FILE_RETRY_SECONDS)
        except OSError as exc:
            return {"error": f"cannot write {self.part}: {exc}"}
        finally:
            if self.running.get(self.local_path) is self:
                del self.running[self.local_path]

    async def _is_here(self) -> bool:
        """Did all of it come already, for example between two calls that wait
        for it? The instance compares it with its own file."""
        if os.path.exists(self.part) or not os.path.isfile(self.local_path):
            return False
        size = os.path.getsize(self.local_path)
        there = await self._ask_size()
        if there != size:
            return False
        _, have = await asyncio.to_thread(_sha256, _File(self.local_path), 0)
        self.arrived = size
        return await self._ask_size(offset=size, sha256=have) == size

    async def _ask_size(self, **params) -> int | None:
        """How large it is there, and with `sha256` whether it is the same.
        None: no, or nobody can say."""
        target, path = self.source
        try:
            resp = await _http().get(
                f"/instances/{target}/files/download",
                params={"path": path, "max_bytes": 0, **params},
                timeout=httpx.Timeout(None, connect=10.0))
        except httpx.HTTPError:
            return None
        if resp.status_code != 200 or (
                resp.headers.get("X-Offset-SHA256") != params.get("sha256")):
            return None
        return int(resp.headers["X-File-Size"])

    async def _get(self, **params) -> None:
        """Ask for what comes behind the bytes that are here. The instance
        compares those with its own file first."""
        target, path = self.source
        have = None
        there = os.path.exists(self.part)
        self.found = self.arrived = os.path.getsize(self.part) if there else 0
        if there:
            _, have = await asyncio.to_thread(_sha256, _File(self.part), 0)
            params["sha256"] = have
        self.began = time.monotonic()
        try:
            # No limit on the answer: comparing takes as long as it takes. The
            # backend notices a dead link by itself.
            async with _http().stream(
                    "GET", f"/instances/{target}/files/download",
                    params={"path": path, "offset": self.arrived, **params},
                    timeout=httpx.Timeout(None, connect=10.0)) as resp:
                if resp.status_code in (412, 416):
                    raise _FileChanged
                if resp.status_code >= 400:
                    raise _FileStopped(_error_text(resp, await resp.aread()))
                if have and resp.headers.get("X-Offset-SHA256") != have:
                    raise _FileStopped("the running Manifold app is older than "
                                       "this tool; restart or update it", final=True)
                self.problem = ""
                if params.get("max_bytes") == 0:
                    return
                self.total = int(resp.headers["X-File-Size"])
                await self._write(resp)
        except httpx.HTTPError as exc:
            raise _FileStopped(_broke_off("download interrupted", exc))
        if self.arrived < self.total:
            raise _FileStopped("download interrupted: it ended too soon")

    async def _write(self, resp: httpx.Response) -> None:
        free = shutil.disk_usage(os.path.dirname(self.part)).free - KEEP_FREE_BYTES
        if self.total - self.arrived > free:
            raise OSError(f"it does not fit on this computer: "
                          f"{self.total - self.arrived} more bytes are coming, and "
                          f"{max(0, free)} can be used")
        with open(self.part, "ab") as file:
            async for block in resp.aiter_bytes():
                file.write(block)
                self.arrived += len(block)

    def progress(self) -> dict:
        result: dict = {"complete": False, "bytes_done": self.arrived}
        if self.total is not None:
            result["total_bytes"] = self.total
        if self.problem:
            result["problem"] = f"{self.problem}. Trying again."
        result["detail"] = _goes_on(
            "download_file", self.arrived - self.found,
            (self.total or 0) - self.arrived, self.began)
        return result


class _StoredFile(_Download):
    """The same from a filesystem without a machine (Phase 509). Manifold goes on
    by itself after a break and never mixes two versions of a file, so all of it
    is asked for at once. `there`: its size and time, when they are known."""

    def __init__(self, target: str, path: str, local_path: str, there: dict | None = None):
        super().__init__(target, path, local_path)
        self.there = there

    async def _is_here(self) -> bool:
        if self.there is None or not os.path.isfile(self.local_path):
            return False
        here = os.stat(self.local_path)
        self.arrived = here.st_size
        return (here.st_size, int(here.st_mtime)) == (
            self.there["size"], self.there["modified"])

    async def _get(self, **params) -> None:
        if params:              # whether it is still that file: Manifold looked
            return
        target, key = self.source
        self.found = self.arrived = 0
        self.began = time.monotonic()
        if os.path.exists(self.part):
            os.remove(self.part)
        try:
            async with _http().stream(
                    "GET", _stored_url(key), params={"filesystem": _filesystem_of(target)},
                    timeout=httpx.Timeout(None, connect=10.0)) as resp:
                if resp.status_code >= 400:
                    raise _FileStopped(_error_text(resp, await resp.aread()), final=True)
                self.total = int(resp.headers["Content-Length"])
                await self._write(resp)
        except httpx.HTTPError as exc:
            self.arrived = 0
            if os.path.exists(self.part):
                os.remove(self.part)
            raise _FileStopped(_broke_off("download interrupted", exc), final=True)
        if not self.total:
            open(self.part, "wb").close()
        if self.there:
            os.utime(self.part, (self.there["modified"],) * 2)


def _one_file(target: str, path: str, place: str, there: dict | None = None) -> _Download:
    if _filesystem_of(target) is None:
        return _Download(target, path, place)
    return _StoredFile(target, path.lstrip("/"), place, there)


class _FolderDownload:
    """A folder on its way from an instance (Phase 177). Small files come
    together in archives, a large one as a download of its own. Each gets its
    name when all of it is here. A file with the size and the time that the
    instance names is here already, so after a break, or when the same is
    asked again later, only the rest comes."""

    def __init__(self, target: str, path: str, place: str):
        self.source = (target, path)
        self.local_path = place
        self.total: int | None = None                   # not known before it answers
        self.found = self.arrived = 0                   # bytes
        self.large: _Download | None = None             # the one that comes now
        self.refused: set[str] = set()                  # links that lead out
        self.problem = ""
        self.began = time.monotonic()
        _Download.running[place] = self
        self.task = asyncio.create_task(self._run())

    async def _run(self) -> dict:
        tries = 0
        try:
            while True:
                before = self.arrived
                try:
                    await self._fetch(await self._look())
                    return await self._answer()
                except _FileStopped as exc:
                    self.problem = str(exc)
                    if exc.final or self.total is None:
                        return {"error": self.problem}
                tries = 1 if self.arrived > before else tries + 1
                if tries > FILE_TRIES:
                    return {"error": f"{self.problem} (what arrived is in "
                                     f"place, {self.arrived} of {self.total} "
                                     f"bytes; call again to go on)"}
                await asyncio.sleep(FILE_RETRY_SECONDS)
        except OSError as exc:
            return {"error": f"cannot write into {self.local_path}: {exc}"}
        finally:
            if _Download.running.get(self.local_path) is self:
                del _Download.running[self.local_path]

    async def _look(self) -> dict:
        tree = await _tree(*self.source)
        if tree["kind"] != "folder":
            raise _FileStopped(f"{self.source[1]} is no longer a folder on the "
                               f"instance", final=True)
        return tree

    async def _fetch(self, tree: dict) -> None:
        os.makedirs(self.local_path, exist_ok=True)
        sorted_out = await asyncio.to_thread(self._compare, tree)
        missing = sorted_out["other"]
        coming = _bytes(missing)
        self.total = coming + _bytes(sorted_out["same"])
        self.found = self.arrived = self.total - coming
        self.began, self.problem = time.monotonic(), ""
        free = shutil.disk_usage(self.local_path).free - KEEP_FREE_BYTES
        if missing and coming + FOLDER_ARCHIVE_BYTES > free:
            raise OSError(f"it does not fit on this computer: {coming} more bytes "
                          f"are coming, and {max(0, free)} can be used")
        links = [[name, 0, 0] for name in tree["links"]
                 if self._is_inside(name) and name not in self.refused
                 and not os.path.lexists(os.path.join(self.local_path, name))]
        # Without a machine nobody makes an archive.
        most = FOLDER_ARCHIVE_BYTES if _filesystem_of(self.source[0]) is None else -1
        small = [file for file in missing if file[1] <= most]
        for some in _by_size(small + links):
            await self._fetch_archive(some)
        for name, size, modified in missing:
            if size > most:
                await self._fetch_large(name, size, modified)

    def _compare(self, tree: dict) -> dict[str, list]:
        """The files there by what is here under their names: the "same" file,
        a "newer" one (somebody worked on it here), some "other" or none. What
        would land "outside" of the folder is not taken: the names come from
        another machine. Nor is a "twin", whose place another one has."""
        found: dict[str, list] = {"same": [], "newer": [], "other": [], "outside": [],
                                  "twin": []}
        inside: dict[str, bool] = {}
        twins = self._twins([name for name, *_ in tree["files"]])
        for file in tree["files"]:
            name, size, modified = file
            if name in twins:
                found["twin"].append(file)
                continue
            folder = os.path.dirname(name)
            if folder not in inside:
                inside[folder] = self._is_inside(os.path.join(folder, "x"))
            if not inside[folder] or not self._is_name(name):
                found["outside"].append(file)
                continue
            try:
                here = os.stat(os.path.join(self.local_path, name))
            except (FileNotFoundError, NotADirectoryError):
                found["other"].append(file)
                continue
            if here.st_size == size and int(here.st_mtime) == modified:
                found["same"].append(file)
            else:
                found["newer" if int(here.st_mtime) > modified else "other"].append(file)
        return found

    def _twins(self, names: list[str]) -> set[str]:
        """A Mac and Windows take "Model.pt" and "model.pt" for one file, and
        the second was written over the first (Phase 299). The names that have
        no place of their own here."""
        first: dict[str, str] = {}
        twins = {name for name in sorted(names)
                 if first.setdefault(name.casefold(), name) != name}
        if not twins:
            return twins
        probe = os.path.join(self.local_path, FOLDER_ONE_FILE)
        open(probe, "wb").close()
        same = os.path.lexists(os.path.join(self.local_path, FOLDER_ONE_FILE.upper()))
        os.remove(probe)
        return twins if same else set()

    @staticmethod
    def _is_name(name: str) -> bool:
        # Windows cannot have every name that Linux has: "10:30.log" there is
        # a part of the file "10".
        reserved = getattr(os.path, "isreserved", None)
        if reserved and (os.sep in name or reserved(name)):
            return False
        return os.path.basename(name) not in ("", os.curdir, os.pardir)

    def _is_inside(self, name: str) -> bool:
        folder = os.path.realpath(self.local_path)
        place = os.path.realpath(os.path.dirname(os.path.join(folder, name)))
        return self._is_name(name) and (
            place == folder or place.startswith(os.path.join(folder, "")))

    async def _fetch_large(self, name: str, size: int, modified: int) -> None:
        target, path = self.source
        place = os.path.join(self.local_path, name)
        os.makedirs(os.path.dirname(place), exist_ok=True)
        self.large = large = _one_file(target, f"{path.rstrip('/')}/{name}", place)
        try:
            await asyncio.wait({large.task})
        finally:
            if not large.task.done():           # this folder was given up
                large.task.cancel()
                await asyncio.wait({large.task})
        self.large = None
        if large.task.cancelled():
            raise _FileStopped(f"{name}: its download was stopped", final=True)
        result = large.task.result()
        if "error" in result:                   # it has tried often enough
            raise _FileStopped(f"{name}: {result['error']}", final=True)
        os.utime(place, (modified, modified))
        self.arrived += size

    async def _fetch_archive(self, some: list) -> None:
        target, path = self.source
        names = [name for name, *_ in some]
        archive = os.path.join(self.local_path, FOLDER_ARCHIVE)
        try:
            async with _http().stream(
                    "POST", f"/instances/{target}/files/archive",
                    json={"path": path, "names": names},
                    timeout=httpx.Timeout(None, connect=10.0)) as resp:
                if resp.status_code >= 400:
                    raise _FileStopped(_error_text(resp, await resp.aread()))
                with open(archive, "wb") as file:
                    async for block in resp.aiter_bytes():
                        file.write(block)
            unpacking = asyncio.ensure_future(
                asyncio.to_thread(self._unpack, archive, set(names)))
            try:
                await asyncio.shield(unpacking)
            finally:
                if not unpacking.done():        # nothing stops a thread
                    await asyncio.wait({unpacking})
        except httpx.HTTPError as exc:
            raise _FileStopped(_broke_off("download interrupted", exc))
        except (tarfile.TarError, EOFError, zlib.error) as exc:
            raise _FileStopped(f"download interrupted: the archive is not whole "
                               f"({exc})")
        finally:
            for left in (archive, os.path.join(self.local_path, FOLDER_ONE_FILE)):
                if os.path.lexists(left):
                    os.remove(left)
        self.arrived += _bytes(some)

    def _unpack(self, archive: str, asked: set[str]) -> None:
        half = os.path.join(self.local_path, FOLDER_ONE_FILE)
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if name not in asked or member.isdir():
                    continue
                if os.path.lexists(half):       # may be a link to another file
                    os.remove(half)
                try:
                    # Refuses devices, and what is or points outside.
                    safe = tarfile.data_filter(member, self.local_path)
                    tar.extract(safe.replace(name=FOLDER_ONE_FILE, deep=False),
                                self.local_path, filter="fully_trusted")
                except tarfile.FilterError:
                    self.refused.add(name)
                    continue
                except (OSError, KeyError):
                    if not member.issym():      # Windows may forbid links
                        raise
                    self.refused.add(name)
                    continue
                place = os.path.join(self.local_path, name)
                os.makedirs(os.path.dirname(place), exist_ok=True)
                os.replace(half, place)

    async def _answer(self) -> dict:
        """What is here, compared with what is there now."""
        tree = await self._look()
        found = await asyncio.to_thread(self._compare, tree)
        result: dict = {"local_path": self.local_path,
                        "files": len(found["same"]),
                        "bytes": _bytes(found["same"]), "complete": True}
        for key, names in (
                ("changed_meanwhile", [name for name, *_ in found["other"]
                                       if name not in self.refused]),
                ("kept_newer_here", [name for name, *_ in found["newer"]]),
                ("left_out", tree["left_out"] + sorted(self.refused)
                 + [name for name, *_ in found["outside"]]),
                ("same_name_here", [name for name, *_ in found["twin"]])):
            if names:
                result[key] = names[:20]
            if len(names) > 20:
                result[f"{key}_count"] = len(names)
        if found["twin"]:
            result["detail"] = (
                "This computer takes names that differ only in upper and lower case "
                "for one file. Those in same_name_here did not come: download each "
                "with a local_path of its own.")
        return result

    def progress(self) -> dict:
        arrived = self.arrived + (self.large.arrived if self.large else 0)
        result: dict = {"complete": False, "bytes_done": arrived}
        if self.total is not None:
            result["total_bytes"] = self.total
        problem = self.problem or (self.large.problem if self.large else "")
        if problem:
            result["problem"] = f"{problem}. Trying again."
        result["detail"] = _goes_on("download_file", arrived - self.found,
                                    (self.total or 0) - arrived, self.began)
        return result


# So much of a folder comes in one archive, and a larger file by itself. After
# a break no more than this is sent again.
FOLDER_ARCHIVE_BYTES = 64 * 1024 * 1024
FOLDER_ARCHIVE_FILES = 5_000
FOLDER_ARCHIVE = ".manifold-download.tar.gz"
FOLDER_ONE_FILE = ".manifold-download.part"


def _bytes(files: list) -> int:
    return sum(size for _name, size, _modified in files)


def _by_size(files: list) -> list[list]:
    """The files in groups, one for each archive."""
    groups: list[list] = []
    for file in files:
        if not groups or len(groups[-1]) == FOLDER_ARCHIVE_FILES or (
                held + file[1] > FOLDER_ARCHIVE_BYTES):
            groups.append([])
            held = 0
        groups[-1].append(file)
        held += file[1]
    return groups


async def _tree(target: str, path: str, **params) -> dict:
    """What is below a folder on the instance; with `check` only whether it is
    one. {"kind": "file"} when it is not, or when an app from before Phase 177
    does not know the question."""
    if (filesystem := _filesystem_of(target)) is not None:
        return await _stored_tree(filesystem, path)
    try:
        resp = await _http().get(f"/instances/{target}/files/tree",
                                 params={"path": path, **params},
                                 timeout=httpx.Timeout(None, connect=10.0))
    except httpx.HTTPError as exc:
        raise _FileStopped(_broke_off("download interrupted", exc))
    if resp.status_code == 404:
        return {"kind": "file"}
    if resp.status_code >= 400:
        raise _FileStopped(_error_text(resp, resp.content),
                           final=resp.status_code == 422)
    try:
        return resp.json()
    except ValueError:
        return {"kind": "file"}


def _error_text(resp: httpx.Response, body: bytes) -> str:
    try:
        detail = json.loads(body).get("detail")
    except (ValueError, AttributeError):
        detail = body.decode(errors="replace").strip()[:300]
    return str(detail or f"HTTP {resp.status_code}")


@mcp.tool()
async def download_file(remote_path: str, local_path: str,
                        instance_id: str | None = None, stop: bool = False,
                        note: str = "") -> dict:
    """Download a file or a whole folder (ONE call) of any size from an
    instance to THIS machine. A relative remote_path is on the persistent
    filesystem. With '/' at the end of local_path it keeps its name. Without
    instance_id: as for upload_file.

    Of a folder only what is new is sent. `kept_newer_here`: not replaced.

    complete=true: all of it is here. A large one answers complete=false like
    upload_file and goes on by itself: call again with the SAME arguments to
    wait. What broke off goes on where it stopped. stop=true gives it up."""
    args = {"remote_path": remote_path, "local_path": local_path,
            "instance_id": instance_id}
    into = local_path.endswith(("/", os.sep))
    place = os.path.abspath(os.path.expanduser(local_path))
    inside = os.path.join(place, os.path.basename(remote_path.rstrip("/")))
    file_place = inside if into or os.path.isdir(place) else place
    folder_place = inside if into else place
    if stop:
        return await _stop_download(file_place, folder_place, args, note)
    picked = await _pick_place(instance_id, remote_path, "download_file", note, args)
    if isinstance(picked, dict):
        return await _or_wait(picked, instance_id)
    target, path = picked
    tree = None
    try:
        # Asked again after each wait: another call may have begun it.
        while (download := _Download.running.get(folder_place)
               or _Download.running.get(file_place)) or tree is None:
            if download is None:
                tree = await _tree(target, path, check=True)
            elif download.source == picked:
                break
            else:
                download.task.cancel()
                await asyncio.wait({download.task})
        if download is None:
            os.makedirs(os.path.dirname(file_place), exist_ok=True)
            download = (
                _FolderDownload(target, path, folder_place)
                if tree["kind"] == "folder" else
                _one_file(target, path, file_place, tree))
            if _filesystem_of(target) is not None:
                _goes_without_machine(args, picked, download.task)
    except (OSError, _FileStopped) as exc:
        result = {"error": f"cannot write {file_place}: {exc}"
                  if isinstance(exc, OSError) else str(exc)}
        await _audit("download_file", args, note, f"rejected: {result['error']}")
        return await _or_wait(result, target)
    await asyncio.wait({download.task}, timeout=_call_seconds() - FILE_MARGIN_SECONDS)
    if not download.task.done():
        await _audit("download_file", args, note,
                     f"in progress: {download.arrived}/{download.total} bytes")
        return download.progress()
    result = ({"error": "another call stopped this download"}
              if download.task.cancelled() else download.task.result())
    await _audit("download_file", args, note,
                 f"rejected: {result['error']}" if "error" in result else
                 f"ok: {result['bytes']} bytes -> {result['local_path']}")
    if "error" not in result and not isinstance(download, _FolderDownload) and (
            hint := _one_by_one.hint("download_file", target, remote_path)):
        result = {**result, "hint": hint}
    return await _or_wait(result, target)


async def _stop_download(place: str, folder_place: str, args: dict,
                         note: str) -> dict:
    folder = _Download.running.get(folder_place)
    download = folder or _Download.running.get(place)
    if download is not None:
        download.task.cancel()
        await asyncio.wait({download.task})
    if isinstance(folder, _FolderDownload) and folder.large:
        place = folder.large.local_path
    left = os.path.exists(place + ".part")
    try:
        if left:
            os.remove(place + ".part")
        result: dict = ({"stopped": True} if download or left else
                        {"error": f"no download to {place} is running, and "
                                  f"nothing of one is left"})
        if isinstance(folder, _FolderDownload):
            result["detail"] = (f"The files that had arrived whole stay in "
                                f"{folder_place}.")
    except OSError as exc:
        result = {"error": f"stopped, but cannot remove {place}.part: {exc}"}
    await _audit("download_file", args, note, result.get("error", "stopped"))
    return result


@mcp.tool()
async def stream_job_logs(task_id: str, max_seconds: float | None = None,
                          after: int = -1, note: str = "") -> dict:
    """WAIT for a job and read what it wrote: answers when the job has ended,
    or after max_seconds (at most 50, in Claude Code 1500: the default).
    While `settled` is false, call again with after=next_after for the lines
    you have not seen, the newest 100 at most; get_job_logs with a larger
    `tail` has what lines_left_out counts. A model server never ends: ask
    get_model_status whether it is ready."""
    after = max(-1, int(after))
    seconds = _seconds(max_seconds)
    answer = await _wait(
        "stream_job_logs", f"/tasks/{task_id}/logs",
        lambda answer: answer.get("settled"), note=note, seconds=seconds,
        params={"after": after, "tail": 100},
        args={"task_id": task_id, "max_seconds": seconds, "after": after})
    if "lines" in answer:
        # A job's lines are numbered from 0 without a gap.
        seqs = [line["seq"] for line in answer["lines"]] or [after + 1]
        answer["count"] = len(answer["lines"])
        answer["lines_left_out"] = max(0, seqs[0] - after - 1)
        answer["next_after"] = max(seqs[-1], after) if answer["lines"] else after
        answer["lines"] = _log_in_short(answer["lines"])
    return answer


@mcp.tool()
async def stream_task_events(task_id: str, max_seconds: float | None = None,
                             note: str = "") -> dict:
    """Wait for a job like stream_job_logs, and return its lifecycle events
    (queued -> launched -> started -> finished/failed) instead of its log:
    every one, in order, with `settled`."""
    seconds = _seconds(max_seconds)
    args = {"task_id": task_id, "max_seconds": seconds}
    waited = await _wait(
        "stream_task_events", f"/tasks/{task_id}/logs",
        lambda answer: answer.get("settled"), note=note, seconds=seconds,
        params={"tail": 0}, args=args)
    if "settled" not in waited:
        return waited                   # refused, or no backend
    answer = await _call("stream_task_events", "GET", f"/tasks/{task_id}/events",
                         note=note, args=args, audit_to=[])
    if "events" in answer:
        answer |= {"count": len(answer["events"]), "settled": waited["settled"]}
    return answer


@mcp.tool()
async def get_pending_approvals(note: str = "") -> dict:
    """List actions waiting on a human Approve/Deny (gated launches or spend-heavy actions)."""
    return await _call("get_pending_approvals", "GET", "/approvals/pending", note=note)


@mcp.tool()
async def decide_approval(approval_id: str, approve: bool, note: str = "") -> dict:
    """Approve or reject a pending approval request. Decides this one call
    only: allowing a command for a whole harness session is for a person,
    in the Workbench or manifold-agent."""
    body = {"approve": approve}
    return await _call(
        "decide_approval", "POST", f"/approvals/{approval_id}",
        note=note, args={"approval_id": approval_id, "approve": approve}, body=body,
    )


@mcp.tool()
async def launch_cluster(
    instance_type: str,
    region: str,
    filesystem: str,
    node_count: int = 1,
    name: str = "",
    note: str = "",
    provider: str = "",
    mesh_mode: str = "",
) -> dict:
    """Launch a guarded GPU cluster: node_count identical machines.

    node_count=1 (the default) is one GPU workspace; the machine may itself
    hold several GPUs, which serving and training frameworks use inside it.
    node_count above 1 launches that many machines of the same type, on the
    same provider, in the same region, up to the backend's
    clusters.max_nodes. The whole cluster passes the spend and concurrency
    guards AS ONE request: either every node is admitted or none is, and a
    refusal leaves nothing behind. A cluster of N nodes bills N times the
    instance price.

    mesh_mode ("tailscale" or "wireguard") is how the nodes of a
    multi-node cluster will reach each other; empty lets the backend
    choose. The backend brings the mesh up by itself once every node is
    up, behind a host firewall on each node. IMPORTANT: until the cluster
    reports mesh_state "ready" (get_cluster_mesh_status) its nodes are NOT
    proven to reach each other, the cluster stays "provisioning", and
    nothing distributed should be started across them. A "degraded" mesh
    says why, per node and per pair; with wireguard that is often a cloud
    firewall that does not admit the mesh's UDP port, which the status
    names (the owner opens it; the backend never edits cloud firewalls).
    Multi-node is off unless the backend's clusters.max_nodes allows it.

    `provider` is normally left empty so the account's default cloud
    decides, exactly like launch_gpu; name one ("lambda", "gcp") only when
    the instance_type/region came from that cloud's catalog.
    """
    body = {
        "instance_type": instance_type,
        "region": region,
        "filesystem": filesystem,
        "node_count": node_count,
        "name": name,
    }
    if provider:
        body["provider"] = provider
    if mesh_mode:
        body["mesh_mode"] = mesh_mode
    return await _call("launch_cluster", "POST", "/clusters/launch", note=note, body=body)


@mcp.tool()
async def list_clusters(note: str = "") -> dict:
    """List GPU clusters and workspaces, terminated ones included."""
    return await _call("list_clusters", "GET", "/clusters", note=note)


@mcp.tool()
async def get_cluster_details(cluster_id: str, note: str = "") -> dict:
    """Get a cluster: its status (provisioning | active | degraded |
    failed | terminated) with status_detail saying why, its mesh fields,
    and per node (node_rank 0 is the head) the node's own status, its
    launch_status, its cloud instance id and its reason when not well."""
    return await _call("get_cluster_details", "GET", f"/clusters/{cluster_id}", note=note)


@mcp.tool()
async def get_cluster_mesh_status(cluster_id: str, note: str = "") -> dict:
    """Get the private mesh between a multi-node cluster's nodes, as the
    backend last checked it: mesh_mode, mesh_cidr, mesh_state (pending |
    configuring | ready | degraded) with mesh_error saying why, per node
    its mesh_ip, nccl_interface, state, host-firewall check and listener
    audit, and per ordered pair of nodes whether it is proven reachable
    (with the fix when a cloud firewall is in the way). Start distributed
    work only when mesh_state is "ready". A one-node cluster has no mesh.
    Fields nobody has checked yet are null, never a guess."""
    return await _call("get_cluster_mesh_status", "GET",
                       f"/clusters/{cluster_id}/mesh", note=note,
                       args={"cluster_id": cluster_id})


@mcp.tool()
async def serve_on_cluster(cluster_id: str, model_id: str, purpose: str,
                           engine_preference: str = "auto",
                           workload: str = "agent",
                           target_context: int = 0,
                           served_model_name: str = "", port: int = 8080,
                           allow_remote_code: bool = False,
                           allow_rdma_fabric: bool = False,
                           note: str = "") -> dict:
    """Serve ONE model across every node of a multi-node cluster.

    Only on a cluster whose mesh is proven (get_cluster_mesh_status says
    mesh_state "ready") and that runs nothing else. The backend plans it
    with the cluster as one machine (tensor parallel inside each node,
    pipeline parallel across the nodes, memory counted over every GPU) on
    vLLM or SGLang (engine_preference "auto", "vllm" or "sglang"; llama.cpp
    cannot span machines), then queues a head (node 0) and one worker per
    other node as ONE group: they start together, and if one fails the
    rest are stopped. The head's API binds 127.0.0.1 on node 0 and is
    reached only through the backend's SSH forward. Once it answers, the
    model is listed by the gateway's /v1/models under `served_model` and
    served on /v1/chat/completions, /v1/messages and /v1/responses.

    purpose (required) says what the GPUs are for; it lands in the audit
    log. allow_rdma_fabric lets NCCL use an InfiniBand/RoCE fabric if a
    node has one; that traffic does not cross the encrypted mesh, so it is
    off unless you need it. Returns the group id, every member task and
    the plan; poll get_job_status on the head task."""
    body: dict = {"model_id": model_id, "purpose": purpose,
                  "engine_preference": engine_preference,
                  "workload": workload, "port": port,
                  "allow_remote_code": allow_remote_code,
                  "allow_rdma_fabric": allow_rdma_fabric}
    if target_context:
        body["target_context"] = target_context
    if served_model_name:
        body["served_model_name"] = served_model_name
    return await _call("serve_on_cluster", "POST",
                       f"/clusters/{cluster_id}/serve", note=note,
                       args={"cluster_id": cluster_id, **body}, body=body)


@mcp.tool()
async def run_on_cluster(cluster_id: str, template: str,
                         parameters: dict | None = None, purpose: str = "",
                         note: str = "") -> dict:
    """Run a cluster template as ONE group across every node of a
    multi-node cluster whose mesh is ready: ray-cluster (a Ray head and
    workers; reach it with run_command on the head node), deepspeed-cluster
    (torchrun training on every node), or vllm-cluster / sglang-cluster
    with parameters you choose (serve_on_cluster plans those for you).

    `parameters` are shared by every node. The per-node ones (node rank,
    node count, this node's and the head's mesh address, the mesh
    interface, the role) are filled in by the backend from the proven mesh;
    setting one is refused. Members start together, and if one fails the
    others are stopped. Only one group runs on a cluster at a time."""
    body = {"template": template, "parameters": parameters or {},
            "purpose": purpose}
    return await _call("run_on_cluster", "POST",
                       f"/clusters/{cluster_id}/jobs", note=note,
                       args={"cluster_id": cluster_id, **body}, body=body)


@mcp.tool()
async def terminate_cluster(cluster_id: str, force: bool = False,
                            confirm_owner: str = "", lose_home_files: bool = False,
                            note: str = "") -> dict:
    """Safely terminate every node of a cluster, all nodes at once.

    With force=false each node's unsaved scratch files are rescued first.
    A node whose files cannot be saved is LEFT RUNNING and reported with
    outcome "blocked" and its unpersisted_files; the other nodes still go
    down, and `terminated` is true only when every node is down. Save the
    files (or pass force=true to accept the loss) and call this again:
    nodes already down are reported as such and not touched again. A node
    whose machine creation was in flight reports "create_unconfirmed"
    until the backend has found out whether a machine was started.

    While a node's home folder, which is never saved, holds results, the
    answer is blocked=true with their paths (n1:~/...), and nothing was done:
    move them to /workspace/ephemeral, or pass lose_home_files=true.

    Only terminate clusters you launched: another principal's cluster is
    refused with its owner's name, and confirm_owner=<that name> overrides
    when you are sure."""
    args = {"cluster_id": cluster_id, "force": force,
            "confirm_owner": confirm_owner, "lose_home_files": lose_home_files}
    params: dict = {"force": str(force).lower()}
    if confirm_owner:
        params["confirm_owner"] = confirm_owner
    if lose_home_files:
        params["lose_home_files"] = "true"
    return await _call("terminate_cluster", "POST",
                       f"/clusters/{cluster_id}/terminate", note=note,
                       args=args, params=params)


@mcp.tool()
async def dispatch_local_subagent(
    model: str,
    prompt: str,
    role: str = "coding",
    tools: list[dict] | None = None,
    lora_name: str | None = None,
    note: str = "",
) -> dict:
    """Dispatch a single-turn task to a local or instance-served model subagent
    (with optional role and multi-LoRA adapter name)."""
    body: dict = {"model": model, "prompt": prompt, "role": role}
    if tools:
        body["tools"] = tools
    if lora_name:
        body["lora_name"] = lora_name
    return await _call("dispatch_local_subagent", "POST", "/subagents/dispatch", note=note, body=body)

@mcp.tool()
async def list_local_subagent_models(note: str = "") -> dict:
    """List available local GPU models & active subagent endpoints."""
    return await _call("list_local_subagent_models", "GET", "/subagents/models", note=note)

@mcp.tool()
async def get_swarm_status(note: str = "") -> dict:
    """Returns swarm health (idle: no model is served; degraded: none of those
    served answers), queue depth, active subagent stats, and in gateway_load how
    busy each model server is (null: not known)."""
    return await _call("get_swarm_status", "GET", "/subagents/swarm/status", note=note)


@mcp.tool()
async def agent_handshake(
    session_id: str,
    protocol: str = "manifold-v1",
    reset: bool = False,
    note: str = "",
) -> dict:
    """Negotiates agent handshake and returns durable AgentContext (reattaches
    an existing session without wiping unless reset=true)."""
    body = {"session_id": session_id, "protocol": protocol, "reset": reset}
    return await _call("agent_handshake", "POST", "/agent/handshake", note=note, body=body)

@mcp.tool()
async def get_agent_context(session_id: str, note: str = "") -> dict:
    """Retrieves active agent context."""
    return await _call("get_agent_context", "GET", f"/agent/context/{session_id}", note=note)

@mcp.tool()
async def update_agent_context(
    session_id: str,
    workspace_environment: dict | None = None,
    active_gpu_connections: dict | None = None,
    task_graphs: dict | None = None,
    expected_version: int | None = None,
    note: str = ""
) -> dict:
    """Updates context variables with optional optimistic version locking.
    There is no session_tokens field: secrets stay in .env, never in context."""
    body: dict = {}
    if workspace_environment is not None:
        body["workspace_environment"] = workspace_environment
    if active_gpu_connections is not None:
        body["active_gpu_connections"] = active_gpu_connections
    if task_graphs is not None:
        body["task_graphs"] = task_graphs
    if expected_version is not None:
        body["expected_version"] = expected_version
    return await _call("update_agent_context", "POST", f"/agent/context/{session_id}/update", note=note, body=body)


# -- agent harness sessions (Phase 119) --------------------------------------------
# A harness session is a coding agent Manifold runs itself, on any model its
# gateway can reach, working in a local folder (admin only), on a GPU
# instance, or with no workspace. These tools start, watch and steer one;
# every rule (who may control it, approvals, budgets, sandboxing) is the
# backend's. Approvals the session asks for are decided with the existing
# get_pending_approvals / decide_approval tools.

# A text in a session's events or turns is cut to LONG_TEXT_CHARS: a model's
# thinking, a file it writes, what a command printed. What the model answered
# is never cut. And one reply of harness_wait_events holds about
# HARNESS_REPLY_CHARS of events, with `more` true when there are others:
# some clients drop the middle of an answer much longer than that.
HARNESS_REPLY_CHARS = 10_000

# What to do about a session that is not running, by status_reason, or by
# status when there is no reason. It goes out as `next_step` with the answer
# that says so. In harness_wait_events's description, where all of it used
# to be, every agent read it at every start, whether it ran a session or not.
HARNESS_NEXT_STEP = {
    "idle": "Nothing was asked yet: harness_send_message starts it.",
    "waiting_for_rollback": (
        "A queued message waits for a rollback of the workspace, or a merge into it, "
        "and runs by itself when that ends: call harness_wait_events again."),
    "waiting_approval": (
        "A tool call waits for a person. get_pending_approvals shows it; use "
        "decide_approval only if the user asked you to decide."),
    "completed": (
        "The last assistant_turn is the answer. harness_send_message continues the "
        "conversation."),
    "interrupted_by_user": "Someone stopped it. harness_resume continues.",
    "interrupted_by_restart": (
        "The backend stopped while this was running. harness_resume continues; the tool "
        "results say what is known about the calls that were running."),
    "step_limit_reached": (
        "It made the most model calls one run may make. harness_resume gives it "
        "another run."),
    "repeated_failure": (
        "One call kept failing with nothing changed in between; last_error in "
        "harness_get_session names it. A message that says what to try instead does "
        "more than harness_resume."),
    "tool_call_not_run": (
        "The model kept writing tool calls in a form that cannot be run (last_error in "
        "harness_get_session). harness_resume lets it try again; a model that is better "
        "at calling tools (harness_set_model) does more."),
    "no_answer": (
        "Its replies held no finished answer and no tool call. harness_resume lets it try "
        "again; if they ended at the output limit (last_error in harness_get_session), a "
        "session with a higher max_output_tokens helps."),
    "token_budget_reached": (
        "It pauses again at once unless harness_resume is given a higher token_budget."),
    "spend_limit_reached": (
        "It pauses again at once unless harness_resume is given a higher "
        "spend_limit_usd. That is the user's money, so ask them first."),
    "context_exhausted": (
        "What must be kept no longer fits the context window (last_error in "
        "harness_get_session has both numbers). harness_resume tries again "
        "and pauses again if it still does not fit; the way on is a model that reads more "
        "(harness_set_model), or harness_fork from an earlier step."),
    "access_revoked": (
        "The session's folder is no longer allowed, or the current config no longer "
        "allows its sandbox or one of its MCP servers (last_error in harness_get_session "
        "says which), or the key that created the session was revoked. "
        "harness_resume, harness_send_message and harness_fork are refused (409) until "
        "an admin restores that access; for a revoked creator key nothing is restored, "
        "and an admin's fork (theirs) is the way to continue. When a server was only "
        "closed to operators, an operator gets 403 and an admin may continue the "
        "session. harness_rollback is refused (409) only when the folder or sandbox was "
        "revoked: a revoked MCP server does not block it. Tell the user."),
    "failed": (
        "last_error in harness_get_session says why. harness_resume tries again. When its "
        "model is gone, give it another one first: harness_set_model."),
    "cancelled": "Ended for good.",
}


def _with_next_step(answer: dict) -> dict:
    """The answer about a session, with what to do when it is not running."""
    status, reason = answer.get("status"), answer.get("status_reason")
    # Only these explain a status further: a cancelled session keeps the
    # reason interrupted_by_user, and cannot be resumed.
    explains = status == "paused" or reason == "waiting_for_rollback"
    step = HARNESS_NEXT_STEP.get(reason if explains else status)
    if step:
        answer["next_step"] = step
    return answer


def _in_short(turn: dict, *, by_model: bool) -> dict:
    """A turn, or an event's data, with its long texts cut. What the model
    answered (by_model) stays whole."""
    short = _cut(turn)
    if by_model:
        short["content"] = turn.get("content")
    return short


def _session_in_short(session: dict, keep: int, *, first: bool = False) -> dict:
    """A session as an agent reads it: without the system prompt, and with
    at most `keep` turns, the newest ones (first=True: the first ones), in
    which long texts are cut unless there is only the one. Whole, a 40-step
    session is 300,000 characters. `turns_left_out` counts the missing."""
    session.pop("system_prompt", None)
    turns = session.get("turns")
    if isinstance(turns, list):
        shown = turns[:keep] if first else turns[max(0, len(turns) - keep):]
        session["turns_left_out"] = len(turns) - len(shown)
        session["turns"] = shown if keep == 1 else [
            _in_short(turn, by_model=turn.get("role") == "assistant") for turn in shown]
    return _with_next_step(session)


def _events_in_short(answer: dict) -> None:
    """Cut the long texts in an answer's events, and keep as many of the
    events as fit in one reply (always one). The rest come with the next
    call, as they do when the backend's own limit of 500 is reached."""
    shown, size = [], 0
    for event in answer["events"]:
        event = {"id": event["id"], "at": event["at"], "kind": event["kind"],
                 "data": _in_short(event.get("data") or {},
                                   by_model=event["kind"] == "assistant_turn")}
        size += len(json.dumps(event))
        if shown and size > HARNESS_REPLY_CHARS:
            answer.update(next_after=shown[-1]["id"], more=True)
            break
        shown.append(event)
    answer["events"] = shown


@mcp.tool()
async def harness_start_session(model: str, workspace_kind: str = "none",
                                workspace_root: str = "", instance_id: str = "",
                                message: str = "", mcp_servers: list[str] | None = None,
                                sandbox: str = "auto", sandbox_image: str = "",
                                note: str = "") -> dict:
    """Start an agent harness session: Manifold's own coding agent, driven
    by `model` (any name the /v1 gateway routes: a served model, an alias,
    a local engine's model). A paid API needs an alias.

    workspace_kind: "none" (talk, manifold_ops and MCP tools only),
    "remote_gpu" (needs instance_id of a CONNECTED instance; workspace_root
    defaults to /workspace/ephemeral) or "local" (a folder on the user's
    machine; admin role only). Only the user can allow a folder, in
    Manifold's Settings or config.yaml: there is no tool for it.

    With `message` the first run starts at once; without one the session is
    idle until harness_send_message. Then follow it with harness_wait_events.
    (While a rollback of the same workspace is in progress the run waits,
    status_reason waiting_for_rollback, and starts by itself.) A refusal
    comes back as `error` in the backend's words.

    For "local" only: `sandbox` is where its commands run. "docker" is a
    container that sees only the folder and has no network; builds and tests
    run there without asking. "host" is the user's computer, where every
    command that is not plainly read-only asks them first. "auto" follows
    config.yaml. sandbox_image is the Docker image, which must already hold
    the project's tools (node:22 for a Node project; the default has only
    Python).

    mcp_servers: names from harness_list_mcp_servers to give the agent
    (admin role, unless each of them is open to operators)."""
    body: dict = {"model": model, "workspace_kind": workspace_kind, "note": note[:200]}
    if workspace_root:
        body["workspace_root"] = workspace_root
    if instance_id:
        body["instance_id"] = instance_id
    if message:
        body["message"] = message
    if mcp_servers:
        body["mcp_servers"] = list(mcp_servers)
    if sandbox and sandbox != "auto":
        body["sandbox"] = sandbox
    if sandbox_image:
        body["sandbox_image"] = sandbox_image
    # The message text is not audited here (it is in the session's own
    # history); its length is. A LOCAL session's audit row carries only its
    # kind: the audit log is viewer-readable, and the folder (and a refusal
    # naming it or the allowed folders) is admin-only (DESIGN 20.6;
    # the backend's own harness_session_start row keeps the same rule). A
    # kind that is neither of the other two (a typo of "local", refused by
    # the backend) is treated the same way: its folder may be just as private.
    local = workspace_kind not in ("none", "remote_gpu")
    if local:
        args: dict = {"workspace_kind": workspace_kind[:20]}
    else:
        args = {"model": model, "workspace_kind": workspace_kind,
                "workspace_root": workspace_root[:200], "instance_id": instance_id,
                "message_chars": len(message), "mcp_servers": list(mcp_servers or [])}
    return _session_in_short(
        await _call("harness_start_session", "POST", "/harness/sessions",
                    note=note, args=args, body=body, audit_refusal_text=not local),
        keep=0)


# What harness_list_sessions says about each session: enough to pick one.
_SESSION_ROW = ("id", "title", "status", "status_reason", "last_error", "model_ref",
                "workspace_kind", "workspace_root", "instance_id", "created_by",
                "parent_session_id", "created_at", "updated_at")


@mcp.tool()
async def harness_list_sessions(limit: int = 20, note: str = "") -> dict:
    """Agent harness sessions, newest first, with status and status_reason.
    harness_get_session has the rest of each. Local-workspace sessions are
    listed only to admins."""
    limit = max(1, min(int(limit), 1000))
    answer = await _call("harness_list_sessions", "GET", "/harness/sessions",
                         note=note, args={"limit": limit}, params={"limit": limit})
    if "sessions" in answer:
        answer["sessions"] = [{key: session.get(key) for key in _SESSION_ROW}
                              for session in answer["sessions"]]
    return answer


@mcp.tool()
async def harness_get_session(session_id: str, turns_after: int | None = None,
                              max_turns: int = 4, note: str = "") -> dict:
    """One harness session: status and what to do next, `did` (what its last
    run did, by Manifold's own records), last_error, its newest `max_turns`
    turns, checkpoints (ids for harness_rollback), pending approvals, and
    spend, context and cache figures (null means not known, never zero). `turns_left_out` counts the turns not shown. To read older
    ones, pass turns_after=<step_index>: the first `max_turns` turns after
    that step (-1 is the beginning). Long texts other than the model's
    answers are cut, and say so; max_turns=1 returns its turn whole. To
    FOLLOW a running session use harness_wait_events instead."""
    params = {"turns_after": turns_after} if turns_after is not None else None
    answer = await _call("harness_get_session", "GET", f"/harness/sessions/{session_id}",
                         note=note, args={"session_id": session_id,
                                          "turns_after": turns_after}, params=params)
    return _session_in_short(answer, max(0, int(max_turns)),
                             first=turns_after is not None)


@mcp.tool()
async def harness_send_message(session_id: str, content: str, note: str = "") -> dict:
    """Send the session a user message, then call harness_wait_events. If it
    is running, the message steers it: it is read at the next safe boundary
    (started=false). If it is at rest a new run starts (started=true), or,
    with deferred=true, starts by itself once a rollback of the workspace
    (status_reason waiting_for_rollback) or an interrupt has ended. A session
    that was cancelled, or whose access was revoked, refuses it. Only the
    session's creator or an admin may send."""
    return await _call("harness_send_message", "POST",
                       f"/harness/sessions/{session_id}/messages", note=note,
                       args={"session_id": session_id, "content_chars": len(content)},
                       body={"content": content})


@mcp.tool()
async def harness_wait_events(session_id: str, after: int = 0,
                              wait_seconds: float | None = None,
                              live: bool = False, note: str = "") -> dict:
    """Follow a harness session: what happened after event `after`. The call
    waits until the session stops running (it is at rest, or a tool call
    waits for an approval) or wait_seconds pass (at most 50, in Claude Code
    1500: the default). When it is not running, `next_step` says what to do.
    Call it again with after=next_after until `done` is true: the session is
    at rest and you have read everything. `did` then says what the run did
    by Manifold's own records; believe it over the model's answer. `more` is
    true when there are further events already.

    Event kinds: session_status {status, reason}, turn_started,
    assistant_turn (the whole reply, with its tool_calls), tool_started,
    tool_result {ok, summary}, approval_requested, approval_decided,
    approval_skipped (a command a person allowed for the session ran without
    asking), command_allow_granted, command_allow_revoked,
    checkpoint_created, compaction, rollback, error, steer_queued (a message
    was queued; deferred=true: its run waits for a rollback), steer_consumed
    (the model read it), access_revoked, model_retry, machine_waiting, tool_mode_switched, model_changed,
    checkpoint_unavailable, context_truncation_suspected. Long texts other
    than the model's answers are cut, and say so: harness_get_session
    returns a turn whole.

    live=true answers at the first new event and adds text while it is being
    written (text_delta, reasoning_delta, tool_output_delta). That takes many
    calls and is a lot to read, and every reply arrives whole in its
    assistant_turn anyway: use it only to look inside a long step."""
    wait = _seconds(wait_seconds)
    after = max(0, int(after))

    def over(answer: dict) -> bool:
        busy = (answer["status"] == "running"
                or answer["status_reason"] == "waiting_for_rollback")
        return not busy or answer["more"] or (live and bool(answer["events"]))

    answer = await _wait(
        "harness_wait_events", f"/harness/sessions/{session_id}/events", over,
        note=note, args={"session_id": session_id, "after": after, "wait_seconds": wait},
        params={"after": after, "stream": "false", "live": "true" if live else "false"},
        seconds=wait)
    if "events" in answer:
        if not live:
            _events_in_short(answer)
        answer["done"] = (answer["status"] not in ("running", "waiting_approval")
                          and answer["status_reason"] != "waiting_for_rollback"
                          and not answer["more"])
    return _with_next_step(answer)


@mcp.tool()
async def harness_interrupt(session_id: str, cancel: bool = False, note: str = "") -> dict:
    """Stop a running session. The reply so far is kept, a running command
    is killed, a pending approval expires, and unfinished tool calls get
    results that say exactly what is known. Ends paused
    (interrupted_by_user; harness_resume continues), or cancelled for good
    with cancel=true. A run still waiting for a rollback (status_reason
    waiting_for_rollback) is dropped the same way before it starts; its
    message stays queued for harness_resume. 409 when it is not running."""
    return await _call("harness_interrupt", "POST",
                       f"/harness/sessions/{session_id}/interrupt", note=note,
                       args={"session_id": session_id, "cancel": cancel},
                       body={"cancel": cancel})


@mcp.tool()
async def harness_resume(session_id: str, token_budget: int | None = None,
                         spend_limit_usd: float | None = None, note: str = "") -> dict:
    """Start a new run of a paused or failed session, then call
    harness_wait_events. One paused on token_budget_reached or
    spend_limit_reached needs a higher token_budget or spend_limit_usd here,
    or it pauses again at once. Refused with the reason: 409 "nothing to
    resume" when the model already answered (send a message instead), and a
    session whose access was revoked, until an admin restores it."""
    body: dict = {}
    if token_budget is not None:
        body["token_budget"] = token_budget
    if spend_limit_usd is not None:
        body["spend_limit_usd"] = spend_limit_usd
    return await _call("harness_resume", "POST", f"/harness/sessions/{session_id}/resume",
                       note=note, args={"session_id": session_id, **body}, body=body)


@mcp.tool()
async def harness_set_model(session_id: str, model: str, note: str = "") -> dict:
    """Give a session that is not running another model, such as when its own
    is gone, too weak, or reads too little. `model` as in
    harness_start_session. The conversation, folder and limits stay. Then
    harness_send_message, or harness_resume when it is paused or failed."""
    return await _call("harness_set_model", "PUT", f"/harness/sessions/{session_id}/model",
                       note=note, args={"session_id": session_id, "model": model},
                       body={"model": model})


@mcp.tool()
async def harness_fork(session_id: str, from_step: int, rollback: bool = False,
                       note: str = "") -> dict:
    """Copy the session's history through step `from_step` (moved back to
    the nearest complete step: effective_step) into a NEW idle session that
    shares the same workspace; send it a message to try another approach.
    rollback=true also restores the workspace to how it was after that step
    (the current state is checkpointed first, so it can be undone); refused
    while any session sharing the workspace is running. The fork is yours and
    keeps the session's MCP servers and gates. A session paused on
    access_revoked is refused (409) like harness_resume, unless the cause is
    that the key that created it was revoked: then an admin's fork is the
    way to continue."""
    answer = await _call("harness_fork", "POST", f"/harness/sessions/{session_id}/fork",
                         note=note, args={"session_id": session_id, "from_step": from_step,
                                          "rollback": rollback},
                         body={"from_step": from_step, "rollback": rollback})
    if isinstance(answer.get("session"), dict):
        _session_in_short(answer["session"], keep=0)
    return answer


@mcp.tool()
async def harness_rollback(session_id: str, checkpoint_id: str, note: str = "") -> dict:
    """Restore the session's workspace to a checkpoint (ids are in
    harness_get_session's `checkpoints`). The current state is saved first
    (safety_checkpoint_id), ignored files are never deleted, and every
    session on that workspace is told at its next turn. Refused (409) while
    any of them is running or waiting for approval: interrupt first. For a
    session paused on access_revoked it is refused (409) only when the
    local root or sandbox was revoked; a revoked MCP server does not block
    it (a rollback touches only the workspace). Read the result:
    performed=false means no file was changed; ok=false lists in `errors`
    the files that could not be restored, and `uncertain_files` the ones a
    failed write or a dropped connection may have changed."""
    return await _call("harness_rollback", "POST",
                       f"/harness/sessions/{session_id}/rollback", note=note,
                       args={"session_id": session_id, "checkpoint_id": checkpoint_id},
                       body={"checkpoint_id": checkpoint_id})


@mcp.tool()
async def harness_list_mcp_servers(refresh: bool = False, note: str = "") -> dict:
    """The external MCP servers a harness session may be given (admin role):
    name, transport, valid/error, enabled, operators (true: an operator may
    use it), auto_approve, and the env and header KEY names (never values).
    `connected` is true only for one that just answered a ping, null when
    that cannot be told. `tools` is null for a server that is not connected:
    not listed, which is not "no tools". refresh=true connects each valid,
    enabled server that is not connected (it starts their programs) and
    lists its tools."""
    return await _call("harness_list_mcp_servers", "GET", "/harness/mcp-servers",
                       note=note, args={"refresh": refresh},
                       params={"refresh": "true" if refresh else "false"})


# -- Phase 120: multi-agent & multi-LoRA swarm orchestration ------------------


@mcp.tool()
async def spawn_harness_subagent(
    session_id: str,
    role: str,
    goal: str,
    model_ref: str | None = None,
    lora_name: str | None = None,
    lora_path: str | None = None,
    workspace_mode: str | None = None,
    max_steps: int | None = None,
    token_budget: int | None = None,
    spend_limit_usd: float | None = None,
    allow_nesting: bool = False,
    note: str = "",
) -> dict:
    """Spawn a specialized multi-turn subagent child session (roles: planner,
    explorer, coder, reviewer, verifier, researcher, gpu_ops). A coding subagent
    works in a private copy of the session's folder as it is now: uncommitted
    changes are included, files git ignores are not. Enforces depth,
    concurrency and inherited budget guards."""
    body: dict = {"role": role, "goal": goal, "allow_nesting": allow_nesting}
    if model_ref:
        body["model_ref"] = model_ref
    if lora_name:
        body["lora_name"] = lora_name
    if lora_path:
        body["lora_path"] = lora_path
    if workspace_mode:
        body["workspace_mode"] = workspace_mode
    if max_steps is not None:
        body["max_steps"] = max_steps
    if token_budget is not None:
        body["token_budget"] = token_budget
    if spend_limit_usd is not None:
        body["spend_limit_usd"] = spend_limit_usd
    return await _call(
        "spawn_harness_subagent", "POST",
        f"/harness/sessions/{session_id}/subagents",
        note=note, args={"session_id": session_id, "role": role}, body=body,
    )


@mcp.tool()
async def get_harness_swarm(session_id: str, note: str = "") -> dict:
    """Return the live recursive swarm tree for a coordinator session (roles,
    models/LoRAs, statuses, changes not merged yet, tokens, observed tok/s, and
    what the instances each one launched cost)."""
    return await _call(
        "get_harness_swarm", "GET",
        f"/harness/sessions/{session_id}/swarm",
        note=note, args={"session_id": session_id},
    )


@mcp.tool()
async def integrate_subagent_diff(
    subagent_id: str,
    strategy: str = "apply_check",
    cleanup_after: bool = False,
    note: str = "",
) -> dict:
    """Merge a finished subagent's changes into its parent session's folder.
    All or nothing: on a conflict no file is changed (HTTP 409 with the reason
    per file). The folder is checkpointed first; read `outcome` when `applied`
    is false. Call it again after the subagent did more work: only what is new
    is merged. `strategy` no longer changes anything."""
    return await _call(
        "integrate_subagent_diff", "POST",
        f"/harness/subagents/{subagent_id}/integrate",
        note=note,
        args={"subagent_id": subagent_id, "strategy": strategy},
        body={"strategy": strategy, "cleanup_after": cleanup_after},
    )


@mcp.tool()
async def cancel_harness_subagent(
    subagent_id: str,
    cleanup_worktree: bool | None = None,
    note: str = "",
) -> dict:
    """Cancel a swarm subagent (cascading to nested children) and, unless
    cleanup_worktree is false, delete its private copy. Work in it that was
    never merged is saved as a git commit first (`saved_commit`)."""
    body: dict = {}
    if cleanup_worktree is not None:
        body["cleanup_worktree"] = cleanup_worktree
    return await _call(
        "cancel_harness_subagent", "POST",
        f"/harness/subagents/{subagent_id}/cancel",
        note=note, args={"subagent_id": subagent_id}, body=body,
    )


# -- Phase 121: local workstation engines & hybrid tier escalation ------------


@mcp.tool()
async def list_local_runners(note: str = "") -> dict:
    """Detect available local workstation engines (Apple Silicon MLX,
    llama-server, Ollama) and list all managed loopback runners. `download`: how
    far the model of one is, which loads when both numbers are the same."""
    return await _call("list_local_runners", "GET", "/local-runners", note=note)


@mcp.tool()
async def start_local_runner(
    engine: str,
    model: str,
    port: int | None = None,
    ctx_size: int = 32768,
    max_tokens: int | None = None,
    n_gpu_layers: int = 999,
    parallel: int = 2,
    cache_type_k: str = "q8_0",
    cache_type_v: str = "q8_0",
    flash_attn: bool = True,
    no_thinking: bool = False,
    note: str = "",
) -> dict:
    """Start a managed local MLX or llama-server runner strictly on 127.0.0.1
    and expose it automatically through BrainRegistry and the /v1 Gateway.
    A model has the same `brain_ref` after each start. `no_thinking`: it answers
    without thinking first, which is faster."""
    body: dict = {
        "engine": engine,
        "model": model,
        "ctx_size": ctx_size,
        "n_gpu_layers": n_gpu_layers,
        "parallel": parallel,
        "cache_type_k": cache_type_k,
        "cache_type_v": cache_type_v,
        "flash_attn": flash_attn,
        "no_thinking": no_thinking,
    }
    if port is not None:
        body["port"] = port
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return await _call(
        "start_local_runner", "POST", "/local-runners/start",
        note=note, args={"engine": engine, "model": model}, body=body,
    )


@mcp.tool()
async def stop_local_runner(runner_id: str, note: str = "") -> dict:
    """Gracefully stop a managed local MLX or llama-server runner."""
    return await _call(
        "stop_local_runner", "POST", f"/local-runners/{runner_id}/stop",
        note=note, args={"runner_id": runner_id},
    )


@mcp.tool()
async def list_model_pulls(note: str = "") -> dict:
    """List active and recent resumable local model pulls (SFTP and HuggingFace Hub).
    "unfinished": Manifold was closed meanwhile; the same pull goes on from `kept_bytes`."""
    return await _call("list_model_pulls", "GET", "/models/pulls", note=note)


@mcp.tool()
async def delete_local_model(name: str, note: str = "") -> dict:
    """Delete a local .gguf model (and any .partial) from the workstation
    model library to reclaim disk space."""
    return await _call(
        "delete_local_model", "DELETE", f"/models/local/{name}",
        note=note, args={"name": name},
    )


@mcp.tool()
async def set_harness_tier_policy(
    session_id: str,
    deep_model: str | None = None,
    auto_escalate_after_failures: int | None = None,
    max_escalations: int | None = None,
    require_approval: bool | None = None,
    escalate_next_turn: bool = False,
    reason: str | None = None,
    clear: bool = False,
    note: str = "",
) -> dict:
    """Configure, clear, or arm explicit hybrid local <-> cloud-GPU escalation
    for a harness session. A setting you leave out keeps its value (new policy:
    after 2 failures, at most 5 times, no approval)."""
    settings = {
        "deep_model": deep_model,
        "auto_escalate_after_failures": auto_escalate_after_failures,
        "max_escalations": max_escalations,
        "require_approval": require_approval,
        "reason": reason,
    }
    body: dict = {k: v for k, v in settings.items() if v is not None}
    body.update(escalate_next_turn=escalate_next_turn, clear=clear)
    return await _call(
        "set_harness_tier_policy", "PUT",
        f"/harness/sessions/{session_id}/tier-policy",
        note=note, args={"session_id": session_id}, body=body,
    )


# -- Phase 123: Agent Run Capsules, Model Shootouts & Distillation Export -----


@mcp.tool()
async def list_agent_capsules(
    session_id: str | None = None,
    eval_id: str | None = None,
    limit: int = 20,
    note: str = "",
) -> dict:
    """List immutable, SHA-256-verified Agent Run Capsules, newest first,
    without their turns and patch: get_run_capsule has those."""
    params: dict = {"limit": limit}
    if session_id:
        params["session_id"] = session_id
    if eval_id:
        params["eval_id"] = eval_id
    return await _call(
        "list_agent_capsules", "GET", "/agent-capsules",
        note=note, args=params, params=params,
    )


@mcp.tool()
async def seal_agent_capsule(
    session_id: str,
    parent_capsule_id: str | None = None,
    verification_command: str | None = None,
    verification_passed: bool | None = None,
    note: str = "",
) -> dict:
    """Seal an immutable, SHA-256-hashed Agent Run Capsule from a harness
    session. Returns its summary; get_run_capsule reads it."""
    body: dict = {}
    if parent_capsule_id is not None:
        body["parent_capsule_id"] = parent_capsule_id
    if verification_command is not None:
        body["verification_command"] = verification_command
    if verification_passed is not None:
        body["verification_passed"] = verification_passed
    return await _call(
        "seal_agent_capsule", "POST",
        f"/harness/sessions/{session_id}/seal-capsule",
        note=note, args={"session_id": session_id}, body=body,
    )


@mcp.tool()
async def run_model_shootout(
    name: str,
    workspace_root: str,
    candidates: list[dict],
    source_capsule_ids: list[str] | None = None,
    tasks: list[dict] | None = None,
    max_steps_per_task: int = 12,
    budget_usd_cap: float | None = None,
    note: str = "",
) -> dict:
    """Give the same tasks to several models, each in its own copy of the
    folder, and seal an Agent Run Capsule per (task x candidate) run.
    candidates: {label, model_ref, lora_name?, lora_path?,
    system_prompt_override?}. tasks: {goal, verification_command?,
    base_commit?, task_id?}; without base_commit a run starts from the folder
    as it is now. budget_usd_cap needs models whose cost is known (this
    machine or a GPU instance, not an API)."""
    body: dict = {
        "name": name,
        "workspace_root": workspace_root,
        "candidates": candidates,
        "source_capsule_ids": list(source_capsule_ids or []),
        "tasks": list(tasks or []),
        "max_steps_per_task": max_steps_per_task,
    }
    if budget_usd_cap is not None:
        body["budget_usd_cap"] = budget_usd_cap
    return await _call(
        "run_model_shootout", "POST", "/harness/evals",
        note=note, args={"name": name, "candidates": len(candidates)}, body=body,
    )


@mcp.tool()
async def get_model_shootout(eval_id: str, note: str = "") -> dict:
    """Read a model shootout's runs and scorecard. A run whose check already
    passed before any work (`baseline_passed`) is not in the pass rate; `error`
    and `check_output` say why a run failed."""
    return await _call(
        "get_model_shootout", "GET", f"/harness/evals/{eval_id}",
        note=note, args={"eval_id": eval_id},
    )


@mcp.tool()
async def export_capsules_to_dataset(
    capsule_ids: list[str],
    dataset_name: str,
    format: str = "openai_messages",
    only_verified_passing: bool = True,
    include_reasoning: bool = True,
    destination: str = "local",
    instance_id: str | None = None,
    student_base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    note: str = "",
) -> dict:
    """Export sealed Agent Run Capsules into a secret-redacted training dataset
    (openai_messages, dpo_pairs, or sharegpt_tools for trainers elsewhere) with a
    reviewable axolotl-finetune -> lora-merge -> gguf-quantize / multi-LoRA recipe."""
    body: dict = {
        "capsule_ids": capsule_ids,
        "dataset_name": dataset_name,
        "format": format,
        "only_verified_passing": only_verified_passing,
        "include_reasoning": include_reasoning,
        "destination": destination,
        "student_base_model": student_base_model,
    }
    if instance_id is not None:
        body["instance_id"] = instance_id
    return await _call(
        "export_capsules_to_dataset", "POST", "/agent-capsules/export-dataset",
        note=note, args={"dataset_name": dataset_name, "format": format}, body=body,
    )


def main() -> None:
    try:
        mcp.show_only(os.environ.get("MANIFOLD_MCP_TOOLS", ""))
    except ValueError as exc:
        # The client shows or logs this line. Starting with other tools than
        # the ones asked for would hide the mistake.
        raise SystemExit(f"manifold: {exc}")
    mcp.run()   # stdio transport


if __name__ == "__main__":
    main()
