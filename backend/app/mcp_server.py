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

Run: `uv run manifold-mcp` from backend/ (stdio transport).
Config: MANIFOLD_API_URL (default http://localhost:8000), and
MANIFOLD_API_TOKEN when the backend enforces its API token (real mode
does; see docs/mcp-setup.md).
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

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
_UNREACHABLE_HINT = (
    "The Manifold app is probably not running - the backend goes down with "
    "it by design. Any GPU instances are UNAFFECTED and still billing; they "
    "outlive the backend and will be re-adopted when it returns. Relaunch "
    "Manifold, then run `manifold-doctor` (or `manifold-watch --once`) to "
    "see whether it is gone, wedged, or merely slow."
)

mcp = FastMCP(
    "manifold",
    instructions=(
        "Manifold orchestrates Lambda Cloud GPU instances through a guarded "
        "local backend. FIRST call get_skill once per session: it returns "
        "the full playbook (recipes for launching, serving models, batch "
        "jobs, fine-tuning, teardown, and the rules that keep work safe). "
        "Core rules: go through Manifold, never around it (no raw Lambda "
        "API calls, no hand-rolled SSH for long work). Launches are "
        "asynchronous: launch_gpu returns a launch id immediately; then "
        "call wait_for_launch to block until it is 'active' or 'failed' "
        "(one call, not a poll loop - large GPU instances can take 15-40 "
        "min to boot). Termination may be blocked by a safety hook if "
        "unsaved files exist on the instance; sync_outputs saves them. "
        "Pass a short `note` with each call saying why - it lands in the "
        "audit log the user reviews. If list_instances, list_filesystems, "
        "or list_launch_options responses carry \"mock\": true, the backend "
        "is in demo mode: everything is fixture data, no real GPUs or spend "
        "- say so instead of acting on it as production state."
    ),
)

# Injectable for tests: tests replace this with an ASGI-transport client
# aimed at an in-process app instance.
_client: httpx.AsyncClient | None = None

# Version drift (Phase 95): this bridge is a child of the AGENT'S session,
# not of the app, so an upgrade behind it leaves it running an older tool
# schema until the session restarts. Twice, a tool shipped that a running
# agent provably needed and could not call - and nothing told it a newer
# surface existed. Checked once per process against /health, then appended
# to every result while drift exists. stdlib only: this module may import
# nothing from the rest of the application (AST-enforced).
_drift_note: str | None = None


def _bridge_version() -> str:
    try:
        from importlib.metadata import version
        return version("manifold-backend")
    except Exception:   # noqa: BLE001
        return "unknown"


async def _version_drift() -> str:
    global _drift_note
    if _drift_note is None:
        try:
            resp = await _http().get("/health", timeout=5.0)
            backend = resp.json().get("version", "unknown")
            mine = _bridge_version()
            if backend != "unknown" and mine != "unknown" and backend != mine:
                _drift_note = (
                    f"your MCP bridge is v{mine} but the backend is "
                    f"v{backend}: tools added since your session started are "
                    f"invisible to you. Restart your session to refresh the "
                    f"tool schema.")
            else:
                _drift_note = ""
        except Exception:   # noqa: BLE001 - drift detection must never
            # break a real call; try again next call.
            return ""
    return _drift_note


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=API_URL, timeout=60.0,
            headers=({"Authorization": f"Bearer {API_TOKEN}"}
                     if API_TOKEN else {}),
        )
    return _client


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

    `request_timeout` overrides the client's default 60s ceiling for calls
    that legitimately hold the socket longer (the wait_for_launch long-poll
    parks server-side for up to 300s).

    CONNECTION-REFUSED IS RETRIED, quietly, for up to ~40s. A refused
    connection means the request never reached the backend, so retrying
    anything - including a launch - cannot double an effect. A sub-minute
    backend restart (an app upgrade) therefore looks like one slow call
    instead of an error, which matters because a restart provably does not
    touch in-flight instance work (observed mid-boot and mid-transfer; see
    DECISIONS.md) - the calls were the only casualty. 40s and not longer
    because the MCP client kills the whole request at ~60s, and an answer
    that arrives after the caller stopped listening is not an answer
    (observed restarts: 24-41s). TIMEOUTS ARE NEVER RETRIED: a timed-out
    request may have landed, and replaying it could launch twice."""
    args = args or {}
    if body is not None and _unsendable(body):
        # NaN or Infinity (Phase 119 review round 4): JSON cannot carry
        # it, so nothing is sent, and the agent is told so plainly.
        result = {"error": f"{tool}: an argument is NaN or infinite, which "
                           f"cannot be sent as JSON; nothing was sent. Give a "
                           f"finite number, or leave the argument out."}
        await _audit(tool, args, note, result["error"])
        return result
    try:
        deadline = 40.0
        waited = 0.0
        while True:
            try:
                resp = await _http().request(
                    method, path, json=body, params=params,
                    **({"timeout": request_timeout} if request_timeout else {}),
                )
                break
            except httpx.ConnectError:
                if waited >= deadline:
                    raise
                await asyncio.sleep(3.0)
                waited += 3.0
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
    except (httpx.ReadTimeout, httpx.WriteTimeout):
        # The request was SENT and no answer came back in time. That is
        # not "the app is not running": the backend may still be working
        # on it, and a launch or deploy may already exist. Saying
        # "relaunch Manifold" here invited the retry that buys a second
        # GPU. `unreachable` stays true (no answer was read, and the
        # wait_for_launch loop keys on it); `timed_out` says which kind.
        # A CONNECT timeout is not this case: nothing was sent, and it
        # falls through to the plain "unreachable" below.
        result = {
            "error": f"Manifold backend at {API_URL} did not answer "
                     f"{tool} in time. The request MAY HAVE LANDED: before "
                     f"repeating anything that launches, deploys, queues "
                     f"or terminates, look for it first (list_instances, "
                     f"get_launch_status, get_job_status). Do not assume "
                     f"it failed, and do not assume it worked.",
            "unreachable": True,
            "timed_out": True,
        }
        await _audit(tool, args, note, result["error"])
        return result
    except httpx.HTTPError as exc:
        result = {
            "error": f"Manifold backend unreachable at {API_URL}: {exc}. "
                     f"{_UNREACHABLE_HINT}",
            "unreachable": True,
        }
        await _audit(tool, args, note, result["error"])
        return result
    drift = await _version_drift()
    if resp.status_code >= 400:
        result = {"error": payload.get("detail", f"HTTP {resp.status_code}")}
        # Termination safety hook: return the evidence, not just the error.
        if payload.get("blocked"):
            result["blocked"] = True
            result["unpersisted_files"] = payload.get("unpersisted_files", [])
        if drift:
            result["bridge_version_note"] = drift
        audited = (f"rejected: {result['error']}" if audit_refusal_text
                   else f"rejected (HTTP {resp.status_code})")
        await _audit(tool, args, note, audited)
        return result
    await _audit(tool, args, note, "ok")
    if drift and isinstance(payload, dict):
        payload["bridge_version_note"] = drift
    return payload


# -- onboarding --------------------------------------------------------------------


@mcp.tool()
async def get_skill(note: str = "") -> str:
    """The Manifold playbook for AI agents: task recipes (launch a GPU,
    serve a model, batch work, fine-tune, browse files, clean up) and the
    rules that keep work safe and cheap. Call this ONCE at the start of a
    session, before other Manifold tools."""
    try:
        resp = await _http().get("/skill")
    except httpx.HTTPError as exc:
        return (f"Manifold backend unreachable at {API_URL}: {exc}. "
                f"{_UNREACHABLE_HINT}")
    if resp.status_code >= 400:
        return f"skill document unavailable (HTTP {resp.status_code})"
    await _audit("get_skill", {}, note, "ok")
    return resp.text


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


@mcp.tool()
async def list_launch_options(provider: str = "", model_id: str = "",
                              persistent: bool = False,
                              note: str = "") -> dict:
    """Launchable {instance_type, region, filesystem} targets your cloud can
    satisfy RIGHT NOW, ranked best-first. CALL THIS BEFORE launch_gpu: it is
    the only way to see which instance types have capacity in which regions,
    and it keeps you from guessing a region that has no capacity or no
    filesystem.

    The account has a DEFAULT PROVIDER and these targets come from it; the
    response and every target say which one (`provider`). Leave `provider`
    empty unless you are also passing that same name to launch_gpu - a
    target is only launchable on the cloud it came from. If the response
    carries `unavailable_reason`, that cloud is not set up yet and the
    field says what would fix it: report it rather than reading the empty
    target list as "no capacity".

    A launch needs the three to line up — the type must have capacity in the
    region, and a persistent filesystem is region-locked, so it can only be
    used from its own region. Each returned target is a combination that lines
    up, so you can copy one straight into launch_gpu.

    `targets` is ranked: co-located with your EXISTING data first (a filesystem
    that already holds files, so a job runs next to what it reads/writes), then
    co-located with an empty filesystem, then scratch-only (capacity but no
    filesystem there — everything on it is ephemeral), and cheaper first within
    each band. A target's `filesystem` is null for a scratch-only launch; pass
    "" as launch_gpu's filesystem for those. `unavailable` lists types with no
    capacity anywhere right now (retry later or pick another from `targets`).

    "Right now" is only true of a cloud that reports live capacity (Lambda).
    One that does not (Google Cloud) marks each target `capacity: "unknown"`
    and adds a `capacity_note`: those targets are where the type is OFFERED,
    and a launch there can still be turned away for stock - which the launch
    then says, so try another zone.

    CROSS-CLOUD: provider="all" asks every configured cloud at once and
    returns one ranked list. It is opt-in; nothing else changes the answer
    above. Each target names its `provider`, and you MUST pass that same
    provider to launch_gpu with the target's instance_type and region.
    Ranking: (1) with `model_id` (a HuggingFace repo, as in
    plan_model_deployment), machines the model fits on come first - each
    target carries `fit` {verdict: fits|tight|unknown|no, context}, and a
    target ranked first is still not a fit when its verdict says "no";
    (2) with persistent=true, targets co-located with one of your
    filesystems come before the rest - every target says `storage`:
    "persistent", "scratch" (nothing on that box survives termination), or
    "unknown" (the cloud has volumes this list does not show; see
    `storage_notes`); (3) cheapest first. Read these before acting:
    `unavailable_providers` {provider: reason} names every cloud that could
    NOT be read. That is an outage or a missing credential, not "no
    capacity there": report it, and do not conclude the listed targets are
    the cheapest that exist. `blocked_targets` are targets policy.yaml or
    the hourly spend limit refuses, each with `blocked` saying why: never
    launch one. The spend check is on price alone, so launch_gpu can still
    refuse a listed target once what is already running is counted. A
    `price_basis` on a target means its price is a dated list price, not a
    live rate. model_id and persistent need provider="all"."""
    params: dict = {"provider": provider} if provider else {}
    if model_id:
        params["model_id"] = model_id
    if persistent:
        params["persistent"] = "true"
    return await _call(
        "list_launch_options", "GET", "/launch-options", note=note,
        args=params, params=params,
    )


@mcp.tool()
async def launch_gpu(
    instance_type: str,
    region: str,
    filesystem: str,
    purpose: str,
    name: str = "",
    connection_mode: str | None = None,
    idle_timeout_seconds: float | None = None,
    max_lifetime_seconds: float | None = None,
    max_active_seconds: float | None = None,
    provider: str = "",
    extra_filesystems: list[str] | None = None,
    bootstrap: str = "",
    note: str = "",
) -> dict:
    """Launch a GPU instance. Flows through ALL backend guards (budget,
    concurrency, region-filesystem match); a rejection returns the guard's
    message in `error`. Returns a launch record — poll get_launch_status
    with its `id` until status is 'active' (SSH up) or 'failed'.

    Call list_launch_options FIRST and pass one of its targets: it returns
    only {type, region, filesystem} combinations that have capacity right now
    and are co-located with your data, which avoids a blind region guess that
    fails on capacity or a region-filesystem mismatch.

    `provider` is normally left empty: the ACCOUNT HAS A DEFAULT PROVIDER
    and an empty value follows it, so the human can move this project to
    another cloud without you changing anything. Name one (e.g. "gcp")
    only to override that default for this single launch, and then take
    the instance type and region from list_launch_options for that same
    cloud - types and regions do not carry across providers.

    `filesystem` means TWO different things depending on the cloud, and the
    same field carries both because they behave identically once mounted -
    /lambda/nfs/<name>, where jobs, sync_outputs and relative paths resolve.
    On Lambda it is a Lambda filesystem from list_filesystems. On GCP it is
    a DATA VOLUME from list_volumes, and three GCP-only rules apply: pass
    the volume's own `zone` as `region` (a volume is zonal and cannot attach
    from anywhere else), attach exactly one (a disk attaches to one instance
    at a time, so extra_filesystems is refused), and expect the launch to
    take slightly longer to report active - Manifold formats a new volume
    and mounts it before promoting the launch, and FAILS the launch rather
    than reporting active over an unmounted path. list_launch_options does
    not know about volumes yet, so its GCP targets all say filesystem: null;
    read list_volumes and pass the name yourself.

    `max_lifetime_seconds` is an optional hard ceiling on the instance's TOTAL
    lifetime, timed from the moment the provider accepts the launch, so it
    includes boot (15-40 minutes on a big box) — the backend rejects a value
    that does not cover the boot budget rather than quietly raising it. Unlike
    the idle timeout, nothing on the instance can push it out, and it applies
    even to a box serving a model. Manifold terminates at the ceiling if it
    can reach the instance and save its files first.

    `max_active_seconds` is the ceiling on ACTIVE time, anchored at the
    moment the instance passes health checks - boot, driver reboots and
    model-load retries never come out of this budget, so budget the run you
    actually control instead of hand-sizing "run + 40 minutes for boot".
    Use it alongside (or instead of) max_lifetime_seconds; the absolute
    ceiling remains the outer bound and either firing terminates through
    the same save-files-first flow.

    `extra_filesystems` mounts MORE filesystems next to `filesystem`, for a
    run that reads one dataset and writes another. It is attach-only: template
    jobs mount the PRIMARY filesystem, and extras are for your own commands
    and file access - reach them by absolute path, /lambda/nfs/<name>, from
    run_command, run_detached, browse_files and upload_file. Every name must
    exist and live in the launch region (they are region-locked), and the cap
    is 4 beyond the primary. Filesystems attach only at launch, so a name you
    leave out here cannot be added later without relaunching.
    `bootstrap` is an optional shell script (bash) the box runs ONCE when it
    comes up - the clone, the pip install, the model pull you would
    otherwise have to come back and start by hand. It runs detached, so it
    survives a backend restart; its exit code is recorded and while it runs
    the box counts as busy, so the idle sweep leaves it alone. A NONZERO
    EXIT DOES NOT TERMINATE THE BOX: nothing is destroyed because your
    setup script failed. Check it with detached_status using the handle
    from list_detached_commands (its note is "bootstrap:<launch id>"), or
    read the `bootstrap` field on the instance in list_instances. If the
    work is long and you want to watch it, run_detached after the box is up
    is the same machinery with a handle in your hand from second zero.

    `purpose` is REQUIRED: a short phrase saying what this box is for, e.g.
    "Tally extraction+evaluation run" or "Red Hope mesh cleanup batch". You
    are probably not the only agent on this account, and purpose is what
    everyone else sees in list_instances. A box with no purpose reads as
    unexplained, and an unexplained box gets terminated by someone trying to
    be helpful — that has already happened here and cost a multi-hour run.
    (The backend still accepts purposeless launches from older bridges and
    the dashboard; this surface requires it because agents are the
    population that both causes and suffers the unattributed-box problem.)"""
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
    return await _call(
        "launch_gpu", "POST", "/instances",
        note=note, args=args, body=body,
    )


@mcp.tool()
async def get_launch_status(launch_id: str, note: str = "") -> dict:
    """Progress of an asynchronous launch: launching -> retrying (capacity)
    -> booting -> active | failed. Returns a stable `phase`
    (requesting_capacity | retrying_capacity | waiting_for_active | ready |
    failed | terminated), a human `phase_detail`, and `settled` (true once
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
async def wait_for_launch(launch_id: str, timeout: float = 45,
                          note: str = "") -> dict:
    """Wait (up to `timeout` seconds, max 50) for a launch to settle
    (active | failed | terminated), then return the same enriched record
    as get_launch_status. Each call is deliberately bounded to fit inside
    MCP client request timeouts (~60s): a still-booting result
    (settled=false, with boot_elapsed/remaining seconds) is NORMAL for big
    GPUs - just call wait_for_launch again to keep waiting; the wait parks
    server-side, not in a poll loop. A backend restart mid-wait (dev
    --reload) is absorbed: the wait reconnects and keeps parking; the
    launch itself is resumed by the backend and keeps booting either
    way."""
    timeout = max(1.0, min(float(timeout), 50.0))
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    while True:
        remaining = max(1.0, deadline - loop.time())
        result = await _call(
            "wait_for_launch", "GET", f"/launches/{launch_id}/wait",
            note=note, args={"launch_id": launch_id, "timeout": timeout},
            params={"timeout": remaining},
            # The server parks up to `remaining`; give the socket headroom
            # past that so a legitimate long park is not misread as death.
            request_timeout=remaining + 15.0,
        )
        # A restart mid-park drops the socket. The launch is unharmed (the
        # backend resumes it on startup), so reconnect and keep waiting
        # instead of alarming the caller with a transport error.
        if not result.get("unreachable"):
            return result
        if loop.time() >= deadline:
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
        await asyncio.sleep(2.0)


@mcp.tool()
async def list_instances(note: str = "") -> dict:
    """Running instances with live status, SSH connection state, GPU type,
    region, and hourly rate.

    Also `created_by` (which principal launched it), `purpose` (what they
    said it is for), and `activity` — the idle sweep's own verdict, with a
    `state` (loading | booting | serving | gpu_busy | batch_running |
    auto_managed | keep_alive | harness_running | detached_running |
    idle_countdown | unreachable | unknown), a `busy` flag, and the reason
    in words. Read those three before acting on anyone's instance but your
    own. busy=null means the sweep could not tell, which is not the same as
    false and must not be treated as one."""
    return await _call("list_instances", "GET", "/instances", note=note)


@mcp.tool()
async def terminate_instance(
    instance_id: str, force: bool = False, confirm_owner: str = "",
    note: str = ""
) -> dict:
    """Terminate an instance. With force=false the safety hook checks for
    unsaved files in ephemeral scratch first: if any exist, this returns
    blocked=true with the file list INSTEAD of terminating. Either call
    sync_outputs then retry, or pass force=true to accept the loss.

    SCOPE, stated plainly: the hook checks /workspace/ephemeral - NOT the
    home directory. State kept in $HOME (logs, venvs, checkouts) dies with
    the box and never appears in the file list, so "files_found: 0" means
    nothing IN SCOPE was found, not that nothing was lost. Keep anything
    worth keeping in ephemeral scratch or on the persistent filesystem.

    ONLY TERMINATE BOXES YOU LAUNCHED. Check `created_by` and `purpose` in
    list_instances first. An instance launched by another principal is
    refused with refused=true, the owner's name, and what they said it is
    for; confirm_owner=<that name> overrides, and is for when you are sure,
    not for when you are unsure.

    A box that looks idle is the case to be most careful about, not least.
    Read `activity` in list_instances before concluding anything: a model
    server loading its weights has no user processes, writes nothing, and
    holds the GPU for 10+ minutes, which is indistinguishable from an
    abandoned box by every signal except that one. If you believe someone
    else's instance should die, ask the human rather than deciding."""
    params: dict = {"force": str(force).lower()}
    if confirm_owner:
        params["confirm_owner"] = confirm_owner
    return await _call(
        "terminate_instance", "DELETE", f"/instances/{instance_id}",
        note=note,
        args={"instance_id": instance_id, "force": force,
              "confirm_owner": confirm_owner},
        params=params,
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
    and lands in the audit log with your identity - say what the key is
    about to be used for.

    HANDLE THE VALUE LIKE THE SECRET IT IS: use it, never re-print it.
    Do not echo it into chat, write it into files or code, or put it on a
    command line that gets logged - pass it to subprocesses via an
    environment variable. It will exist in your context; that is the
    accepted cost of the handout model, and it is the only place it
    should exist.

    This tool can only return keys the user deposited in the research
    vault. Manifold's own credentials (the Lambda key, its API token)
    live in a different file this tool structurally cannot read - asking
    for them is a 404, so do not try."""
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
    """Deposit or rotate a research key in the shared vault, so the next
    agent (any CLI, any model) finds it instead of asking the user again.
    Names are lowercase snake_case ("congress_gov", "youtube"). Rotating
    is just setting the same name again; provenance is recorded.

    Deposit keys the USER gave you for research APIs. Do not deposit
    Manifold's own credentials or LLM provider keys - those have their
    own homes. There is deliberately no delete tool: agents rotate by
    overwriting, and removal is a human action in Settings."""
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

    Use this before a long stretch where Manifold will see no traffic from
    you — a detached training run, a model you serve over your own SSH
    tunnel, anything you fire and then stop polling. Manifold counts only
    the traffic that goes THROUGH it as activity, so a box working hard on
    a channel it cannot see looks abandoned and is reaped at the idle
    timeout. That has already destroyed a serving box and the run using it.

    THIS COSTS MONEY IF YOU FORGET IT. A box with keep-alive on bills until
    something else stops it, and the idle sweep is the thing that usually
    would. Switch it back on (enabled=false) the moment the long stretch
    ends, and prefer a max_lifetime_seconds ceiling at launch as the backstop
    — the ceiling still applies with keep-alive on, and is the only guard
    that does."""
    return await _call(
        "set_keep_alive", "POST", f"/instances/{instance_id}/keep-alive",
        note=note, args={"instance_id": instance_id, "enabled": enabled},
        body={"enabled": enabled},
    )


@mcp.tool()
async def sync_outputs(instance_id: str, note: str = "") -> dict:
    """rsync the instance's ephemeral scratch (/workspace/ephemeral) to
    the persistent filesystem (ephemeral-backup/), over the managed SSH
    connection. A node of a cluster, including a one-node GPU workspace,
    goes to its own folder, ephemeral-backup/<cluster id>/n<rank>/; the
    reply's synced_to names the folder used. $HOME is NOT in scope -
    state kept there dies with the box."""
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

    Call this BEFORE launching anything expensive. An agent that can start
    GPUs but cannot see the bill cannot limit itself; this is how you check
    what the session has already spent, and how you notice a box that is
    still running.

    Two honest limits on every number here:

    - It is MANIFOLD-OBSERVED. Only launches Manifold itself started are
      counted. An instance created in the Lambda console is not in these
      figures, and filesystem storage (billed per GB-month for as long as
      it exists) is not in the TOTALS - it appears as its own
      `storage_estimate` block, at the user-configured rate, never folded
      in. `lower_bound` says so in the response.
    - It is an UPPER BOUND on what it does count: the clock starts when the
      cloud accepted the launch, while billing really starts a little later,
      when the instance passes health checks. Over-reporting is the safe
      direction for a spend guard; `disclaimer` carries the same sentence
      the dashboard shows.

    Costs that cannot be known are reported as `unresolved` (a low/high
    range, with launch ids) and `rate_unknown` (a count) — never folded into
    a total as $0. Report them as unknown too; do not treat them as free.
    Times are bucketed in UTC. `mock: true` means fixture data, not spend.
    """
    return await _call("get_spend", "GET", "/spend/summary", note=note)


# -- jobs -----------------------------------------------------------------------


@mcp.tool()
async def list_templates(note: str = "") -> dict:
    """Job templates with parameter schemas (name, type, default, required).
    Templates run as Docker containers on the instance with the GPU attached.
    The user's favorite templates come FIRST, each flagged favorite: true -
    when several templates could do the job, prefer a favorite: it is the
    one the user actually reaches for."""
    return await _call("list_templates", "GET", "/templates", note=note)


@mcp.tool()
async def run_job(template: str, parameters: dict, note: str = "",
                  depends_on: list[str] | None = None,
                  code_revision: str = "",
                  input_artifacts: list[dict] | None = None) -> dict:
    """Enqueue a job from a template. Parameters are validated against the
    template schema immediately. The job runs on the connected instance;
    poll get_job_status. Logs stream to get_job_logs.

    depends_on chains jobs into a pipeline: pass task ids from earlier
    run_job calls and this job waits until ALL of them succeed, settling as
    'skipped' if any of them fails. Deps must already exist and may not be
    servers (a server never exits; to run a batch job against a live server,
    just run it - server and batch coexist on an instance by design)."""
    body: dict = {"template": template, "parameters": parameters}
    if depends_on:
        body["depends_on"] = depends_on
    if code_revision:
        body["code_revision"] = code_revision
    if input_artifacts:
        body["input_artifacts"] = input_artifacts
    return await _call(
        "run_job", "POST", "/tasks",
        note=note, args={"template": template, "parameters": parameters,
                         **({"depends_on": depends_on} if depends_on else {})},
        body=body,
    )


@mcp.tool()
async def plan_model_deployment(model_id: str, workload: str = "agent",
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

    model_id: a HuggingFace repo ("Qwen/Qwen3-8B"), a GGUF repo with a
    quant ("bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M"), or a local path under
    /data/models. workload: agent (tool calling, 32K context), chat, or
    swarm (many concurrent agents; prefers SGLang). Returns the engine
    (vllm/sglang/llamacpp), the agent parsers for the model family, the
    memory arithmetic (weights + KV cache vs VRAM, with its basis), and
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
    return await _call(
        "plan_model_deployment", "POST", "/models/plan", note=note,
        args={"model_id": model_id, "workload": workload}, body=body,
    )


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
    machine it names. To put a planned model on a NEW GPU while a
    connected box also fits, use the arguments, not plan= (that plan names
    the connected box). A plan is compiled for one machine (fp8, for
    instance, is only applied on GPUs that support it), so name the same
    instance_type to get the same plan. The reply's `plan` and `task` say
    what was queued: read them.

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
    """Is the model on this instance serving, answering, and verified for
    agents? `ready` = its API answers; `agent_ready` = a real tool call
    came back from it (checked once each time it becomes ready; false
    with `probe_error` when tool calling did not work, null fields while
    `agent_probe` is still running). `context_window_reported` is what
    the server itself says, or null."""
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
async def list_run_capsules(limit: int = 100, group_id: str = "",
                            note: str = "") -> dict:
    """List durable execution records, including capsules whose mutable job
    history has been cleared. Each entry includes lineage, frozen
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
    export_run_capsule."""
    params = {} if log_tail is None else {"log_tail": log_tail}
    return await _call(
        "get_run_capsule", "GET", f"/run-capsules/{capsule_id}",
        note=note, args={"capsule_id": capsule_id, **params},
        params=params or None,
    )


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
    """Export a run capsule as portable JSON or human-readable Markdown."""
    return await _call(
        "export_run_capsule", "GET",
        f"/run-capsules/{capsule_id}/export", note=note,
        args={"capsule_id": capsule_id, "format": format},
        params={"format": format}, text_response=True,
    )


@mcp.tool()
async def save_template(yaml_text: str, note: str = "") -> dict:
    """Create or update a CUSTOM job template from raw YAML, so a workflow
    you have proven by hand becomes a one-click recipe the user can rerun
    from the Jobs page without any agent involved. Validated exactly like
    bundled templates (image, command with {{param}} placeholders, parameter
    schema; volume mounts only under /workspace/ephemeral or {persistent};
    ports always loopback-bound). Returns the parsed template or the
    validation error. Prefer parameterizing over hardcoding: a template with
    good parameters serves the user forever."""
    return await _call(
        "save_template", "POST", "/templates/custom",
        note=note, args={"yaml": f"({len(yaml_text)} chars)"},
        body={"yaml": yaml_text},
    )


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
        # A CLI brain is allowed to think for up to 280s server-side; the
        # client's default 60s would abandon the call mid-answer.
        request_timeout=300.0,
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
                      note: str = "") -> dict:
    """Run ONE shell command on the instance over the managed SSH connection
    and return {exit_code, stdout, stderr}. Full shell parity, but audited:
    every command lands in the user's activity log with its exit code, which
    raw SSH would not. `timeout` is capped at 50s so the response always
    arrives before an MCP client request timeout (~60s). Use this for the
    quick real commands in between: inspecting files, checking nvidia-smi,
    preparing directories. Anything longer belongs in a job (run_job
    streams logs and survives restarts) or in run_detached - do NOT
    hand-roll `nohup ... &` here: run_detached does that properly, records
    the exit code, and keeps the idle sweep off the box while it runs."""
    timeout = max(1.0, min(float(timeout), 50.0))
    return await _call(
        "run_command", "POST", f"/instances/{instance_id}/run",
        note=note, args={"instance_id": instance_id, "command": command[:200]},
        body={"command": command, "timeout": timeout},
        request_timeout=timeout + 10.0,
    )


@mcp.tool()
async def run_detached(instance_id: str, command: str, purpose: str = "",
                       note: str = "") -> dict:
    """Start LONG work on the instance - a transfer, a compile, a bootstrap,
    anything that outlasts run_command's 50s cap - and return immediately
    with a handle. The command runs under setsid on the box, so it survives
    the SSH connection, this call, and even a backend restart; its exit
    code is recorded when it finishes.

    THIS ALSO PROTECTS THE BOX. While the command runs, Manifold's
    telemetry probe counts it as activity, so the idle sweep will not reap
    the instance mid-transfer even at 0% GPU - the case where a working box
    is otherwise indistinguishable from an abandoned one. You do NOT need
    to poll to keep it alive, and you do not need set_keep_alive for work
    started this way.

    `purpose` is what the work IS, in words - it appears in the activity
    verdict every other agent sees, so a good purpose is how your box
    avoids being mistaken for a stray. Poll detached_status(handle) for
    progress and the log tail; the full log is at
    ~/.manifold/detached/<handle>.log on the instance."""
    body = {"command": command, "note": purpose}
    return await _call(
        "run_detached", "POST", f"/instances/{instance_id}/run-detached",
        note=note,
        args={"instance_id": instance_id, "command": command[:200],
              "purpose": purpose},
        body=body,
    )


@mcp.tool()
async def detached_status(instance_id: str, handle: str,
                          note: str = "") -> dict:
    """Where a detached command stands: `state` is running | exited (with
    exit_code) | vanished | unreachable.

    Read the states literally. VANISHED means it ended and HOW is not
    knowable (a reboot, an external kill) - it is not a normal exit and not
    an error code. UNREACHABLE is a state of the connection, not the
    command: the work may well still be running; retry rather than
    concluding it stopped. `log_tail` carries the last lines of output."""
    return await _call(
        "detached_status", "GET",
        f"/instances/{instance_id}/detached/{handle}",
        note=note, args={"instance_id": instance_id, "handle": handle},
    )


@mcp.tool()
async def get_job_status(task_id: str, note: str = "") -> dict:
    """Job state (queued|running|succeeded|failed|skipped), exit code, and the
    persistent output paths it writes to."""
    return await _call(
        "get_job_status", "GET", f"/tasks/{task_id}",
        note=note, args={"task_id": task_id},
    )


@mcp.tool()
async def get_job_logs(task_id: str, tail: int = 100, note: str = "") -> dict:
    """The last `tail` log lines of a job (live while it runs)."""
    return await _call(
        "get_job_logs", "GET", f"/tasks/{task_id}/logs",
        note=note, args={"task_id": task_id, "tail": tail},
        params={"tail": tail},
    )


# -- storage ---------------------------------------------------------------------


@mcp.tool()
async def list_filesystems(note: str = "") -> dict:
    """Persistent filesystems with their regions. Filesystems are
    region-locked: an instance can only mount one in its own region."""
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
      - it attaches to ONE instance at a time. `attached_to` names the
        holder; a launch naming a held volume is refused, not queued.
      - it has NO bytes_used, on purpose. Nothing outside the instance can
        read a detached disk, and a 0 there would claim it is empty.
        `size_gb` is what was provisioned, which is also what bills.

    To use one, pass its name as launch_gpu's `filesystem` with
    provider="gcp" and its own `zone` as the region. Manifold formats it on
    first use and mounts it before the launch reports active; a launch whose
    volume could not be mounted FAILS rather than coming up with an
    unmounted path that looks persistent."""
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


@mcp.tool()
async def list_persistent_files(
    prefix: str = "", filesystem: str | None = None, note: str = ""
) -> dict:
    """Browse one directory level of a persistent filesystem.

    Prefers a RUNNING instance: if one is connected and mounts the target
    filesystem, this browses over its SSH connection (via the sidecar, at
    local-disk speed and needing NO S3 keys) — the same path the dashboard's
    per-instance Files panel uses. It returns {source, filesystem, root, path,
    entries:[{name, is_dir, size_bytes, modified}]}. `prefix` is relative to
    the filesystem, e.g. "outputs/images".

    Only when no connected instance mounts the filesystem does it fall back to
    Lambda's S3 "Files" API — which CAN browse with nothing running, but needs
    S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY in .env and returns {filesystem,
    files:[...]}. If `filesystem` is omitted and exactly one exists (or one
    instance is connected), it is used."""
    # 1) Keyless path: a connected instance that mounts this filesystem.
    hit = await _connected_instance_for_fs(filesystem)
    if hit is not None:
        instance_id, fs_name = hit
        # The sidecar's persistent root is /lambda/nfs (the filesystem's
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
        return result

    # 2) S3 fallback (needs keys; works with no instance running).
    if filesystem is None:
        listing = await _call(
            "list_persistent_files", "GET", "/filesystems", note="",
        )
        names = [f["name"] for f in listing.get("filesystems", [])]
        if len(names) != 1:
            result = {
                "error": f"Specify `filesystem`; available: {', '.join(names) or '(none)'}"
            }
            await _audit("list_persistent_files",
                         {"prefix": prefix}, note, result["error"])
            return result
        filesystem = names[0]
    result = await _call(
        "list_persistent_files", "GET", "/storage/files",
        note=note, args={"filesystem": filesystem, "prefix": prefix},
        params={"filesystem": filesystem, "prefix": prefix},
    )
    # No S3 keys AND no connected instance: point at the keyless route.
    if result.get("error") and "credential" in result["error"].lower():
        result["hint"] = (
            "No S3 Files keys configured. Launch or connect an instance that "
            "mounts this filesystem, then this browses it over SSH with no keys."
        )
    return result


async def _pick_instance(instance_id: str | None, tool: str, note: str,
                         args: dict) -> str | dict:
    """Use the given instance, or auto-select when exactly one is connected."""
    if instance_id:
        return instance_id
    listing = await _call(tool, "GET", "/instances", note="", args={})
    if listing.get("error"):
        # An unreachable backend must surface as exactly that - reporting
        # "connected instances: (none)" here would present a dead backend
        # as a healthy account with nothing running.
        return listing
    connected = [i["id"] for i in listing.get("instances", [])
                 if i.get("connection_state") == "connected"]
    if len(connected) != 1:
        result = {"error": f"Specify `instance_id`; connected instances: "
                           f"{', '.join(connected) or '(none)'}"}
        await _audit(tool, args, note, result["error"])
        return result
    return connected[0]


@mcp.tool()
async def upload_file(local_path: str, remote_path: str = "inbox/",
                      instance_id: str | None = None, note: str = "") -> dict:
    """Upload a file from THIS machine to an instance over the managed SSH
    connection. remote_path ending in '/' keeps the filename; a relative
    path is resolved against the instance's persistent filesystem.

    That path survives termination only while it is really mounted, so the
    upload is REFUSED (409) when it is not - on GCP a data volume is
    attached minutes before it is mounted, and writing into the unmounted
    path would put the file on the boot disk, which is deleted with the
    instance, while this tool reported it saved. Nothing is uploaded in that
    case and nothing is lost; wait for the launch to go active and retry.
    If instance_id is omitted and exactly one instance is connected, it is
    used."""
    args = {"local_path": local_path, "remote_path": remote_path,
            "instance_id": instance_id}
    if not os.path.isfile(local_path):
        result = {"error": f"local file not found: {local_path}"}
        await _audit("upload_file", args, note, result["error"])
        return result
    target = await _pick_instance(instance_id, "upload_file", note, args)
    if isinstance(target, dict):
        return target
    try:
        with open(local_path, "rb") as fh:
            resp = await _http().post(
                f"/instances/{target}/files/upload",
                files={"file": (os.path.basename(local_path), fh)},
                data={"dest": remote_path},
            )
        # Same guard as _call: a 500 that escaped the route is a plain-text
        # page, and .json() on it would raise instead of reporting the status.
        try:
            payload = resp.json() if resp.content else {}
        except ValueError:
            payload = {"detail": (resp.text or "").strip()[:300]
                       or f"HTTP {resp.status_code} (non-JSON response)"}
    except httpx.HTTPError as exc:
        result = {"error": f"upload failed: {exc}"}
        await _audit("upload_file", args, note, result["error"])
        return result
    if resp.status_code >= 400:
        result = {"error": payload.get("detail", f"HTTP {resp.status_code}")}
        await _audit("upload_file", args, note, f"rejected: {result['error']}")
        return result
    await _audit("upload_file", args, note,
                 f"ok: {payload.get('bytes', 0)} bytes -> {payload.get('path')}")
    return payload


# Resumable download tuning. Each ranged request stays small enough to
# finish quickly; the whole tool call returns before a typical MCP client
# request timeout (~60s) and reports progress instead of erroring, so a
# large file is fetched by calling download_file repeatedly (it resumes
# from the .part file automatically). A 127MB batch output used to require
# manual split/reassemble on the instance; this bakes that pattern in.
DOWNLOAD_CHUNK_BYTES = 16 * 1024 * 1024
DOWNLOAD_TIME_BUDGET_SECONDS = 40.0


@mcp.tool()
async def download_file(remote_path: str, local_path: str,
                        instance_id: str | None = None, note: str = "") -> dict:
    """Download a file from an instance to THIS machine over the managed
    SSH connection. Relative remote paths read from the persistent
    filesystem. If instance_id is omitted and exactly one instance is
    connected, it is used.

    Large files are safe here: the transfer runs in bounded chunks and
    this returns complete=false with progress before any client timeout
    would hit. When you see complete=false, just call download_file again
    with the SAME arguments - it resumes from where it stopped (progress
    lives in <local_path>.part until the file is whole and verified by
    size, then it is moved into place)."""
    args = {"remote_path": remote_path, "local_path": local_path,
            "instance_id": instance_id}
    target = await _pick_instance(instance_id, "download_file", note, args)
    if isinstance(target, dict):
        return target

    part_path = local_path + ".part"
    parent = os.path.dirname(os.path.abspath(local_path))
    os.makedirs(parent, exist_ok=True)
    offset = os.path.getsize(part_path) if os.path.exists(part_path) else 0

    loop = asyncio.get_event_loop()
    started = loop.time()
    total = None
    try:
        while True:
            async with _http().stream(
                "GET", f"/instances/{target}/files/download",
                params={"path": remote_path, "offset": offset,
                        "max_bytes": DOWNLOAD_CHUNK_BYTES},
            ) as resp:
                if resp.status_code == 416:
                    # The remote file changed under our .part: start over.
                    await _audit("download_file", args, note,
                                 "remote file changed; restarting from 0")
                    os.remove(part_path)
                    offset = 0
                    continue
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode(errors="replace")
                    result = {"error": body[:300] or f"HTTP {resp.status_code}"}
                    await _audit("download_file", args, note,
                                 f"rejected: {result['error'][:150]}")
                    return result
                total = int(resp.headers["X-File-Size"])
                with open(part_path, "ab") as fh:
                    async for chunk in resp.aiter_bytes():
                        fh.write(chunk)
                offset = os.path.getsize(part_path)

            if offset >= total:
                os.replace(part_path, local_path)
                await _audit("download_file", args, note,
                             f"ok: {offset} bytes -> {local_path}")
                return {"local_path": local_path, "bytes": offset,
                        "complete": True}
            if loop.time() - started > DOWNLOAD_TIME_BUDGET_SECONDS:
                await _audit(
                    "download_file", args, note,
                    f"in progress: {offset}/{total} bytes")
                return {
                    "complete": False,
                    "bytes_done": offset,
                    "total_bytes": total,
                    "detail": (
                        f"{offset}/{total} bytes so far. Call download_file "
                        f"again with the same arguments to resume - progress "
                        f"is kept in {part_path}."
                    ),
                }
    except httpx.HTTPError as exc:
        result = {
            "error": f"download interrupted: {exc}",
            "detail": (f"progress is kept in {part_path}; call "
                       f"download_file again to resume"),
        }
        await _audit("download_file", args, note, result["error"])
        return result


async def _task_settled(task_id: str) -> bool:
    """True once the task reached a terminal state. Best-effort: any error
    (unreachable backend, bad status) reads as 'not settled', leaving the
    follow loop's own deadline and error handling to decide what to do."""
    try:
        resp = await _http().get(f"/tasks/{task_id}", timeout=15.0)
        if resp.status_code >= 400:
            return False
        status = resp.json().get("status")
    except (httpx.HTTPError, ValueError):
        return False
    return status in ("succeeded", "failed", "skipped")


@mcp.tool()
async def stream_job_logs(task_id: str, max_seconds: float = 1800.0,
                          note: str = "") -> dict:
    """Follow a job's logs until it finishes (or max_seconds elapses), then
    return every collected line in order. Useful for agents tracking long
    training or fine-tuning runs.

    Poll-based on the log sequence cursor rather than a long-held SSE socket:
    each HTTP call is short, so a run that goes quiet for minutes between log
    lines never trips a request timeout (the old SSE version errored after
    30s of quiet)."""
    args = {"task_id": task_id, "max_seconds": max_seconds}
    loop = asyncio.get_event_loop()
    deadline = loop.time() + max_seconds
    last_seq = -1
    lines: list[dict] = []
    try:
        while True:
            resp = await _http().get(f"/tasks/{task_id}/logs", timeout=15.0)
            if resp.status_code >= 400:
                body = (resp.text or "").strip()
                result = {"error": body[:300] or f"HTTP {resp.status_code}"}
                await _audit("stream_job_logs", args, note,
                             f"rejected: {result['error']}")
                return result
            for line in resp.json().get("lines", []):
                if line.get("seq", 0) > last_seq:
                    last_seq = line["seq"]
                    lines.append(line)
            if await _task_settled(task_id) or loop.time() >= deadline:
                break
            await asyncio.sleep(2.0)
    except httpx.HTTPError as exc:
        result = {"error": f"streaming failed: {exc}"}
        await _audit("stream_job_logs", args, note, result["error"])
        return result
    await _audit("stream_job_logs", args, note,
                 f"ok: {len(lines)} lines streamed")
    return {"task_id": task_id, "lines": lines, "count": len(lines)}


@mcp.tool()
async def stream_task_events(task_id: str, max_seconds: float = 1800.0,
                             note: str = "") -> dict:
    """Follow a task's lifecycle events (queued -> launched -> started ->
    finished/failed) until it settles (or max_seconds elapses), then return
    every event once, in order.

    Poll-based on the event-id cursor rather than a long-held SSE socket:
    each HTTP call is short, so a training run's long quiet period never
    trips a request timeout (the old SSE version errored after 30s of
    quiet)."""
    args = {"task_id": task_id, "max_seconds": max_seconds}
    loop = asyncio.get_event_loop()
    deadline = loop.time() + max_seconds
    seen_ids: set = set()
    events: list[dict] = []
    try:
        while True:
            resp = await _http().get(f"/tasks/{task_id}/events", timeout=15.0)
            if resp.status_code >= 400:
                body = (resp.text or "").strip()
                result = {"error": body[:300] or f"HTTP {resp.status_code}"}
                await _audit("stream_task_events", args, note,
                             f"rejected: {result['error']}")
                return result
            for ev in resp.json().get("events", []):
                if ev.get("id") not in seen_ids:
                    seen_ids.add(ev.get("id"))
                    events.append(ev)
            if await _task_settled(task_id) or loop.time() >= deadline:
                break
            await asyncio.sleep(2.0)
    except httpx.HTTPError as exc:
        result = {"error": f"streaming failed: {exc}"}
        await _audit("stream_task_events", args, note, result["error"])
        return result
    await _audit("stream_task_events", args, note,
                 f"ok: {len(events)} events streamed")
    return {"task_id": task_id, "events": events, "count": len(events)}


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
                            confirm_owner: str = "", note: str = "") -> dict:
    """Safely terminate every node of a cluster, all nodes at once.

    With force=false each node's unsaved scratch files are rescued first.
    A node whose files cannot be saved is LEFT RUNNING and reported with
    outcome "blocked" and its unpersisted_files; the other nodes still go
    down, and `terminated` is true only when every node is down. Save the
    files (or pass force=true to accept the loss) and call this again:
    nodes already down are reported as such and not touched again. A node
    whose machine creation was in flight reports "create_unconfirmed"
    until the backend has found out whether a machine was started.

    Only terminate clusters you launched: another principal's cluster is
    refused with its owner's name, and confirm_owner=<that name> overrides
    when you are sure."""
    args = {"cluster_id": cluster_id, "force": force,
            "confirm_owner": confirm_owner}
    params: dict = {"force": str(force).lower()}
    if confirm_owner:
        params["confirm_owner"] = confirm_owner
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
    """Returns swarm health, queue depth, and active subagent stats."""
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
# get_pending_approvals / decide_approval tools. harness_wait_events's
# docstring is where the statuses are spelled out for the agent.

# The long-poll's server-side wait per call: under the ~60 s an MCP client
# allows one request, with room for the reply.
HARNESS_WAIT_CAP_SECONDS = 50.0


@mcp.tool()
async def harness_start_session(model: str, workspace_kind: str = "none",
                                workspace_root: str = "", instance_id: str = "",
                                message: str = "", mcp_servers: list[str] | None = None,
                                sandbox: str = "auto", sandbox_image: str = "",
                                note: str = "") -> dict:
    """Start an agent harness session: Manifold's own coding agent, driven
    by `model` (any name the /v1 gateway routes: a served model, an alias,
    a local engine's model, an api: brain).

    workspace_kind: "none" (talk, manifold_ops and MCP tools only),
    "remote_gpu" (needs instance_id of a CONNECTED instance; workspace_root
    defaults to /workspace/ephemeral) or "local" (a folder on the user's
    machine that the user allowed, in Manifold's Settings or under
    harness.local_roots in config.yaml: only they can allow one, there is no
    tool for it; admin role only, and refused in mock mode, without an API
    token, or on Windows).

    sandbox and sandbox_image are for "local" only: where its commands run.
    "docker" is a container that sees only the folder and has no network;
    builds and tests run there without asking. "host" is the user's
    computer, where every command that is not plainly read-only asks them
    first. "auto" is what config.yaml says (Docker when it is usable, if it
    says nothing). sandbox_image names the Docker image to use, which must
    already hold the project's tools (node:22 for a Node project); the
    default image has only Python. What cannot be had is refused (409) with
    the reason, never swapped for the other one.

    mcp_servers names external MCP servers from harness_list_mcp_servers to
    give the agent (admin role, unless every one named has "operators": true
    in its config).

    With `message` the first run starts at once (status running), unless
    a rollback of the same workspace is in progress: the session then says
    idle with status_reason waiting_for_rollback, and its run starts by
    itself when the rollback ends. Without a message the session is idle
    until harness_send_message. Then call harness_wait_events with the
    returned id to follow it. The backend's refusal (409 model not
    available, 403 role, ...) comes back verbatim as `error`."""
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
    return await _call("harness_start_session", "POST", "/harness/sessions",
                       note=note, args=args, body=body,
                       audit_refusal_text=not local)


@mcp.tool()
async def harness_list_sessions(limit: int = 20, note: str = "") -> dict:
    """Agent harness sessions, newest first, with status and status_reason
    (no prompts or turns: harness_get_session has those). Local-workspace
    sessions are listed only to admins."""
    limit = max(1, min(int(limit), 1000))
    return await _call("harness_list_sessions", "GET", "/harness/sessions",
                       note=note, args={"limit": limit}, params={"limit": limit})


@mcp.tool()
async def harness_get_session(session_id: str, turns_after: int | None = None,
                              note: str = "") -> dict:
    """One harness session: status, status_reason, turns (each with
    step_index and role), checkpoints (ids for harness_rollback), pending
    approvals, and spend/context/cache figures (null means not known,
    never zero). Pass turns_after=<step> to get only newer turns. To FOLLOW
    a running session use harness_wait_events instead of calling this in a
    loop."""
    params = {"turns_after": turns_after} if turns_after is not None else None
    return await _call("harness_get_session", "GET", f"/harness/sessions/{session_id}",
                       note=note, args={"session_id": session_id,
                                        "turns_after": turns_after}, params=params)


@mcp.tool()
async def harness_send_message(session_id: str, content: str, note: str = "") -> dict:
    """Send the session a user message. If it is running, the message
    steers it: it is read at the next safe boundary (started=false,
    deferred=false). If it is at rest it starts a new run (started=true),
    unless a rollback of the same workspace is in progress: then
    started=false and deferred=true, the session keeps its status with
    status_reason waiting_for_rollback, and the run starts by itself when
    the rollback ends (harness_interrupt drops that run; the message stays
    queued for harness_resume). `after_interrupt: true` (with
    deferred=true): an interrupt is still stopping the run; the message
    starts a new run once it has stopped. Either way, then call
    harness_wait_events. Refused: a cancelled session or one whose cancel
    is still in progress (409), and a session whose access was
    revoked (409, or 403 to an operator for an admin-only MCP server; see
    access_revoked in harness_wait_events). Only the session's creator or
    an admin may send."""
    return await _call("harness_send_message", "POST",
                       f"/harness/sessions/{session_id}/messages", note=note,
                       args={"session_id": session_id, "content_chars": len(content)},
                       body={"content": content})


@mcp.tool()
async def harness_wait_events(session_id: str, after: int = 0, wait_seconds: float = 25,
                              note: str = "") -> dict:
    """Follow a harness session: the events after cursor `after`, waiting up
    to wait_seconds (capped at 50, to fit MCP client timeouts) for the
    first new one while the session is running or waiting for approval.
    A reply holds at most 500 events; `more` is true when newer events are
    already waiting. Call it repeatedly, passing next_after as `after`,
    until `status` is not running or waiting_approval, `status_reason` is
    not waiting_for_rollback, AND more is false (`status` is the session's
    status now, so a finished session read from an old cursor says
    completed while its last events are still unread). A session at rest
    answers at once, except one whose status_reason is
    waiting_for_rollback: its queued message runs when a rollback of its
    workspace ends, so the call waits for that like for a running one.

    Event kinds: session_status {status, reason}, turn_started,
    text_delta / reasoning_delta (streamed text), assistant_turn (the whole
    reply, with tool_calls), tool_started, tool_output_delta, tool_result
    {ok, summary}, approval_requested (decide it with decide_approval),
    approval_decided, approval_skipped (a command a person allowed for the
    session ran without a card), command_allow_granted,
    command_allow_revoked, checkpoint_created, compaction, rollback, error,
    steer_queued {inbox_id, deferred} (a message was queued; deferred=true
    when its run waits for a rollback), steer_consumed (the model read it),
    access_revoked {message}, model_retry, tool_mode_switched,
    checkpoint_unavailable, context_truncation_suspected.
    Status meanings: idle = nothing asked yet (or, with status_reason
    waiting_for_rollback, a queued message waits for a rollback); running
    = working; waiting_approval = a tool call waits for a human
    (get_pending_approvals / decide_approval); paused = stopped on purpose,
    status_reason says why: interrupted_by_user, interrupted_by_restart or
    step_limit_reached, which harness_resume continues; repeated_failure
    (one call kept failing with nothing changed in between, last_error
    names the tool), where a message saying what to try instead does more
    than harness_resume; tool_call_not_run (the model kept writing tool
    calls in a form that cannot be run) or no_answer (its replies were
    empty), which harness_resume lets it try again, though a model that is
    better at calling tools does more;
    token_budget_reached or spend_limit_reached, which needs a higher
    token_budget or spend_limit_usd passed to harness_resume;
    context_exhausted (what must be kept no longer fits the context
    window): harness_resume tries again and pauses again if it still does
    not fit, so harness_fork from an earlier step is the way on; or
    access_revoked: the session's folder is no longer allowed, or the
    current config no longer allows its sandbox or one of its MCP servers
    (last_error says which), or the key that created the session was
    revoked. Then
    harness_resume and harness_send_message are refused (409), and
    harness_fork too until an admin restores that access; for a revoked
    creator key nothing is restored, and an admin's fork (theirs) is the
    way to continue. When the server
    was only closed to operators (admin-only), they are refused with 403
    to an operator, and an admin may continue the session.
    harness_rollback is refused (409) only when the local root or sandbox
    was revoked: a revoked MCP server does not block it, because a
    rollback touches only the workspace. completed = final answer given,
    send a message to continue; failed = status_reason and last_error say
    why, harness_resume retries; cancelled = ended for good."""
    wait = max(0.0, min(float(wait_seconds), HARNESS_WAIT_CAP_SECONDS))
    after = max(0, int(after))
    return await _call(
        "harness_wait_events", "GET", f"/harness/sessions/{session_id}/events",
        note=note, args={"session_id": session_id, "after": after, "wait_seconds": wait},
        params={"after": after, "stream": "false", "wait_seconds": wait},
        # The backend parks up to `wait`; headroom past that so a legitimate
        # wait is not misread as a dead backend.
        request_timeout=wait + 15.0)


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
    """Start a new run of a paused or failed session. A session paused on
    token_budget_reached or spend_limit_reached needs a higher token_budget
    or spend_limit_usd here, or it pauses again at once. One paused on
    context_exhausted pauses again if what must be kept still does not
    fit (harness_fork from an earlier step instead). One paused on
    access_revoked is refused with 409 "cannot continue: ..." until an
    admin restores the folder, sandbox or MCP server that last_error
    names; when the session's creator key was revoked it stays refused
    (a revoked key is never restored) and an admin forks it instead. When that server is only closed to operators (admin-only), an
    operator gets 403 and an admin may resume it. 409 "nothing to resume"
    means the model already answered: send a message instead. Then call
    harness_wait_events."""
    body: dict = {}
    if token_budget is not None:
        body["token_budget"] = token_budget
    if spend_limit_usd is not None:
        body["spend_limit_usd"] = spend_limit_usd
    return await _call("harness_resume", "POST", f"/harness/sessions/{session_id}/resume",
                       note=note, args={"session_id": session_id, **body}, body=body)


@mcp.tool()
async def harness_fork(session_id: str, from_step: int, rollback: bool = False,
                       note: str = "") -> dict:
    """Copy the session's history through step `from_step` (moved back to
    the nearest complete step: effective_step) into a NEW idle session that
    shares the same workspace; send it a message to try another approach.
    rollback=true also restores the workspace to how it was after that step
    (the current state is checkpointed first, so it can be undone); refused
    while any session sharing the workspace is running. The fork gets this
    session's MCP servers and gates (its gated classes are the parent's
    plus the current harness.gated_classes), so a session paused on
    access_revoked because the config no longer allows its local root,
    sandbox or an MCP server is refused like harness_resume (409, or 403 to
    an operator for an admin-only MCP server). When the cause is that the
    key that created the session was revoked, the fork is the way on: it
    is the caller's own new session, so an admin's fork continues the
    work."""
    return await _call("harness_fork", "POST", f"/harness/sessions/{session_id}/fork",
                       note=note, args={"session_id": session_id, "from_step": from_step,
                                        "rollback": rollback},
                       body={"from_step": from_step, "rollback": rollback})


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
    """The external MCP servers a harness session may be given (admin
    role): name, transport, valid/error, enabled, operators (true = an
    operator may use it), auto_approve, and env/header KEY names (never
    values). tools is null while a server is not connected (not listed,
    which is not "no tools"); refresh=true connects each valid, enabled
    server that is not connected and lists its tools (it starts their
    programs); a connected server shows the list it gave when it
    connected; every open connection is pinged first: connected is true
    only when it answered, null when that cannot be told (no answer in
    time, or a -32000 error), false when it had ended (refresh=true then reconnects it)."""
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
    llama-server, Ollama) and list all managed loopback runners."""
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
    note: str = "",
) -> dict:
    """Start a managed local MLX or llama-server runner strictly on 127.0.0.1
    and expose it automatically through BrainRegistry and the /v1 Gateway."""
    body: dict = {
        "engine": engine,
        "model": model,
        "ctx_size": ctx_size,
        "n_gpu_layers": n_gpu_layers,
        "parallel": parallel,
        "cache_type_k": cache_type_k,
        "cache_type_v": cache_type_v,
        "flash_attn": flash_attn,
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
    """List active and recent resumable local model pulls (SFTP and HuggingFace Hub)."""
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
    auto_escalate_after_failures: int = 2,
    max_escalations: int = 5,
    require_approval: bool = False,
    escalate_next_turn: bool = False,
    reason: str | None = None,
    clear: bool = False,
    note: str = "",
) -> dict:
    """Configure, clear, or arm explicit hybrid local <-> cloud-GPU escalation
    for a harness session."""
    body: dict = {
        "auto_escalate_after_failures": auto_escalate_after_failures,
        "max_escalations": max_escalations,
        "require_approval": require_approval,
        "escalate_next_turn": escalate_next_turn,
        "clear": clear,
    }
    if deep_model is not None:
        body["deep_model"] = deep_model
    if reason is not None:
        body["reason"] = reason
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
    limit: int = 50,
    note: str = "",
) -> dict:
    """List immutable, SHA-256-verified Agent Run Capsules."""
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
    """Seal an immutable, SHA-256-hashed Agent Run Capsule from a harness session."""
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
    format: str = "sharegpt_tools",
    only_verified_passing: bool = True,
    include_reasoning: bool = True,
    destination: str = "local",
    instance_id: str | None = None,
    student_base_model: str = "Qwen/Qwen2.5-7B-Instruct",
    note: str = "",
) -> dict:
    """Export sealed Agent Run Capsules into a secret-redacted training dataset
    (sharegpt_tools, openai_messages, or dpo_pairs) with a reviewable
    axolotl-finetune -> lora-merge -> gguf-quantize / multi-LoRA recipe."""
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
    mcp.run()   # stdio transport


if __name__ == "__main__":
    main()
