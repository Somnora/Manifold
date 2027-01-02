"""manifold_ops: Manifold's own GPU, job, spend and model operations as one
harness tool (Phase 119, DESIGN 10.2 and 8.4).

Every op calls the SAME guarded function its HTTP route calls, with the
session's principal: launches go through orchestrator.request_launch (the
budget, concurrency, policy and region guards), termination through
orchestrator.terminate (which rescues the instance's files first), jobs
through coerce_parameters -> guard_remote_code -> a run capsule -> the
queue. A guard's refusal comes back to the model as "Error: <the guard's
own sentence>".

Launches are tagged `purpose = "harness:<session id> <purpose>"`, which is
how a session's spend is found (spend_for_session) and how its
spend_limit_usd is enforced before the next launch.

What this module must never do:
- reach a cloud, the queue or the database around a guard;
- run an op in the name of a principal whose key has been revoked (asked
  again in the op's own task, right before the guarded call);
- terminate with force=True, or override another principal's ownership
  (confirm_owner): the model gets the owner's message instead;
- launch past the session's spend limit, or launch at all when the
  session's spend cannot be bounded (a launch with no known rate);
- launch a different machine than the one the approval card showed:
  request_launch gets allow_fallback_types=False, so config.yaml's
  fallback types never stand in for the approved type and price (the
  dispatcher does the same for a job with a machine of its own);
- let an interrupt cut a spending or destructive op in half: those ops
  are shielded, left to finish, and their real outcome is audited;
- say an op failed when it may have taken effect (ok is None then);
- invent a value: a field the source did not give is absent.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import posixpath
import stat
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable

from app import job_results, needs_files, own_machine, spend
from app.auth import bind_principal
from app.counted import counted
from app.data_safety import describe_size
from app.db import utcnow
from app.disk import disk_is_full
from app.dispatcher import ParameterError, coerce_parameters
from app.harness import budgets
from app.harness.approvals import gpu_spend_preview, principal_problem
from app.harness.context_engine import display_name
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    approval_for,
    audit_tool,
    session_id,
)
from app.harness.tools import job_folder
from app.harness.tools.files import READ_CAP_BYTES, file_to_read
from app.harness.workspace import WorkspaceError, looks_binary
from app.job_files import folder_place, place
from app.lambda_api import LambdaAPIError
from app.model_catalog import models_to_start_with
from app.model_compiler import parser_advice
from app.orchestrator import (HomeFilesAtRisk, LaunchRejected, TerminationBlocked,
                              TerminationRefused, TurnedOff, answer_lost)
from app.providers.base import ProviderError, price_note
from app.run_capsules import manual_job_snapshot
from app.serving import port_collisions, with_port_to_ask
from app.storage import StorageError
from app.stored_files import CannotLook

logger = logging.getLogger("manifold.harness.tools.manifold_ops")

# The launch route caps purpose at 200 characters; "harness:hs_<12 hex> "
# takes 24 of them.
PURPOSE_MAX_CHARS = 170
LOG_TAIL_DEFAULT = 50
LOG_TAIL_MAX = 500

# op -> (required args, optional args, read-only?). Arg types are in the
# schema below; this table says which op takes which.
OPS: dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]] = {
    "list_instances": ((), (), True),
    "list_instance_types": ((), ("provider",), True),
    "list_files": (("filesystem",), ("folder",), True),
    "launch_gpu": (("instance_type", "region"),
                   ("filesystem", "provider", "purpose", "name"), False),
    "get_launch_status": (("launch_id",), (), True),
    "cancel_launch": (("launch_id",), (), False),
    "terminate_instance": (("instance_id",), ("lose_home_files", "save_here"), False),
    "list_templates": ((), (), True),
    "run_job": (("template",), ("parameters", "instance_id", "files", "copy_results",
                                "auto_manage", *own_machine.MACHINE_ARGS), False),
    "get_job_status": (("task_id",), (), True),
    "get_job_logs": (("task_id",), ("tail",), True),
    "get_job_results": (("task_id",), ("file",), True),
    "cancel_job": (("task_id",), (), False),
    "sync_outputs": (("instance_id",), (), False),
    "spend_summary": ((), (), True),
    "list_models": ((), (), True),
}
READ_OPS = frozenset(op for op, (_, _, read) in OPS.items() if read)

ARG_PROPERTIES: dict[str, dict] = {
    "instance_type": {"type": "string", "minLength": 1,
                      "description": "e.g. gpu_1x_a10 (from list_instance_types)."},
    "region": {"type": "string", "minLength": 1},
    "filesystem": {"type": "string", "minLength": 1,
                   "description": "One of list_instance_types' filesystems, "
                                  "in the same region."},
    "folder": {"type": "string",
               "description": "From the filesystem's root, e.g. datasets/rows. Left out: "
                              "the root."},
    "provider": {"type": "string", "minLength": 1,
                 "description": "Cloud name; default: the account's default cloud."},
    "purpose": {"type": "string", "maxLength": PURPOSE_MAX_CHARS,
                "description": "Why this GPU is needed (shown to the user)."},
    "name": {"type": "string", "maxLength": 64},
    "launch_id": {"type": "string", "minLength": 1},
    "instance_id": {"type": "string", "minLength": 1},
    "lose_home_files": {"type": "boolean",
                        "description": "The files in its home folder may be deleted."},
    "save_here": {"type": "boolean",
                  "description": "Copy its files to the user's computer as well: for an "
                                 "instance without a filesystem."},
    "auto_manage": {"type": "boolean",
                    "description": "Launch a GPU only for this job, save its files and "
                                   "terminate it when the job ends."},
    "template": {"type": "string", "minLength": 1},
    "parameters": {"type": "object", "description": "Template parameters."},
    "files": {"type": "object",
              "description": 'What the job reads from this session\'s folder, as '
                             '{"scripts/train.py": "train.py"}: the place on its '
                             'filesystem, and the file or folder here. No upload is needed '
                             'before. Of a folder, what git ignores is not sent.'},
    "copy_results": {"type": "boolean",
                     "description": "Copy what it wrote to the user's computer when it "
                                    "has succeeded."},
    "task_id": {"type": "string", "minLength": 1},
    "tail": {"type": "integer", "minimum": 1, "maximum": LOG_TAIL_MAX},
    "file": {"type": "string", "minLength": 1,
             "description": "One of the files that get_job_results lists: its text."},
}

PARAMS = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": list(OPS)},
        "args": {"type": "object", "properties": ARG_PROPERTIES,
                 "additionalProperties": False,
                 "description": "The op's arguments, listed in the tool description."},
    },
    "required": ["op"],
    "additionalProperties": False,
}

DESCRIPTION = (
    "Use Manifold itself: GPU instances, jobs, spend, served models. launch_gpu "
    "and run_job may wait for a human's approval. Ops:\n"
    "- list_instances {}\n"
    "- list_instance_types {provider?}: also filesystems\n"
    "- list_files {filesystem, folder?}: names there; never guess\n"
    "- launch_gpu {instance_type, region, filesystem?, provider?, purpose?, name?}: "
    "starts billing; then poll get_launch_status. Without a filesystem most jobs "
    "refuse to run on it. No other type is tried\n"
    "- get_launch_status {launch_id}\n"
    "- cancel_launch {launch_id}: while it waits for a GPU\n"
    "- terminate_instance {instance_id, lose_home_files?, save_here?}: saves "
    "/workspace/ephemeral first; refused while the home folder, never saved, "
    "holds files\n"
    "- list_templates {}\n"
    "- run_job {template, parameters?, files?, copy_results?, instance_id?}: "
    "queues a job. Best for one job: no instance_id but {auto_manage: true, "
    "instance_type, region, filesystem}\n"
    "- get_job_status {task_id}\n"
    "- get_job_logs {task_id, tail?}\n"
    "- get_job_results {task_id, file?}: what copy_results copied\n"
    "- cancel_job {task_id}: only a machine of its own ends too\n"
    "- sync_outputs {instance_id}: copies scratch files to its filesystem\n"
    "- spend_summary {}\n"
    "- list_models {}: those served now")


# -- argument checks the schema cannot express --------------------------------------


def check_args(arguments: Any) -> list[str]:
    """Which args each op takes. Copes with malformed input (the schema
    check reports that)."""
    if not isinstance(arguments, dict):
        return []
    op = arguments.get("op")
    args = arguments.get("args") or {}
    if op not in OPS or not isinstance(args, dict):
        return []
    required, optional, _ = OPS[op]
    problems = []
    if "force" in args:
        problems.append("force is not allowed: termination always saves the "
                        "instance's files first, and the harness may never skip that")
    if "confirm_owner" in args:
        problems.append("confirm_owner is not allowed: an instance another principal "
                        "launched is terminated only by them or by a human")
    for key in args:
        if key in ARG_PROPERTIES and key not in required and key not in optional:
            takes = ", ".join(required + optional) or "no args"
            problems.append(f"{op} does not take {key!r} (it takes: {takes})")
    for key in required:
        if key not in args:
            problems.append(f"{op} needs args.{key}")
    if op == "run_job" and (why := own_machine.misplaced(args)):
        problems.append(why)
    return problems


# -- spend (DESIGN 8.4) ----------------------------------------------------------------


def session_purpose_prefix(sid: str) -> str:
    return f"harness:{sid}"


def _is_session_launch(row: dict, sid: str) -> bool:
    purpose = row.get("purpose") or ""
    prefix = session_purpose_prefix(sid)
    return purpose == prefix or purpose.startswith(prefix + " ")


def launches_of(db, sessions: list[str]) -> list[dict]:
    """What these sessions launched."""
    return [row for row in db.list_launches()
            if any(_is_session_launch(row, sid) for sid in sessions)]


def spend_for_session(db, orchestrator, sid: str, *, now_iso: str | None = None) -> dict:
    """What the instances this session launched have cost, from the launch
    rows tagged with its purpose prefix, priced by spend.launch_cost with
    the same evidence /spend uses (never a second accrual).

    {"spend_usd": sum of point costs, or None if any is unknown,
     "spend_usd_upper": sum of upper bounds, or None if any is unknown,
     "complete": every upper bound known, "launches": count}
    """
    rows = launches_of(db, [sid])
    live_ids, listed_providers = orchestrator.last_cloud_snapshot()
    boot_timeout = orchestrator.settings.launch.boot_timeout_seconds
    now = now_iso or utcnow()
    costs = []
    for row in rows:
        provider = row.get("provider") or "lambda"
        listed = True if listed_providers is None else provider in listed_providers
        costs.append(spend.launch_cost(row, now_iso=now, live_ids=live_ids,
                                       provider_listed=listed,
                                       boot_timeout_seconds=boot_timeout))
    points = [c["usd"] for c in costs]
    uppers = [c["usd_high"] for c in costs]
    return {
        "spend_usd": None if any(v is None for v in points) else round(sum(points), 4),
        "spend_usd_upper": None if any(v is None for v in uppers) else round(sum(uppers), 4),
        "complete": all(v is not None for v in uppers),
        "launches": len(rows),
    }


def _refuse_over_spend_limit(ctx: ToolContext) -> None:
    """Before launch_gpu, and before a job that gets a machine of its own."""
    why = over_spend_limit(ctx.services.db, ctx.services.spend_of_session,
                           session_id(ctx), ctx.session)
    if why:
        raise ToolProblem(why)


def over_spend_limit(db, spend_of_session, own: str,
                     session: dict | None = None) -> str | None:
    """Why session `own` may not launch a machine now: a spend limit it counts
    towards is reached, or the spend under it cannot be bounded
    (conservative: the upper bound is what is compared). A limit covers the
    session's helpers, so a helper counts towards its coordinator's limit
    too (budgets.py, phase 134)."""
    for sid in budgets.with_coordinators(db, own):
        row = session if session and sid == own else db.get_harness_session(sid)
        limit = row.get("spend_limit_usd") if row else None
        if limit is None:
            continue
        spent = budgets.spend(db, spend_of_session, sid)
        upper = spent["spend_usd_upper"] if spent else None
        whose = "this session" if sid == own else f"session {sid}, which started this helper,"
        if upper is None:
            return (f"launch refused: {whose} has a spend limit, and the cost "
                    f"of an instance launched under it is not known, so its "
                    f"spend cannot be bounded. Ask the user.")
        if upper >= limit:
            limit_of = "this session's spend limit" if sid == own else (
                f"the spend limit of session {sid}, which covers its helpers,")
            return (f"launch refused: {limit_of} of ${limit:.2f} "
                    f"is reached (up to ${upper:.2f} so far). Ask the user to "
                    f"raise it.")
    return None


# -- a job's files from the session's folder (Phase 499) -------------------------------

FILES_MAX = 50
# Read into memory, one after the other. The same for all of a folder.
FILE_MAX_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _Brought:
    """One file or folder that comes with a job."""

    path: str                               # in the session's folder
    bytes: int
    folder: job_folder.Folder | None = None
    imports: tuple[str, ...] = ()           # that nobody sends

    def on_the_card(self, where: str) -> str:
        if self.folder is None:
            missing = f"; it imports {self.not_sent()}, not sent" if self.imports else ""
            return (f"{display_name(self.path)} ({describe_size(self.bytes)}) as "
                    f"{display_name(where)}{missing}")
        name = ("this session's whole folder" if self.folder.root == "."
                else f"{display_name(self.folder.root)}/")
        return f"{name} ({self.folder.said()}) as {display_name(where)}/"

    def not_sent(self) -> str:
        return job_folder.names(self.folder.stays if self.folder else list(self.imports))


async def _files_to_bring(ctx: ToolContext, args: dict) -> dict[str, _Brought]:
    """What comes with this job, by its place on the filesystem, or a
    ToolProblem before a person is asked for it."""
    files = args.get("files") or {}
    if not files:
        return {}
    if ctx.adapter.kind == "none":
        raise ToolProblem("this session has no folder that a job could bring files from")
    if len(files) > FILES_MAX:
        raise ToolProblem(f"{len(files)} files are too many: a job brings at most {FILES_MAX}")
    if getattr(ctx.services.dispatcher, "job_files", None) is None:
        raise ToolProblem("a job cannot bring files here")
    target = args.get("instance_id")
    if target and ctx.services.db.find_launch_by_instance(target) and (
            not ctx.services.db.filesystem_of(target)):
        raise ToolProblem(f"{ctx.services.db.machine_name(target)} was launched without a "
                          f"filesystem to put files on")
    bring: dict[str, _Brought] = {}
    scripts: dict[str, list[str]] = {}
    sent = set()
    for asked, path in files.items():
        if not isinstance(path, str) or not path:
            raise ToolProblem(f"files: {asked!r} needs the path of a file in this session's "
                              f"folder")
        facts = await file_to_read(ctx, path, or_folder=True)
        if not (facts.is_file or facts.is_dir):
            raise ToolProblem(f"{display_name(path)} is not a regular file")
        name = posixpath.basename(facts.real if facts.is_dir else path)
        try:
            where = (folder_place if facts.is_dir else place)(
                asked + name if asked.endswith("/") else asked)
        except ValueError as exc:
            raise ToolProblem(f"files: {asked!r} is no place on the filesystem: {exc}") from exc
        for other in bring:
            if where == other:
                raise ToolProblem(f"two files are for {where}")
            # A folder takes the place of what was there, so the order would count.
            if where.startswith(other + "/") or other.startswith(where + "/"):
                raise ToolProblem(f"{where} and {other} are inside one another. Give each a "
                                  f"place of its own")
        if facts.is_dir:
            folder = await job_folder.look(ctx, path, facts.real, FILE_MAX_BYTES)
            bring[where] = _Brought(path.rstrip("/"), folder.bytes, folder)
            continue
        _, size = await ctx.adapter.read_bytes(path, max_bytes=0)
        _refuse_too_large(path, size)
        bring[where] = _Brought(path, size)
        scripts[where] = await job_folder.imports_beside(ctx, facts.real)
        sent.add(posixpath.relpath(facts.real, ctx.adapter.root))
    folders = tuple(f"{one.folder.root}/" for one in bring.values() if one.folder)
    for where, imports in scripts.items():
        missing = tuple(name for name in imports if name not in sent and "./" not in folders
                        and not name.startswith(folders))
        bring[where] = replace(bring[where], imports=missing)
    return bring


def _refuse_too_large(path: str, size: int) -> None:
    if size > FILE_MAX_BYTES:
        raise ToolProblem(
            f"{display_name(path)} has {describe_size(size)}, and a session sends at most "
            f"{describe_size(FILE_MAX_BYTES)} a file. Let the job download it, or ask the user "
            f"to add it to the job on the Jobs page")


async def _refuse_what_stays_behind(ctx: ToolContext, template, coerced: dict,
                                    args: dict) -> None:
    """The job reads a file of the filesystem, and one of that name lies in the
    session's folder: a model that has just written it takes it for the same
    one. The job would only say so on a machine that costs money. With `files`
    given, also as {}, it has thought of it."""
    if ctx.adapter.kind == "none" or args.get("files") is not None:
        return
    for wanted in needs_files.wanted(template, coerced):
        for here in dict.fromkeys((wanted, posixpath.basename(wanted))):
            try:
                facts = await ctx.adapter.resolve_facts(here)
            except (WorkspaceError, OSError):
                continue                    # nobody can tell
            if facts.exists and facts.is_file:
                raise ToolProblem(
                    f"nothing was queued: {template.name} reads {wanted} from the "
                    f"filesystem of its machine, not from this session's folder. To send "
                    f"{display_name(here)} with the job, add files: "
                    f"{json.dumps({wanted: here})}. If the one that is already on the "
                    f"filesystem is meant, add files: {{}}")


async def _kept_files(ctx: ToolContext, args: dict) -> tuple[list[dict], dict[str, str]]:
    """The files as they are now, kept by Manifold until the job has them, and
    what of which folder does not go."""
    kept, not_sent = [], {}
    for where, one in (await _files_to_bring(ctx, args)).items():
        path = one.path
        if one.folder:
            data = await job_folder.pack(ctx, one.folder, FILE_MAX_BYTES)
        else:
            try:
                data, size = await ctx.adapter.read_bytes(path, max_bytes=FILE_MAX_BYTES)
            except (WorkspaceError, OSError) as exc:
                raise ToolProblem(f"nothing was queued: {exc}") from exc
            _refuse_too_large(path, size)
        if one.imports:
            not_sent[path] = f"{one.not_sent()}, which it imports"
        elif one.folder and one.folder.stays:
            not_sent[path] = one.not_sent()

        async def pieces(data=data):
            for at in range(0, len(data), 1 << 20):
                yield data[at:at + (1 << 20)]
                await asyncio.sleep(0)      # the backend has others to answer

        try:
            facts = await ctx.services.dispatcher.job_files.keep(pieces(), len(data))
        except OSError as exc:
            if not disk_is_full(exc):
                raise
            raise ToolProblem(f"the computer that Manifold runs on has no room to keep "
                              f"{display_name(path)} until the job starts") from exc
        kept.append({**facts, "path": where, **({"folder": True} if one.folder else {})})
    return kept, not_sent


# -- prepare ---------------------------------------------------------------------------


def _services(ctx: ToolContext):
    if ctx.services is None:
        raise ToolProblem("Manifold operations are not available in this session")
    return ctx.services


async def _prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    op = call.arguments["op"]
    args = call.arguments.get("args") or {}
    services = _services(ctx)
    cls = approval_for(ctx, "manifold_ops", op=op)
    preview, provider = None, None
    template, coerced, coming = None, {}, {}
    if op == "run_job":
        template = services.templates.get(args["template"])
        if template is None:
            raise ToolProblem(_unknown_template(services, args["template"]))
        try:
            coerced = coerce_parameters(template, args.get("parameters") or {})
        except ParameterError as exc:
            raise ToolProblem(str(exc)) from exc
        if args.get("copy_results") and template.is_server:
            raise ToolProblem(f"{template.name} runs until it is stopped, so there is no "
                              f"end at which copy_results could copy what it wrote")
        await _refuse_what_stays_behind(ctx, template, coerced, args)
        coming = {"brings": [
            one.on_the_card(where)
            for where, one in (await _files_to_bring(ctx, args)).items()],
                  "copy_results": bool(args.get("copy_results"))}
    rents = op == "launch_gpu" or (op == "run_job" and args.get("auto_manage"))
    if rents:
        _refuse_over_spend_limit(ctx)
    if cls is not None and rents:
        try:
            provider, rate = await _where_and_how_much(ctx, op, args, template, coerced)
        except LaunchRejected as exc:
            raise ToolProblem(exc.detail) from exc
        except LambdaAPIError as exc:       # it did not answer
            raise ToolProblem(str(exc)) from exc
        preview = gpu_spend_preview(
            op=op, template=args.get("template"), instance_type=args["instance_type"],
            region=args["region"], hourly_rate_usd=rate,
            filesystem=args.get("filesystem") or "none, nothing outlives it", **coming)
        preview["provider"] = provider
        if op == "run_job":
            preview["parameters"] = args.get("parameters") or {}
            preview["machine"] = own_machine.ON_THE_CARD
        elif args.get("purpose"):
            preview["purpose"] = args["purpose"]
    elif cls is not None and op == "run_job":
        preview = gpu_spend_preview(op=op, template=args["template"],
                                    instance_id=args.get("instance_id"), **coming)
        preview["parameters"] = args.get("parameters") or {}
    return Prepared(call=call, approval_class=cls, preview=preview,
                    parallel_safe=op in READ_OPS,
                    # The cloud on the card, also when the default changes
                    # while the person is thinking.
                    extra={"provider": provider} if provider else {})


async def _where_and_how_much(ctx, op: str, args: dict, template,
                              coerced: dict) -> tuple[str, float]:
    """The cloud and dollars per hour of the machine that `op` rents. Raises
    what the launch would be refused for: nobody is asked then (Phase 328)."""
    orchestrator, principal = ctx.services.orchestrator, ctx.session.get("created_by")
    provider = orchestrator.resolve_provider(
        args.get("provider") or None, args.get("instance_type"))
    if op == "run_job":
        return provider, await own_machine.check(
            orchestrator, template, coerced, provider=args.get("provider"),
            gpu_type=args.get("instance_type"), region=args.get("region"),
            filesystem=args.get("filesystem"), created_by=principal,
            brings=[{"path": path} for path in await _files_to_bring(ctx, args)])
    launch = await orchestrator.check_launch(
        instance_type=args["instance_type"], region=args["region"],
        filesystem=args.get("filesystem") or "", provider=args.get("provider") or None,
        created_by=principal, allow_fallback_types=False)
    return provider, launch.price_cents / 100


# -- the ops -----------------------------------------------------------------------------

Handler = Callable[[ToolContext, dict, "str | None"], Awaitable[Any]]


def _present(row: dict, keys: tuple[str, ...]) -> dict:
    """The keys the row actually has (absent stays absent)."""
    return {k: row[k] for k in keys if k in row}


def _unknown_template(services, name: str) -> str:
    return (f"unknown template {name!r}. Available: "
            f"{', '.join(sorted(services.templates)) or '(none)'}")


async def _list_instances(ctx, args, principal):
    fleet = await ctx.services.orchestrator.fleet()
    keys = ("id", "name", "status", "region", "instance_type", "hourly_rate_usd",
            "connection_state", "provider", "as_of", "jobs")
    return {**fleet, "instances": [_present(i, keys) for i in fleet["instances"]]}


async def _list_instance_types(ctx, args, principal):
    orchestrator = ctx.services.orchestrator
    named = args.get("provider") or None
    provider = orchestrator.resolve_provider(named)
    specs = await orchestrator.machine_types(provider, named=bool(named))

    def where(spec) -> dict:
        # Only a cloud that reports live capacity gets "regions_with_capacity";
        # one that only says where a type is sold says so, with capacity
        # "unknown" (the Autopilot list_instance_types rule).
        if spec.regions_with_capacity is None:
            return {"regions_offered": list(spec.regions_available),
                    "capacity": "unknown"}
        return {"regions_with_capacity": spec.regions_with_capacity}

    return {"provider": provider, "instance_types": {
        spec.name: {"usd_per_hour": spec.price_cents_per_hour / 100, **where(spec)}
        for spec in sorted(specs, key=lambda s: s.name)},
        **price_note(specs), **await orchestrator.storage_for_launch(provider)}


async def _list_files(ctx, args, principal):
    files = ctx.services.orchestrator.stored_files
    if files is None:
        raise ToolProblem("looking at files is not available in this session")
    try:
        return await files.list(args["filesystem"], args.get("folder") or "")
    except (CannotLook, StorageError) as exc:
        raise ToolProblem(str(exc)) from exc


async def _launch_gpu(ctx, args, principal):
    _refuse_over_spend_limit(ctx)
    orchestrator = ctx.services.orchestrator
    provider = orchestrator.resolve_provider(
        args.get("provider") or None, args.get("instance_type"))
    purpose = (args.get("purpose") or "agent session")[:PURPOSE_MAX_CHARS]
    # allow_fallback_types=False: the approval card names ONE type and its
    # price, so that type is the only one tried (the Phase 117 rule for a
    # pinned, approved type). Listing config.yaml's fallbacks on the card
    # instead would mean re-deriving request_launch's budget and policy
    # filter here, and that set can change between the card and the launch.
    launch = await orchestrator.request_launch(
        instance_type=args["instance_type"], region=args["region"],
        filesystem=args.get("filesystem") or "", provider=provider,
        name=args.get("name") or "", created_by=principal,
        purpose=f"{session_purpose_prefix(session_id(ctx))} {purpose}",
        allow_fallback_types=False)
    launch = await orchestrator.first_answer(launch["id"]) or launch
    said = _present(launch, ("id", "status", "provider", "region", "requested_type"))
    if launch["status"] == "failed":
        return {"launch": {**said, "error": launch["error"]}}
    return {"launch": said,
            "next": "poll get_launch_status with this launch id until its status is "
                    "active or failed; large GPUs can take 15-40 minutes to boot"}


async def _get_launch_status(ctx, args, principal):
    launch = ctx.services.db.get_launch(args["launch_id"])
    if launch is None:
        raise ToolProblem(f"launch {args['launch_id']} not found")
    return _present(launch, ("id", "status", "lambda_instance_id", "launched_type",
                             "region", "provider", "attempts", "error"))


async def _cancel_launch(ctx, args, principal):
    return await ctx.services.orchestrator.cancel_launch(
        args["launch_id"], caller=principal)


async def _cancel_job(ctx, args, principal):
    if ctx.services.dispatcher is None:
        raise ToolProblem("jobs cannot be cancelled in this session")
    return await ctx.services.dispatcher.cancel_task(args["task_id"], caller=principal)


async def _terminate_instance(ctx, args, principal):
    # force is never passed: termination rescues the instance's files first.
    return await ctx.services.orchestrator.terminate(
        args["instance_id"], force=False, caller=principal,
        lose_home_files=args.get("lose_home_files", False),
        save_here=args.get("save_here", False))


async def _list_templates(ctx, args, principal):
    return {"templates": [
        {"name": t.name, "description": t.description, **models_to_start_with(t.original),
         "parameters": [{"name": p.name, "type": p.type, "required": p.required,
                         "default": p.default, **p.limits(), **t.names_file(p.name)}
                        for p in t.parameters]}
        for t in ctx.services.templates.values()]}


async def _run_job(ctx, args, principal):
    services = ctx.services
    name = args["template"]
    parameters = args.get("parameters") or {}
    target = args.get("instance_id")
    template = services.templates.get(name)
    if template is None:
        raise ToolProblem(_unknown_template(services, name))
    try:
        if not args.get("auto_manage"):
            parameters = with_port_to_ask(template, parameters, services.templates,
                                          services.db, target)
        coerced = coerce_parameters(template, parameters)
    except ParameterError as exc:
        raise ToolProblem(str(exc)) from exc
    if target:
        services.orchestrator.guard_job_target(target, template, coerced)
        # A port the target already serves on is refused now, not found as
        # a bind error after a multi-GB image pull (the POST /tasks rule).
        collisions = port_collisions(template, coerced, services.templates,
                                     services.db, target)
        if collisions:
            raise ToolProblem("; ".join(collisions))
    services.orchestrator.guard_remote_code(
        template_name=name, parameters=coerced, created_by=principal, stage="harness")
    services.orchestrator.guard_mesh_task(
        template=template, parameters=coerced, target_instance_id=target,
        group=None, stage="harness", created_by=principal)
    files, not_sent = await _kept_files(ctx, args)
    results = {"results": "copied to the user's computer when it has succeeded; "
                          "get_job_results lists and reads them"
               } if args.get("copy_results") else {}
    if not_sent:
        results["not_sent"] = not_sent
    if args.get("auto_manage"):
        _refuse_over_spend_limit(ctx)
        task_id = await own_machine.queue_for_an_agent(
            services.orchestrator, services.queue, template, parameters, coerced, args,
            created_by=principal, for_session=session_id(ctx), files=files)
        return {"task": {"id": task_id, "status": "queued"}, **results,
                "next": "poll get_job_status with this task id. Manifold launches the GPU, "
                        "saves the job's files and terminates it: do neither yourself"}
    # Every submitted job gets a run capsule: the frozen spec dispatch runs.
    snapshot = manual_job_snapshot(
        template=template, parameters=coerced,
        launch=services.db.find_launch_by_instance(target) if target else None,
        target_instance_id=target, created_by=principal, files=files,
        copy_results=bool(args.get("copy_results")))
    task_id = services.queue.enqueue(
        template=name, parameters=parameters, target_instance_id=target,
        created_by=principal, capsule_snapshot=snapshot, files=files,
        copy_results=bool(args.get("copy_results")))
    task = {"id": task_id, "status": "queued"}
    if target:
        task["instance_id"] = target
    return {"task": task, **results, **parser_advice(template, coerced),
            "next": "poll get_job_status with this task id; read logs with get_job_logs"}


async def _get_job_status(ctx, args, principal):
    task = ctx.services.queue.get(args["task_id"])
    if task is None:
        raise ToolProblem(f"task {args['task_id']} not found")
    if ctx.services.dispatcher is not None:
        task["waiting_reason"] = ctx.services.dispatcher.waiting_reason(task)
    return _present(task, ("id", "template", "status", "waiting_reason", "exit_code",
                           "lifecycle", "error", "output_paths", "results",
                           "instance_id"))


async def _get_job_logs(ctx, args, principal):
    task_id = args["task_id"]
    if ctx.services.queue.get(task_id) is None:
        raise ToolProblem(f"task {task_id} not found")
    tail = args.get("tail", LOG_TAIL_DEFAULT)
    lines = [row["line"] for row in ctx.services.queue.get_logs(task_id, tail=tail)]
    if not lines:
        return f"task {task_id} has no log lines yet"
    return f"last {len(lines)} log lines of task {task_id}:\n" + "\n".join(lines)


RESULTS_LISTED = 200


async def _get_job_results(ctx, args, principal):
    """What `copy_results` brought to this computer (job_results.py): the list,
    or the text of one of them. The session has no other way to its files: they
    lie outside of its folder, and the machine may be gone."""
    task = ctx.services.queue.get(args["task_id"])
    if task is None:
        raise ToolProblem(f"task {args['task_id']} not found")
    if task.get("created_by") != principal:
        raise ToolProblem(f"task {task['id']} was queued by somebody else, and its results "
                          f"are theirs")
    results = task.get("results")
    if results is None:
        raise ToolProblem(f"task {task['id']} was queued without copy_results, so what it "
                          f"wrote is only on the filesystem of its machine")
    folder = results.get("folder")
    if results["state"] in job_results.GOES_ON or not folder:
        if args.get("file"):
            raise ToolProblem(f"nothing can be read yet: the results are {results['state']!r} "
                              f"and the job is {task['status']}"
                              if results["state"] in job_results.GOES_ON else
                              f"task {task['id']} has no results here: "
                              f"{job_results.summary(results)}")
        return {"status": task["status"], "results": results}
    if args.get("file"):
        return await asyncio.to_thread(_text_of_a_result, folder, args["file"])
    files, more = await asyncio.to_thread(_files_of_a_result, folder)
    return {"status": task["status"], "results": results, "files": files,
            **({"not_listed": more} if more else {}),
            "next": "get_job_results with file: one of these shows its text"}


def _files_of_a_result(folder: str) -> tuple[list[dict], int]:
    """For a thread: (the first files with their size, how many more)."""
    found = []
    for at, folders, names in os.walk(folder):
        folders.sort()
        for name in sorted(names):
            path = os.path.join(at, name)
            with contextlib.suppress(OSError):      # deleted meanwhile
                info = os.lstat(path)
                if stat.S_ISREG(info.st_mode):
                    found.append({"file": os.path.relpath(path, folder).replace(os.sep, "/"),
                                  "bytes": info.st_size})
    return found[:RESULTS_LISTED], max(0, len(found) - RESULTS_LISTED)


def _text_of_a_result(folder: str, file: str) -> str:
    """For a thread. Nothing outside of the folder of this job, also not through
    a link in it."""
    root = os.path.realpath(folder)
    path = os.path.realpath(os.path.join(root, file))
    name = display_name(file)
    if os.path.commonpath([root, path]) != root or path == root:
        raise ToolProblem(f"{name} is not one of the results of this job")
    try:
        with open(path, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise ToolProblem(f"{name} is not a regular file")
            data = handle.read(READ_CAP_BYTES + 1)
    except (FileNotFoundError, NotADirectoryError):
        raise ToolProblem(f"{name} is not one of the results of this job; without file they "
                          f"are listed") from None
    except IsADirectoryError:
        raise ToolProblem(f"{name} is a folder; without file its files are listed") from None
    except OSError as exc:
        raise ToolProblem(f"{name} cannot be read: {exc.strerror}") from exc
    if looks_binary(data):
        raise ToolProblem(f"{name} looks binary; only text can be shown. It is on the user's "
                          f"computer")
    cut = len(data) > READ_CAP_BYTES
    text = data[:READ_CAP_BYTES].decode("utf-8", errors="replace")
    return (f"{name}{f', its first {describe_size(READ_CAP_BYTES)}' if cut else ''}:\n{text}"
            if text else f"{name} is empty")


async def _sync_outputs(ctx, args, principal):
    return await ctx.services.orchestrator.sync_ephemeral(args["instance_id"])


async def _spend_summary(ctx, args, principal):
    """The same spend.summarize /spend/summary uses, with the same evidence
    (the last cloud sweep, never a fresh cloud call), in UTC."""
    services = ctx.services
    orchestrator = services.orchestrator
    live_ids, listed_providers = orchestrator.last_cloud_snapshot()
    budget = 0.0
    if getattr(orchestrator, "prefs", None) is not None:
        budget = orchestrator.prefs.get().guardrails.monthly_budget_usd
    return spend.summarize(
        services.db.list_launches(), now_iso=utcnow(), live_ids=live_ids,
        listed_providers=listed_providers,
        boot_timeout_seconds=orchestrator.settings.launch.boot_timeout_seconds,
        monthly_budget_usd=budget)


async def _list_models(ctx, args, principal):
    return {"models": await ctx.services.gateway.list_models()}


HANDLERS: dict[str, Handler] = {
    "list_instances": _list_instances,
    "list_instance_types": _list_instance_types,
    "list_files": _list_files,
    "launch_gpu": _launch_gpu,
    "get_launch_status": _get_launch_status,
    "cancel_launch": _cancel_launch,
    "terminate_instance": _terminate_instance,
    "list_templates": _list_templates,
    "run_job": _run_job,
    "get_job_status": _get_job_status,
    "get_job_logs": _get_job_logs,
    "get_job_results": _get_job_results,
    "cancel_job": _cancel_job,
    "sync_outputs": _sync_outputs,
    "spend_summary": _spend_summary,
    "list_models": _list_models,
}


# -- running an op ------------------------------------------------------------------------

# Ops that spend money or change something. An interrupt (or a backend
# stop) must never cut one of these in half: orchestrator.terminate, for
# one, closes the connection and forgets the host-key pin before it calls
# the cloud, and stamps the launch row only after. So such an op runs in
# its own task behind asyncio.shield: the interrupt still reaches the
# runtime at once, the op runs to its end, and its real outcome is
# audited when it ends. Read ops stay cancellable: stopping one loses
# nothing.
SHIELDED_OPS = frozenset(OPS) - READ_OPS

# Refusals: a guard said no, or the cloud answered with an error. Mostly
# raised before the op did anything; answer_lost() picks out the cloud
# errors that are NOT an answer (a timeout, a 5xx), after which a write may
# have happened.
REFUSALS = (LaunchRejected, TerminationBlocked, TerminationRefused, ToolProblem,
            ProviderError, LambdaAPIError)

# Ops whose own cloud call is a WRITE the op waits on: terminate_instance
# deletes the box before it returns, and cancel_job the box of an auto-managed
# job. launch_gpu is not one: request_launch
# only admits the launch (its cloud calls before it returns are reads), and
# the create call runs in a background task that reports through the
# launch row. run_job and sync_outputs make no cloud call.
CLOUD_WRITE_OPS = frozenset({"terminate_instance", "cancel_job"})

# Shielded ops that may still run after their caller stopped waiting. Held
# here so finish_in_flight() can wait for them before the backend closes its
# connections, and so a task is never garbage-collected mid-flight (the
# event loop keeps only a weak reference to a task).
_IN_FLIGHT: set[asyncio.Task] = set()


def _this_loops_in_flight() -> list[asyncio.Task]:
    loop = asyncio.get_running_loop()
    return [t for t in _IN_FLIGHT if not t.done() and t.get_loop() is loop]


def in_flight_count() -> int:
    """How many interrupted ops are still running on this event loop."""
    return len(_this_loops_in_flight())


async def finish_if_cancelled(work: Awaitable[Any]) -> Any:
    """Await `work`. If the caller is cancelled meanwhile (the app quits, so
    its open requests end), `work` runs on and finish_in_flight() waits for
    it. For the routes that shut a GPU down: the quit would otherwise leave
    the instance running, and billing."""
    task = asyncio.ensure_future(work)
    _IN_FLIGHT.add(task)
    task.add_done_callback(_IN_FLIGHT.discard)
    return await asyncio.shield(task)


async def finish_in_flight(timeout: float) -> int:
    """Wait up to `timeout` seconds for interrupted ops to finish, then stop
    the rest. Returns how many it stopped.

    The lifespan shutdown calls this after stopping the harness and before
    the orchestrator closes its connections. That order protects files: a
    termination that is still saving them takes a closed connection for a
    machine nobody can reach, and deletes the instance without them."""
    pending = _this_loops_in_flight()
    if pending:
        await asyncio.wait(pending, timeout=timeout)
    left = _this_loops_in_flight()
    for task in left:
        # Again until it is done: Python 3.11 can drop a cancel (see
        # Dispatcher.stop).
        while not task.done():
            task.cancel()
            await asyncio.wait([task], timeout=1)
    return len(left)


def _start_as_principal(principal: str | None,
                        work: Callable[[], Awaitable[Any]]) -> asyncio.Task:
    """Start `work()` in its own task with `principal` bound
    (auth.bind_principal). A task runs in a COPY of the current context,
    so the binding ends with it and the caller's binding is unchanged."""
    async def bound():
        bind_principal(principal)
        return await work()
    return asyncio.create_task(bound())


def _ok_for(op: str, exc: BaseException) -> bool | None:
    """`ok` for an op that raised. False when it provably did nothing: a
    refusal, or any failure of a read op. None (unknown) when an op that
    spends or changes something may have taken effect anyway: it broke in
    an unexpected way (a timeout, a dropped connection, a bug), or its
    cloud write got no answer (answer_lost). Never False for "could not
    determine" (CLAUDE.md)."""
    if op in READ_OPS:
        return False
    if op in CLOUD_WRITE_OPS and answer_lost(exc):
        return None
    if isinstance(exc, REFUSALS):
        return False
    return None


def _failure_text(op: str, exc: BaseException, ok: bool | None) -> str:
    """The sentence the model reads for a failed op (DESIGN 10.2)."""
    if ok is None:
        # A cloud error carries its own sentence; anything else is named by
        # its type, because its message alone may say nothing useful.
        cause = (str(exc) if isinstance(exc, REFUSALS)
                 else f"{type(exc).__name__}: {exc}")
        return (f"{op} did not finish cleanly, and it may have taken effect "
                f"before that: {cause.rstrip('.')}. Check with list_instances, "
                f"get_launch_status or get_job_status before repeating it.")
    if isinstance(exc, REFUSALS):
        return _guard_message(exc)
    return f"{op} failed ({type(exc).__name__}: {exc})"


def _log_failure(op: str, exc: BaseException, ok: bool | None, when: str = "") -> None:
    """A refusal is the guard's normal answer: not logged. A cloud write
    whose answer was lost is worth a line for the operator, without a
    traceback (the cloud's sentence says it all). Anything else is a bug
    or an outage: logged with its traceback."""
    suffix = f" {when}" if when else ""
    if ok is None and isinstance(exc, REFUSALS):
        logger.warning("manifold_ops %s%s: the cloud gave no usable answer, so whether "
                       "it took effect is unknown: %s", op, suffix, exc)
    elif not isinstance(exc, REFUSALS):
        logger.error("manifold_ops %s failed%s", op, suffix, exc_info=exc)


def _left_to_finish_text(op: str) -> str:
    return (f"The session was interrupted while manifold_ops {op} was running. "
            f"Manifold never cuts a launch, a termination, a job submission, a "
            f"cancel or a sync in half, so it was left to finish; how it ended was not known "
            f"when the session stopped. Check with list_instances, get_launch_status "
            f"or get_job_status before relying on it or repeating it.")


def _guard_message(exc: Exception) -> str:
    """The guard's own sentence for the model (DESIGN 10.2)."""
    if isinstance(exc, LaunchRejected):
        return exc.detail
    if isinstance(exc, TerminationRefused):
        return exc.for_a_model
    if isinstance(exc, HomeFilesAtRisk):
        return f"{exc}. The biggest: " + ", ".join(f["path"] for f in exc.files)
    if isinstance(exc, TerminationBlocked) and not isinstance(exc, TurnedOff):
        files = [str(f.get("path", f)) if isinstance(f, dict) else str(f)
                 for f in exc.files]
        shown = ", ".join(files[:20]) + (f", ... ({len(files)} files)" if len(files) > 20 else "")
        return (f"termination blocked: {counted(len(files), 'file')} on {exc.instance_id} could "
                f"not be saved, so the instance was NOT terminated. Unsaved: {shown}. "
                f"Save them (sync_outputs, or save_here without a filesystem) or ask the user.")
    return str(exc)


def _leave_to_finish(task: asyncio.Task, op: str,
                     audit: Callable[..., None]) -> None:
    """After an interrupt: keep the op's task running, and audit how it
    really ended once it does."""
    _IN_FLIGHT.add(task)

    def finished(done: asyncio.Task) -> None:
        _IN_FLIGHT.discard(done)
        if done.cancelled():
            # Only a backend that stops cancels it (finish_in_flight).
            audit(None, finished_after_interrupt=False)
            return
        exc = done.exception()
        if exc is None:
            audit(True, finished_after_interrupt=True)
            return
        ok = _ok_for(op, exc)
        _log_failure(op, exc, ok, "after an interrupt")
        audit(ok, finished_after_interrupt=True)

    task.add_done_callback(finished)


async def _run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    op = prepared.call.arguments["op"]
    args = prepared.call.arguments.get("args") or {}
    if prepared.extra.get("provider"):
        args = {**args, "provider": prepared.extra["provider"]}
    _services(ctx)
    principal = ctx.session.get("created_by")

    def audit(ok: bool | None, **facts: Any) -> None:
        detail = {"op": op, **facts}
        audit_tool(ctx, "harness_op", tool="manifold_ops", ok=ok, detail=detail,
                   local_safe=detail)

    async def act():
        # Asked again here, in the op's own task right before the guarded
        # call, not only when the run or the call began: an approval can
        # wait for minutes, and the creator's key may be revoked meanwhile.
        # An op never runs in a revoked principal's name (review round 15,
        # contested1). A ToolProblem is a refusal: ok False, nothing done.
        problem = principal_problem(ctx.services.db, principal)
        if problem is not None:
            raise ToolProblem(f"not run: {problem}")
        return await HANDLERS[op](ctx, args, principal)

    task = _start_as_principal(principal, act)
    try:
        # A cancel of `await task` cancels the task too; through shield it
        # does not (SHIELDED_OPS above says why).
        result = await (asyncio.shield(task) if op in SHIELDED_OPS else task)
    except asyncio.CancelledError:
        if op in SHIELDED_OPS:
            _leave_to_finish(task, op, audit)
            prepared.extra["interrupted_text"] = _left_to_finish_text(op)
        else:
            audit(None)   # a read cut short; it changed nothing
        raise
    except Exception as exc:   # noqa: BLE001 - becomes the model's error text
        ok = _ok_for(op, exc)
        _log_failure(op, exc, ok)
        audit(ok)
        return ToolOutput(text=f"Error: {_failure_text(op, exc, ok)}", ok=ok,
                          data={"op": op}, spillable=True)
    audit(True)
    if isinstance(result, str):
        text = result
    else:
        text = json.dumps(result, ensure_ascii=False, sort_keys=True, default=str, indent=1)
    return ToolOutput(text=text, ok=True, data={"op": op}, spillable=True)


TOOL = Tool("manifold_ops", DESCRIPTION, PARAMS, _prepare, _run, check_args=check_args)
