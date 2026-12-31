"""Tools for the in-dashboard chat: let the served model touch the system.

A vLLM-served model is pure text — it has no access to anything. This module
gives the chat endpoint a small, guarded action surface (same philosophy as
the Autopilot allowlist, scoped to what a chat needs): browse and read files
on the instance's mounted filesystems, and queue/inspect jobs. The backend
runs the loop: the model replies with a JSON action, we execute it through
Manifold's existing guarded paths, feed the observation back, and repeat
until the model answers in plain text.

No shell action, no arbitrary HTTP, no launch/terminate from chat (that is
Autopilot's job, with its own step caps and run ledger). File reads are
capped and confined to the same roots the file navigator allows.
"""

from __future__ import annotations

import json
import logging
import posixpath
import shlex

from . import serving
from .agent import refuse_args
from .auth import current_principal
from .db import Database
from .dispatcher import ParameterError, coerce_parameters
from .model_compiler import parser_advice
from .orchestrator import LaunchRejected, Orchestrator, TerminationRefused
from .run_capsules import manual_job_snapshot
from .sidecar_client import SidecarError
from .task_queue import TaskQueue
from .templates import JobTemplate

logger = logging.getLogger("manifold.chat_tools")

MAX_TOOL_TURNS = 8              # tool calls per user message, then answer
READ_CAP_BYTES = 16_384         # head-read cap per file

ALLOWED_FILE_ROOTS = ("/lambda/nfs/", "/workspace/ephemeral/")

TOOLS_PROMPT = """You are the model served on a Manifold GPU instance, with tools.

To use a tool, reply with EXACTLY ONE JSON object and nothing else:
{"action": "<name>", "args": {...}}

Tools:
- list_files {"root": "persistent"|"ephemeral", "path": "<dir>"} -> one directory level of the instance's filesystem
- read_file {"path": "<file>"} -> first 16 KB of a file (relative paths = the persistent filesystem root)
- list_templates {} -> runnable job templates and their parameters
- run_job {"template": str, "parameters": {...}} -> queue a job on this instance (scrapes, transcodes, synthesis...)
- get_job_status {"task_id": str} -> queued|running|succeeded|failed|skipped + output paths
- get_job_logs {"task_id": str, "tail": int} -> recent log lines
- cancel_job {"task_id": str} -> stop a job on this instance, or take it out of the queue

The tool result arrives as JSON in the next user message; an "error" key
means the call was refused — read it and adapt. Chain tools as needed.
When you have what you need, reply in PLAIN TEXT (no JSON) to answer the
user. Plain text is always treated as your final answer."""


# Every tool and the arguments that it reads (agent.refuse_args).
TOOL_ARGS = {
    "list_files": ("root", "path"),
    "read_file": ("path",),
    "list_templates": (),
    "run_job": ("template", "parameters"),
    "get_job_status": ("task_id",),
    "get_job_logs": ("task_id", "tail"),
    "cancel_job": ("task_id",),
}

# Exit status the confined read uses for "the real path left the roots".
ESCAPE_EXIT = 3


def confined_read_command(path: str, roots: tuple[str, ...],
                          cap_bytes: int) -> str:
    """Shell that reads at most `cap_bytes` of `path` ONLY if its real path
    (every symlink resolved, on the instance) is still under one of `roots`.

    The lexical check in _resolve_path cannot see a link like
    /lambda/nfs/fs/x -> /etc; this one asks the filesystem that has it.
    readlink -f resolves every component (GNU coreutils on the instance;
    macOS 12.3+ for the real-shell test). Exit ESCAPE_EXIT = escaped.
    """
    patterns = "|".join(f"{shlex.quote(r)}*" for r in roots)
    return (
        f"p=$(readlink -f -- {shlex.quote(path)}) || exit 1; "
        f'case "$p" in {patterns}) '
        f'head -c {int(cap_bytes)} -- "$p" ;; '
        f'*) echo "manifold: path resolves outside the allowed roots" >&2; '
        f"exit {ESCAPE_EXIT} ;; esac"
    )


class ChatToolExecutor:
    """Executes one chat tool call through the guarded paths. Every failure
    returns {"error": ...} data for the model; nothing raises out."""

    def __init__(self, orchestrator: Orchestrator, queue: TaskQueue,
                 templates: dict[str, JobTemplate], db: Database,
                 instance_id: str, waiting_reason=lambda task: None,
                 cancel_task=None, own_task_id: str = ""):
        self.orchestrator = orchestrator
        self.queue = queue
        self.templates = templates
        self.db = db
        self.instance_id = instance_id
        self._waiting_reason = waiting_reason     # Dispatcher.waiting_reason
        self._cancel_task = cancel_task           # Dispatcher.cancel_task
        self.own_task_id = own_task_id            # the server of this very model

    async def execute(self, action: str, args: dict) -> dict:
        refused = refuse_args(action, args, TOOL_ARGS)
        if refused:
            return {"error": refused}
        try:
            result = await getattr(self, f"_act_{action}")(args)
        except SidecarError as exc:
            result = {"error": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            result = {"error": f"bad arguments for {action}: {exc}"}
        except Exception as exc:   # noqa: BLE001 - surface, never crash chat
            logger.exception("chat tool %s failed", action)
            result = {"error": f"{action} failed internally: {exc}"}
        outcome = "error" if result.get("error") else "ok"
        self.db.record_audit(
            "chat", f"tool_{action}",
            f"{self.instance_id}: {json.dumps(args)[:150]} -> {outcome}")
        return result

    # -- filesystem -----------------------------------------------------------------

    async def _act_list_files(self, args: dict) -> dict:
        sidecar = self.orchestrator.sidecar_for(self.instance_id)
        if sidecar is None:
            return {"error": self.orchestrator.no_connection(self.instance_id)}
        root = str(args.get("root", "persistent"))
        path = str(args.get("path", ""))
        return await sidecar.list_dir(root, path)

    def _resolve_path(self, path: str) -> str | None:
        """Same containment rule as the file navigator: relative paths land
        on the instance's persistent filesystem; everything must stay under
        the sanctioned roots.

        LEXICAL ONLY. normpath cannot see symlinks, so a link under an
        allowed root that points at /etc passes here; the read itself
        re-checks the REAL path on the instance (confined_read_command)."""
        if not path.startswith("/"):
            filesystem = self.db.filesystem_of(self.instance_id)
            if not filesystem:
                return None
            path = f"/lambda/nfs/{filesystem}/{path}"
        resolved = posixpath.normpath(path)
        if not any(resolved.startswith(root) for root in ALLOWED_FILE_ROOTS):
            return None
        return resolved

    async def _act_read_file(self, args: dict) -> dict:
        conn = self.orchestrator.connections.get(self.instance_id)
        if conn is None:
            return {"error": self.orchestrator.no_connection(self.instance_id)}
        resolved = self._resolve_path(str(args["path"]))
        if resolved is None:
            return {"error": "path must stay under "
                             + " or ".join(ALLOWED_FILE_ROOTS)
                             + " (relative paths = the persistent filesystem)"}
        exit_status, stdout, stderr = await conn.run(
            # More than it gets, to know whether there is more: four bytes,
            # because the last ones may be a part of a character and not come.
            confined_read_command(resolved, ALLOWED_FILE_ROOTS, READ_CAP_BYTES + 4))
        if exit_status == ESCAPE_EXIT:
            return {"error": f"{resolved} resolves outside "
                             + " and ".join(ALLOWED_FILE_ROOTS)
                             + " (a symlink); refused"}
        if exit_status != 0:
            return {"error": f"cannot read {resolved}: {stderr.strip()[:200]}"}
        content = stdout.encode("utf-8", "replace")
        if len(content) <= READ_CAP_BYTES:
            return {"path": resolved, "content": stdout}
        return {"path": resolved,
                "content": content[:READ_CAP_BYTES].decode("utf-8", "ignore"),
                "truncated_at_bytes": READ_CAP_BYTES}

    # -- jobs ------------------------------------------------------------------------

    async def _act_list_templates(self, args: dict) -> dict:
        return {"templates": [
            {"name": t.name, "description": t.description,
             "parameters": [
                 {"name": p.name, "type": p.type,
                  "required": p.required, "default": p.default, **p.limits()}
                 for p in t.parameters
             ]}
            for t in self.templates.values()
        ]}

    async def _act_run_job(self, args: dict) -> dict:
        name = str(args["template"])
        parameters = args.get("parameters") or {}
        template = self.templates.get(name)
        if template is None:
            return {"error": f"unknown template '{name}'. Available: "
                             f"{', '.join(sorted(self.templates))}"}
        try:
            parameters = serving.with_port_to_ask(
                template, parameters, self.templates, self.db, self.instance_id)
            coerced = coerce_parameters(template, parameters)
        except ParameterError as exc:
            return {"error": str(exc)}
        # The prompt promises "queue a job on this instance", so it is
        # pinned here (Phase 114; it used to take whatever box was free),
        # and a port this box already serves on is refused now rather than
        # failing at docker bind after the image pull.
        collisions = serving.port_collisions(
            template, coerced, self.templates, self.db, self.instance_id)
        if collisions:
            return {"error": "; ".join(collisions)}
        try:
            self.orchestrator.guard_remote_code(
                template_name=name, parameters=coerced,
                created_by=current_principal(), stage="chat tools")
            # Phase 118: a network: mesh template queued on its own runs on
            # one machine; across nodes only as a cluster group.
            self.orchestrator.guard_mesh_task(
                template=template, parameters=coerced,
                target_instance_id=self.instance_id, group=None,
                stage="chat tools", created_by=current_principal())
        except LaunchRejected as exc:
            return {"error": exc.detail}
        # Every submitted job gets a run capsule (Phase 113b): the same
        # record POST /tasks writes for a job pinned to an instance.
        snapshot = manual_job_snapshot(
            template=template, parameters=coerced,
            launch=self.db.find_launch_by_instance(self.instance_id),
            target_instance_id=self.instance_id,
            created_by=current_principal())
        task_id = self.queue.enqueue(
            template=name, parameters=parameters,
            target_instance_id=self.instance_id,
            created_by=current_principal(),
            capsule_snapshot=snapshot)
        return {"task": {"id": task_id, "status": "queued",
                         "instance_id": self.instance_id},
                **parser_advice(template, coerced),
                "note": "poll get_job_status; logs via get_job_logs"}

    async def _act_get_job_status(self, args: dict) -> dict:
        task = self.queue.get(str(args["task_id"]))
        if task is None:
            return {"error": f"task {args['task_id']} not found"}
        return {**{k: task[k] for k in ("id", "status", "exit_code", "error",
                                        "output_paths", "instance_id")},
                "waiting_reason": self._waiting_reason(task)}

    async def _act_get_job_logs(self, args: dict) -> dict:
        task_id = str(args["task_id"])
        if self.queue.get(task_id) is None:
            return {"error": f"task {task_id} not found"}
        tail = max(1, min(int(args.get("tail", 30)), 200))
        lines = self.queue.get_logs(task_id, tail=tail)
        return {"lines": [l["line"] for l in lines]}

    async def _act_cancel_job(self, args: dict) -> dict:
        task_id = str(args["task_id"])
        task = self.queue.get(task_id)
        if task is None:
            return {"error": f"task {task_id} not found"}
        if task_id == self.own_task_id:
            return {"error": "that job is the server you run in; only the user stops it"}
        if self.instance_id not in (task.get("instance_id"),
                                    task.get("target_instance_id")):
            return {"error": f"job {task_id} is not on this instance; only the "
                             f"user cancels it, on the Jobs page"}
        if task.get("auto_manage"):
            return {"error": f"job {task_id} has this machine for itself, which "
                             f"would end with it; only the user cancels it"}
        if self._cancel_task is None:
            return {"error": "cancelling a job is not available here"}
        try:
            return await self._cancel_task(task_id, caller=current_principal())
        except TerminationRefused as exc:
            return {"error": exc.for_a_model}
        except LaunchRejected as exc:
            return {"error": exc.detail}
