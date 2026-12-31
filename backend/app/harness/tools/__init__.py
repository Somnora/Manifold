"""The harness tool suite (Phase 119): the tools a harness session's model
can call, and the registry that offers, checks, prepares and runs them.

Tools: read_file, edit_file, write_file, glob_files, grep_search
(files.py); run_shell, verify_workspace (shell.py); git_status, git_diff,
git_rollback (git.py); manifold_ops (manifold_ops.py); and one tool per
external MCP server tool, `mcp__<server>__<tool>` (mcp_tools.py).

How a call flows (DESIGN 10 and 11.4; the binding interface is the stage B
contract):
1. `ToolRegistry.validate(name, args)` checks the arguments against the
   tool's frozen JSON schema (MCP tools: the server validates).
2. `ToolRegistry.prepare(call, ctx)` works out, WITHOUT changing anything,
   what the call would do: the shell risk after the operand jail, the
   approval class (approvals.required_class) and the exact preview a human
   would see, whether a checkpoint is due first, and whether it may run in
   parallel with its neighbours. A tool-level problem (unknown tool, bad
   arguments, a path outside the workspace) comes back as Prepared.error.
3. The runtime checkpoints, asks for approval, emits tool_started.
4. `ToolRegistry.execute(prepared, ctx)` runs it and returns a ToolOutput.

The schemas are part of the cached prompt prefix: `schemas()` must be the
same bytes for the same session every time, so it is built only from
constants and the MCP specs frozen at session creation.

What this package must never do:
- run a tool from prepare(), or run one whose Prepared carries an error;
- create checkpoints, request approvals, spill output, persist turns or
  emit tool_started/tool_result: those belong to the runtime;
- raise from prepare() or execute() for a tool-level problem (only
  CancelledError propagates; an interrupt has to reach the runtime);
- put a command, path or argument of a LOCAL session into the audit log
  (DESIGN 20.6: the audit log is readable by viewers);
- say ok=False for a call that may have acted before it failed (a command
  whose SSH link dropped mid-run): that outcome is unknown, ok=None, and
  it is audited like a success would have been (ToolRegistry.execute).
"""

from __future__ import annotations

import logging
import math
import posixpath
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

from app.harness.approvals import required_class
from app.harness.mcp_client import interrupted_call_text
from app.harness.workspace import WorkspaceError

logger = logging.getLogger("manifold.harness.tools")


# -- the types the runtime and the tools share (stage B contract) ----------------


@dataclass(frozen=True)
class ToolCall:
    """One call the model made, after parsing."""

    call_id: str
    name: str
    arguments: dict | None   # None = the arguments could not be parsed (see raw_arguments)
    raw_arguments: str
    step_index: int          # the owning assistant turn's step_index


@dataclass
class ManifoldServices:
    """What manifold_ops may touch; built by main.py / the runtime."""

    orchestrator: Any
    queue: Any
    templates: dict
    gateway: Any
    db: Any
    dispatcher: Any | None
    # session id -> {"spend_usd", "spend_usd_upper", "complete": bool}
    # (manifold_ops.spend_for_session computes exactly that).
    spend_of_session: Callable[[str], dict]


@dataclass
class ToolContext:
    """Everything a tool may use for one call; built by the runtime."""

    session: dict                     # the session row (decoded)
    adapter: Any                      # WorkspaceAdapter (NullWorkspace for kind none)
    settings: Any                     # HarnessSettings
    scratch_root: Path
    session_chain: list[str]          # [session_id, parent_id, ...] for @scratch reads
    checkpoints_available: bool       # checkpoints.checkpoint_support at run start
    checkpoints_reason: str | None
    # Real paths of the pinned repository's git dir and common dir (() when
    # not a repo). Information only: NO jail check reads it. "Is this path
    # in a git directory" has one test, workspace.PathFacts.inside_git_dir,
    # which covers these dirs by their shape (review round 5, class A).
    git_dirs: tuple[str, ...]
    emit_output: Callable[[str], None]          # streams tool_output_delta text
    on_start: Callable[[Any], None]             # receives workspace.ProcessInfo
    audit: Callable[[str, dict], None]          # approvals.audit_writer(db, by=principal)
    store: Any                                  # HarnessStore (checkpoint lookups)
    services: ManifoldServices | None
    mcp: Any | None                             # McpClientManager
    mcp_specs: dict[str, Any]                   # namespaced -> McpToolSpec (frozen)
    rollback_blocked: Callable[[], str | None]  # 20.12: a reason when another session is busy
    after_rollback: Callable[[dict, dict], None]  # (checkpoint_row, rollback_result)
    local_detail: bool                          # False for LOCAL sessions (20.6)
    swarm: Any | None = None                    # Phase 120: SwarmOrchestrator
    caller_role: str | None = None              # caller role for swarm tool calls
    # model name -> the RouteError that says why it could not take a turn, or None
    deep_model_problem: Callable[[str], Awaitable[Any]] | None = None
    # (checkpoint_row, step, what was saved), before a rollback changes a file
    rollback_saved: Callable[[dict, int, dict], None] | None = None


@dataclass
class Prepared:
    """What one call would do, worked out before anything runs."""

    call: ToolCall
    error: str | None = None          # set -> do not execute; the model sees "Error: <error>"
    risk: Any | None = None           # risk.Risk after the 20.3 operand re-classification
    approval_class: str | None = None
    preview: dict | None = None       # set when approval_class is set
    mutating: bool = False            # a checkpoint is due before it
    parallel_safe: bool = False
    mcp_server: str | None = None     # for the 20.6 admin rule on approvals
    # MCP only. Set to True just before the request is handed to the
    # server. After an interrupt (CancelledError, so no ToolOutput) the
    # runtime reads it to word the synthetic result truthfully
    # (ToolRegistry.interrupted_text). None for every other tool.
    dispatched: bool | None = None
    # Facts a tool's prepare() worked out for its own execute() (the
    # resolved cwd and timeout, the content an approved diff was made
    # from). Not part of any event or prompt, except "interrupted_text":
    # a tool that knows how an interrupted call really ended leaves the
    # sentence there for interrupted_text().
    extra: dict = field(default_factory=dict)


@dataclass
class ToolOutput:
    text: str          # what the model sees; errors start with "Error: "
    ok: bool | None    # None = outcome unknown (e.g. an MCP connection lost mid-call)
    data: dict         # structured fields for events / UI
    spillable: bool    # read_file -> False; everything else True (20.8)


PrepareFn = Callable[[ToolCall, ToolContext], Awaitable[Prepared]]
RunFn = Callable[[ToolContext, Prepared], Awaitable[ToolOutput]]


@dataclass(frozen=True)
class Tool:
    """One tool: its frozen schema and its two steps."""

    name: str
    description: str
    parameters: dict                  # strict JSON schema of the arguments
    prepare: PrepareFn
    run: RunFn
    spillable: bool = True
    # Checks the schema cannot express (manifold_ops: which args each op
    # takes). Returns problems as sentences; [] when fine.
    check_args: Callable[[dict], list[str]] | None = None
    # MCP tools: the server validates its own arguments.
    server_validates: bool = False
    # Arguments an earlier version had. They are accepted and mean nothing:
    # a session keeps the schemas it was created with, so its model may go
    # on sending them.
    retired_args: frozenset[str] = frozenset()

    def schema(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters}}


# -- small helpers the tool modules share -----------------------------------------


class ToolProblem(Exception):
    """A tool-level problem the model can act on (no match for old_text, an
    unknown checkpoint, a refused op). The registry turns it into
    "Error: <message>"; it is never logged as a bug."""


# The longest error sentence a tool result carries. Ordinary errors are far
# shorter: the longest, edit_file's closest-lines hint, is about 6,300
# characters (3 lines of at most 2,000). One longer than this quotes a
# value the model sent, such as a 200,000-character path or tool name.
# read_file's errors and every call refused before it runs are never
# spilled, so such an error used to be kept whole and filled the context
# for good (review round 17).
ERROR_TEXT_MAX_CHARS = 8192


def bounded_error(message: str) -> str:
    """`message`, or when it is longer than ERROR_TEXT_MAX_CHARS, its head
    and tail (half of the cap each) around a note saying how much is not
    shown. The head says what failed and the tail usually says why ("...
    does not exist")."""
    if len(message) <= ERROR_TEXT_MAX_CHARS:
        return message
    keep = ERROR_TEXT_MAX_CHARS // 2
    hidden = len(message) - 2 * keep
    return (f"{message[:keep]}[... {hidden} characters of this error are not shown ...]"
            f"{message[-keep:]}")


def error_output(message: str, *, spillable: bool = True, **data: Any) -> ToolOutput:
    """A failed call: the model reads "Error: <message>", cut to
    ERROR_TEXT_MAX_CHARS (bounded_error)."""
    return ToolOutput(text=f"Error: {bounded_error(message)}", ok=False, data=dict(data),
                      spillable=spillable)


def outcome_unknown(exc: BaseException) -> bool:
    """True when the error itself says the action may have been carried
    out: the request was sent, then the link to it died before the answer
    came back (an SSH stream dropped mid-command). The workspace marks
    such errors with a class attribute `outcome_unknown = True`."""
    return getattr(exc, "outcome_unknown", False) is True


# The tools that can CHANGE something, with the audit action their own
# success row uses (DESIGN 10.2 / 20.15) and the argument that row names.
# When one of them fails after it may already have acted, the tool never
# reached its own audit call, so the registry writes the row instead: an
# action that may have happened must never be missing from the audit log.
# (manifold_ops, a merge of a helper's work and the MCP tools audit every
# outcome themselves.)
ACTING_TOOL_AUDIT: dict[str, tuple[str, str]] = {
    "run_shell": ("harness_shell", "command"),
    "verify_workspace": ("harness_shell", "command"),
    "edit_file": ("harness_file_edit", "path"),
    "write_file": ("harness_file_edit", "path"),
    "git_rollback": ("harness_rollback", "checkpoint_id"),
}


def session_id(ctx: ToolContext) -> str:
    return ctx.session["id"]


def gated(ctx: ToolContext) -> frozenset:
    return frozenset(ctx.session.get("gated_classes") or ())


def rel_path(adapter: Any, real: str) -> str:
    """A workspace path as the model should see it: relative to the root."""
    return posixpath.relpath(real, adapter.root)


def approval_for(ctx: ToolContext, tool: str, **facts: Any) -> str | None:
    """approvals.required_class for this session (DESIGN 8.2 + 20.5): the
    session's sandbox, gated classes and checkpoint availability, plus the
    call's own facts (op, risk_level, path_covered, mcp_auto_approved)."""
    return required_class(tool, sandbox=ctx.session["sandbox"], gated=gated(ctx),
                          checkpoints_available=ctx.checkpoints_available, **facts)


def session_checkpoints(ctx: ToolContext) -> list[dict]:
    """This session's checkpoint rows, oldest first ([] without a store)."""
    if ctx.store is None:
        return []
    return ctx.store.db.list_harness_checkpoints(session_id(ctx))


def checkpoint_for_step(ctx: ToolContext, step_index: int) -> str | None:
    """The id of the automatic checkpoint taken before this assistant step's
    first mutating call, or None when there is none (checkpoints off, or
    not taken)."""
    for row in reversed(session_checkpoints(ctx)):
        if row["step_index"] == step_index and row["kind"] == "auto":
            return row["id"]
    return None


def changed_paths(row: dict) -> list[str]:
    """The paths of one checkpoint row's files_changed ([{status, path}]
    from checkpoints.create_checkpoint; plain strings are accepted too)."""
    out = []
    for item in row.get("files_changed") or []:
        path = item.get("path") if isinstance(item, dict) else item
        if isinstance(path, str):
            out.append(path)
    return out


def audit_tool(ctx: ToolContext, action: str, *, tool: str, ok: bool | None,
               detail: dict, local_safe: dict | None = None) -> None:
    """One audit row for a tool call (actor "harness", `by` added by
    ctx.audit). A LOCAL session's row carries only {session, tool, ok}
    plus `local_safe` (ids and counts, never a command, path or argument),
    because the audit log is readable by viewers and a local session's
    details are admin-only (DESIGN 20.6). An audit failure never fails
    the tool: the action has already happened."""
    row: dict = {"session": session_id(ctx), "tool": tool, "ok": ok}
    if ctx.local_detail:
        row.update(detail)
    else:
        row.update(local_safe or {})
    try:
        ctx.audit(action, row)
    except Exception:
        logger.exception("harness audit %s failed", action)


# -- argument validation (DESIGN 10.1: our own small validator) ---------------------

_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    # JSON text can carry NaN and Infinity; neither is a usable number here.
    "number": lambda v: (isinstance(v, (int, float)) and not isinstance(v, bool)
                         and math.isfinite(v)),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "null": lambda v: v is None,
}


def _allows_null(schema: dict) -> bool:
    wanted = schema.get("type")
    return wanted == "null" or (isinstance(wanted, list) and "null" in wanted)


def drop_null_optionals(value: Any, schema: dict) -> Any:
    """`value` with every OPTIONAL property whose value is null removed,
    at every level the schema describes.

    Small local models often send `"start_line": null` for an argument they
    mean to leave out. Read literally that is a type error, and passed on
    it would reach `args.get(key, default)` as None instead of the
    default. A null where the schema has no null means "not given"; a
    REQUIRED property sent as null is still an error."""
    if not isinstance(value, dict) or not isinstance(schema.get("properties"), dict):
        return value
    properties = schema["properties"]
    required = set(schema.get("required", ()))
    out = {}
    for key, item in value.items():
        sub = properties.get(key)
        if (item is None and key not in required and isinstance(sub, dict)
                and not _allows_null(sub)):
            continue
        out[key] = drop_null_optionals(item, sub) if isinstance(sub, dict) else item
    return out


def validate_value(value: Any, schema: dict, where: str) -> list[str]:
    """Problems with `value` against the subset of JSON Schema our tool
    schemas use: type, enum, minimum/maximum, minLength/maxLength,
    required, properties with additionalProperties false, items.
    Call drop_null_optionals first (the registry does)."""
    problems: list[str] = []
    wanted = schema.get("type")
    if wanted is not None:
        types = wanted if isinstance(wanted, list) else [wanted]
        if not any(_TYPE_CHECKS[t](value) for t in types):
            if isinstance(value, float) and not math.isfinite(value):
                return [f"{where} must be a finite number"]
            got = "null" if value is None else type(value).__name__
            return [f"{where} must be {' or '.join(types)}, not {got}"]
    if "enum" in schema and value not in schema["enum"]:
        options = ", ".join(map(str, schema["enum"]))
        problems.append(f"{where} must be one of: {options}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{where} must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{where} must be at most {schema['maximum']}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            problems.append(f"{where} must not be empty" if schema["minLength"] == 1
                            else f"{where} must be at least {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            problems.append(f"{where} must be at most {schema['maxLength']} characters")
    if isinstance(value, dict):
        properties = schema.get("properties")
        for key in schema.get("required", ()):
            if key not in value:
                problems.append(f"{where}.{key} is required" if where != "arguments"
                                else f"{key} is required")
        for key, item in value.items():
            if properties is not None and key in properties:
                problems += validate_value(
                    item, properties[key],
                    key if where == "arguments" else f"{where}.{key}")
            elif schema.get("additionalProperties") is False:
                problems.append(f"unknown argument {key!r}" if where == "arguments"
                                else f"{where}: unknown key {key!r}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            problems += validate_value(item, schema["items"], f"{where}[{index}]")
    return problems


# -- the registry ---------------------------------------------------------------------

# The fixed order of the built-in tools (DESIGN 10.1, stage B contract).
# MCP tools follow, sorted by namespaced name.
BUILTIN_ORDER = (
    "read_file", "edit_file", "write_file", "glob_files", "grep_search",
    "run_shell", "verify_workspace", "git_status", "git_diff", "git_rollback",
    "manifold_ops",
)
GIT_TOOLS = ("git_status", "git_diff", "git_rollback")


def _builtin_tools(workspace_kind: str) -> dict[str, Tool]:
    """name -> Tool for the built-in tools.

    Imported here rather than at the top of the module: every tool module
    imports the types defined above from this package, so importing them
    at module level would be circular."""
    from app.harness.tools import files, git, manifold_ops, shell

    tools: dict[str, Tool] = {}
    for tool in (*files.tools(workspace_kind), *shell.TOOLS, *git.TOOLS,
                 manifold_ops.TOOL):
        tools[tool.name] = tool
    return tools


class ToolRegistry:
    """The tools ONE session offers, in a fixed order."""

    def __init__(self, tools: Sequence[Tool]):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"duplicate tool name {tool.name!r}")
            self._tools[tool.name] = tool

    @classmethod
    def for_session(cls, *, workspace_kind: str, manifold_ops: bool,
                    mcp_specs: Sequence[Any],
                    checkpoints_available: bool,
                    swarm_tools: bool = False,
                    escalation_tool: bool = False,
                    allowed_tools: Sequence[str] | frozenset[str] | None = None,
                    ) -> "ToolRegistry":
        """The registry for a session.

        - "none": read_file (restricted to @scratch/ files), manifold_ops
          when enabled, and the MCP tools. No workspace, so nothing else.
        - "local" / "remote_gpu": the file and shell tools; the git tools
          only when checkpoints are available (the root is a repository's
          top level: from a subdirectory git shows paths outside the jail).
        - `swarm_tools=True` (Phase 120): appends the coordinator swarm tools.
        - `escalation_tool=True` (Phase 121): appends `escalate_turn` for
          sessions with an explicit hybrid tier policy.
        - `allowed_tools` (Phase 120): optional allowlist restricting built-in
          tools to a subagent role's permitted set (e.g. read-only explorer).
        """
        if workspace_kind not in ("local", "remote_gpu", "none"):
            raise ValueError(f"unknown workspace kind {workspace_kind!r}")
        from app.harness.tools import mcp_tools

        builtin = _builtin_tools(workspace_kind)
        if workspace_kind == "none":
            names = ["read_file"]
        else:
            names = [n for n in BUILTIN_ORDER if n != "manifold_ops"
                     and (n not in GIT_TOOLS or checkpoints_available)]
        if manifold_ops:
            names.append("manifold_ops")
        if allowed_tools is not None:
            permitted = set(allowed_tools)
            names = [n for n in names if n in permitted]
        tools = [builtin[n] for n in names]
        if swarm_tools:
            from app.harness.tools import swarm_tools as swarm_tool_mod
            tools += list(swarm_tool_mod.TOOLS)
        if escalation_tool:
            from app.harness.tools import escalation_tools
            tools.append(escalation_tools.TOOL)
        tools += sorted((mcp_tools.mcp_tool(spec) for spec in mcp_specs),
                        key=lambda t: t.name)
        return cls(tools)

    # -- what the model is offered
    def schemas(self) -> list[dict]:
        """The OpenAI `tools` list; its canonical JSON is frozen as tools_json."""
        return [tool.schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def declared(self) -> dict[str, dict]:
        """name -> parameters schema (for the fallback normalizer)."""
        return {name: tool.parameters for name, tool in self._tools.items()}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    # -- checking a call
    def validate(self, name: str, args: Any) -> list[str]:
        """Problems with a call's arguments; [] when valid."""
        tool = self._tools.get(name)
        if tool is None:
            return [f"unknown tool {name!r}; available: {', '.join(self._tools)}"]
        if not isinstance(args, dict):
            return ["the arguments must be a JSON object"]
        if tool.server_validates:
            return []
        args = {key: value for key, value in args.items() if key not in tool.retired_args}
        args = drop_null_optionals(args, tool.parameters)
        problems = validate_value(args, tool.parameters, "arguments")
        if tool.check_args is not None:
            # Run even when the schema found problems: its sentences say
            # WHY (e.g. that terminate never takes force), which "unknown
            # key" alone does not. check_args copes with malformed input.
            problems += [p for p in tool.check_args(args) if p not in problems]
        return problems

    async def prepare(self, call: ToolCall, ctx: ToolContext) -> Prepared:
        """What the call would do. Never raises for a tool-level problem:
        the problem comes back as Prepared.error."""
        tool = self._tools.get(call.name)
        if tool is None:
            return Prepared(call=call, error=(
                f"unknown tool {call.name!r}. Available tools: {', '.join(self._tools)}"))
        if call.arguments is None:
            raw = (call.raw_arguments or "")[:200]
            return Prepared(call=call, error=(
                f"the arguments for {call.name} are not valid JSON: {raw!r}. "
                f"Send one JSON object."))
        problems = self.validate(call.name, call.arguments)
        if problems:
            return Prepared(call=call, error=(
                f"invalid arguments for {call.name}: " + "; ".join(problems)))
        if not tool.server_validates:
            # The tool sees exactly what validate() checked: optional nulls
            # removed, so its defaults apply.
            cleaned = drop_null_optionals(call.arguments, tool.parameters)
            if cleaned != call.arguments:
                call = replace(call, arguments=cleaned)
        try:
            return await tool.prepare(call, ctx)
        except Exception as exc:   # noqa: BLE001 - becomes the model's error text
            if not isinstance(exc, (ToolProblem, WorkspaceError, OSError)):
                logger.exception("harness tool %s: prepare failed", call.name)
            return Prepared(call=call, error=describe_exception(exc))

    async def execute(self, prepared: Prepared, ctx: ToolContext) -> ToolOutput:
        """Run a prepared call. Never raises except CancelledError.

        A failure is ok=False only when nothing can have happened. When a
        tool that changes things fails after its command started (or the
        error says the request was sent), how it ended is unknown: ok is
        None and the attempt is audited (see _unknown_outcome)."""
        tool = self._tools.get(prepared.call.name)
        spillable = tool.spillable if tool is not None else True
        if prepared.error is not None or tool is None:
            return error_output(prepared.error or f"unknown tool {prepared.call.name!r}",
                                spillable=spillable)
        # Note whether a process for this call was started: an error after
        # that point cannot say the command did not run.
        started: list = []

        def on_start(info: Any) -> None:
            started.append(info)
            ctx.on_start(info)

        run_ctx = replace(ctx, on_start=on_start)
        try:
            return await tool.run(run_ctx, prepared)
        except Exception as exc:   # noqa: BLE001 - becomes the model's error text
            if not isinstance(exc, (ToolProblem, WorkspaceError, OSError)):
                logger.exception("harness tool %s failed", tool.name)
            may_have_acted = outcome_unknown(exc) or (
                bool(started) and not isinstance(exc, ToolProblem))
            if tool.name in ACTING_TOOL_AUDIT and may_have_acted:
                return _unknown_outcome(tool, prepared, ctx, exc)
            return error_output(describe_exception(exc), spillable=spillable)

    def interrupted_text(self, prepared: Prepared) -> str | None:
        """The synthetic tool result for a call the user interrupted
        (DESIGN 20.11), when the tool knows better than the runtime's
        generic wording: an MCP call, worded by whether the request had
        been handed to the server, or a call whose tool left a sentence
        in `prepared.extra["interrupted_text"]` (a manifold op that was
        left to finish). None otherwise (the runtime words those)."""
        if prepared.mcp_server is not None:
            return interrupted_call_text(prepared.mcp_server,
                                         dispatched=bool(prepared.dispatched))
        return prepared.extra.get("interrupted_text")


def _unknown_outcome(tool: Tool, prepared: Prepared, ctx: ToolContext,
                     exc: BaseException) -> ToolOutput:
    """The result of an acting tool that failed after it may have acted:
    ok=None (unknown, never False: CLAUDE.md "no false for could not
    determine"), a sentence that tells the model to look before it
    repeats anything, and the audit row the tool itself never wrote."""
    sentence = describe_exception(exc)
    action, arg = ACTING_TOOL_AUDIT[tool.name]
    detail: dict = {"outcome_unknown": True, "error": sentence[:300]}
    value = (prepared.call.arguments or {}).get(arg)
    if isinstance(value, str):
        detail[arg] = value[:200]
    audit_tool(ctx, action, tool=tool.name, ok=None, detail=detail,
               local_safe={"outcome_unknown": True})
    # An error that knows how it may have acted says so itself (a write
    # that failed part way: workspace.PartialChange); otherwise it is a
    # request whose answer never came back.
    after = getattr(exc, "after_text", None) or (
        "It had already been sent, so it may already have taken effect, fully or "
        "in part. Check the workspace before repeating it.")
    text = f"Error: {sentence}\n{after}"
    return ToolOutput(text=text, ok=None, data={"outcome_unknown": True},
                      spillable=tool.spillable)


def describe_exception(exc: BaseException) -> str:
    """The sentence a model reads for a failure. Workspace and file errors
    carry their own sentence; anything else is named by type, because it
    is a bug and its message may say nothing useful."""
    if isinstance(exc, (ToolProblem, WorkspaceError)):
        return str(exc)
    if isinstance(exc, OSError):
        # Raised by the adapters with a sentence of their own (no filename),
        # or by the OS (strerror, e.g. "Permission denied").
        if exc.filename is None and exc.args and isinstance(exc.args[0], str):
            return str(exc)
        return exc.strerror or str(exc)
    return f"internal error ({type(exc).__name__}: {exc})"


__all__ = [
    "ACTING_TOOL_AUDIT", "BUILTIN_ORDER", "ERROR_TEXT_MAX_CHARS", "ManifoldServices",
    "Prepared", "Tool",
    "ToolCall", "ToolContext", "ToolOutput", "ToolProblem", "ToolRegistry",
    "approval_for", "audit_tool", "bounded_error", "changed_paths", "checkpoint_for_step",
    "describe_exception", "drop_null_optionals", "error_output", "outcome_unknown",
    "rel_path", "session_checkpoints", "validate_value",
]
