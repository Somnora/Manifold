"""Shell tools for harness sessions (Phase 119): run_shell and
verify_workspace. DESIGN 10.2, with 8.2/20.5 (approval classes), 20.2
(docker), 20.3 (the shell operand jail) and 20.6 (local audit detail).

How a command is judged before it runs:
1. risk.classify(command) gives its level (read_only ... destructive). It
   is pure and cannot see the filesystem. It runs in a worker thread so a
   long command never stalls the event loop, and if it fails the command
   does not run.
2. The operand jail (this module, I/O side), the same in every sandbox:
   a read_only command stays read_only only if every path it names
   resolves inside the workspace and outside every git directory, with no
   expansion or glob characters, no `..` after a symlinked folder and no
   /proc or /dev name (adapter.judge_operands). A recursive read (grep -r,
   rg) whose start directory is in, or HOLDS, a git directory asks too: a
   config there can hold a token. Any failure re-classifies the command as
   mutating, so it asks first. In Docker an operand this machine resolves
   outside the root asks too (review round 7): the container's kernel and
   image can lead it back into the workspace mount (/proc/self/cwd/..,
   an image symlink like /var/run -> /run).
3. approvals.required_class maps the level and the sandbox to a class
   (the host floor: anything not read_only asks on the host).

What this module must never do:
- run a command from prepare();
- lower a level (the jail only ever raises it);
- report a count the test output did not state: a count that was not
  parsed is None, never 0;
- put a command or cwd of a LOCAL session into the audit log (20.6).
"""

from __future__ import annotations

import asyncio
import logging
import re

from app.harness import workspace
from app.harness.approvals import shell_preview
from app.harness.checkpoints import changes_since
from app.harness.context_engine import display_name
from app.harness.risk import ANALYSE_MAX_CHARS, RISKS, Risk, classify
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    approval_for,
    audit_tool,
    rel_path,
    session_checkpoints,
)
from app.harness.workspace import (
    OPERAND_GIT_DIR,
    OPERAND_HOLDS_GIT_DIR,
    OPERAND_HOLDS_GIT_DIR_UNCHECKED,
    OPERAND_HOLDS_GIT_DIR_UNKNOWN,
    OPERAND_OUTSIDE,
    OPERAND_PROC_OR_DEV,
    OPERAND_TWO_READINGS,
    OPERAND_UNCLEAR,
    OPERAND_UNRESOLVED,
    docker_missing_command_text,
)

logger = logging.getLogger("manifold.harness.tools.shell")

# The classifier reads no more than this, so the schema accepts no more.
COMMAND_MAX_CHARS = ANALYSE_MAX_CHARS
FAILING_SHOWN = 50          # failing test names a verify result lists
FAILING_KEPT = 200          # failing test names kept in the result data


# -- schemas ---------------------------------------------------------------------------

RUN_SHELL_PARAMS = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "minLength": 1, "maxLength": COMMAND_MAX_CHARS,
                    "description": "The bash command to run."},
        "timeout_seconds": {"type": "number", "minimum": 1,
                            "description": "Stop it after this many seconds. Default: "
                                           "the configured shell timeout."},
        "cwd": {"type": "string", "minLength": 1,
                "description": "Folder to run in, relative to the workspace root. "
                               "Default: the root."},
    },
    "required": ["command"],
    "additionalProperties": False,
}
RUN_SHELL_DESCRIPTION = (
    "Run a bash command in the workspace; returns the exit code and the output. "
    "Each call starts a fresh shell. A command that is not plainly read-only may "
    "wait for a human's approval. Use read_file, grep_search and glob_files to "
    "read and find files.")

VERIFY_PARAMS = {
    "type": "object",
    "properties": {
        "command": {"type": "string", "minLength": 1, "maxLength": COMMAND_MAX_CHARS,
                    "description": "The test, lint or type-check command, e.g. "
                                   "'pytest -q', 'npm test', 'cargo test', "
                                   "'ruff check .'."},
    },
    "required": ["command"],
    "additionalProperties": False,
}
VERIFY_DESCRIPTION = (
    "Run the project's tests, linter or type checker and get a verdict: passed or "
    "failed, counts, and the failing test names. Run it after changing code.")


# -- the operand jail (DESIGN 20.3) -------------------------------------------------
#
# Everything here asks the workspace adapter; this module holds no rule of
# its own about what a git directory is or where a path leads. There is ONE
# test for "in a git directory" (workspace.PathFacts.inside_git_dir: a
# folder named `.git` in any case, or shaped like a git directory) and one
# place that judges operands (WorkspaceAdapter.judge_operands). Earlier
# rounds each added a check here with its own notion (the `.git` name, the
# session's own git dirs, a text-only path for `cd`), and each review found
# the input one of them missed (review round 5, class A).

# Why an operand is not read unasked, said after the operand. Every
# sandbox uses DESIGN 20.3's own words, "reads outside the workspace:
# <arg>", and these add the true cause when the operand is not literally
# outside (review round 6: a card said `.git/config` or `src/*.py` read
# outside the workspace). Docker uses the same words (review round 7: its
# own "outside but may lead back" rule was got around twice).
_CAUSES = {
    OPERAND_GIT_DIR: "a git directory",
    OPERAND_UNCLEAR: "a glob or expansion: cannot tell what it reads",
    OPERAND_TWO_READINGS: "`..` after a symlink: cannot tell what it reads",
    OPERAND_PROC_OR_DEV: "a /proc or /dev name: cannot tell what it reads",
    # A lookup failed (the absolute path is too long, a folder cannot be
    # searched, too many symlinks): the command, which names the path
    # relative to its folder, may still read through it (review round 25).
    OPERAND_UNRESOLVED: "the path could not be looked up: cannot tell what it reads",
}
# In Docker, "outside" is only how THIS machine resolves the path; the
# container resolves it with its own kernel and image, so the card says so
# rather than claim where it leads there.
_DOCKER_OUTSIDE = "as this computer resolves it; the container may resolve it differently"


def _operand_reason(sandbox: str, arg: str, verdict: str) -> str:
    """The reason one operand asks. Every verdict asks."""
    cause = _CAUSES.get(verdict)
    if verdict == OPERAND_OUTSIDE and sandbox == "docker":
        cause = _DOCKER_OUTSIDE
    return (f"reads outside the workspace: {display_name(arg)}"
            + (f" ({cause})" if cause else ""))


def _recursive_reason(arg: str, verdict: str) -> str | None:
    """The reason one recursive start asks; None when its operand reason
    already says everything (a folder outside the workspace)."""
    shown = display_name(arg)
    if verdict == OPERAND_OUTSIDE:
        return None
    if verdict in (OPERAND_GIT_DIR, OPERAND_HOLDS_GIT_DIR):
        return f"reads a git directory recursively: {shown}"
    if verdict == OPERAND_HOLDS_GIT_DIR_UNKNOWN:
        # The bound belongs to the COMMAND, not to this folder: all its
        # recursive operands share one budget (holds_git_dirs), so a folder
        # named after a big one may never have been walked at all (review
        # round 9, conf6: a one-folder `small` was said to hold "more than
        # 20,000"). Read from the module at call time: the bounds the walk
        # really used.
        # Two causes share this verdict, and the card names both: the
        # bound, or a folder that could not be listed at all (its absolute
        # path is too long; review round 25).
        return (f"may read a git directory recursively: {shown} (could not check "
                f"every folder: one could not be listed, or this command's check "
                f"passed its limit of {workspace.HOLDS_GIT_DIR_MAX_DIRS:,} folders or "
                f"{workspace.HOLDS_GIT_DIR_SECONDS:g} seconds in all)")
    if verdict == OPERAND_HOLDS_GIT_DIR_UNCHECKED:
        return (f"may read a git directory recursively: {shown} "
                f"(cannot check on this instance)")
    if verdict in (OPERAND_UNCLEAR, OPERAND_TWO_READINGS, OPERAND_PROC_OR_DEV,
                   OPERAND_UNRESOLVED):
        return (f"may read a git directory recursively: {shown} "
                f"(cannot tell where it starts)")
    # A verdict this table does not know still asks.
    return f"may read a git directory recursively: {shown}"


async def operand_jail(ctx: ToolContext, risk: Risk, *, sandbox: str,
                       cwd: str | None, cwd_facts) -> Risk:
    """The classifier's verdict after the I/O-side checks: a read_only
    command that reads outside the workspace, into a git directory, or
    somewhere that cannot be told becomes mutating, with the reason saying
    which operand. `cwd_facts` are the facts of the directory the command
    starts in.

    What asks:
    - a working directory inside a git directory (the executor enters the
      real path, so every relative read, and rg, ls or grep -r with no
      operand, reads there; its config can hold a token);
    - in every sandbox (host, Docker, GPU box): an operand that resolves
      outside the root or into a git directory, or whose target cannot be
      told (an expansion or glob character, a `..` right after a symlinked
      folder, a /proc or /dev name, or a path that could not be looked up);
    - a recursive content read (grep -r, rg) that starts in a git
      directory, or in a folder that holds one anywhere below it (a nested
      clone, a bare mirror), or whose start cannot be told.
    """
    if risk.level != "read_only":
        return risk
    reasons: list[str] = []
    if cwd_facts.inside_git_dir() is not None:
        reasons.append(f"runs inside a git directory: {display_name(cwd or '.')}")
    operands = list(risk.path_operands)
    recursive = list(risk.recursive_operands)
    verdicts, starts = await ctx.adapter.judge_operands(operands, recursive=recursive,
                                                        cwd=cwd)
    for arg, verdict in zip(operands, verdicts):
        if verdict is not None:
            reasons.append(_operand_reason(sandbox, arg, verdict))
    for arg, verdict in zip(recursive, starts):
        if verdict is not None:
            reason = _recursive_reason(arg, verdict)
            if reason is not None:
                reasons.append(reason)
    if not reasons:
        return risk
    return Risk(level="mutating", reasons=list(dict.fromkeys(reasons)),
                path_operands=operands, recursive_operands=recursive)


async def files_changed_by_session(ctx: ToolContext) -> list[str] | None:
    """For the host-floor preview: the files that differ now from the
    session's first checkpoint, which was taken before its first change.

    Not the checkpoints' own files_changed: each of those is a diff against
    the commit or checkpoint before it, so the first one lists the user's
    own uncommitted work and the session's latest edits are in no row yet.

    [] when the session has no checkpoint (it has changed nothing through a
    checkpointed step). None, meaning unknown, when checkpoints are off or
    were off at any time in this session (changes made then are in no
    checkpoint), or when the comparison fails: an empty or partial list
    would claim more than is known. The list can include edits someone made
    to the folder meanwhile, and leaves out gitignored files and files too
    big to checkpoint.
    """
    if not ctx.checkpoints_available or ctx.store is None:
        return None
    if ctx.store.db.harness_events_by_kind(ctx.session["id"], ("checkpoint_unavailable",)):
        return None
    rows = session_checkpoints(ctx)
    if not rows:
        return []
    try:
        changes = await changes_since(ctx.adapter, rows[0]["commit_sha"],
                                      max_file_bytes=ctx.settings.checkpoint_max_file_bytes)
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - a preview fact, never a reason to fail the call
        return None
    return list(dict.fromkeys(change["path"] for change in changes))


# -- prepare --------------------------------------------------------------------------


async def _classify(command: str) -> Risk:
    """risk.classify, run in a worker thread: a long command can take a
    noticeable time to classify, and the event loop serves every other
    session, stream and route meanwhile (review round 2, cont0).

    Fails safe: if the classifier itself breaks, the command does not run.
    (The registry would also turn the exception into an error, but this
    says why, and logs the bug.)"""
    try:
        return await asyncio.to_thread(classify, command)
    except Exception as exc:  # noqa: BLE001 - any classifier bug blocks the command
        logger.exception("harness: the shell risk classifier failed")
        raise ToolProblem("the command could not be classified, so it was not run; "
                          "try a simpler command") from exc


def _timeout(ctx: ToolContext, asked: float | None, *, verify: bool) -> float:
    ceiling = float(ctx.settings.max_shell_timeout_seconds)
    if verify:
        return ceiling
    wanted = float(asked) if asked is not None else float(ctx.settings.shell_timeout_seconds)
    return min(wanted, ceiling)


async def _shell_prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    args = call.arguments
    verify = call.name == "verify_workspace"
    sandbox = ctx.session["sandbox"]
    if sandbox not in ("host", "docker", "remote") or ctx.adapter.kind == "none":
        raise ToolProblem("this session has no workspace, so it cannot run commands")
    command = args["command"]
    cwd = None if verify else args.get("cwd")
    cwd_facts = await ctx.adapter.resolve_facts(cwd or ".")
    if not cwd_facts.is_dir:
        raise ToolProblem(f"cwd {display_name(cwd or '.')} is not a directory")
    risk = await operand_jail(ctx, await _classify(command), sandbox=sandbox, cwd=cwd,
                              cwd_facts=cwd_facts)
    cls = approval_for(ctx, call.name, risk_level=risk.level)
    preview = None
    if cls is not None:
        preview = shell_preview(
            command=command, cwd=cwd_facts.real, sandbox=sandbox, risk=risk.level,
            reasons=risk.reasons,
            files_changed_by_session=(await files_changed_by_session(ctx)
                                      if sandbox == "host" else None))
    return Prepared(
        call=call, risk=risk, approval_class=cls, preview=preview,
        # build_test counts as mutating so the runtime takes a checkpoint
        # first: it runs unasked in Docker, and a test suite or a project's
        # lint script can rewrite files with no flag the classifier could
        # see (review round 3, cont0). The checkpoint makes that undoable
        # when there is one: a git top-level root, and never ignored files,
        # nested repositories or large untracked files (round 4, conf18).
        mutating=RISKS.index(risk.level) >= RISKS.index("build_test"),
        parallel_safe=risk.level == "read_only" and cls is None,
        extra={"cwd": cwd, "cwd_rel": rel_path(ctx.adapter, cwd_facts.real),
               "timeout": _timeout(ctx, args.get("timeout_seconds"), verify=verify)})


# -- execute --------------------------------------------------------------------------


def status_line(result, timeout: float) -> str:
    """First line of a shell result: how the command ended."""
    unseen = getattr(result, "start_unseen", None)
    if unseen:
        # No record that it started (review rounds 12 and 14): never
        # "exit N", which may be the login profile's status, nor "killed".
        if result.timed_out:
            return f"{unseen} (the {timeout:g}s time limit ran out first)"
        return unseen
    if result.timed_out:
        line = f"timed out after {timeout:g}s"
        if result.stop_confirmed is False:
            line += " (it was told to stop; whether it stopped is unknown)"
        return line
    if result.exit_code is None:
        return "killed"
    if result.exit_code < 0:
        return f"killed by signal {-result.exit_code}"
    return f"exit {result.exit_code}"


def _leftover_note(result, sandbox: str | None = None) -> str:
    """What happened to processes the command left running in the
    background (`cmd &`): every process left in the command's session (in
    any process group: GNU timeout, `set -m` jobs) is stopped when it ends;
    one that left the session (setsid, a daemon) is never stopped, only
    reported when it still held the output (ExecResult.escaped).

    A command with no record that it started (ExecResult.start_unseen: a
    GPU box's start mark was still set) names no one: what was left
    running may be the login profile's or, if it ran, the command's
    (review rounds 13 and 14).

    Outside the host sandbox (`sandbox` is not "host": a GPU box, or not
    known) the command runs in a login shell, and the profile may have put
    processes in the background in the same session before the command
    started (review round 19, conf5: a profile's `sleep 30 &` was reported
    as left running by `ls`). Manifold cannot tell the two apart, so the
    note names both."""
    note = ""
    leftover = getattr(result, "leftover_stopped", None)
    if getattr(result, "start_unseen", None):
        if leftover is True:
            note = ("\n[processes left running in the background were stopped when "
                    "the login shell ended]")
        elif leftover is False:
            note = ("\n[processes left running in the background were told to stop "
                    "when the login shell ended; whether they stopped is unknown]")
        if getattr(result, "escaped", None):
            note += ("\n[a process that detached from the login shell (setsid, a "
                     "daemon) still held the output when it ended: it was NOT stopped "
                     "and may still be running; output it writes later is not shown]")
        return note
    # Who may have started them: the command, or (not on the host) also the
    # login profile that ran before it.
    if sandbox == "host":
        left, started = "", "the command"
    else:
        left = (" (or the login profile started before it; Manifold cannot tell "
                "which)")
        started = ("the command (or the login profile before it; Manifold cannot "
                   "tell which)")
    if leftover is True:
        note = ("\n[processes the command left running in the background" + left
                + " were stopped when it ended; run_shell does not keep background "
                "processes]")
    elif leftover is False:
        note = ("\n[processes the command left running in the background" + left
                + " were told to stop; whether they stopped is unknown]")
    if getattr(result, "escaped", None):
        note += ("\n[a process " + started + " started detached from it "
                 "(setsid, a daemon) and still held its output when it ended: "
                 "it was NOT stopped and may still be running; output it writes "
                 "later is not shown]")
    return note


def output_body(result) -> str:
    """stdout, then stderr labelled [stderr] (DESIGN 10.2)."""
    body = result.stdout.rstrip("\n")
    if result.stderr.strip():
        body += ("\n" if body else "") + "[stderr]\n" + result.stderr.rstrip("\n")
    return body or "(no output)"


# What an interrupted run_shell call says when this module knows how the
# command really ended (it goes to the model through
# prepared.extra["interrupted_text"]; otherwise the runtime words it).
TEXT_NEVER_STARTED_REMOTE = (
    "Interrupted before the command was started on the instance: it did not "
    "run, and it cannot start later.")


def interrupted_note(sandbox: str, info) -> str | None:
    """The truthful sentence for an interrupted command in the two cases
    where the generic "it was stopped / whether it stopped is unknown"
    would be a guess (review round 5, class C). `info` is the command's
    workspace.ProcessInfo, or None when on_start never fired. None: this
    module knows nothing more than the runtime does.

    - A GPU-box command whose process record never came (conf7): the
      interrupt arrived before the wrapper on the box was given its nonce,
      and the wrapper refuses to run without one (SshExecutor.wrap). On
      the host this cannot be said: a process may exist before its record.
      (`info.never_started` gets the same sentence, but since review round
      14 no executor sets it: a stop that finds the box's `.refused` or
      start mark claims nothing, as a command that ran can write either.)
    - A command whose own process had already exited by itself when the
      stop reached it (cont1): it is not "stopped while running"; its real
      exit code is known, and only what it left running was stopped.
      Outside the host, what was left running may also be the login
      profile's (review round 19, conf5), so the sentence names both.
    """
    if info is None:
        return TEXT_NEVER_STARTED_REMOTE if sandbox == "remote" else None
    if getattr(info, "never_started", False):
        return TEXT_NEVER_STARTED_REMOTE
    code = getattr(info, "exit_code_before_stop", None)
    if not getattr(info, "ended_before_stop", False) or code is None:
        return None
    ended = (f"been killed by signal {-code}" if code < 0
             else f"exited with exit code {code}")
    # Outside the host the login profile ran first in the same session and
    # may have left processes there too (review round 19, conf5).
    it = "it" if sandbox == "host" else "it, or the login profile before it,"
    if getattr(info, "escaped", None):
        left = (f"The processes {it} left running were stopped, but one that "
                "detached from them (setsid, a daemon) still held its output and "
                "may still be running.")
    elif info.stop_confirmed is True:
        # A process that detached and closed its output cannot be seen.
        left = (f"Everything {it} left running in the background was then stopped, "
                "except any process that detached from it (setsid, a daemon).")
    else:
        left = (f"Whether everything {it} left running in the background was "
                "stopped is unknown.")
    # No "by the user": the same sentence serves a backend that is stopping.
    return (f"Interrupted just as the command ended: its own process "
            f"had already {ended} before the stop reached it. {left} Its output "
            f"is not part of this result.")


async def _run_command(ctx: ToolContext, prepared: Prepared):
    """Run the prepared command; (result, what its exit code does not say: a
    program that the sandbox lacks, or memory that was full; or None).
    An interrupt is audited, then re-raised for the runtime."""
    command = prepared.call.arguments["command"]
    seen: list = []          # the command's ProcessInfo, once it has one

    def on_start(info) -> None:
        seen.append(info)
        ctx.on_start(info)

    try:
        result = await ctx.adapter.shell(
            command, cwd=prepared.extra["cwd"], timeout=prepared.extra["timeout"],
            on_output=ctx.emit_output, on_start=on_start)
    except asyncio.CancelledError:
        note = interrupted_note(ctx.session["sandbox"], seen[-1] if seen else None)
        if note is not None:
            prepared.extra["interrupted_text"] = note
            # When the note says how the command ended, the result's `ok`
            # says it too (the runtime reads this; absent = unknown): a
            # command that never started did not succeed, and one that had
            # already exited succeeded exactly when its exit code is 0.
            info = seen[-1] if seen else None
            if note is TEXT_NEVER_STARTED_REMOTE:
                prepared.extra["interrupted_ok"] = False
            elif getattr(info, "exit_code_before_stop", None) is not None:
                prepared.extra["interrupted_ok"] = info.exit_code_before_stop == 0
        _audit_shell(ctx, prepared, None, None,
                     never_started=note is TEXT_NEVER_STARTED_REMOTE)
        raise
    unsaid = result.memory_full
    if ctx.session["sandbox"] == "docker" and result.exit_code == 127:
        # Only when the shell's own "not found" line names the program
        # (None otherwise): a program can exit 127 by itself (round 14).
        image = ctx.adapter.describe().get("image") or ctx.settings.sandbox_image
        unsaid = docker_missing_command_text(image, result.stderr)
    return result, unsaid


def _shell_data(ctx: ToolContext, prepared: Prepared, result) -> dict:
    data = {"exit_code": result.exit_code, "timed_out": result.timed_out,
            "duration_ms": result.duration_ms, "truncated": result.truncated,
            "sandbox": ctx.session["sandbox"], "risk": prepared.risk.level,
            "cwd": prepared.extra["cwd_rel"],
            "timeout_seconds": prepared.extra["timeout"]}
    if result.stop_confirmed is not None:
        data["stop_confirmed"] = result.stop_confirmed
    if result.leftover_stopped is not None:
        data["leftover_stopped"] = result.leftover_stopped
    if getattr(result, "escaped", None):
        data["escaped"] = True
    if getattr(result, "start_unseen", None):
        # Whether it started is not known (review round 14): null, never
        # False. Ordinary results have no "started" key at all.
        data["started"] = None
    return data


def _audit_shell(ctx: ToolContext, prepared: Prepared, result, ok: bool | None, *,
                 never_started: bool = False) -> None:
    """harness_shell (DESIGN 10.2); a local session's row has no command or
    cwd (20.6). `result` None means the command was interrupted: it ran
    for a while and how far it got is unknown, so ok is None. Unless it is
    known never to have started (`never_started`): the row then says so,
    and ok is False (nothing ran). A finished result with no record that
    it started (ExecResult.start_unseen) has started null and ok null:
    whether it ran is not known."""
    detail = {"command": prepared.call.arguments["command"][:200],
              "cwd": prepared.extra["cwd_rel"], "sandbox": ctx.session["sandbox"],
              "risk": prepared.risk.level}
    if result is None:
        detail["interrupted"] = True
        if never_started:
            detail["started"] = False
            ok = False
    else:
        detail.update({"exit_code": result.exit_code, "timed_out": result.timed_out,
                       "duration_ms": result.duration_ms})
        if getattr(result, "start_unseen", None):
            detail["started"] = None        # not known (review round 14)
    audit_tool(ctx, "harness_shell", tool=prepared.call.name, ok=ok, detail=detail)


def command_succeeded(result) -> bool | None:
    """Whether the command succeeded (exit 0 within its time limit). None
    when whether it even ran is not known (ExecResult.start_unseen): its
    outcome is unknown, never "failed" (review round 14)."""
    if getattr(result, "start_unseen", None):
        return None
    return result.exit_code == 0 and not result.timed_out


async def _run_shell_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    result, unsaid = await _run_command(ctx, prepared)
    ok = command_succeeded(result)
    _audit_shell(ctx, prepared, result, ok)
    data = _shell_data(ctx, prepared, result)
    text = (status_line(result, prepared.extra["timeout"])
            + _leftover_note(result, ctx.session["sandbox"])
            + "\n" + output_body(result))
    if unsaid is not None:
        # In front of the usual result, never in its place: the output
        # shows what the shell said (review round 14).
        text = unsaid + "\n" + text
    return ToolOutput(text=text, ok=ok, data=data, spillable=True)


# -- verify_workspace: test output parsers -------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
COUNT_KEYS = ("passed", "failed", "errors", "skipped")


def _counts(**known: int | None) -> dict:
    """The four counts, each None unless the output stated it."""
    return {key: known.get(key) for key in COUNT_KEYS}


def _add(total: int | None, value: int) -> int:
    return value if total is None else total + value


def _parse_pytest(text: str) -> dict | None:
    summary = re.compile(
        r"^=*\s*((?:\d+ [a-z]+)(?:, \d+ [a-z]+)*) in \d+(?:\.\d+)?s\b", re.M)
    lines = summary.findall(text)
    # "FAILED path::test - reason" / "ERROR path - reason". A name never
    # starts with "(", which keeps unittest's "FAILED (failures=1)" out.
    failing = [m.strip() for m in re.findall(r"^(?:FAILED|ERROR) ([^(\s].*?)(?: - .*)?$",
                                              text, re.M)]
    no_tests = re.search(r"^=*\s*no tests ran in \d", text, re.M)
    started = re.search(r"^=+ test session starts =+", text, re.M)
    if not lines and not failing and not no_tests and not started:
        return None
    known: dict[str, int] = {}
    if lines:
        for number, word in re.findall(r"(\d+) ([a-z]+)", lines[-1]):
            key = {"passed": "passed", "failed": "failed", "error": "errors",
                   "errors": "errors", "skipped": "skipped"}.get(word)
            if key:
                known[key] = int(number)
    return {"framework": "pytest", "counts": _counts(**known), "failing": failing}


def _parse_unittest(text: str) -> dict | None:
    if not re.search(r"^Ran \d+ tests? in ", text, re.M):
        return None
    known: dict[str, int] = {}
    verdict = re.findall(r"^(?:FAILED|OK) \(([^)]*)\)", text, re.M)
    if verdict:
        for key, number in re.findall(r"([a-z ]+)=(\d+)", verdict[-1]):
            name = {"failures": "failed", "errors": "errors",
                    "skipped": "skipped"}.get(key.strip())
            if name:
                known[name] = int(number)
    failing = []
    for kind, method, where in re.findall(r"^(FAIL|ERROR): (\S+) \((.+?)\)", text, re.M):
        # Python 3.11+ prints the full dotted name in the parentheses;
        # older versions print the class only.
        failing.append(where if where.endswith("." + method) else f"{where}.{method}")
    return {"framework": "unittest", "counts": _counts(**known), "failing": failing}


def _parse_jest(text: str) -> dict | None:
    match = re.findall(r"^Tests:\s+(.*?\d+ total)", text, re.M)
    if not match:
        return None
    known: dict[str, int] = {}
    for number, word in re.findall(r"(\d+) (failed|passed|skipped)", match[-1]):
        known[word] = int(number)
    failing = [m.strip() for m in re.findall(r"^\s*● (.+)$", text, re.M)
               if not m.startswith("Console")]
    return {"framework": "jest", "counts": _counts(**known),
            "failing": list(dict.fromkeys(failing))}


def _parse_vitest(text: str) -> dict | None:
    match = re.findall(r"^\s*Tests\s+(\d+ \w+(?: \| \d+ \w+)*)\s+\(\d+\)", text, re.M)
    if not match:
        return None
    known: dict[str, int] = {}
    for number, word in re.findall(r"(\d+) (failed|passed|skipped)", match[-1]):
        known[word] = int(number)
    failing = [m.strip() for m in re.findall(r"^\s*FAIL\s+(.+? > .+)$", text, re.M)]
    return {"framework": "vitest", "counts": _counts(**known),
            "failing": list(dict.fromkeys(failing))}


def _parse_cargo(text: str) -> dict | None:
    results = re.findall(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored",
                         text, re.M)
    if not results:
        return None
    passed = failed = skipped = None
    for p, f, i in results:
        passed, failed, skipped = _add(passed, int(p)), _add(failed, int(f)), _add(skipped, int(i))
    failing = re.findall(r"^---- (\S+) stdout ----", text, re.M)
    return {"framework": "cargo", "failing": list(dict.fromkeys(failing)),
            "counts": _counts(passed=passed, failed=failed, skipped=skipped)}


def _parse_go(text: str) -> dict | None:
    fails = re.findall(r"^\s*--- FAIL: (\S+)", text, re.M)
    passes = re.findall(r"^\s*--- PASS: ", text, re.M)
    skips = re.findall(r"^\s*--- SKIP: ", text, re.M)
    packages = re.search(r"^(?:ok|FAIL)\s+\S+\s+(?:[\d.]+s|\(cached\)|\[)", text, re.M)
    if not (fails or passes or skips or packages):
        return None
    failing = list(dict.fromkeys(fails))
    failing += [f"build failed: {pkg}" for pkg in
                re.findall(r"^FAIL\s+(\S+)\s+\[(?:build|setup) failed\]", text, re.M)]
    return {"framework": "go", "failing": failing,
            "counts": _counts(passed=len(passes) or None, failed=len(fails) or None,
                              skipped=len(skips) or None)}


def _parse_tsc(text: str) -> dict | None:
    lines = re.findall(r"^(.+?)(?:\(\d+,\d+\)|:\d+:\d+)\s*[:-]\s*error TS\d+", text, re.M)
    found = re.findall(r"^Found (\d+) errors?\b", text, re.M)
    if not lines and not (found and "error TS" in text):
        return None
    errors = int(found[-1]) if found else len(lines)
    return {"framework": "tsc", "counts": _counts(errors=errors),
            "failing": list(dict.fromkeys(f.strip() for f in lines))}


def _parse_mypy(text: str) -> dict | None:
    found = re.findall(r"^Found (\d+) errors? in \d+ files? \(checked", text, re.M)
    success = re.search(r"^Success: no issues found", text, re.M)
    if not found and not success:
        return None
    failing = [f"{f}:{n}" for f, n in re.findall(r"^(.+?):(\d+): error:", text, re.M)]
    errors = int(found[-1]) if found else None
    return {"framework": "mypy", "counts": _counts(errors=errors),
            "failing": list(dict.fromkeys(failing))}


def _parse_eslint(text: str) -> dict | None:
    found = re.findall(r"✖ \d+ problems? \((\d+) errors?, \d+ warnings?\)", text)
    if not found:
        return None
    failing, current = [], None
    for line in text.splitlines():
        if line and not line[0].isspace() and not line.startswith("✖"):
            current = line.strip()
        elif current and re.match(r"^\s+\d+:\d+\s+error\s", line):
            failing.append(current)
    return {"framework": "eslint", "counts": _counts(errors=int(found[-1])),
            "failing": list(dict.fromkeys(failing))}


def _parse_ruff(text: str) -> dict | None:
    found = re.findall(r"^Found (\d+) errors?\.", text, re.M)
    if not found and not re.search(r"^All checks passed!", text, re.M):
        return None
    failing = [f"{loc} {code}" for loc, code in
               re.findall(r"^(\S+?:\d+:\d+): ([A-Z]+\d+)\b", text, re.M)]
    failing += re.findall(r"^\s*--> (\S+?:\d+:\d+)", text, re.M)
    errors = int(found[-1]) if found else None
    return {"framework": "ruff", "counts": _counts(errors=errors),
            "failing": list(dict.fromkeys(failing))}


# Tried in this order; the first that recognises the output wins.
PARSERS = (_parse_pytest, _parse_unittest, _parse_jest, _parse_vitest, _parse_cargo,
           _parse_go, _parse_tsc, _parse_mypy, _parse_eslint, _parse_ruff)


def parse_verify_output(output: str) -> dict:
    """{framework, counts: {passed, failed, errors, skipped}, failing: [...]}.

    framework is None and every count None when no parser recognised the
    output. A count the output did not state is None, never 0: "3 failed"
    says nothing about how many were skipped."""
    text = _ANSI.sub("", output)
    for parser in PARSERS:
        parsed = parser(text)
        if parsed is not None:
            return parsed
    return {"framework": None, "counts": _counts(), "failing": []}


def verdict_line(*, passed: bool | None, result, timeout: float, parsed: dict) -> str:
    if getattr(result, "start_unseen", None):
        # Whether the check ran is not known, so there is no verdict.
        return f"NO VERDICT ({status_line(result, timeout)})"
    if result.timed_out:
        head = f"TIMED OUT after {timeout:g}s"
    else:
        head = f"{'PASSED' if passed else 'FAILED'} ({status_line(result, timeout)})"
    if parsed["framework"] is None:
        return head + "; the output was not recognised as a known test or lint tool"
    known = [f"{value} {key}" for key, value in parsed["counts"].items()
             if value is not None]
    counts = ", ".join(known) if known else "no counts found in the output"
    return f"{head}; {parsed['framework']}: {counts}"


async def _verify_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    result, unsaid = await _run_command(ctx, prepared)
    passed = command_succeeded(result)
    _audit_shell(ctx, prepared, result, passed)
    data = _shell_data(ctx, prepared, result)
    if getattr(result, "start_unseen", None):
        # The output may be the login profile's, not the check's: a parser
        # must not read counts out of it (it is still shown).
        parsed = {"framework": None, "counts": _counts(), "failing": []}
    else:
        parsed = parse_verify_output(result.stdout + "\n" + result.stderr)
    failing = parsed["failing"]
    data.update({"passed": passed, "framework": parsed["framework"],
                 "counts": parsed["counts"], "failing": failing[:FAILING_KEPT],
                 "failing_total": len(failing)})
    parts = [verdict_line(passed=passed, result=result,
                          timeout=prepared.extra["timeout"], parsed=parsed)
             + _leftover_note(result, ctx.session["sandbox"])]
    if failing:
        shown = "\n".join(f"- {name}" for name in failing[:FAILING_SHOWN])
        more = (f"\n... and {len(failing) - FAILING_SHOWN} more"
                if len(failing) > FAILING_SHOWN else "")
        parts.append(f"Failing ({len(failing)}):\n{shown}{more}")
    parts.append("Output:\n" + output_body(result))
    if unsaid is not None:
        parts.insert(0, unsaid)         # in front, as in run_shell
    return ToolOutput(text="\n".join(parts), ok=passed, data=data, spillable=True)


TOOLS = [
    Tool("run_shell", RUN_SHELL_DESCRIPTION, RUN_SHELL_PARAMS, _shell_prepare,
         _run_shell_run),
    Tool("verify_workspace", VERIFY_DESCRIPTION, VERIFY_PARAMS, _shell_prepare,
         _verify_run),
]
