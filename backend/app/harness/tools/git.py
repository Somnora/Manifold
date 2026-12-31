"""Git tools for harness sessions (Phase 119): git_status, git_diff,
git_rollback. DESIGN 10.2, with 6 (checkpoints), 20.1 (git hardening) and
20.12 (rollback while another session shares the workspace).

They are offered only when the workspace root is a repository's top level
(checkpoints.checkpoint_support): from a subdirectory git reports paths
outside the jail. Every git call goes through checkpoints.py, which runs
the hardened, filter-neutralised plumbing; the model's own `git` in
run_shell is never trusted the same way (a repository's config can make
porcelain git run programs).

A rollback is never cut in half: the runtime runs git_rollback as a task
of its own behind asyncio.shield (runtime._run_held_tool), so an
interrupt or a shutdown waits for it. Its report lists exactly what it
changed, what a failed write may have changed, and what it could not do,
and its headline comes from checkpoints.rollback_outcome, the same truth
table the note to the sharing sessions uses (review round 2: conf2,
conf13, conf15).

What this module must never do:
- touch HEAD, the real index, a branch or the stash (checkpoints.py
  guarantees it; this module adds no git call of its own);
- roll back while another session sharing the workspace is running
  (DESIGN 20.12): its next edit would act on files that changed under it;
- roll back to a checkpoint of another session;
- say "no file was changed" when a write may have touched one.
"""

from __future__ import annotations

import asyncio
import logging

from app.harness.approvals import rollback_preview
from app.harness.context_engine import display_name
from app.harness.checkpoints import (
    CheckpointError,
    RollbackProgress,
    git_diff,
    git_status,
    interrupted_rollback_result,
    rollback_outcome,
    rollback_to,
)
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    approval_for,
    audit_tool,
    changed_paths,
    describe_exception,
    session_checkpoints,
    session_id,
)
from app.harness.workspace import WorkspaceError

logger = logging.getLogger("manifold.harness.tools.git")

LIST_SHOWN = 50   # file names a rollback result lists per group

GIT_STATUS_PARAMS = {"type": "object", "properties": {}, "required": [],
                     "additionalProperties": False}
GIT_STATUS_DESCRIPTION = (
    "Show the working tree status (branch, modified, added, deleted and untracked "
    "files) and this session's checkpoints, which git_rollback can return to.")

GIT_DIFF_PARAMS = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "minLength": 1,
                 "description": "Only this file or folder."},
        "staged": {"type": "boolean", "default": False,
                   "description": "Show staged changes (the index) instead of the "
                                  "working tree."},
        "checkpoint_id": {"type": "string", "minLength": 1,
                          "description": "Compare the current files with this "
                                         "checkpoint instead of HEAD."},
    },
    "required": [],
    "additionalProperties": False,
}
GIT_DIFF_DESCRIPTION = (
    "Show a unified diff of the working tree against HEAD, or against one of this "
    "session's checkpoints. Untracked files appear only in the checkpoint diff; "
    "git_status lists them.")

GIT_ROLLBACK_PARAMS = {
    "type": "object",
    "properties": {
        "checkpoint_id": {"type": "string", "minLength": 1,
                          "description": "A checkpoint id from git_status."},
    },
    "required": ["checkpoint_id"],
    "additionalProperties": False,
}
GIT_ROLLBACK_DESCRIPTION = (
    "Put every file back the way it was at a checkpoint of this session. The "
    "current state is saved first, and files git ignores are never deleted.")


def _checkpoint(ctx: ToolContext, checkpoint_id: str) -> dict:
    """This session's checkpoint row, or ToolProblem. A fork's copies of its
    parent's checkpoints carry the fork's own session id, so they count."""
    row = ctx.store.db.get_harness_checkpoint(checkpoint_id) if ctx.store else None
    if row is None or row["session_id"] != session_id(ctx):
        raise ToolProblem(f"there is no checkpoint {checkpoint_id!r} in this session; "
                          f"git_status lists them")
    return row


def _checkpoint_line(row: dict) -> str:
    # The stored names are ALREADY in display form: every checkpoint row is
    # written through runtime._listed_names (a fork copies them as they
    # are). display_name again would quote a quoted name a second time, so
    # `"a\nb"` would look like a file really named with quotes (review
    # round 8, conf1). They are joined as stored, exactly as
    # data.checkpoints[].files_changed shows them.
    paths = changed_paths(row)
    files = ", ".join(paths[:10]) + (f", ... ({len(paths)} files)" if len(paths) > 10 else "")
    kind = "" if row["kind"] == "auto" else f" ({row['kind'].replace('_', ' ')})"
    changed = f": {files}" if paths else ": no file changes recorded"
    return f"{row['id']} step {row['step_index']}{kind}{changed}"


def _refuse_without_checkpoints(ctx: ToolContext, tool: str) -> None:
    """The git tools work only while checkpoints do: the registry is frozen
    when the session is created, but whether the root is still the top of
    the repository the session pinned is checked at every run start
    (checkpoint_support). When it is not (the root's .git was changed or
    replaced, say), these tools must not run git there (review round 4,
    conf4: a frozen git_diff kept reading a folder outside the root)."""
    if not ctx.checkpoints_available:
        raise ToolProblem(f"{tool} is not available in this run: "
                          f"{ctx.checkpoints_reason or 'checkpoints are not available'}")


async def _read_prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    _refuse_without_checkpoints(ctx, call.name)       # git_status, git_diff
    return Prepared(call=call, approval_class=approval_for(ctx, call.name),
                    parallel_safe=True)


# -- git_status ------------------------------------------------------------------------


async def _status_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    _refuse_without_checkpoints(ctx, "git_status")
    status = await git_status(ctx.adapter)
    rows = session_checkpoints(ctx)
    text = status["text"] or "(no branch information)"
    if not status["entries"]:
        text += "\nnothing to commit, working tree clean"
    if rows:
        text += "\n\nCheckpoints of this session (oldest first):\n" + "\n".join(
            _checkpoint_line(row) for row in rows)
    else:
        text += "\n\nNo checkpoints in this session yet."
    data = {"branch": status["branch"],
            "entries": [{**e, "path": display_name(e["path"])} for e in status["entries"]],
            "checkpoints": [{"id": r["id"], "step_index": r["step_index"],
                             "kind": r["kind"], "files_changed": r.get("files_changed")}
                            for r in rows]}
    return ToolOutput(text=text, ok=True, data=data, spillable=True)


# -- git_diff ----------------------------------------------------------------------------


async def _diff_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    _refuse_without_checkpoints(ctx, "git_diff")
    args = prepared.call.arguments
    staged = args.get("staged", False)
    checkpoint_id = args.get("checkpoint_id")
    commit = None
    if checkpoint_id:
        if staged:
            raise ToolProblem("staged and checkpoint_id cannot be combined: a checkpoint "
                              "diff compares the files themselves")
        commit = _checkpoint(ctx, checkpoint_id)["commit_sha"]
    result = await git_diff(ctx.adapter, path=args.get("path"), staged=staged,
                            commit=commit,
                            max_file_bytes=ctx.settings.checkpoint_max_file_bytes)
    if result.timed_out or result.exit_code not in (0, 1):
        detail = result.stderr.strip()[-500:] or f"exit {result.exit_code}"
        raise ToolProblem(f"git diff failed: {detail}")
    data = {"path": args.get("path"), "staged": staged, "checkpoint_id": checkpoint_id,
            "bytes": len(result.stdout_bytes), "truncated": result.truncated}
    if not result.stdout.strip():
        against = f"checkpoint {checkpoint_id}" if checkpoint_id else (
            "HEAD (staged)" if staged else "HEAD")
        return ToolOutput(text=f"No differences against {against}.", ok=True,
                          data=data, spillable=True)
    return ToolOutput(text=result.stdout.rstrip("\n"), ok=True, data=data,
                      spillable=True)


# -- git_rollback --------------------------------------------------------------------------


def _refuse_if_blocked(ctx: ToolContext) -> None:
    reason = ctx.rollback_blocked()
    if reason:
        raise ToolProblem(f"rollback refused: {reason}")


async def _rollback_prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    # No _refuse_without_checkpoints here: the rollback's own safety
    # checkpoint runs through the same pinned, checked git, and when it
    # fails the rollback is refused, audited, with "no file was changed".
    row = _checkpoint(ctx, call.arguments["checkpoint_id"])
    _refuse_if_blocked(ctx)
    cls = approval_for(ctx, "git_rollback")
    preview = (rollback_preview(checkpoint_id=row["id"], step_index=row["step_index"],
                                git_ref=row["git_ref"]) if cls else None)
    return Prepared(call=call, approval_class=cls, preview=preview, mutating=True)


def _listing(title: str, items: list[str]) -> str | None:
    if not items:
        return None
    shown = ", ".join(display_name(item) for item in items[:LIST_SHOWN])
    more = f", ... ({len(items)} in all)" if len(items) > LIST_SHOWN else ""
    return f"{title} ({len(items)}): {shown}{more}"


def _rollback_headline(row: dict, result: dict) -> str:
    """The first line of git_rollback's text, chosen from what actually
    happened (review round 1, conf19: it used to say "Rolled the workspace
    back" and "No file needed changing" even when every differing file was
    refused). checkpoints.rollback_outcome decides; the runtime's note to
    the sharers uses the same function, so the two never disagree."""
    where = f"checkpoint {row['id']} (step {row['step_index']})"
    outcome = rollback_outcome(result)
    incomplete = bool(result.get("incomplete"))
    if outcome == "done":
        return f"Rolled the workspace back to {where}."
    if outcome == "partial":
        if incomplete:
            return f"Partly rolled back to {where}: it stopped part way."
        if not (result["restored_files"] or result["removed_files"]):
            return (f"Partly rolled back to {where}: a write failed part way, so some "
                    f"files may have been changed and were not put back.")
        return f"Partly rolled back to {where}: some files were not put back."
    if outcome == "unknown":
        # It had started writing when the workspace failed: the lists are
        # what is KNOWN to have changed, so "no file was changed" can never
        # be claimed here.
        return (f"The rollback to {where} stopped part way after it had started "
                f"changing files; the problems below say what is known.")
    if incomplete:
        return f"Did not roll back to {where}: it stopped before changing any file."
    return f"Did not roll back to {where}: no file was changed."


def _rollback_text(row: dict, result: dict) -> str:
    """git_rollback's whole report: the headline, then exactly the files it
    changed (or may have changed), the problems and the safety ref."""
    lines = [_rollback_headline(row, result)]
    for title, items in (("Restored", result["restored_files"]),
                         ("Removed", result["removed_files"]),
                         ("May have been changed", result.get("uncertain_files") or []),
                         ("Kept because git ignores them", result["kept_ignored"]),
                         ("Skipped inside nested repositories", result["skipped_nested"]),
                         ("Left alone inside git directories",
                          result.get("skipped_git_dirs") or [])):
        listed = _listing(title, items)
        if listed:
            lines.append(listed)
    if not (result["restored_files"] or result["removed_files"] or result["errors"]):
        lines.append("No file needed changing.")
    if result["errors"]:
        lines.append(f"Problems ({len(result['errors'])}):")
        lines += [f"- {display_name(e.get('path')) or '(general)'}: {e['error']}"
                  for e in result["errors"][:LIST_SHOWN]]
    safety = result.get("safety_checkpoint")
    if safety:
        lines.append(f"The state before this rollback was saved as {safety['git_ref']} "
                     f"(commit {safety['commit_sha'][:12]}).")
    return "\n".join(lines)


def _audit_counts(row: dict, result: dict) -> dict:
    return {"checkpoint_id": row["id"], "restored": len(result["restored_files"]),
            "removed": len(result["removed_files"]),
            "uncertain": len(result.get("uncertain_files") or []),
            "errors": len(result["errors"]),
            "incomplete": bool(result.get("incomplete"))}


def _after_rollback(ctx: ToolContext, row: dict, result: dict) -> None:
    """Record the safety checkpoint, tell the sharers, publish the event."""
    try:
        ctx.after_rollback(row, result)
    except Exception:
        # The files are already back; a failed inbox note must not turn a
        # done rollback into a reported failure.
        logger.exception("harness after_rollback failed for %s", row["id"])


async def _rollback_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    row = _checkpoint(ctx, prepared.call.arguments["checkpoint_id"])
    _refuse_if_blocked(ctx)
    step = prepared.call.step_index
    progress = RollbackProgress(
        on_saved=ctx.rollback_saved and (lambda safety: ctx.rollback_saved(row, step, safety)))
    try:
        result = await rollback_to(ctx.adapter, row["commit_sha"], session_id(ctx), step,
                                   max_file_bytes=ctx.settings.checkpoint_max_file_bytes,
                                   progress=progress)
    except asyncio.CancelledError:
        # The runtime runs this tool behind a shield, so only an event loop
        # tearing down gets here. Whatever it did so far is still recorded:
        # the safety checkpoint (how the rollback is undone), the note to
        # the sharers, the audit row, and a result listing the changes.
        partial = interrupted_rollback_result(progress)
        detail = ({"checkpoint_id": row["id"], "interrupted": True} if partial is None
                  else {**_audit_counts(row, partial), "interrupted": True})
        if partial is not None:
            _after_rollback(ctx, row, partial)
            prepared.extra["interrupted_text"] = (
                "The session was interrupted while git_rollback was running, and the "
                "rollback stopped part way.\n" + _rollback_text(row, partial))
        audit_tool(ctx, "harness_rollback", tool="git_rollback", ok=None,
                   detail=detail, local_safe={"checkpoint_id": row["id"]})
        raise
    except (WorkspaceError, OSError) as exc:
        # rollback_to raises only BEFORE its safety checkpoint exists (after
        # it, a failure comes back as an incomplete result), so no file was
        # changed. WorkspaceError covers CheckpointError and a dropped link
        # (WorkspaceUnavailable), which used to escape unaudited.
        audit_tool(ctx, "harness_rollback", tool="git_rollback", ok=False,
                   detail={"checkpoint_id": row["id"], "error": str(exc)[:300]},
                   local_safe={"checkpoint_id": row["id"]})
        if isinstance(exc, CheckpointError) and "nothing was changed" in str(exc):
            raise ToolProblem(str(exc)) from exc
        raise ToolProblem(f"rollback failed and no file was changed: "
                          f"{describe_exception(exc)}") from exc
    _after_rollback(ctx, row, result)
    safety = result["safety_checkpoint"]
    audit_tool(ctx, "harness_rollback", tool="git_rollback", ok=result["ok"], detail={
        **_audit_counts(row, result), "outcome": rollback_outcome(result),
        "safety_ref": safety["git_ref"]}, local_safe={"checkpoint_id": row["id"]})
    def listed(names) -> list:
        # File names as they are listed (display_name): exact, and storable.
        return [display_name(name) for name in names or []]

    data = {"checkpoint_id": row["id"], "outcome": rollback_outcome(result),
            "restored_files": listed(result["restored_files"]),
            "removed_files": listed(result["removed_files"]),
            "uncertain_files": listed(result["uncertain_files"]),
            "kept_ignored": listed(result["kept_ignored"]),
            "skipped_nested": listed(result["skipped_nested"]),
            "skipped_git_dirs": listed(result.get("skipped_git_dirs")),
            "errors": [{**e, "path": display_name(e.get("path"))} for e in result["errors"]],
            "incomplete": bool(result.get("incomplete")),
            "safety_ref": safety["git_ref"], "safety_commit": safety["commit_sha"]}
    return ToolOutput(text=_rollback_text(row, result), ok=result["ok"], data=data,
                      spillable=True)


TOOLS = [
    Tool("git_status", GIT_STATUS_DESCRIPTION, GIT_STATUS_PARAMS, _read_prepare,
         _status_run),
    Tool("git_diff", GIT_DIFF_DESCRIPTION, GIT_DIFF_PARAMS, _read_prepare, _diff_run),
    Tool("git_rollback", GIT_ROLLBACK_DESCRIPTION, GIT_ROLLBACK_PARAMS, _rollback_prepare,
         _rollback_run),
]
