"""What a run did, read from its tool results (Phase 185). Pure.

A model's last answer says what it did, and a small model can say it wrongly:
in a trial on 2026-12-24 one reported a changed file and a passed test after
two edits that failed and no command at all, and the session was "completed".
Manifold has the results, so it says what they show beside that answer. (It
does not ask the model about it: DECISIONS.md, Phase 185, has the numbers.)

Only the session's own calls are covered. What a person, another program or an
MCP tool did to the files is not in them.
"""

from __future__ import annotations

import json
import posixpath

from app.agent_capsules import command_ran, last_check, original_turns
from app.harness.context_engine import INBOX_NOTE_KEY

FILES_LISTED = 20
_WRITERS = ("edit_file", "write_file")
_COMMANDS = ("run_shell", "verify_workspace")
# risk.RISKS: commands of these levels do not change sources.
_HARMLESS = ("read_only", "build_test")


def latest_run(turns: list[dict]) -> list[dict]:
    """The turns since the message that asked for the latest work. A message
    sent while the model was at it steers the same work, and a resume goes on
    with it: it begins at the first message or at one after a final answer."""
    start, answered = 0, True
    for i, turn in enumerate(turns):
        meta = turn.get("meta") or {}
        if turn["role"] == "assistant":
            answered = not turn.get("tool_calls")
        elif turn["role"] == "tool":
            answered = False
        elif (turn["role"] == "user" and answered
              and not meta.get("synthetic") and not meta.get(INBOX_NOTE_KEY)):
            start, answered = i, False
    return turns[start:]


def _path(value: object, root: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = posixpath.normpath(value.strip().replace("\\", "/"))
    base = posixpath.normpath(root.replace("\\", "/")) if root else None
    if base and path.startswith(base + "/"):
        path = path[len(base) + 1:]
    return path


def _asked_paths(turns: list[dict], root: str | None) -> dict[str, str]:
    """Call id -> the file it was about: a failed result does not name it."""
    paths = {}
    for turn in turns:
        for call in turn.get("tool_calls") or []:
            args = call.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
            path = _path(args.get("path"), root) if isinstance(args, dict) else None
            if path is not None:
                paths[str(call.get("id"))] = path
    return paths


def what_it_did(turns: list[dict], *, root: str | None = None) -> dict | None:
    """The record of the latest run, or None when nobody has asked for
    anything yet. Lists are in the order in which things happened.

    files_written: by its file tools and merges of its helpers' work.
    failed_edits: files whose last write failed, with nothing after it that
    could have written them. commands_may_have_written: a command ran that is
    not known to leave the files alone, so files_written may lack some.
    refused: calls a person did not allow. unknown: calls whose end nobody
    saw. check: the last verify_workspace, None when there was none; a test
    started with run_shell is one of the commands. text: all of it in words."""
    run = latest_run(original_turns(turns))
    if not any(turn["role"] == "user" for turn in run):
        return None
    asked = _asked_paths(run, root)
    written: dict[str, None] = {}
    failed: dict[str, None] = {}
    commands = commands_failed = refused = unknown = 0
    may_have_written = rolled_back = False
    for turn in run:
        if turn["role"] != "tool":
            continue
        meta = turn.get("meta") or {}
        data = meta.get("data") if isinstance(meta.get("data"), dict) else {}
        name, ok = turn.get("tool_name"), meta.get("ok")
        asked_for = asked.get(str(turn.get("tool_call_id")))
        if meta.get("approval") in ("denied", "expired"):
            refused += 1
            failed.pop(asked_for, None)         # a person decided it
        elif ok is None or (name in _COMMANDS and command_ran(meta) is None):
            unknown += 1
        elif name in _WRITERS:
            path = _path(data.get("path"), root) or asked_for
            if path is None:
                continue
            failed.pop(path, None)
            if not ok:
                failed[path] = None
            elif data.get("changed") is not False:
                written[path] = None
        elif name in _COMMANDS and command_ran(meta):
            commands += 1
            commands_failed += not ok
            if name == "run_shell" and meta.get("risk") not in _HARMLESS:
                may_have_written = True
                failed.clear()
        elif name == "integrate_subagent_diff" and ok:
            for row in data.get("files_changed") or []:
                path = _path(row.get("path") if isinstance(row, dict) else row, None)
                if path is not None:
                    written[path] = None
                    failed.pop(path, None)
        elif name == "git_rollback" and ok:
            rolled_back = True
            failed.clear()
    check = last_check(run)
    record = {
        "files_written": list(written)[:FILES_LISTED],
        "failed_edits": list(failed)[:FILES_LISTED],
        "commands_run": commands,
        "commands_failed": commands_failed,
        "commands_may_have_written": may_have_written,
        "refused": refused,
        "unknown": unknown,
        "check": ({"command": check.command, "passed": check.passed, "note": check.note}
                  if check.command or check.passed is not None or check.note else None),
    }
    if len(written) > FILES_LISTED:
        record["files_written_not_listed"] = len(written) - FILES_LISTED
    if rolled_back:
        record["rolled_back"] = True
    record["text"] = in_words(record)
    return record


def _names(files: list[str], more: int = 0) -> str:
    shown, more = files[:3], more + max(0, len(files) - 3)
    return ", ".join(shown) + (f" and {more} more" if more else "")


def _count(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def in_words(record: dict) -> str:
    """The record as the sentences that people and agents read."""
    files, failed, check = record["files_written"], record["failed_edits"], record["check"]
    said = [f"Wrote {_names(files, record.get('files_written_not_listed', 0))}."
            if files else "Wrote no file."]
    if failed:
        said.append(f"The last edit of {_names(failed)} failed.")
    if record["commands_run"]:
        said.append(f"Ran {_count(record['commands_run'], 'command')}, "
                    f"{record['commands_failed']} failed.")
        if record["commands_may_have_written"]:
            said.append("A command may have written files too.")
    else:
        said.append("Ran no command.")
    if record.get("rolled_back"):
        said.append("Rolled files back.")
    if check is not None:
        name = f"The check ({check['command']})" if check["command"] else "The check"
        if check["passed"] is None:
            said.append(f"{name}: {check['note'] or 'how it ended is unknown'}.")
        else:
            said.append(f"{name} {'passed' if check['passed'] else 'failed'}.")
    if record["refused"]:
        said.append(f"{_count(record['refused'], 'call')} not allowed.")
    if record["unknown"]:
        said.append(f"How {_count(record['unknown'], 'call')} ended is not known.")
    return " ".join(said)
