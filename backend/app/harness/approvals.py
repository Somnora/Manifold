"""Approval policy and the approval gate for the agent harness (Phase 119).

Two halves, kept apart on purpose:

- `required_class()` is a PURE decision: given the facts about one tool
  call (which tool, its shell risk or manifold op, the sandbox, the gated
  classes, checkpoint coverage, MCP auto-approval) it names the approval
  class the call needs, or None. No I/O, so the whole policy is one table
  that tests can walk exhaustively (DESIGN sections 8.2 and 20.5).
- `ApprovalGate` asks a human through Manifold's EXISTING approvals table
  (the same rows, routes and dashboard panel Autopilot and autowake use),
  waits for the decision, and expires the card when nobody answers or the
  session is interrupted (DESIGN section 8.3).

The preview builders produce the exact payloads a human sees on the card,
and the outcome texts are what the model reads when it was refused.

What this module must never do:
- run, or let run, the action it is asked about. The gate answers
  "approved", "denied" or "expired"; only "approved" means go, and every
  other outcome (including an error or a cancel) leaves the action unrun.
- let configuration remove a floor. A non-read-only command on the host
  sandbox (owner decision 1) and an MCP tool its server does not
  auto-approve (owner decision 4) always ask, whatever gated_classes says.
  The one thing that stops a shell command asking again is not
  configuration: the person who approved its card chose "allow for this
  session" for that exact command (Phase 126, session_allow_offered).
- leave a card pending after the gate stops waiting for it. A pending card
  nobody is waiting on lies to the human looking at it.
- put a command, path, diff or argument into the notification or the audit
  detail. Both are readable by viewers, and a local session's details are
  admin-only (DESIGN 20.6). Those details go only into the approval row and
  the session's events, which the routes filter by role.
- invent a preview field. A value the caller does not know is absent.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

from app.auth import role_allows
from app.config import HARNESS_APPROVAL_CLASSES
from app.harness.context_engine import display_name, shown_value

logger = logging.getLogger("manifold.harness.approvals")

# The vocabulary. Defined in config.py (see the comment there on why) and
# re-exported here, its natural home.
APPROVAL_CLASSES: tuple[str, ...] = HARNESS_APPROVAL_CLASSES

# Shell risk levels, least to most severe. Must match app/harness/risk.py's
# RISKS; repeated here so this pure policy does not depend on the classifier
# module to be importable.
RISK_LEVELS: tuple[str, ...] = (
    "read_only", "build_test", "mutating", "network", "destructive")

# Where a session's commands run. "none" is the no-workspace session, which
# is never offered a file, shell or git tool.
SANDBOXES: tuple[str, ...] = ("host", "docker", "remote", "none")

READ_TOOLS = frozenset(
    {"read_file", "glob_files", "grep_search", "git_status", "git_diff"})
WRITE_TOOLS = frozenset({"edit_file", "write_file"})
SHELL_TOOLS = frozenset({"run_shell", "verify_workspace"})

# manifold_ops: the ops that can start billing, and everything else.
# terminate_instance is deliberately NOT gated (DESIGN 20.5): termination
# always rescues files first, the harness may never force it, and an
# unanswered approval would keep a GPU billing (the ApprovalPrefs reasoning).
SPEND_OPS = frozenset({"launch_gpu", "run_job"})
UNGATED_OPS = frozenset({
    "list_instances", "list_instance_types", "list_files", "get_launch_status",
    "terminate_instance", "cancel_launch", "list_templates", "get_job_status",
    "get_job_logs", "get_job_results", "cancel_job", "sync_outputs", "spend_summary",
    "list_models"})

MCP_PREFIX = "mcp__"

# Each class in the words of the bell.
_ASKS_TO = {
    "gpu_spend": "use something that costs money",
    "shell_mutating": "run a command",
    "shell_destructive": "run a command that may destroy something",
    "external_mcp_write": "use a tool of an MCP server",
    "file_write": "change files",
}

# How often the gate re-reads the approval row. Same cadence as Autopilot.
APPROVAL_POLL_SECONDS = 0.5
# The most of a unified diff an approval card carries.
DIFF_PREVIEW_MAX_BYTES = 8192
# The most file names a shell card lists; the rest are counted (round 7:
# a card's size is capped, whatever the workspace holds).
CARD_FILES_MAX = 200

# The hint fields an MCP server may report about a tool. Shown on the card
# as the server reported them; never used to decide anything.
MCP_HINT_KEYS = ("readOnlyHint", "destructiveHint", "openWorldHint")


# -- the pure decision -------------------------------------------------------

def is_mcp_tool(tool_name: str) -> bool:
    """True for a namespaced external tool, `mcp__<server>__<tool>`.

    Server names cannot contain an underscore (mcp_client validates them),
    so the first `__` after the prefix always ends the server name."""
    if not tool_name.startswith(MCP_PREFIX):
        return False
    server, sep, tool = tool_name[len(MCP_PREFIX):].partition("__")
    return bool(server and sep and tool)


def _check_gated(gated: Iterable[str]) -> None:
    unknown = [g for g in gated if g not in APPROVAL_CLASSES]
    if unknown:
        raise ValueError(
            f"unknown approval class(es) in gated: {', '.join(map(str, unknown))}")


def _shell_class(risk_level: str | None, sandbox: str,
                 gated: frozenset) -> str | None:
    if sandbox not in ("host", "docker", "remote"):
        raise ValueError(
            f"shell tools need a workspace; sandbox {sandbox!r} has none")
    if risk_level not in RISK_LEVELS:
        raise ValueError(
            f"a shell call needs a risk level, one of {', '.join(RISK_LEVELS)};"
            f" got {risk_level!r}")
    if risk_level == "read_only":
        return None
    severity = ("shell_destructive" if risk_level == "destructive"
                else "shell_mutating")
    if sandbox == "host":
        # Owner decision 1, a floor: on the host nothing isolates the
        # command, so anything not plainly read-only asks, gated or not.
        return severity
    if sandbox == "docker" and risk_level == "build_test":
        # Build and test run free only here: a container that sees just
        # the workspace and has no network. On "remote" they do not: a GPU
        # box has the network and the persistent filesystems, so a test
        # run there can do as much damage as any command (DESIGN 20.5).
        return None
    return severity if severity in gated else None


def required_class(tool_name: str, *, op: str | None = None,
                   risk_level: str | None = None, sandbox: str,
                   gated: frozenset, checkpoints_available: bool,
                   path_covered: bool | None = None,
                   mcp_auto_approved: bool | None = None) -> str | None:
    """The approval class one tool call needs, or None to run it at once.

    - tool_name: the registry name (`run_shell`, `mcp__github__create_issue`).
    - op: the manifold_ops `op` argument (only for manifold_ops).
    - risk_level: risk.classify(command).level, AFTER the run_shell tool's
      operand jail has had its say (only for run_shell/verify_workspace).
    - sandbox: the session's sandbox, one of SANDBOXES.
    - gated: the session's gated classes (effective_gated()).
    - checkpoints_available: whether this session can checkpoint at all.
    - path_covered: whether checkpoints cover THIS path (edit_file and
      write_file). None means "could not tell", and is treated as not
      covered: a write nobody can promise to undo asks first.
    - mcp_auto_approved: whether the tool is in its server's auto_approve.
      None (unknown) is treated as not listed.

    Raises ValueError for a tool, op, sandbox, risk level or class name it
    does not know: a policy that guessed would be a policy that leaks.
    """
    if sandbox not in SANDBOXES:
        raise ValueError(f"unknown sandbox {sandbox!r}")
    gated = frozenset(gated)
    _check_gated(gated)

    if tool_name in READ_TOOLS:
        return None
    if tool_name in WRITE_TOOLS:
        if ("file_write" in gated or not checkpoints_available
                or path_covered is not True):
            return "file_write"
        return None
    if tool_name in ("git_rollback", "integrate_subagent_diff"):
        # A rollback, and a merge of a helper's work, save the current state
        # in a safety checkpoint before they change anything, so each is
        # itself undoable: gated only on request.
        return "file_write" if "file_write" in gated else None
    if tool_name in SHELL_TOOLS:
        return _shell_class(risk_level, sandbox, gated)
    if tool_name == "manifold_ops":
        if op in SPEND_OPS:
            return "gpu_spend" if "gpu_spend" in gated else None
        if op in UNGATED_OPS:
            return None
        raise ValueError(f"unknown manifold_ops op {op!r}")
    if is_mcp_tool(tool_name):
        # Owner decision 4, a floor: an external tool asks unless the admin
        # listed it under its server's auto_approve. The server's own
        # readOnlyHint is never trusted to waive this.
        return None if mcp_auto_approved is True else "external_mcp_write"
    raise ValueError(f"unknown tool {tool_name!r}")


def effective_gated(config_classes: Iterable[str],
                    requested_additions: Iterable[str] | None = ()) -> frozenset:
    """The classes a new session gates: the config's, plus any the request
    adds. A request can only ADD a gate (the autowake precedent), never
    remove one, so there is no way to express removal here at all.

    Raises ValueError naming every unknown class in the request (the route
    turns it into a 422). Unknown names in the config cannot occur (the
    config loader drops them with a warning) and are ignored here."""
    additions = list(requested_additions or ())
    unknown: list[str] = []
    for name in additions:
        if name not in APPROVAL_CLASSES and name not in unknown:
            unknown.append(name)
    if unknown:
        raise ValueError(
            f"unknown approval class(es): {', '.join(map(str, unknown))}. "
            f"Known: {', '.join(APPROVAL_CLASSES)}")
    base = frozenset(c for c in config_classes if c in APPROVAL_CLASSES)
    return base | frozenset(additions)


def ordered_classes(gated: Iterable[str]) -> list[str]:
    """Gated classes as a list in APPROVAL_CLASSES order, so the stored
    gated_classes_json is the same for the same set."""
    gated = set(gated)
    return [c for c in APPROVAL_CLASSES if c in gated]


# -- allow for this session (Phase 126) ---------------------------------------
# A person approving a shell card may also say "and do not ask me again for
# this exact command in this session". The rule is these three pure
# functions; the rows live in harness_command_allows (db.py), the runtime
# writes one when a card is approved that way and reads them before a shell
# call would ask. DECISIONS.md "2026-12-21 - Phase 126".

# The shell risk levels an allow may cover. A command classified `network` or
# `destructive` is left out on purpose: it asks every time, in every sandbox,
# whatever was approved before. (The classifier is best effort there, as it
# is for gated_classes: `x=rm; $x -rf /` is only seen as mutating. What the
# person allows is the exact text the card showed them.)
#
# An allow fixes the command's TEXT, not what it does: `pytest -q` runs what
# the project's files say, and the agent edits those files. Every surface
# that offers it says so beside the choice.
SESSION_ALLOW_RISKS: tuple[str, ...] = ("build_test", "mutating")


def session_allow_key(preview: Mapping | None) -> tuple[str, str, str] | None:
    """(command, cwd, sandbox) of a shell preview: the three facts an allow
    is compared on. None when the preview does not state all three as
    non-empty text."""
    if not isinstance(preview, Mapping):
        return None
    command, cwd, sandbox = (preview.get("command"), preview.get("cwd"),
                             preview.get("sandbox"))
    for part in (command, cwd, sandbox):
        if not isinstance(part, str) or not part:
            return None
    return command, cwd, sandbox


def session_allow_offered(tool: str, approval_class: str | None,
                          preview: Mapping | None) -> bool:
    """Whether the card for this call may offer "allow for this session".

    Only a shell call (run_shell, verify_workspace) of class shell_mutating
    whose risk is build_test or mutating and whose preview names the
    command, folder and sandbox. Everything else is decided one call at a
    time, always: a destructive or network command, a file write, GPU
    spend, an MCP tool, a rollback."""
    if tool not in SHELL_TOOLS or approval_class != "shell_mutating":
        return False
    if session_allow_key(preview) is None:
        return False
    return preview.get("risk") in SESSION_ALLOW_RISKS


def matching_session_allow(allows: Iterable[Mapping], tool: str,
                           approval_class: str | None,
                           preview: Mapping | None) -> Mapping | None:
    """The allow that covers this call, or None (the call asks).

    The command is compared as text, exactly: no pattern, no prefix, no
    tidying of spaces. A call that could not be OFFERED an allow is never
    covered by one, so no row lets through a command classified network or
    destructive."""
    if not session_allow_offered(tool, approval_class, preview):
        return None
    key = session_allow_key(preview)
    for allow in allows:
        if (allow.get("command"), allow.get("cwd"), allow.get("sandbox")) == key:
            return allow
    return None


# -- preview payloads (what the human sees on the card) ----------------------

# What the classifier found, for the person who decides. A command that it does
# not know counts as "mutating", so that one is no statement about what it does.
_RISK_IN_WORDS = {
    "read_only": "It only reads",
    "build_test": "It builds or tests",
    "mutating": "It may change files or settings",
    "network": "It uses the network",
    "destructive": "It may destroy something for good",
}


def _shell_note(sandbox: str, risk: str, reasons: Sequence[str]) -> str:
    if sandbox == "host":
        where = ("Runs directly on the computer that Manifold runs on (no sandbox), "
                 "with your user's rights and network access.")
    elif sandbox == "docker":
        where = ("Runs in a Docker container that sees only the workspace "
                 "folder and has no network.")
        if risk == "network":
            where += (" This command looks like it needs the network, so it "
                      "will most likely fail there.")
    elif sandbox == "remote":
        where = ("Runs on the GPU instance over SSH, in the workspace folder, "
                 "with the instance's network access.")
    else:
        raise ValueError(f"shell tools need a workspace; sandbox {sandbox!r} "
                         "has none")
    why = f" {_RISK_IN_WORDS[risk]}"
    why += (": " + "; ".join(reasons) + ".") if reasons else "."
    return where + why


def shell_preview(*, command: str, cwd: str, sandbox: str, risk: str,
                  reasons: Sequence[str] = (),
                  files_changed_by_session: Sequence[str] | None = None
                  ) -> dict:
    """The card for run_shell / verify_workspace (DESIGN 8.3).

    `network: "none"` appears only for docker, the one sandbox where it is
    true. `files_changed_by_session` appears only on the host (where the
    floor is what asks) and only when the caller knows it; None = absent.
    It is the files that differ from the session's first checkpoint, so
    it can include edits someone else made to the folder meanwhile, and
    it leaves out gitignored files and files too big to checkpoint. At
    most CARD_FILES_MAX names are listed; `files_changed_by_session_not_listed`
    then says how many more there are (one command can create 100,000
    files, and every later card would carry all their names).
    The classifier's reasons go into `note`, so the human sees WHY a
    command was judged the way it was."""
    preview: dict[str, Any] = {
        "command": command, "cwd": cwd, "sandbox": sandbox, "risk": risk}
    if sandbox == "docker":
        preview["network"] = "none"
    if sandbox == "host" and files_changed_by_session is not None:
        # Git's names, each as git lists an unusual one, so two different
        # files never look the same on the card (review round 5, conf14).
        preview["files_changed_by_session"] = [
            display_name(name) for name in files_changed_by_session[:CARD_FILES_MAX]]
        if len(files_changed_by_session) > CARD_FILES_MAX:
            preview["files_changed_by_session_not_listed"] = (
                len(files_changed_by_session) - CARD_FILES_MAX)
    preview["note"] = _shell_note(sandbox, risk, reasons)
    return preview


def _diff_lines(text: str) -> list[str]:
    """`text` cut into lines at "\\n" only, each keeping its "\\n", as git
    cuts a file. str.splitlines() also cuts at U+2028, a form feed or a
    lone CR, which are ordinary characters inside a line of a file: the
    diff then showed half lines and claimed "No newline at end of file" in
    the middle of one (review round 6, the round-5 class B)."""
    pieces = text.split("\n")
    lines = [piece + "\n" for piece in pieces[:-1]]
    if pieces[-1]:
        lines.append(pieces[-1])        # the last line, with no newline after it
    return lines


# difflib's line matching can take time that grows with the square of the
# line count: 500 KB of short, often repeated lines took 15 s (review round
# 6). Up to this many lines (both sides together) the diff is difflib's, as
# it always was; above it, a diff built in one linear pass (file_diff).
DIFF_MATCH_MAX_LINES = 20_000
DIFF_CONTEXT_LINES = 3

# A diff line that ends within the diff's first DIFF_SURE_BYTES bytes and
# DIFF_SURE_LINES lines is on every cut card (8 KB less the cut marker)
# and every cut result (tools/files.py: 200 lines, 64 KB). Half of the
# smallest budget, so the marker's size never matters; a test checks it.
DIFF_SURE_BYTES = DIFF_PREVIEW_MAX_BYTES // 2
DIFF_SURE_LINES = 100
# How much of a line a note quotes (_quote).
NOTE_QUOTE_CHARS = 200


class FileDiff(NamedTuple):
    """A unified diff, and the sentences a card shows before it: that the
    diff may not be the smallest one, and the start of a new line a cut may
    not show (file_diff). None when there is nothing to say, as for every
    difflib diff."""

    text: str
    note: str | None


def _hunk_range(start: int, stop: int) -> str:
    """A hunk header's range for lines [start, stop) (0-based), as difflib
    and git write it: "first,count", "first" alone for one line, and
    "first-1,0" for none."""
    count = stop - start
    if count == 1:
        return f"{start + 1}"
    if count == 0:
        return f"{start},0"
    return f"{start + 1},{count}"


def _line_span(start: int, stop: int) -> str:
    """Lines [start, stop) (0-based) in words: "line 6" or "lines 6-9"."""
    if stop - start == 1:
        return f"line {start + 1}"
    return f"lines {start + 1}-{stop}"


def _marked(mark: str, lines: list[str]) -> str:
    """`lines` as diff lines starting with `mark`, in one string. Only a
    file's last line can lack its newline; it gets git's marker."""
    if not lines:
        return ""
    text = mark + mark.join(lines)
    if not text.endswith("\n"):
        text += "\n\\ No newline at end of file\n"
    return text


def _trimmed(old: list[str], new: list[str],
             block: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """A change block (old[i1:i2] became new[j1:j2]) without the lines its
    two sides share at its start and at its end."""
    i1, i2, j1, j2 = block
    while i1 < i2 and j1 < j2 and old[i1] == new[j1]:
        i1, j1 = i1 + 1, j1 + 1
    while i1 < i2 and j1 < j2 and old[i2 - 1] == new[j2 - 1]:
        i2, j2 = i2 - 1, j2 - 1
    return i1, i2, j1, j2


def _paired(old: list[str], new: list[str]) -> list[str]:
    """Removed and added lines in turn: old[0], new[0], old[1], new[1], ...;
    the longer side's leftover lines follow. A patch reads the old side
    from the ' ' and '-' lines and the new side from the ' ' and '+' lines,
    so this order is as exact as all-removed-then-all-added.

    A last line without its newline is held back and written at the very
    end, the old one before the new one, as git writes them: its "No
    newline at end of file" marker must end its side, and BSD patch
    rejects a marker with more removed lines after it (review round 9)."""
    old_last = old[-1:] if old and not old[-1].endswith("\n") else []
    new_last = new[-1:] if new and not new[-1].endswith("\n") else []
    old = old[:len(old) - len(old_last)]
    new = new[:len(new) - len(new_last)]
    pairs = [_marked("-", old[k:k + 1]) + _marked("+", new[k:k + 1])
             for k in range(max(len(old), len(new)))]
    return pairs + [_marked("-", old_last) + _marked("+", new_last)]


def _quote(line: str) -> str:
    """The start of one file line, for a note: its first NOTE_QUOTE_CHARS
    characters as Python writes a string (repr), so a quote mark, a line
    break or a control character in it is escaped and the line cannot pass
    for part of the sentence around it."""
    body = line[:-1] if line.endswith("\n") else line
    shown = repr(body[:NOTE_QUOTE_CHARS])
    if len(body) > NOTE_QUOTE_CHARS:
        shown += f" (the first {NOTE_QUOTE_CHARS} of its {len(body):,} characters)"
    return shown


def _line_end(diff: str, at: int) -> int:
    """Where the diff line holding diff[at] ends, its newline included."""
    return diff.find("\n", at) + 1


def _near_start(diff: str, end: int) -> bool:
    """True when diff[:end] is within the diff's first DIFF_SURE_BYTES
    bytes and DIFF_SURE_LINES lines, so every cut card and result shows
    it."""
    if end > DIFF_SURE_BYTES:           # every character is at least one byte
        return False
    head = diff[:end]
    return (len(head.encode("utf-8", "surrogatepass")) <= DIFF_SURE_BYTES
            and head.count("\n") <= DIFF_SURE_LINES)


def _far_new_lines(diff: str, new: list[str], j1: int, j2: int) -> str | None:
    """The note for a paired diff (one change: new[j1:j2] replaces old
    lines) whose new text a cut card or result may not show from its start
    (review round 10). None when it does.

    Two lines can be past the cut although they belong at the start:
    - the first line the diff adds, behind a long line before it, or
      itself long (a cut never shows half a line);
    - the file's last line when it has no newline. git and patch accept it
      in one place only: last in the diff, after every removed line (its
      "No newline at end of file" marker must end the diff, round 9). When
      it is the only new line, or a short new text replaces many lines, no
      other place can show it.
    Each is quoted (its start, _quote) when its diff line does not end near
    the diff's start (_near_start)."""
    if j1 == j2:
        return None                     # the change adds no line
    far = f"more than {DIFF_SURE_BYTES // 1024} KB or {DIFF_SURE_LINES} lines into the diff"
    sentences = []
    held = not new[j2 - 1].endswith("\n")
    # The first added line is the first "+" line after the hunk header: every
    # "\n" in a diff ends a line, so "\n+" starts an added line.
    first = diff.find("\n+", diff.find("\n@@")) + 1
    if not _near_start(diff, _line_end(diff, first)) and not (held and j2 - j1 == 1):
        sentences.append(f"New line {j1 + 1}, the first line the diff adds, ends {far}, "
                         f"where a cut card or result may not show it: "
                         f"{_quote(new[j1])}.")
    if held and not _near_start(diff, _line_end(diff, diff.rfind("\n+") + 1)):
        sentences.append(f"New line {j2}, the file's last, has no newline at its end, "
                         f"so the diff can only show it after every removed line; it "
                         f"ends {far}, where a cut card or result may not show it: "
                         f"{_quote(new[j2 - 1])}.")
    return " ".join(sentences) or None


def _hunks(old: list[str], new: list[str], blocks: list[tuple[int, int, int, int]],
           fromfile: str, tofile: str, context: int = DIFF_CONTEXT_LINES,
           paired: bool = False) -> list[str]:
    """The unified diff of `blocks`, in pieces of text.

    `blocks` are (i1, i2, j1, j2), in order and apart: old[i1:i2] became
    new[j1:j2], and every line outside the blocks is the same on both
    sides (the caller has checked that). Hunks are grouped as difflib
    groups them: two blocks share a hunk when at most 2 * context
    unchanged lines lie between them. A block shows its old lines removed,
    then its new lines added, as difflib shows a replacement; with
    `paired`, its old and new lines in turn (_paired)."""
    out: list[str] = []
    group: list[tuple[int, int, int, int]] = []

    def flush() -> None:
        first, last = group[0], group[-1]
        lo = max(0, first[0] - context)
        hi = min(len(old), last[1] + context)
        new_lo = first[2] - (first[0] - lo)
        new_hi = last[3] + (hi - last[1])
        out.append(f"@@ -{_hunk_range(lo, hi)} +{_hunk_range(new_lo, new_hi)} @@\n")
        at = lo
        for i1, i2, j1, j2 in group:
            out.append(_marked(" ", old[at:i1]))
            if paired:
                out.extend(_paired(old[i1:i2], new[j1:j2]))
            else:
                out.append(_marked("-", old[i1:i2]))
                out.append(_marked("+", new[j1:j2]))
            at = i2
        out.append(_marked(" ", old[at:hi]))

    for block in blocks:
        if group and block[0] - group[-1][1] > 2 * context:
            flush()
            group = []
        group.append(block)
    if group:
        flush()
        out[:0] = [f"--- {fromfile}\n", f"+++ {tofile}\n"]
    return out


class _Inexact(Exception):
    """A replacement diff did not check out (see _replacement_blocks)."""


def _replacement_blocks(old_text: str, new_text: str, old: list[str], new: list[str],
                        needle: str, replacement: str, count: int
                        ) -> tuple[list[tuple[int, int, int, int]], bool] | None:
    """(blocks, may_show_unchanged) of an edit that replaced the first
    `count` occurrences of `needle` with `replacement`, left to right and
    not overlapping (str.replace's rule); None when that does not check
    out, and the caller shows the whole change instead.

    Worked out from where each match is, in one pass: a block is the lines
    a replacement touched plus the line holding the character right after
    it (a replacement that ends a line may join it to the next), trimmed of
    the lines both sides share. Matches whose lines touch make one block.
    Exact by checking, not by argument: every line outside the blocks is
    compared with its counterpart. `may_show_unchanged` is True when a
    block's old side and new side hold a line in common, so the block may
    show a line that did not change as removed and added."""
    if not needle or count < 1:
        return None
    blocks: list[tuple[int, int, int, int]] = []
    state = {"old_seen": 0, "new_seen": 0, "may_show_unchanged": False}

    def close(block: tuple[int, int, int, int]) -> None:
        """Check the unchanged lines before `block`, then keep it trimmed."""
        i1, i2, j1, j2 = block
        old_seen, new_seen = state["old_seen"], state["new_seen"]
        if i1 - old_seen != j1 - new_seen or old[old_seen:i1] != new[new_seen:j1]:
            raise _Inexact
        state["old_seen"], state["new_seen"] = i2, j2
        i1, i2, j1, j2 = _trimmed(old, new, block)
        if i1 == i2 and j1 == j2:
            return                              # nothing changed in it after all
        # One line against one line cannot share a line: trimming found them
        # different. Anything larger is checked.
        if (i2 - i1 > 1 or j2 - j1 > 1) and not set(old[i1:i2]).isdisjoint(new[j1:j2]):
            state["may_show_unchanged"] = True
        blocks.append((i1, i2, j1, j2))

    grow = len(replacement) - len(needle)
    old_lines_before = new_lines_before = 0     # newlines counted so far
    old_at = new_at = 0                         # ... up to these offsets
    current = None                              # the block being built
    pos, done = old_text.find(needle), 0
    try:
        while pos != -1 and done < count:
            end = pos + len(needle)
            new_pos = pos + done * grow
            new_end = new_pos + len(replacement)
            old_lines_before += old_text.count("\n", old_at, pos)
            new_lines_before += new_text.count("\n", new_at, new_pos)
            i1, j1 = old_lines_before, new_lines_before
            old_lines_before += old_text.count("\n", pos, end)
            new_lines_before += new_text.count("\n", new_pos, new_end)
            old_at, new_at = end, new_end
            i2 = min(old_lines_before + 1, len(old))
            j2 = min(new_lines_before + 1, len(new))
            if current is not None and i1 <= current[1]:
                current = (current[0], max(current[1], i2), current[2], max(current[3], j2))
            else:
                if current is not None:
                    close(current)
                current = (i1, i2, j1, j2)
            done += 1
            pos = old_text.find(needle, end)
        if done != count or current is None:
            return None
        close(current)
    except _Inexact:
        return None
    old_seen, new_seen = state["old_seen"], state["new_seen"]
    if len(old) - old_seen != len(new) - new_seen or old[old_seen:] != new[new_seen:]:
        return None
    return blocks, state["may_show_unchanged"]


def _too_many_lines() -> str:
    return (f"This diff may not be the smallest one: the file has too many lines "
            f"(more than {DIFF_MATCH_MAX_LINES:,}, both versions together) to "
            f"match line by line")


def file_diff(path: str, old_text: str | None, new_text: str, *,
              replaced: tuple[str, str, int] | None = None) -> FileDiff:
    """A unified diff (3 lines of context) of one file's change, in the
    shape `git diff` prints, with the note a card shows before it. old_text
    None means the file does not exist yet. A final line without a newline
    gets git's marker, so the diff never silently joins two lines.

    `path` is the real name. The header shows it as git does: an unusual
    name (a newline, a quote, a byte that is not UTF-8) is quoted whole,
    "b/x\\ny" (display_name), so it cannot print a header for another
    file.

    Up to DIFF_MATCH_MAX_LINES the diff is difflib's. Above that, difflib
    could take minutes, so the diff is built in one pass:
    - `replaced` = (old, new, count) says the change is edit_file's: the
      first `count` occurrences of `old` became `new`. Each replacement is
      then its own small change, so a card shows every place that changes
      (review round 7: one first-to-last change hid every place after the
      first behind the card's 8 KB cut).
    - otherwise everything from the first differing line to the last is
      one change, its old and new lines in turn (review round 8: as all
      old lines then all new ones, a change about as long as the file put
      only removed lines on the card and in the result, never the new text
      being approved).
    Either way it is exact (applied, it turns old_text into new_text). When
    it may show an unchanged line as removed and added, `note` says so in
    words. For the one paired change, `note` also quotes the first line it
    adds and a last line without its newline, when a cut may not show them
    (_far_new_lines). It is None otherwise.

    Pure CPU work over up to 4 MB: callers run it off the event loop."""
    old = [] if old_text is None else _diff_lines(old_text)
    new = _diff_lines(new_text)
    fromfile = "/dev/null" if old_text is None else display_name(f"a/{path}")
    tofile = display_name(f"b/{path}")
    if len(old) + len(new) <= DIFF_MATCH_MAX_LINES:
        out = []
        for line in difflib.unified_diff(old, new, fromfile=fromfile, tofile=tofile,
                                         n=DIFF_CONTEXT_LINES):
            if line.endswith("\n"):
                out.append(line)
            else:
                out.append(line + "\n\\ No newline at end of file\n")
        return FileDiff("".join(out), None)
    found = None
    if replaced is not None and old_text is not None:
        found = _replacement_blocks(old_text, new_text, old, new, *replaced)
    if found is not None:
        blocks, may_show_unchanged = found
        note = (f"{_too_many_lines()}, so each replaced text is shown as one change. "
                f"Some lines inside a replaced text may be unchanged; the diff is "
                f"still exact." if may_show_unchanged else None)
        return FileDiff("".join(_hunks(old, new, blocks, fromfile, tofile)), note)
    if old == new:
        return FileDiff("", None)       # difflib, too, prints nothing then
    i1, i2, j1, j2 = _trimmed(old, new, (0, len(old), 0, len(new)))
    notes = []
    if not set(old[i1:i2]).isdisjoint(new[j1:j2]):
        # A line on both sides of the one change: a smaller diff may exist.
        notes.append(f"{_too_many_lines()}, so old {_line_span(i1, i2)} and new "
                     f"{_line_span(j1, j2)} are shown as one change. Some lines inside "
                     f"it may be unchanged; the diff is still exact.")
    text = "".join(_hunks(old, new, [(i1, i2, j1, j2)], fromfile, tofile, paired=True))
    far = _far_new_lines(text, new, j1, j2)
    if far is not None:
        notes.append(far)
    return FileDiff(text, " ".join(notes) or None)


def unified_diff(path: str, old_text: str | None, new_text: str) -> str:
    """file_diff's text alone (see there)."""
    return file_diff(path, old_text, new_text).text


def changed_line_counts(diff: str) -> tuple[int, int]:
    """How many lines of a unified diff are removed (-) and added (+). The
    file header (---/+++) is not counted: counting starts at the first
    hunk. Every "\\n" in a diff ends a line (a file's lines are cut at
    "\\n" only), so the character after one starts the next line."""
    start = diff.find("\n@@")
    if start < 0:
        return 0, 0
    return diff.count("\n-", start), diff.count("\n+", start)


def cut_off_words(diff: str, shown: str) -> str:
    """How many of the diff's changed lines a cut left out, in words, with
    the removed and added ones counted apart (review round 8: a cut that
    leaves out added lines must say so, not only a total). `shown` is the
    start of `diff` that is shown; a line it shows only in part counts as
    cut off."""
    whole_lines = shown[:shown.rfind("\n") + 1]
    removed, added = changed_line_counts(diff)
    shown_removed, shown_added = changed_line_counts(whole_lines)
    cut_removed, cut_added = removed - shown_removed, added - shown_added
    return (f"{cut_removed + cut_added} of the diff's {removed + added} changed lines "
            f"are cut off ({cut_removed} removed, {cut_added} added)")


def cap_diff(diff: str, max_bytes: int = DIFF_PREVIEW_MAX_BYTES) -> str:
    """Cap a diff at max_bytes of UTF-8, marker included.

    Cut at a line boundary when there is one, so the card never shows half
    a line as if it were whole, and say how much was left out: the bytes,
    and how many changed lines (review round 7: a card must never let a
    cut hide that changes exist beyond it)."""
    data = diff.encode("utf-8")
    if len(data) <= max_bytes:
        return diff
    total = len(data)

    def marker(shown_text: str, shown_bytes: int) -> str:
        return (f"[diff truncated: {cut_off_words(diff, shown_text)}; showing the "
                f"first {shown_bytes} of {total} bytes]\n")

    # Reserve room for the longest marker this cut can produce: the most
    # digits each number can have.
    longest = (f"[diff truncated: {total} of the diff's {total} changed lines are "
               f"cut off ({total} removed, {total} added); showing the first "
               f"{max_bytes} of {total} bytes]\n")
    room = max(0, max_bytes - len(longest.encode("utf-8")))
    cut = data[:room]
    newline = cut.rfind(b"\n")
    if newline >= 0:
        cut = cut[:newline + 1]
    # Only a cut inside one very long line can split a multi-byte
    # character; drop the partial character rather than show a wrong one.
    text = cut.decode("utf-8", errors="ignore")
    return text + marker(text, len(text.encode("utf-8")))


def file_write_preview(*, path: str, diff: str | None,
                       checkpoint_available: bool,
                       checkpoint_reason: str | None = None,
                       note: str | None = None,
                       replacements: int | None = None) -> dict:
    """The card for edit_file / write_file (DESIGN 8.3).

    `checkpoint_available` is about THIS path: false when the session has no
    checkpoints, or when checkpoints do not cover the path (ignored, inside
    a nested repository, too large). The reason, when known, is shown, so
    the human knows the write could not be undone. `diff` None (the caller
    could not make one, e.g. the old content is binary) leaves it absent.

    `replacements` (edit_file: how many places change) and `note` (what a
    reader must know about the diff, e.g. that it may not be the smallest)
    come BEFORE the diff, in display order, so a cut diff can never hide
    that there is more to it. Absent when the caller does not give them."""
    preview: dict[str, Any] = {"path": path}
    if replacements is not None:
        preview["replacements"] = replacements
    if note is not None:
        preview["note"] = note
    if diff is not None:
        preview["diff"] = cap_diff(diff)
    if checkpoint_available:
        preview["checkpoint"] = "available"
    elif checkpoint_reason:
        preview["checkpoint"] = f"unavailable: {checkpoint_reason}"
    else:
        preview["checkpoint"] = "unavailable"
    return preview


def _known_rate(value) -> float | None:
    """A price is shown only when it is a real, finite, non-negative number.
    Anything else is not a rate anybody knows, so it is left out."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def gpu_spend_preview(*, op: str, instance_type: str | None = None,
                      region: str | None = None,
                      hourly_rate_usd: float | None = None,
                      filesystem: Any = None,
                      instance_id: str | None = None,
                      template: str | None = None,
                      brings: list[str] | None = None,
                      copy_results: bool = False) -> dict:
    """The card for manifold_ops launch_gpu / run_job (DESIGN 8.3).

    hourly_rate_usd comes from the provider's own price list; when it is
    not known it is ABSENT, never 0. instance_id and template are for
    run_job (which instance, which template): a run_job card without them
    would not say what is being approved. brings: what of the session's
    folder goes to the filesystem with the job (Phase 499)."""
    if op not in SPEND_OPS:
        raise ValueError(f"{op!r} is not a gpu_spend op")
    preview: dict[str, Any] = {"op": op}
    if instance_type is not None:
        preview["instance_type"] = instance_type
    if region is not None:
        preview["region"] = region
    rate = _known_rate(hourly_rate_usd)
    if rate is not None:
        preview["hourly_rate_usd"] = rate
    if filesystem is not None:
        preview["filesystem"] = filesystem
    if instance_id is not None:
        preview["instance_id"] = instance_id
    if template is not None:
        preview["template"] = template
    if brings:
        preview["brings"] = brings
    if copy_results:
        preview["copy_results"] = True
    return preview


def mcp_preview(*, server: str, tool: str, arguments: Mapping,
                hints: Mapping | None = None) -> dict:
    """The card for an external MCP tool call (DESIGN 8.3).

    `server_hints` carries only the hints the server actually reported, as
    it reported them. They are labelled untrusted in the UI and never
    decide anything (owner decision 4); absent when none were reported."""
    preview: dict[str, Any] = {
        "server": server, "tool": tool, "arguments": dict(arguments)}
    if hints:
        reported = {k: hints[k] for k in MCP_HINT_KEYS
                    if hints.get(k) is not None}
        if reported:
            preview["server_hints"] = reported
    return preview


def rollback_preview(*, checkpoint_id: str, step_index: int | None = None,
                     git_ref: str | None = None) -> dict:
    """The card for git_rollback, asked only when file_write is gated.

    Not one of DESIGN 8.3's four payloads (8.3 names none for rollback); it
    states only what the checkpoint is and what rollback_to guarantees."""
    preview: dict[str, Any] = {"checkpoint_id": checkpoint_id}
    if step_index is not None:
        preview["step_index"] = step_index
    if git_ref is not None:
        preview["git_ref"] = git_ref
    preview["note"] = ("Rolls the workspace back to this checkpoint. The "
                       "current state is saved in a safety checkpoint first, "
                       "and ignored files are never deleted.")
    return preview


def merge_preview(*, helper: str, subagent_id: str, files: list[str],
                  diff: str, note: str | None = None) -> dict:
    """The card for integrate_subagent_diff, asked only when file_write is
    gated: whose work, which files, and the diff. What is shown is exactly
    what an approval merges (a later change of the helper's is left out)."""
    shown = ", ".join(files[:20]) + (", ..." if len(files) > 20 else "")
    preview: dict[str, Any] = {
        "helper": helper, "subagent_id": subagent_id,
        "files": f"{len(files)}: {shown}" if files else "0"}
    if note is not None:
        preview["note"] = note
    preview["diff"] = cap_diff(diff)
    preview["checkpoint"] = "available"
    return preview


# -- what the model reads when it was refused --------------------------------

def duration_words(seconds: float) -> str:
    """600 -> "10 minutes", 90 -> "1.5 minutes", 30 -> "30 seconds".

    Not Autopilot's `seconds / 60:.0f`, which would tell a human that a
    90-second clock is "2 minutes"."""
    if seconds < 60:
        count = max(1, round(seconds))
        return f"{count} second" + ("" if count == 1 else "s")
    text = f"{seconds / 60:.1f}".rstrip("0").rstrip(".")
    return f"{text} minute" + ("" if text == "1" else "s")


def denied_text(approval_class: str, approver: str | None = None) -> str:
    """The tool result for a denied call. The approver is named only when
    it is known (see approver_of); otherwise it is left out, not guessed."""
    who = f"DENIED by {approver}" if approver else "DENIED"
    return (f"{who}: {approval_class}. The action did not run. Do not retry "
            "it unchanged; adapt your approach or ask the user.")


def expired_text(timeout_seconds: float) -> str:
    """The tool result for a call nobody decided on in time."""
    return (f"No human decision within {duration_words(timeout_seconds)}; "
            "treated as denied. The action did not run.")


def approver_of(db, approval_id: str, *, scan: int = 500) -> str | None:
    """Who decided an approval, or None when that cannot be told.

    The approvals table has no decided_by column; the decide route writes
    an audit row instead: actor = the principal, action approval_approved
    or approval_denied, detail "approval <id>". This reads the newest
    `scan` audit rows for it. Not found (an older decision, a busy log, a
    changed route) means unknown, and unknown is None."""
    target = f"approval {approval_id}"
    for row in db.list_audit(limit=scan):
        if (row.get("action") in ("approval_approved", "approval_denied")
                and row.get("detail") == target):
            return row.get("actor") or None
    return None


def principal_problem(db, name: str | None) -> str | None:
    """Why a session may not act under its creator's name NOW, or None.

    Everything a session does runs as its creator (DESIGN 10.2: launches,
    jobs, model calls), so it is asked again at the moment of each action,
    not once when the session was made (review round 15, contested1).
    Revoking a key stops that key's sessions, as Phase 117 decided for
    autowake aliases.

    Read from the api_principals row:
    - no row: the name is not a minted key. Rows are never deleted (only
      revoked), so that is the owner (.env token, always admin, cannot be
      revoked) or an open backend's "api". Nothing to revoke;
    - revoked_at set: the key was revoked;
    - a role that does not reach operator (the role starting or steering
      a session needs). A NULL role is a row from before roles existed and
      reads as operator, as auth does; an unknown role fails closed."""
    if not name:
        return None
    row = db.principal_by_name(name)
    if row is None:
        return None
    remedy = "An admin can fork the session to continue the work under their own name."
    if row.get("revoked_at"):
        return (f"the key that created this session ('{name}') has been revoked, so "
                f"nothing more runs under that name. {remedy}")
    role = row.get("role") or "operator"
    if not role_allows(role, "operator"):
        return (f"the key that created this session ('{name}') has role '{role}', "
                f"which may not run a session. {remedy}")
    return None


def may_still_decide(db, name: str, needed: str) -> bool:
    """Whether the person who allowed a command for a session could still
    approve it now: their key is not revoked and its role reaches `needed`
    (Phase 126).

    A standing permission is worth what the key behind it is worth. It is
    asked at every use, like principal_problem, and reads the row the same
    way: no row is the owner or an open backend's "api", a NULL role reads
    as operator, an unknown role fails closed."""
    row = db.principal_by_name(name)
    if row is None:
        return True
    return not row.get("revoked_at") and role_allows(row.get("role") or "operator", needed)


# -- the gate ----------------------------------------------------------------

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def audit_writer(db, *, by: str | None) -> Callable[[str, dict], None]:
    """An `audit` callable for ApprovalGate: one audit row per call, actor
    "harness" (the agent acted), with the principal it acted for as `by`
    in the detail (DESIGN 15). `by` None (unknown) is left out."""
    def audit(action: str, detail: dict) -> None:
        payload = dict(detail)
        if by:
            payload["by"] = by
        db.record_audit("harness", action, json.dumps(payload, sort_keys=True))
    return audit


# The longest an approval card may wait (30 days): see ApprovalGate.__init__.
MAX_APPROVAL_TIMEOUT_SECONDS = 30 * 86400.0

class ApprovalGate:
    """Ask a human, wait, and answer "approved", "denied" or "expired".

    Collaborators are injected so the gate is testable without an app:
    - db: needs create_approval, get_approval, decide_approval.
    - notifier: needs notify(kind, title, body, ref=...) (NotificationCenter).
    - audit(action, detail_dict): writes one audit row (see audit_writer).
    - publish(session_id, kind, data): appends a session event (EventHub).
    - set_status(session_id, status): records the session status.
    - timeout_seconds: an unanswered card is expired after this long.
    - sleep, now: the poll's clock; tests pass fakes. `now` returns an
      aware UTC datetime.

    The deadline is wall-clock time, the same instant the card shows as
    expires_at: the human and the gate agree on when the card dies.
    """

    def __init__(self, db, notifier, *, audit: Callable[[str, dict], None],
                 publish: Callable[[str, str, dict], Any],
                 set_status: Callable[[str, str], Any],
                 timeout_seconds: float,
                 sleep: Callable[[float], Any] = asyncio.sleep,
                 now: Callable[[], datetime] = _utc_now) -> None:
        if not timeout_seconds or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        # A deadline is "now + timeout" as a date: past year 9999 that
        # raises at every card (review round 26). config.py already clamps
        # harness.approval_timeout_seconds to the same 30 days.
        timeout_seconds = min(float(timeout_seconds), MAX_APPROVAL_TIMEOUT_SECONDS)
        self._db = db
        self._notifier = notifier
        self._audit = audit
        self._publish = publish
        self._set_status = set_status
        self._timeout = float(timeout_seconds)
        self._sleep = sleep
        self._now = now

    @property
    def timeout_seconds(self) -> float:
        return self._timeout

    async def request(self, session_id: str, step_index: int, call_id: str,
                      tool: str, approval_class: str, preview: dict, *,
                      server: str | None = None) -> str:
        """Create the card, tell the human, wait for the decision.

        Returns "approved", "denied" or "expired". On cancellation (an
        interrupt or a shutdown) or an error, the card is expired BEFORE
        the exception propagates, so nothing is left pending."""
        if approval_class not in APPROVAL_CLASSES:
            raise ValueError(f"unknown approval class {approval_class!r}")
        # The preview quotes the call's arguments (a command, a path, a
        # job's parameters). It is stored on the card, published as an
        # event and served by GET /approvals/pending, a list everyone
        # shares: whatever a caller passes, the card must be one sqlite,
        # strict JSON and UTF-8 can hold, or that list answers 500 for
        # every user until the card is decided (review rounds 4 and 5).
        #
        # When that changed how something is shown (a byte that is not
        # UTF-8 written \xe9, NaN written as text), the card says so in
        # `preview_notes`: the shown text alone cannot be told from text
        # that was always like that, and a person is about to decide on
        # what they read (review round 5, conf14). Absent when the preview
        # is shown exactly as it was.
        preview, preview_notes = shown_value(preview)
        # Whole seconds, so expires_at on the card and the gate's own
        # deadline are the same instant.
        expires = (self._now() + timedelta(seconds=self._timeout)).replace(
            microsecond=0)
        expires_at = expires.isoformat()
        args: dict[str, Any] = {"tool": tool, "call_id": call_id,
                                "preview": preview, "expires_at": expires_at}
        if preview_notes:
            args["preview_notes"] = preview_notes
        if server is not None:
            # Stored so the decide route can tell whose MCP server this is
            # (DESIGN 20.6: some servers are admin-only to approve).
            args["server"] = server
        # Phase 126: say on the card that it may be approved "for this
        # session". Not when the preview had to be changed to be shown
        # (preview_notes): the allow is compared on the command's exact
        # text, and the person would be allowing text they did not see.
        # Absent, never false, when it is not offered.
        session_allow = (not preview_notes
                         and session_allow_offered(tool, approval_class, preview))
        if session_allow:
            args["session_allow"] = True
        approval_id = self._db.create_approval(
            f"harness:{session_id}", step_index, approval_class, args)
        detail = {"session": session_id, "approval_id": approval_id,
                  "class": approval_class, "tool": tool}
        announced = False
        try:
            self._audit("harness_approval_requested", detail)
            self._notifier.notify(
                "approval_requested",
                f"An agent wants to {_ASKS_TO[approval_class]}",
                # Session id and tool only: the bell is readable by viewers.
                f"Session {session_id} asks before it uses {tool}. It is paused "
                f"until you decide under Approvals, and auto-denies after "
                f"{duration_words(self._timeout)}.",
                ref=approval_id)
            requested = {"approval_id": approval_id, "call_id": call_id,
                         "approval_class": approval_class, "preview": preview,
                         "expires_at": expires_at}
            if preview_notes:
                requested["preview_notes"] = preview_notes
            if session_allow:
                requested["session_allow"] = True
            self._publish(session_id, "approval_requested", requested)
            announced = True
            self._set_status(session_id, "waiting_approval")
            status = await self._wait(approval_id, expires, detail)
        except asyncio.CancelledError:
            self._withdraw(session_id, approval_id, detail, announced,
                           reason="cancelled")
            raise
        except Exception:
            self._withdraw(session_id, approval_id, detail, announced,
                           reason="error")
            raise
        self._publish(session_id, "approval_decided",
                      {"approval_id": approval_id, "status": status})
        self._set_status(session_id, "running")
        return status

    def _status_of(self, approval_id: str) -> str:
        """The card's status, folded to the four the gate knows. Anything
        that is not pending, approved or denied counts as expired: only an
        explicit approval may ever let an action run."""
        approval = self._db.get_approval(approval_id)
        if approval is None:
            return "expired"
        status = approval.get("status")
        if status in ("pending", "approved", "denied"):
            return status
        return "expired"

    async def _wait(self, approval_id: str, deadline: datetime,
                    detail: dict) -> str:
        while True:
            status = self._status_of(approval_id)
            if status != "pending":
                return status
            if self._now() >= deadline:
                break
            await self._sleep(APPROVAL_POLL_SECONDS)
        if self._db.decide_approval(approval_id, "expired"):
            self._audit("harness_approval_expired",
                        {**detail, "reason": "timeout"})
            return "expired"
        # A human decided between the last read and the expiry: the
        # compare-and-set refused us, so their decision stands.
        status = self._status_of(approval_id)
        return "expired" if status == "pending" else status

    def _withdraw(self, session_id: str, approval_id: str, detail: dict,
                  announced: bool, *, reason: str) -> None:
        """Expire a card the gate will no longer wait for. Best effort: it
        runs while another exception is propagating, and must not replace
        that exception with its own."""
        try:
            if self._db.decide_approval(approval_id, "expired"):
                self._audit("harness_approval_expired",
                            {**detail, "reason": reason})
            if announced:
                self._publish(session_id, "approval_decided", {
                    "approval_id": approval_id,
                    "status": self._status_of(approval_id)})
        except Exception:   # noqa: BLE001 - the original exception wins
            logger.exception("could not withdraw harness approval %s",
                             approval_id)
