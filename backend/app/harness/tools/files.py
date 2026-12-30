"""File tools for harness sessions (Phase 119): read_file, edit_file,
write_file, glob_files, grep_search. DESIGN 10.2, with 20.5 (per-path
checkpoint coverage) and 20.8 (read_file's byte window).

Every workspace path goes through the session's adapter, which is the
jail: a path that resolves outside the root, a write through a symlink or
into a `.git` directory, all come back as an error the model reads.
`@scratch/<name>` paths are saved tool outputs in the session's scratch
folder; read_file resolves them itself (never through the adapter) so a
session with no workspace can still read them.

What this module must never do:
- write anything from prepare(): it only computes the diff a human would
  approve;
- apply an approved edit to content that changed after the approval was
  asked for (the human approved THAT diff, not whatever the file holds now);
- read a git directory, under any name (its config can hold a token in a
  remote URL; the shell's operand jail refuses `cat .git/config` for the
  same reason, DESIGN 20.3);
- report a count or a size it does not know.
"""

from __future__ import annotations

import asyncio
import codecs
import difflib
import hashlib
import heapq
import os
import posixpath
import stat
import time
from typing import NamedTuple

from app.harness.approvals import (
    FileDiff, cap_diff, cut_off_words, file_diff, file_write_preview)
from app.harness.checkpoints import path_coverage
from app.harness.context_engine import display_name, split_lines
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    approval_for,
    audit_tool,
    checkpoint_for_step,
    rel_path,
    session_checkpoints,
)
from app.harness.workspace import (
    GIT_TOOLS_HINT,
    GLOB_MAX_CHARS,
    LITERAL_PATHSPECS,
    SCRATCH_PREFIX,
    WALK_SKIP_DIRS,
    PathEscape,
    SearchIncomplete,
    WorkspaceError,
    _split_z,
    has_git_component,
    looks_binary,
    resolve_scratch,
)

# read_file (DESIGN 10.2 + 20.8)
READ_CAP_BYTES = 4 * 1024 * 1024        # the most of one file read_file loads
WINDOW_LINES = 2000                     # the most lines one call shows
LINE_CHAR_CAP = 2000                    # one shown line, in characters
LINE_TRUNCATED = "[... line truncated]"
# edit_file / write_file
EDIT_MAX_BYTES = 4 * 1024 * 1024        # the largest file edit_file rewrites
WRITE_MAX_BYTES = 2 * 1024 * 1024       # the largest content write_file takes
DIFF_MAX_LINES = 200                    # the diff a result shows, in lines
RESULT_DIFF_MAX_BYTES = 64 * 1024       # ... and in bytes (one line can be 4 MB)
MATCH_LINES_LIMIT = 100                 # line numbers of matches an edit reports
# The closest-lines hint of a failed edit compares old_text with the file's
# lines in pure Python (difflib): about 2 ms a line in the worst case, so a
# 4 MB file could take 45 s. It runs in a worker thread, and stops here.
HINT_SECONDS = 0.5
EXCERPT_LINES = 40                      # of the file, shown when old_text does not fit
EXCERPT_CHARS = 4000
MOVED_NOTE = (" old_text was indented differently from the file; both texts were moved "
              "to the file's indentation.")
# glob_files / grep_search
GLOB_LIMIT = 500
GREP_LINE_CAP = 300
GREP_MAX_RESULTS = 500


# -- schemas ---------------------------------------------------------------------------

READ_FILE_PARAMS = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "minLength": 1,
                 "description": "File path relative to the workspace root, or an "
                                "@scratch/<name> pointer from an earlier result."},
        "start_line": {"type": "integer", "minimum": 1,
                       "description": "First line to show (1-based). Default 1."},
        "end_line": {"type": "integer", "minimum": 1,
                     "description": "Last line to show (inclusive). Default: "
                                    "start_line + 1999."},
    },
    "required": ["path"],
    "additionalProperties": False,
}
READ_FILE_DESCRIPTION = (
    "Read a text file with line numbers. Shows up to 2000 lines per call (fewer "
    "when lines are long); the result says how to read more. Also reads "
    "@scratch/<name> files, where long tool outputs are saved.")
READ_FILE_DESCRIPTION_NO_WORKSPACE = (
    "Read a saved tool output with line numbers. path must be an @scratch/<name> "
    "pointer from an earlier result: this session has no workspace, so no other "
    "file can be read.")

EDIT_FILE_PARAMS = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "minLength": 1,
                 "description": "File to edit, relative to the workspace root."},
        "old_text": {"type": "string", "minLength": 1,
                     "description": "Exact text to replace, whitespace included. "
                                    "Must match once unless replace_all is true."},
        "new_text": {"type": "string",
                     "description": "Text to put in its place."},
        "replace_all": {"type": "boolean", "default": False,
                        "description": "Replace every match instead of exactly one."},
    },
    "required": ["path", "old_text", "new_text"],
    "additionalProperties": False,
}
EDIT_FILE_DESCRIPTION = (
    "Replace exact text in an existing file and get the diff back. Read the file "
    "first. old_text must match exactly once: include nearby lines to make it "
    "unique, or set replace_all.")

WRITE_FILE_PARAMS = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "minLength": 1,
                 "description": "File to create or replace, relative to the "
                                "workspace root. Parent folders are created."},
        "content": {"type": "string", "description": "The whole new file content."},
    },
    "required": ["path", "content"],
    "additionalProperties": False,
}
WRITE_FILE_DESCRIPTION = (
    "Create a file, or replace a whole file, with the given content. Returns the "
    "diff. Prefer edit_file for changes to part of an existing file.")

GLOB_FILES_PARAMS = {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "minLength": 1, "maxLength": GLOB_MAX_CHARS,
                    "description": "Glob such as '**/*.py' or 'src/*.ts'. A pattern "
                                   "without '/' matches file names anywhere."},
        "path": {"type": "string", "minLength": 1,
                 "description": "Folder to search in, relative to the workspace "
                                "root. Default: the root."},
    },
    "required": ["pattern"],
    "additionalProperties": False,
}

# Which files the listing and the search cover, said once for both tools
# (they cover the same files). Built from WALK_SKIP_DIRS so the sentence
# cannot drift from what the walk skips.
_SKIPPED_OUTSIDE_REPO = ", ".join(sorted(WALK_SKIP_DIRS - {".git"}))
FILES_COVERED = (
    f"In a git repository: tracked files and untracked files git does not ignore, "
    f"dotfiles included (.github/, .eslintrc.js). Elsewhere: every file except "
    f"under {_SKIPPED_OUTSIDE_REPO}. Never anything inside a git directory (.git, "
    f"or any folder git takes for one, such as a bare repository).")

GLOB_FILES_DESCRIPTION = (
    f"Find files by name pattern. {FILES_COVERED} Returns paths relative "
    f"to the workspace root, sorted, up to 500.")

GREP_SEARCH_PARAMS = {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "minLength": 1,
                    "description": "Regular expression to search for."},
        "path": {"type": "string", "minLength": 1,
                 "description": "File or folder to search, relative to the "
                                "workspace root. Default: the root."},
        "glob": {"type": "string", "minLength": 1, "maxLength": GLOB_MAX_CHARS,
                 "description": "Only search files matching this glob, e.g. '*.py'."},
        "max_results": {"type": "integer", "minimum": 1,
                        "maximum": GREP_MAX_RESULTS, "default": 100,
                        "description": "Most matches to return. Default 100."},
    },
    "required": ["pattern"],
    "additionalProperties": False,
}
GREP_SEARCH_DESCRIPTION = (
    f"Search file contents with a regular expression. Returns 'path:line: text' "
    f"for each match. Searches exactly the files glob_files lists (glob is matched "
    f"the way glob_files matches its pattern, relative to path), except binary "
    f"files and symlinks. A file given as path is searched even if git ignores it. "
    f"{FILES_COVERED}")

# The note a result carries when a GPU box had no ripgrep and `grep -E`
# searched instead. It searched the same files; what differs is how the
# pattern is read.
GREP_FALLBACK_NOTE = (
    "[searched with grep -E (this machine has no rg): the pattern was read as a "
    "POSIX extended regular expression, which lacks some of rg's syntax, such as "
    "\\d, \\w and lookaround]")


# -- shared helpers -------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mb(size: int) -> str:
    return f"{size / (1024 * 1024):.1f}"


def _refuse_git_dir(ctx: ToolContext, path: str, facts) -> None:
    """Refuse a path inside a git directory. The test is the one every
    jail check uses (workspace.PathFacts.inside_git_dir): a `.git`
    component in any letter case, or any folder git would take for a git
    directory (the repository's own git dir under another name, `.gitdata`,
    a bare mirror), a symlink to one included. The hint names only tools
    that exist, and says they may not be offered (they are not, unless the
    root is a repository's top level)."""
    git_dir = facts.inside_git_dir()
    if git_dir is None:
        return
    if has_git_component(facts.requested) or has_git_component(facts.real):
        raise ToolProblem(f"{display_name(path)} is inside a .git directory, which "
                          f"the harness never reads; {GIT_TOOLS_HINT}")
    # Under another name: its config can hold a token just the same
    # (review round 4, conf15).
    raise ToolProblem(f"{display_name(path)} is inside a git directory "
                      f"({display_name(rel_path(ctx.adapter, git_dir))}), which the "
                      f"harness never reads; {GIT_TOOLS_HINT}")


def _read_regular(path: str, max_bytes: int) -> tuple[bytes, int]:
    """Read a scratch file without following a final symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ToolProblem("that scratch entry is not a regular file")
        chunks, remaining = [], max_bytes
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), info.st_size
    finally:
        os.close(fd)


def cap_diff_lines(diff: str, max_lines: int = DIFF_MAX_LINES,
                   max_bytes: int = RESULT_DIFF_MAX_BYTES) -> str:
    """A unified diff cut to `max_lines` lines and `max_bytes` bytes,
    saying how much was left out, changed lines included.

    The byte cap is the size class of review round 7: a result's diff was
    capped in lines only, so 200 lines of a minified file could be
    megabytes, in the result and in the durable tool_result event."""
    # Lines end at "\n" only: str.splitlines() also breaks at U+2028, form
    # feed, a lone CR and others, which are ordinary characters inside a
    # line of a file (review round 5, class B). Found with str.find, never
    # by splitting the whole diff, which can be megabytes.
    if not diff:
        return ""
    total = diff.count("\n") + (0 if diff.endswith("\n") else 1)
    if total <= max_lines:
        shown = diff.rstrip("\n")
    else:
        cut = -1
        for _ in range(max_lines):
            cut = diff.find("\n", cut + 1)
        shown = (f"{diff[:cut]}\n[diff truncated: showing {max_lines} of {total} lines; "
                 f"{cut_off_words(diff, diff[:cut + 1])}]")
    if len(shown.encode("utf-8")) > max_bytes:
        return cap_diff(diff, max_bytes).rstrip("\n")
    return shown


# Why a write is not covered although the current rules would cover it.
# The lookup in the checkpoint's tree is by exact name, as git stores it,
# so a name the disk matched with other letter case (macOS: "readme.md"
# opens README.md) is not found there either (review round 6, conf10), and
# neither is the disk's own spelling after a case-only rename git did not
# notice (README.md renamed Readme.md: git still says README.md, round 7).
REASON_NOT_IN_STEP_CHECKPOINT = (
    "this step's checkpoint, taken before this step's first change, does not hold "
    "a file of this name: the file was ignored or too large then, or the checkpoint "
    "holds it under a name in other letter case")


async def write_coverage(ctx: ToolContext, path: str, new_size: int, *,
                         step_index: int | None = None) -> tuple[bool | None, str | None]:
    """(covered, reason): could a rollback undo a write to `path`?

    Two questions, both of which must be yes (review round 3, conf11):
    1. Do the CURRENT rules cover the path (checkpoints.path_coverage:
       tracked, or untracked and neither ignored nor too large)?
    2. When this step already has its checkpoint, does that checkpoint
       actually hold the file? It was taken before the step's first
       change, under the ignore rules of that moment. An earlier call of
       the same reply can change those rules (un-ignore `.env` in
       .gitignore, add a `!.env` file, change .git/info/exclude or the
       global excludes); the file then looks covered now while the only
       checkpoint a rollback could use never saved its bytes. So the
       answer is checked against that checkpoint's own tree, whatever
       changed the rules.

    None means "could not tell", which approvals.required_class treats as
    not covered: a write nobody can promise to undo asks first."""
    if not ctx.checkpoints_available:
        return None, ctx.checkpoints_reason or "checkpoints are not available"
    try:
        covered, reason = await path_coverage(
            ctx.adapter, path, max_file_bytes=ctx.settings.checkpoint_max_file_bytes,
            new_size=new_size)
        if covered and step_index is not None:
            covered, reason = await _held_by_step_checkpoint(ctx, path, step_index)
        return covered, reason
    except PathEscape:
        raise
    except (WorkspaceError, OSError) as exc:
        return None, f"could not determine checkpoint coverage: {exc}"


def _step_checkpoint_commit(ctx: ToolContext, step_index: int) -> str | None:
    """The commit of the automatic checkpoint taken before this step's
    first change; None while there is none (it is taken right after the
    first mutating call is prepared, under the same rules, so until then
    the current rules are the checkpoint's rules)."""
    for row in reversed(session_checkpoints(ctx)):
        if row["step_index"] == step_index and row["kind"] == "auto":
            return row.get("commit_sha")
    return None


async def _held_by_step_checkpoint(ctx: ToolContext, path: str,
                                   step_index: int) -> tuple[bool | None, str | None]:
    """Is the file a write would replace saved in this step's checkpoint?

    Covered when the step has no checkpoint yet, when nothing is at the
    path (there is nothing to lose: a rollback removes what the write
    creates), when the checkpoint's tree holds the path, or when an
    earlier write_file of this same step created it (a rollback removes it
    again). Anything else that exists now but is not in the checkpoint had
    bytes no checkpoint saved."""
    commit = _step_checkpoint_commit(ctx, step_index)
    if commit is None:
        return True, None
    rel = rel_path(ctx.adapter, await ctx.adapter.resolve(path))
    info = (await ctx.adapter.stat_paths([rel]))[0]
    if info.get("t") == "missing":
        return True, None
    listed = await ctx.adapter.git(
        [LITERAL_PATHSPECS, "ls-tree", "-z", "--name-only", commit, "--", rel],
        timeout=60.0, acting=False)
    if listed.exit_code != 0 or listed.truncated:
        return None, "could not determine checkpoint coverage"
    if rel in _split_z(listed.stdout_bytes):
        return True, None
    if _created_earlier_in_step(ctx, step_index, rel):
        return True, None
    return False, REASON_NOT_IN_STEP_CHECKPOINT


def _created_earlier_in_step(ctx: ToolContext, step_index: int, rel: str) -> bool:
    """Did a write_file of this same assistant step create `rel`? Its own
    persisted result says so (`created: true`); the results of a step's
    calls follow its assistant turn, until the next turn of another kind."""
    if ctx.store is None:
        return False
    turns = ctx.store.db.list_harness_turns(ctx.session["id"], after_step=step_index)
    for turn in turns:
        if turn.get("role") != "tool":
            break
        meta = turn.get("meta") or {}
        data = meta.get("data") or {}
        if (turn.get("tool_name") == "write_file" and meta.get("ok") is True
                and data.get("created") is True and data.get("path") == rel):
            return True
    return False


async def _spelling_in_checkpoint(ctx: ToolContext, step_index: int,
                                  rel: str) -> str | None:
    """The name this step's checkpoint holds the file under when only the
    letter case differs from `rel`, or None when there is no single such
    file, the disk tells letter case apart, or the lookup failed.

    Only where git says the disk ignores letter case (core.ignorecase,
    which git sets by probing the disk when the repository is made): on a
    disk that tells case apart, README.md and readme.md are two different
    files, and naming one as "this file" would send the model to the other.

    git compares names exactly, and `ls-tree` takes no case-insensitive
    pathspec, so the tree is walked one folder at a time: at each level
    the one entry whose name equals the next part of `rel` ignoring letter
    case (str.casefold), a folder on the way and a file at the end. Two
    candidates, or none, is None: never a guess. Only for a refusal's
    advice; it decides nothing."""
    commit = _step_checkpoint_commit(ctx, step_index)
    if commit is None:
        return None
    ignorecase = await ctx.adapter.git(["config", "--bool", "core.ignorecase"],
                                       timeout=60.0, acting=False)
    if ignorecase.exit_code != 0 or ignorecase.stdout_bytes.strip() != b"true":
        return None
    found: list[str] = []
    parts = rel.split("/")
    for depth, part in enumerate(parts):
        folder = "/".join(found)
        listed = await ctx.adapter.git(
            [LITERAL_PATHSPECS, "ls-tree", "-z", commit, "--"]
            + ([folder + "/"] if folder else []),
            timeout=60.0, acting=False)
        if listed.exit_code != 0 or listed.truncated:
            return None
        wanted_type = "blob" if depth == len(parts) - 1 else "tree"
        matches = []
        for entry in _split_z(listed.stdout_bytes):
            meta, _, name = entry.partition("\t")
            fields = meta.split()
            base = name.rsplit("/", 1)[-1]
            if (len(fields) == 3 and fields[1] == wanted_type
                    and base.casefold() == part.casefold()):
                matches.append(base)
        if len(matches) != 1:
            return None
        found.append(matches[0])
    held = "/".join(found)
    return held if held != rel else None


async def _still_covered(ctx: ToolContext, prepared: Prepared, path: str,
                         rel: str, new_size: int) -> None:
    """Right before a write that prepare() judged covered (so no card said
    it could not be undone): judge it again, now. Between the two the
    step's checkpoint may have been taken (prepare runs first for the
    step's first change) or the ignore rules changed. A write that is no
    longer covered is refused, never done unasked.

    The refusal says only what the next call really does (review rounds 6
    and 7). A call in a later step is judged again from the start: it asks
    first when a rollback still could not undo it, and simply runs when
    that step's own checkpoint holds the file. A name in other letter case
    than the checkpoint's is never found in a checkpoint, however the disk
    spells it, so retrying it unchanged would be refused again: when the
    checkpoint holds the file under one such name, the refusal names it;
    otherwise it points at glob_files, which lists names as git has them
    (the disk's spelling, `ls`, can be the very name refused)."""
    if prepared.extra.get("covered") is not True:
        return              # a human already approved it as not undoable
    step_index = prepared.call.step_index
    covered, reason = await write_coverage(ctx, path, new_size, step_index=step_index)
    if covered is True:
        return
    shown = display_name(rel)
    held = None
    if covered is False and step_index is not None:
        held = await _spelling_in_checkpoint(ctx, step_index, rel)
    if held is not None:
        raise ToolProblem(
            f"{shown} was not written: this step's checkpoint holds this file as "
            f"{display_name(held)} (git treats this disk as ignoring letter case), "
            f"and finds it only under that name, so a rollback is not known to undo "
            f"a write through {shown}. Use the name {display_name(held)}.")
    raise ToolProblem(
        f"{shown} was not written: a rollback could not undo this write "
        f"({reason or 'checkpoint coverage could not be determined'}), and that "
        f"was not so when the call was checked. Call {prepared.call.name} again: "
        f"it is checked again then, and will ask for approval first if a "
        f"rollback still could not undo it. If {shown} differs in letter case from "
        f"the name glob_files lists for this file, use the name exactly as "
        f"glob_files lists it: a checkpoint holds a file under that name only.")


def _write_approval(ctx: ToolContext, tool: str, rel: str, diff: FileDiff | None,
                    covered: bool | None, reason: str | None, *,
                    replacements: int | None = None) -> tuple[str | None, dict | None]:
    cls = approval_for(ctx, tool, path_covered=covered)
    if cls is None:
        return None, None
    available = ctx.checkpoints_available and covered is True
    # The card lists the name as git would (display_name): a newline in a
    # name must not make the card show another file.
    preview = file_write_preview(path=display_name(rel),
                                 diff=None if diff is None else diff.text,
                                 note=None if diff is None else diff.note,
                                 replacements=replacements,
                                 checkpoint_available=available,
                                 checkpoint_reason=None if available else reason)
    return cls, preview


def _noted(note: str | None, diff: str) -> str:
    """A result's diff, with the diff's note (approvals.file_diff) before
    it when there is one: the model, too, must know the diff may show
    unchanged lines as changed."""
    return diff if note is None else f"[{note}]\n{diff}"


def _audit_file_edit(ctx: ToolContext, prepared: Prepared, *, rel: str,
                     ok: bool, bytes_before: int | None, bytes_after: int | None) -> None:
    """harness_file_edit (DESIGN 20.15). The path is left out for a local
    session (20.6); sizes and the checkpoint id say nothing about it."""
    numbers = {"bytes_before": bytes_before, "bytes_after": bytes_after,
               "checkpoint_id": checkpoint_for_step(ctx, prepared.call.step_index)}
    audit_tool(ctx, "harness_file_edit", tool=prepared.call.name, ok=ok,
               detail={"path": rel, **numbers}, local_safe=numbers)


# -- read_file -------------------------------------------------------------------------


async def _read_prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    args = call.arguments
    start = args.get("start_line", 1)
    end = args.get("end_line")
    if end is not None and end < start:
        raise ToolProblem(f"end_line ({end}) is before start_line ({start})")
    return Prepared(call=call, approval_class=approval_for(ctx, "read_file"),
                    parallel_safe=True)


async def _same_name(ctx: ToolContext, path: str) -> str:
    """For a path that does not exist: where files of that name are, or "".
    A model often has the name right and the folder wrong, and then tries
    one guessed folder after another (seen with a real one, Phase 130)."""
    name = posixpath.basename(path)
    if not name or set(name) & set("*?[]{}!\\"):
        return ""                                # a pattern, not a name
    try:
        found, more = await ctx.adapter.list_files(name, limit=3)
    except WorkspaceError:
        return ""
    if not found:
        return ""
    return (f". Files with that name: {', '.join(display_name(f) for f in found)}"
            + (" and others" if more else ""))


async def file_to_read(ctx: ToolContext, path: str, *, or_folder: bool = False):
    """The facts of a file in the workspace that the harness may read, or a
    ToolProblem that says why this is none."""
    facts = await ctx.adapter.resolve_facts(path)
    _refuse_git_dir(ctx, path, facts)
    if not facts.exists:
        raise ToolProblem(f"{display_name(path)} does not exist{await _same_name(ctx, path)}")
    if facts.is_dir and not or_folder:
        raise ToolProblem(f"{display_name(path)} is a directory; use glob_files to "
                          f"list it")
    return facts


async def _read_source(ctx: ToolContext, path: str) -> tuple[bytes, int, str]:
    """(bytes, total size, the name to show) of what read_file reads."""
    if path.startswith(SCRATCH_PREFIX):
        try:
            file = resolve_scratch(ctx.scratch_root, ctx.session_chain, path)
        except FileNotFoundError as exc:
            raise ToolProblem(str(exc)) from exc
        data, total = await asyncio.to_thread(_read_regular, str(file), READ_CAP_BYTES)
        return data, total, path
    if ctx.adapter.kind == "none":
        raise ToolProblem("this session has no workspace; read_file can only read "
                          "@scratch/ files here")
    facts = await file_to_read(ctx, path)
    data, total = await ctx.adapter.read_bytes(path, max_bytes=READ_CAP_BYTES)
    if looks_binary(data):
        raise ToolProblem(f"{display_name(path)} looks binary ({total} bytes); "
                          f"not shown")
    return data, total, rel_path(ctx.adapter, facts.real)


def decodes_as_utf8(data: bytes, *, cut: bool = False) -> bool:
    """True when `data` is valid UTF-8. `cut` means the read stopped at a
    size cap, so a character left incomplete at the very end is the cap's
    doing, not the file's."""
    try:
        codecs.getincrementaldecoder("utf-8")().decode(data, final=not cut)
    except UnicodeDecodeError:
        return False
    return True


# Said whenever read_file had to show a byte it could not decode.
NOT_UTF8_NOTICE = ("[this file is not valid UTF-8: bytes that could not be decoded "
                   "are shown as U+FFFD, so this text is not the file's exact "
                   "content; edit_file cannot change it, and write_file refuses "
                   "content that still holds U+FFFD for it]")


async def _read_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    args = prepared.call.arguments
    path = args["path"]
    data, total, real_name = await _read_source(ctx, path)
    # The data keeps the real name; the text shows it as git lists it.
    shown_name = display_name(real_name)
    capped = total > len(data)
    text = data.decode("utf-8", errors="replace")
    # Whether what was read decodes exactly. When it does not, the model
    # must know: writing the shown text back would destroy those bytes.
    exact = decodes_as_utf8(data, cut=capped)
    # Counted exactly as the spill pointer counts them (context_engine), so
    # a pointer's start_line/end_line land on the lines it promised.
    lines = split_lines(text)
    if capped and len(lines) > 1 and not text.endswith("\n"):
        lines.pop()   # the cap cut this line in half; never show half a line as whole
    count = len(lines)
    base = {"path": real_name, "bytes": total, "total_lines": None if capped else count,
            "utf8": exact}
    if count == 0:
        return ToolOutput(text=f"{shown_name} is empty.", ok=True,
                          data={**base, "start_line": None, "end_line": None,
                                "truncated": False},
                          spillable=False)
    start = args.get("start_line", 1)
    if start > count:
        where = (f"the readable first 4 MB of {shown_name} ({count} lines)" if capped
                 else f"{shown_name} ({count} lines)")
        raise ToolProblem(f"start_line {start} is past the end of {where}")
    end = min(args.get("end_line") or start + WINDOW_LINES - 1,
              start + WINDOW_LINES - 1, count)

    budget = ctx.settings.read_max_bytes
    shown: list[str] = []
    used = 0
    last = start - 1
    for number in range(start, end + 1):
        line = lines[number - 1]
        if line.endswith("\r"):
            line = line[:-1]   # CRLF files: edit_file retries with CRLF itself
        if len(line) > LINE_CHAR_CAP:
            line = line[:LINE_CHAR_CAP] + LINE_TRUNCATED
        formatted = f"{number:>6}\t{line}"
        size = len(formatted.encode("utf-8")) + 1
        if shown and used + size > budget:
            break
        shown.append(formatted)
        used += size
        last = number

    notices: list[str] = []
    if last < count:
        of = "" if capped else f" of {count}"
        notices.append(f"[showing lines {start}-{last}{of}; read more with "
                       f"start_line={last + 1}]")
    if capped:
        notices.append(f"[file is {_mb(total)} MB; showing the first 4 MB]")
    if not exact:
        notices.append(NOT_UTF8_NOTICE)
    body = "\n".join(shown + notices)
    return ToolOutput(text=body, ok=True,
                      data={**base, "start_line": start, "end_line": last,
                            "truncated": last < count or capped},
                      spillable=False)


# -- edit_file --------------------------------------------------------------------------


def _to_crlf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", "\r\n")


def _match_lines(content: str, needle: str, limit: int) -> list[int]:
    """1-based line numbers where the first `limit` (non-overlapping)
    matches start.

    One pass: the newlines are counted only between one match and the next.
    Counting from the start of the file for every match took quadratic
    time, and old_text "a" in a 4 MB file has two million matches (review
    round 6, conf8). The total count is content.count's job, not this."""
    out: list[int] = []
    line, counted_to = 1, 0
    pos = content.find(needle)
    while pos != -1 and len(out) < limit:
        line += content.count("\n", counted_to, pos)
        counted_to = pos
        out.append(line)
        pos = content.find(needle, pos + len(needle))
    return out


def _listed_lines(lines: list[int], count: int) -> str:
    """"1, 5, 9" for a message: the first 20 line numbers, and "..." when
    there are more matches than that."""
    return ", ".join(map(str, lines[:20])) + (", ..." if count > 20 else "")


def _closest_lines(content: str, old_text: str) -> list[tuple[int, str]] | None:
    """The (up to) 3 file lines most like old_text's first non-blank line,
    with their line numbers; None when there was no time to compare them
    all (HINT_SECONDS), which the caller must say, never "nothing is
    close".

    The comparison is difflib's get_close_matches, written out so it can
    stop on time: the same cutoff (0.5) and the same three filters, from
    cheapest to dearest. Leading and trailing whitespace is ignored: an
    indentation slip is the commonest miss. Only the first LINE_CHAR_CAP
    characters of a line are compared, the part read_file shows, which
    also bounds what one comparison can cost. Among equal scores the
    earlier line wins.

    Pure CPU work: call it off the event loop (plan_edit runs in a worker
    thread)."""
    deadline = time.monotonic() + HINT_SECONDS
    cutoff = 0.5
    file_lines = [line.rstrip("\r") for line in split_lines(content)]
    # Lines end at "\n" only, as everywhere in the file tools (str.splitlines
    # would also cut at U+2028 or a form feed inside a line).
    wanted = next((line.strip() for line in old_text.split("\n") if line.strip()),
                  old_text.strip())
    matcher = difflib.SequenceMatcher()
    matcher.set_seq2(wanted[:LINE_CHAR_CAP])
    # (score, -index): the largest tuples are the best scores and, among
    # equal scores, the earliest lines.
    scored: list[tuple[float, int]] = []
    for index, line in enumerate(file_lines):
        if time.monotonic() > deadline:
            return None
        matcher.set_seq1(line.strip()[:LINE_CHAR_CAP])
        if matcher.real_quick_ratio() < cutoff or matcher.quick_ratio() < cutoff:
            continue
        score = matcher.ratio()
        if score >= cutoff:
            scored.append((score, -index))
    best = sorted(-negated for _, negated in heapq.nlargest(3, scored))
    return [(index + 1, file_lines[index]) for index in best]


def _closest_place(file_lines: list[str], old_text: str,
                   closest: list[tuple[int, str]]) -> tuple[int, int]:
    """(line number where old_text most likely was meant to begin, line
    number of the first difference there), from the closest lines: the one
    after which most of old_text's lines follow in place, then the one most
    like its first line."""
    asked = old_text.strip("\n").split("\n")
    lead = next((i for i, line in enumerate(asked) if line.strip()), 0)
    wanted = asked[lead].strip()[:LINE_CHAR_CAP]

    def fits(candidate: tuple[int, str]) -> tuple[int, float, int]:
        number, line = candidate
        there = file_lines[max(0, number - 1 - lead):][:len(asked)]
        same = sum(a.strip() == b.strip() != "" for a, b in zip(asked, there))
        ratio = difflib.SequenceMatcher(None, line.strip()[:LINE_CHAR_CAP], wanted).ratio()
        return same, ratio, -number

    start = max(1, max(closest, key=fits)[0] - lead)
    there = file_lines[start - 1:start - 1 + len(asked)]
    differs = next((i for i, (a, b) in enumerate(zip(asked, there)) if a != b), len(there))
    return start, min(start + differs, len(file_lines))


def _excerpt(content: str, old_text: str, closest: list[tuple[int, str]]) -> str:
    """The file's own text where old_text was probably meant to be: what the
    next call has to copy. Without line numbers, which small models copy too.
    Measured with a real 3B model (DECISIONS.md, Phase 186): its next edit
    was right in 20 of 40 tries, and in 1 of 40 when it was shown three
    single lines and told to read the file again. A larger excerpt was worse."""
    file_lines = [line.rstrip("\r") for line in split_lines(content)]
    start, differs = _closest_place(file_lines, old_text, closest)
    first = max(1, start - 1)
    last = min(len(file_lines), start + len(old_text.strip("\n").split("\n")) + 1)
    if last - first >= EXCERPT_LINES:       # too long to show: where it differs
        first = max(first, differs - EXCERPT_LINES // 2)
        last = min(last, first + EXCERPT_LINES - 1)
    shown = "\n".join(line[:LINE_CHAR_CAP] for line in file_lines[first - 1:last])
    cut = ""
    if len(shown) > EXCERPT_CHARS:
        shown, cut = shown[:EXCERPT_CHARS], " (cut here)"
    others = [str(number) for number, _ in closest if not first <= number <= last]
    also = f" (Line {' and '.join(others)} is similar, too.)" if len(others) == 1 else (
        f" (Lines {' and '.join(others)} are similar, too.)" if others else "")
    return (f"The closest place is line {start}.{also} Lines {first} to {last} of the file "
            f"are:\n{shown}\n[end of the lines{cut}]\nCopy old_text from these lines exactly, "
            f"whitespace included, and send the edit again.")


def _indent(line: str) -> str:
    return line[:len(line) - len(line.lstrip(" \t"))]


def _common_indent(lines: list[str]) -> str:
    return os.path.commonprefix([_indent(line) for line in lines if line.strip()])


def _moved_to_fit(content: str, old_text: str, new_text: str) -> tuple[str, str] | None:
    """(old, new) with the indentation the file has there, when old_text is
    in the file exactly once apart from being indented as a whole by too much
    or too little; None otherwise. The lines' indentation relative to each
    other must be the file's, so nothing is guessed: new_text is moved by the
    same amount."""
    asked = old_text.split("\n")
    ends_line = len(asked) > 1 and asked[-1] == ""
    if ends_line:
        asked.pop()
    ours = _common_indent(asked)
    bare = [line[len(ours):] if line.strip() else "" for line in asked]
    lead = next((i for i, line in enumerate(bare) if line), None)
    if lead is None:
        return None
    file_lines = content.split("\n")
    found = None
    for at, line in enumerate(file_lines):
        if line.lstrip(" \t") != bare[lead].lstrip(" \t"):
            continue                        # cheap: nearly every line ends here
        start = at - lead
        there = file_lines[max(0, start):start + len(bare)]
        theirs = _common_indent(there)
        if (start < 0 or [row[len(theirs):] if row.strip() else "" for row in there] != bare):
            continue
        if found is not None:
            return None                     # two places: which one is not known
        found = there, theirs, start + len(bare) < len(file_lines)
    if found is None or (ends_line and not found[2]):
        return None
    there, theirs, _ = found
    moved = []
    for line in new_text.split("\n"):
        if not line.strip():
            moved.append(line)
        elif line.startswith(ours):
            moved.append(theirs + line[len(ours):])
        else:
            return None
    old = "\n".join(there) + ("\n" if ends_line else "")
    # As text it may also occur inside other lines ("}" does).
    return (old, "\n".join(moved)) if content.count(old) == 1 else None


class EditPlan(NamedTuple):
    """What an edit_file call would do, worked out before anything is written."""

    updated: str        # the new content
    count: int          # how many places change (replace_all: every match)
    lines: list[int]    # line numbers of the first MATCH_LINES_LIMIT matches
    size: int           # len(updated) in UTF-8 bytes
    old: str            # the text replaced, as matched (CRLF-converted when the
    new: str            # file uses CRLF), and the text put in its place
    moved: bool = False  # both texts were indented as the file is (_moved_to_fit)


def plan_edit(content: str, old_text: str, new_text: str, *, replace_all: bool,
              path: str) -> EditPlan:
    """The plan of an edit, or ToolProblem with the sentence the model needs
    to fix its call. `path` is the name as the message shows it.

    The result's size is worked out from the match count BEFORE the result
    is built, and an edit whose result would be larger than EDIT_MAX_BYTES
    is refused (review round 7, conf7). The input was capped at 4 MB but
    the output was not: old_text "a" to 100 "b"s over a 2 MB file is a
    200 MB string, and str.replace holds the GIL while it builds it, so
    even a worker thread stopped the event loop. The output cap equals the
    input cap: edit_file never writes a file it could not edit again.

    Its cost grows with the file (up to 4 MB) and the closest-lines hint is
    pure Python: callers run it in a worker thread, never on the event
    loop, which serves every other session (review round 6, conf8)."""
    old, new = old_text, new_text
    count = content.count(old)
    if count == 0 and "\r\n" in content:
        # The model saw the file with CRLF shown as LF (read_file drops the
        # CR); retry with its text converted to the file's line endings.
        crlf_old = _to_crlf(old_text)
        if crlf_old != old_text and content.count(crlf_old):
            old, new = crlf_old, _to_crlf(new_text)
            count = content.count(old)
    fitted = _moved_to_fit(content, old_text, new_text) if count == 0 else None
    if fitted is not None:
        old, new = fitted
        count = content.count(old)
    if count == 0:
        closest = _closest_lines(content, old_text)
        again = "\nRead the file again and copy old_text exactly, whitespace included."
        if closest is None:
            hint = (f"Comparing it with the file's lines took longer than "
                    f"{HINT_SECONDS:g} s, so no closest-line hint was computed.{again}")
        elif closest:
            hint = _excerpt(content, old_text, closest)
        else:
            hint = f"No line in the file is close to it.{again}"
        raise ToolProblem(f"old_text was not found in {path}. {hint}")
    lines = _match_lines(content, old, MATCH_LINES_LIMIT)
    if count > 1 and not replace_all:
        raise ToolProblem(f"old_text matches {count} places in {path} (lines "
                          f"{_listed_lines(lines, count)}). Include more surrounding "
                          f"lines so it matches once, or set replace_all to true.")
    used = count if replace_all else 1
    # Exact: the matches do not overlap, so each one swaps len(old) bytes
    # for len(new) bytes and nothing else changes.
    size = (len(content.encode("utf-8"))
            + used * (len(new.encode("utf-8")) - len(old.encode("utf-8"))))
    if size > EDIT_MAX_BYTES:
        noun = "match" if used == 1 else "matches"
        raise ToolProblem(f"{path} was not changed: replacing {used} {noun} of "
                          f"old_text would make it {size} bytes, and edit_file writes "
                          f"files up to {EDIT_MAX_BYTES} bytes "
                          f"({EDIT_MAX_BYTES // (1024 * 1024)} MB).")
    updated = content.replace(old, new) if replace_all else content.replace(old, new, 1)
    return EditPlan(updated, used, lines, size, old, new, moved=fitted is not None)


def _plan_and_diff(content: str, args: dict, rel: str) -> tuple[EditPlan, FileDiff]:
    """plan_edit plus the diff of its result: everything an edit computes
    from the file's text, in one call for a worker thread. The diff knows
    where each replacement is, so above difflib's size each one is its own
    small change (approvals.file_diff)."""
    plan = plan_edit(content, args["old_text"], args["new_text"],
                     replace_all=args.get("replace_all", False),
                     path=display_name(rel))
    return plan, file_diff(rel, content, plan.updated,
                           replaced=(plan.old, plan.new, plan.count))


async def _read_for_edit(ctx: ToolContext, path: str) -> tuple[str, bytes]:
    """(text, raw bytes) of an existing UTF-8 text file edit_file may rewrite."""
    data, total = await ctx.adapter.read_bytes(path, max_bytes=EDIT_MAX_BYTES + 1)
    shown = display_name(path)
    if total > EDIT_MAX_BYTES:
        raise ToolProblem(f"{shown} is {_mb(total)} MB; edit_file edits files up to "
                          f"{EDIT_MAX_BYTES // (1024 * 1024)} MB")
    if looks_binary(data):
        raise ToolProblem(f"{shown} looks binary ({total} bytes); edit_file only "
                          f"edits text")
    try:
        return data.decode("utf-8"), data
    except UnicodeDecodeError as exc:
        raise ToolProblem(f"{shown} is not valid UTF-8 text, so edit_file cannot "
                          f"rewrite it exactly") from exc


async def _existing_for_edit(ctx: ToolContext, path: str) -> str:
    """The jailed real path of a file edit_file may change (refusing a
    missing file, a directory, a symlink and anything in .git)."""
    facts = await ctx.adapter.resolve_facts(path, for_write=True)
    if not facts.exists:
        elsewhere = await _same_name(ctx, path)
        raise ToolProblem(f"{display_name(path)} does not exist"
                          + (elsewhere or "; use write_file to create a file"))
    return facts.real


async def _edit_prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    args = call.arguments
    path = args["path"]
    if args["old_text"] == args["new_text"]:
        raise ToolProblem("old_text and new_text are the same; there is nothing to change")
    real = await _existing_for_edit(ctx, path)
    rel = rel_path(ctx.adapter, real)
    content, raw = await _read_for_edit(ctx, path)
    plan, diff = await asyncio.to_thread(_plan_and_diff, content, args, rel)
    covered, reason = await write_coverage(ctx, path, plan.size,
                                           step_index=call.step_index)
    # The card says how many places change, before the diff (round 7).
    cls, preview = _write_approval(ctx, "edit_file", rel, diff, covered, reason,
                                   replacements=plan.count)
    return Prepared(call=call, approval_class=cls, preview=preview, mutating=True,
                    extra={"before_sha": _sha(raw), "covered": covered})


async def _edit_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    args = prepared.call.arguments
    path = args["path"]
    real = await _existing_for_edit(ctx, path)
    rel = rel_path(ctx.adapter, real)
    shown = display_name(rel)
    content, raw = await _read_for_edit(ctx, path)
    if prepared.approval_class and _sha(raw) != prepared.extra.get("before_sha"):
        raise ToolProblem(f"{shown} changed after the approval was asked for, so the "
                          f"approved edit was not applied. Read it again and retry.")
    plan, full_diff = await asyncio.to_thread(_plan_and_diff, content, args, rel)
    count, lines, after = plan.count, plan.lines, plan.size
    await _still_covered(ctx, prepared, path, rel, after)
    await ctx.adapter.write_text(path, plan.updated)
    _audit_file_edit(ctx, prepared, rel=rel, ok=True, bytes_before=len(raw),
                     bytes_after=after)
    diff = cap_diff_lines(full_diff.text)
    noun = "occurrence" if count == 1 else "occurrences"
    text = (f"Edited {shown}: replaced {count} {noun} "
            f"(line {_listed_lines(lines, count)}).{MOVED_NOTE if plan.moved else ''}"
            f"\n{_noted(full_diff.note, diff)}")
    # `lines` holds the first MATCH_LINES_LIMIT line numbers; replacements
    # is the full count, and lines_truncated says whether they differ.
    data = {"path": rel, "replacements": count, "lines": lines,
            "lines_truncated": len(lines) < count, "diff": diff,
            "bytes_before": len(raw), "bytes_after": after}
    if full_diff.note is not None:
        data["diff_note"] = full_diff.note
    return ToolOutput(text=text, ok=True, data=data, spillable=True)


# -- write_file -------------------------------------------------------------------------


async def _previous_content(ctx: ToolContext, path: str) -> dict:
    """What write_file is about to replace: {exists, text|None, note|None,
    fingerprint, raw|None, not_utf8}. `text` is None when the old content
    cannot be shown as an exact diff (binary, too large to load, or not
    valid UTF-8); `raw` is the old bytes when all of them were read."""
    facts = await ctx.adapter.resolve_facts(path, for_write=True)
    if not facts.exists:
        return {"exists": False, "text": None, "note": None, "fingerprint": None,
                "size": None, "real": facts.real, "raw": None, "not_utf8": False}
    data, total = await ctx.adapter.read_bytes(path, max_bytes=EDIT_MAX_BYTES)
    fingerprint = f"{_sha(data)}:{total}"
    text, not_utf8 = None, False
    if total > len(data):
        note = f"previous content not shown: {_mb(total)} MB"
        # Judged on the bytes read, exactly as read_file judges the same
        # first 4 MB (READ_CAP_BYTES == EDIT_MAX_BYTES): its notice promises
        # the U+FFFD refusal for this file, so the refusal must apply here
        # too. `cut`: a character the cap split in two is not a bad byte.
        not_utf8 = not looks_binary(data) and not decodes_as_utf8(data, cut=True)
    elif looks_binary(data):
        note = f"previous content was binary ({total} bytes)"
    else:
        try:
            # Strict: a lossy decode would put U+FFFD where the real bytes
            # are, and a diff against that hides what the write does to them.
            text, note = data.decode("utf-8"), None
        except UnicodeDecodeError:
            not_utf8 = True
            note = f"previous content is not valid UTF-8 ({total} bytes)"
    return {"exists": True, "text": text, "note": note, "fingerprint": fingerprint,
            "size": total, "real": facts.real,
            "raw": data if total == len(data) else None, "not_utf8": not_utf8}


def _refuse_lossy_write_back(rel: str, before: dict, content: str) -> None:
    """Refuse to write U+FFFD over a file that is not valid UTF-8.

    read_file shows each byte it cannot decode as U+FFFD. New content that
    still holds U+FFFD is, all but certainly, that lossy text written back,
    and it would replace those original bytes (a Latin-1 é, say) with
    EF BF BD for good, in lines the model never meant to touch."""
    if before["not_utf8"] and "�" in content:
        raise ToolProblem(
            f"{display_name(rel)} is not valid UTF-8, and the new content contains "
            f"U+FFFD, the character read_file shows for bytes it could not decode. "
            f"Writing it would replace the file's original bytes for good, so it was "
            f"not written. Write content without U+FFFD (for example the text "
            f"converted to proper UTF-8), or change the file with run_shell.")


def _content_bytes(args: dict) -> bytes:
    data = args["content"].encode("utf-8")
    if len(data) > WRITE_MAX_BYTES:
        raise ToolProblem(f"content is {_mb(len(data))} MB; write_file takes at most "
                          f"{WRITE_MAX_BYTES // (1024 * 1024)} MB")
    return data


async def _write_prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    args = call.arguments
    path = args["path"]
    data = _content_bytes(args)
    before = await _previous_content(ctx, path)
    rel = rel_path(ctx.adapter, before["real"])
    _refuse_lossy_write_back(rel, before, args["content"])
    diff = None
    if before["text"] is not None or not before["exists"]:
        # difflib over up to 4 MB: off the event loop (review round 6, conf8).
        diff = await asyncio.to_thread(file_diff, rel, before["text"],
                                       args["content"])
    covered, reason = await write_coverage(ctx, path, len(data),
                                           step_index=call.step_index)
    cls, preview = _write_approval(ctx, "write_file", rel, diff, covered, reason)
    if preview is not None and diff is None and before["note"]:
        # No diff on the card: say why, so "no diff" never reads as "no change".
        preview["note"] = f"{before['note']}; the file is replaced as a whole"
    return Prepared(call=call, approval_class=cls, preview=preview, mutating=True,
                    extra={"fingerprint": before["fingerprint"], "covered": covered})


async def _write_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    args = prepared.call.arguments
    path = args["path"]
    content = args["content"]
    data = _content_bytes(args)
    before = await _previous_content(ctx, path)
    rel = rel_path(ctx.adapter, before["real"])
    # The data keeps the real name; every sentence shows it as git lists it.
    shown = display_name(rel)
    if prepared.approval_class and before["fingerprint"] != prepared.extra.get("fingerprint"):
        raise ToolProblem(f"{shown} changed after the approval was asked for, so the "
                          f"approved write was not applied. Look at it again and retry.")
    _refuse_lossy_write_back(rel, before, content)
    full_diff = None
    if before["exists"] and before["raw"] != data and before["text"] is not None:
        # Worked out BEFORE the write, in a worker thread (difflib over up
        # to 4 MB, review round 6, conf8): after the write there is no
        # await left, so an interrupt can never land between a write that
        # happened and the result that says so.
        full_diff = await asyncio.to_thread(file_diff, rel, before["text"], content)
    await _still_covered(ctx, prepared, path, rel, len(data))
    await ctx.adapter.write_text(path, content)
    _audit_file_edit(ctx, prepared, rel=rel, ok=True, bytes_before=before["size"],
                     bytes_after=len(data))
    line_count = len(split_lines(content))
    lines_word = "line" if line_count == 1 else "lines"
    result = {"path": rel, "created": not before["exists"], "bytes_before": before["size"],
              "bytes_after": len(data), "lines": line_count,
              "changed": before["raw"] != data}
    if not before["exists"]:
        text = f"Created {shown} ({line_count} {lines_word})"
    elif before["raw"] == data:
        # Bytes, never decoded text: only equal bytes mean nothing changed.
        text = f"{shown} already had exactly this content; nothing changed"
    elif before["text"] is None:
        text = (f"Replaced {shown} ({before['note']}); it now has {line_count} "
                f"{lines_word}")
    else:
        diff = cap_diff_lines(full_diff.text)
        result["diff"] = diff
        if full_diff.note is not None:
            result["diff_note"] = full_diff.note
        text = f"Wrote {shown}:\n{_noted(full_diff.note, diff)}"
    return ToolOutput(text=text, ok=True, data=result, spillable=True)


# -- glob_files / grep_search ------------------------------------------------------------


async def _search_prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
    return Prepared(call=call, approval_class=approval_for(ctx, call.name),
                    parallel_safe=True)


async def _glob_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    args = prepared.call.arguments
    pattern, path = args["pattern"], args.get("path")
    files, truncated = await ctx.adapter.list_files(pattern, path, limit=GLOB_LIMIT)
    data = {"pattern": pattern, "path": path, "count": len(files), "truncated": truncated}
    if not files:
        where = f" under {display_name(path)}" if path else ""
        return ToolOutput(text=f"No files match {pattern!r}{where}.", ok=True,
                          data=data, spillable=True)
    # One name per line, each as git lists it: a name holding a newline
    # must not read as two entries (review round 6, conf9). The data keeps
    # no names, only the count.
    text = "\n".join(display_name(name) for name in files)
    if truncated:
        text += (f"\n[showing the first {GLOB_LIMIT} matches; narrow the pattern "
                 f"or the path]")
    return ToolOutput(text=text, ok=True, data=data, spillable=True)


def _grep_line(file: str, number: int, text: str) -> str:
    """One match as `name:line: text`. The NAME is shown as git lists it
    (display_name), so a file named "x\\nsrc/app.py" cannot print a line
    that reads as a match in src/app.py (review round 6, conf9). The
    matched text is the file's own content and is shown as it is."""
    line = f"{display_name(file)}:{number}: {text.rstrip()}"
    if len(line) > GREP_LINE_CAP:
        line = line[:GREP_LINE_CAP] + LINE_TRUNCATED
    return line


async def _refuse_binary_file(ctx: ToolContext, path: str) -> None:
    """The search engines pass over a binary file without a word. In a folder
    that is what the description says; for one file asked for by name, "No
    matches" would claim it was searched."""
    facts = await ctx.adapter.resolve_facts(path)
    if not facts.is_file:
        return
    data, total = await ctx.adapter.read_bytes(path, max_bytes=READ_CAP_BYTES)
    if looks_binary(data):
        raise ToolProblem(f"{display_name(path)} looks binary ({total} bytes); not searched")


async def _grep_run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    args = prepared.call.arguments
    pattern = args["pattern"]
    limit = args.get("max_results", 100)
    try:
        matches, truncated, engine = await ctx.adapter.grep(
            pattern, args.get("path"), args.get("glob"), limit)
        stopped = None
    except SearchIncomplete as exc:
        if not exc.matches:
            raise  # nothing found before it stopped: an error, never "No matches"
        # Some matches, but the files it did not reach were not searched.
        matches, truncated, engine, stopped = exc.matches, True, exc.engine, str(exc)
    data = {"pattern": pattern, "count": len(matches), "truncated": truncated,
            "engine": engine}
    if stopped is not None:
        data["incomplete"] = True
    # Only a remote box without rg searches with grep -r; say what that
    # changes, so "No matches" or a match in an ignored file reads right.
    fallback = f"\n{GREP_FALLBACK_NOTE}" if engine == "grep" else ""
    if not matches:
        if args.get("path"):
            await _refuse_binary_file(ctx, args["path"])
        return ToolOutput(text=f"No matches for {pattern!r}.{fallback}", ok=True,
                          data=data, spillable=True)
    text = "\n".join(_grep_line(f, n, t) for f, n, t in matches)
    if stopped is not None:
        # Cut by the clock, or some listed file (or a line too long to
        # hold) was not searched: either way not every file was covered.
        text += (f"\n[the search did not cover every file ({stopped}); these "
                 f"results are incomplete]")
    elif truncated:
        # Never advise raising max_results past its maximum: that call
        # would be refused (review round 6, a refusal's advice must work).
        raise_it = ", or raise max_results" if limit < GREP_MAX_RESULTS else ""
        text += (f"\n[stopped at {limit} matches; narrow the pattern, path or "
                 f"glob{raise_it}]")
    return ToolOutput(text=text + fallback, ok=True, data=data, spillable=True)


# -- the tools ---------------------------------------------------------------------------


def tools(workspace_kind: str) -> list[Tool]:
    """The file tools for a session of this kind. A session with no
    workspace gets read_file only, described as @scratch-only."""
    read_description = (READ_FILE_DESCRIPTION_NO_WORKSPACE if workspace_kind == "none"
                        else READ_FILE_DESCRIPTION)
    read = Tool("read_file", read_description, READ_FILE_PARAMS, _read_prepare,
                _read_run, spillable=False)
    if workspace_kind == "none":
        return [read]
    return [
        read,
        Tool("edit_file", EDIT_FILE_DESCRIPTION, EDIT_FILE_PARAMS, _edit_prepare, _edit_run),
        Tool("write_file", WRITE_FILE_DESCRIPTION, WRITE_FILE_PARAMS, _write_prepare,
             _write_run),
        Tool("glob_files", GLOB_FILES_DESCRIPTION, GLOB_FILES_PARAMS, _search_prepare,
             _glob_run),
        Tool("grep_search", GREP_SEARCH_DESCRIPTION, GREP_SEARCH_PARAMS, _search_prepare,
             _grep_run),
    ]
