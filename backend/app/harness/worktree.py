"""Private copies of a workspace, and merging one back (Phases 120 and 134).

A coding helper (swarm.py) and every run of a model comparison
(eval_runner.py) work in a copy of the folder, so parallel workers never
overwrite each other or the person's own files. A copy is a detached git
worktree of the same repository, under `<scratch>/worktrees/<id>` on this
machine or `REMOTE_WORKTREE_BASE/<id>` on a GPU instance.

What a copy holds is the folder AS IT IS when the copy is made: edits that
are not committed and new files included (phase 134: it used to be the last
commit, so a helper worked on code its coordinator had already changed).
Left out, and named in WorktreeInfo.not_copied: nested repositories,
submodules' files and untracked files too large to checkpoint. Files git
ignores (.env, node_modules, virtual environments) are never copied.

Merging a copy's changes back into the folder (integrate_worktree) is the
rollback machinery used forwards, and keeps its promises (checkpoints.py):
- every git call goes through `adapter.git`: the pinned repository, a
  scrubbed environment, no hook, no filter, no program from a config;
- file bytes are taken and written exactly as they are, through the
  workspace jail; text that is not UTF-8 and CR LF line ends survive;
- the folder's current state is saved in a safety checkpoint first, and a
  merge that cannot save it does not start;
- nothing is written unless EVERY changed file merges: a conflict is
  reported per file, with its reason, and the folder is left as it was;
- the user's index, HEAD, branches and stash are never touched.

What each file gets, comparing the copy's starting point (base), the copy
(mine) and the folder (yours): only mine changed -> mine; both the same ->
nothing to do; both changed -> a line-by-line three-way merge of text, else
a conflict.

What this module must never do: decide who may do any of this (swarm.py and
the runtime do), delete a folder outside the two directories above, or run
`git worktree prune` (it also forgets the user's own worktrees whose drive
is not connected right now).
"""

from __future__ import annotations

import asyncio
import logging
import os
import posixpath
import re
import shlex
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from app.brains import which_with_fallback
from app.harness.checkpoints import (
    DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
    GIT_TIMEOUT_SECONDS,
    REASON_NESTED,
    RollbackProgress,
    _enc,
    _git,
    _hash_by_name,
    _names_between,
    _read_into_store,
    _snapshot_tree,
    _Snapshot,
    _under_any,
    apply_tree,
    checkpoint_support,
    filter_neutralizers,
    rollback_outcome,
    store_checkpoint,
    temp_index,
)
from app.harness.context_engine import display_name
from app.harness.workspace import (
    GIT_ENV,
    LITERAL_PATHSPECS,
    MANIFOLD_GIT_IDENTITY,
    LocalExecutor,
    LocalWorkspaceAdapter,
    WorkspaceAdapter,
    WorkspaceError,
    WorkspaceUnavailable,
    _split_z,
    git_argv,
)

logger = logging.getLogger("manifold.harness.worktree")

REMOTE_WORKTREE_BASE = "/workspace/ephemeral/manifold-worktrees"
# What a copy started from, and what of it is already merged: refs, so git
# never cleans those commits up while the copy exists.
WORKTREE_REF_PREFIX = "refs/manifold/worktrees"
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")
# Making or deleting a copy writes or removes every file of the repository.
COPY_TIMEOUT_SECONDS = 600.0
# A file both sides changed is merged line by line up to this size.
MERGE_MAX_FILE_BYTES = 10_000_000
# Names of ignored files in a copy, listed in a merge's result.
IGNORED_SHOWN = 20

_PLAIN_DIFF = ("--no-ext-diff", "--no-textconv", "--no-renames", "--no-color")

REASON_SUBMODULE = "inside a submodule"
REASON_IGNORED_KEPT = "git ignores it, so it was not deleted"

_ABSENT = "000000"
_GITLINK = "160000"
_FILE_MODES = ("100644", "100755")


class WorktreeError(RuntimeError):
    """A copy could not be made, read, merged or removed. The message says
    what did and did not happen."""


@dataclass(frozen=True)
class WorktreeInfo:
    path: str
    base_commit: str                # a commit holding exactly what the copy started with
    kind: str                       # "local" | "remote_gpu"
    not_copied: list[dict] = field(default_factory=list)      # [{path, reason}]


@dataclass(frozen=True)
class WorktreeDiff:
    base_commit: str
    tree: str                       # the copy as it was when this was made
    has_changes: bool
    diff_stat: str
    files_changed: list[dict]       # [{status, path}]
    patch: str                      # "" unless asked for
    not_included: list[dict]        # changes a merge cannot bring over: [{path, reason}]


@dataclass(frozen=True)
class IntegrationResult:
    # "done", "nothing" (no change to bring over) and "conflict" are the
    # normal answers. "partial", "unknown" and "unchanged" are a merge the
    # workspace failed under, in rollback_outcome's words.
    outcome: str
    files_changed: list[dict]       # what the merge wrote or deleted: [{status, path}]
    conflicts: list[dict]           # [{path, reason}]
    left_out: list[dict]            # named, not brought over: [{path, reason}]
    ignored: list[str]              # files git ignores in the copy (at most IGNORED_SHOWN)
    ignored_count: int
    errors: list[dict]              # [{path or None, error}]
    tree: str                       # the state of the copy this was about
    checkpoint: dict | None         # the safety checkpoint (create_checkpoint's dict)
    integrated_commit: str | None   # what the next merge of this copy starts from
    helper_changed: bool            # False: the copy is as it was at the last merge

    @property
    def applied(self) -> bool:
        return self.outcome in ("done", "nothing")


def _validate_id(worktree_id: str) -> str:
    if not _SAFE_ID_RE.match(worktree_id):
        raise WorktreeError(f"invalid id for a private copy: {worktree_id!r}")
    return worktree_id


def local_worktree_dir(scratch_root: Path, worktree_id: str) -> Path:
    _validate_id(worktree_id)
    base = (Path(scratch_root).resolve() / "worktrees").resolve()
    target = (base / worktree_id).resolve()
    if target.parent != base:
        raise WorktreeError("worktree path escapes scratch worktrees directory")
    return target


def remote_worktree_dir(worktree_id: str) -> str:
    _validate_id(worktree_id)
    return posixpath.join(REMOTE_WORKTREE_BASE, worktree_id)


def _ref(worktree_id: str, name: str) -> str:
    return f"{WORKTREE_REF_PREFIX}/{_validate_id(worktree_id)}/{name}"


def _id_of(worktree_path: str) -> str:
    return _validate_id(posixpath.basename(str(worktree_path)))


async def copy_problem(adapter: WorkspaceAdapter) -> str | None:
    """Why no private copy of this workspace can be made, or None. The same
    rule as for checkpoints: from a subfolder of a repository git would copy
    the whole repository, which is more than the session was given."""
    ok, reason = await checkpoint_support(adapter)
    return None if ok else reason


# -- making a copy -----------------------------------------------------------------------


async def folder_commit(adapter: WorkspaceAdapter, *,
                        max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                        ) -> tuple[str, list[dict]]:
    """(a commit holding the folder exactly as it is now, what it could not
    hold). HEAD itself when nothing differs from it."""
    snapshot = await _snapshot_tree(adapter, max_file_bytes=max_file_bytes)
    commit = await _commit_of(adapter, snapshot,
                              "manifold: the folder as it was, unsaved work included")
    return commit, snapshot.not_checkpointed


async def _commit_of(adapter: WorkspaceAdapter, snapshot: _Snapshot, message: str) -> str:
    if snapshot.base:
        head_tree = (await _git(adapter, ["rev-parse", "--verify", "-q",
                                          f"{snapshot.base}^{{tree}}"])).stdout.strip()
        if head_tree == snapshot.tree:
            return snapshot.base
    parent = ["-p", snapshot.base] if snapshot.base else []
    return (await _git(adapter, ["commit-tree", snapshot.tree, *parent, "-m", message],
                       env=MANIFOLD_GIT_IDENTITY)).stdout.strip()


async def _exact_checkout(adapter: WorkspaceAdapter) -> tuple[list[str], dict[str, str]]:
    """Options and environment under which a checkout writes the stored
    bytes as they are: no filter, no line-end conversion, no $Id$. git
    before 2.41 does not know GIT_ATTR_SOURCE and may still convert; the
    copy's base is taken from the copy itself for that reason."""
    empty_tree = (await _git(adapter, ["hash-object", "-w", "-t", "tree", "--stdin"],
                             stdin=b"")).stdout.strip()
    options = [*(await filter_neutralizers(adapter)),
               "-c", "core.attributesFile=/dev/null",
               "-c", "core.autocrlf=false", "-c", "core.eol=lf"]
    return options, {"GIT_ATTR_SOURCE": empty_tree}


async def create_worktree(parent: WorkspaceAdapter, worktree_id: str, *,
                          scratch_root: Path, base_commit: str | None = None,
                          max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                          ) -> WorktreeInfo:
    """Make the private copy `worktree_id` of `parent`'s folder: the folder
    as it is now, or the commit `base_commit`."""
    target = (str(local_worktree_dir(scratch_root, worktree_id)) if parent.kind == "local"
              else remote_worktree_dir(worktree_id))
    started = False                 # from then on, what is at `target` is ours
    try:
        problem = await copy_problem(parent)
        if problem is not None:
            raise WorktreeError(f"no private copy can be made: {problem}")
        if base_commit is None:
            start, not_copied = await folder_commit(parent, max_file_bytes=max_file_bytes)
        else:
            start, not_copied = await resolve_commit(parent, base_commit), []
        if parent.kind == "local":
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(target):
                raise WorktreeError(f"a private copy already exists at {target}")
        options, env = await _exact_checkout(parent)
        started = True
        made = await parent.git([*options, "worktree", "add", "--detach", target, start],
                                env=env, timeout=COPY_TIMEOUT_SECONDS)
        if made.timed_out or made.exit_code != 0:
            why = "it timed out" if made.timed_out else made.stderr.strip()[-500:]
            raise WorktreeError(f"the private copy could not be made: {why}")
        # What the copy holds, asked of the copy: a file system that cannot
        # hold two names that differ in case, or an older git's line-end
        # conversion, must never look like the helper's own change later.
        copy = parent.sibling(target)
        held = await _snapshot_tree(copy, max_file_bytes=max_file_bytes)
        start_tree = (await _git(parent, ["rev-parse", "--verify", "-q",
                                          f"{start}^{{tree}}"])).stdout.strip()
        base = start if held.tree == start_tree else await _commit_of(
            copy, held, "manifold: a private copy as it was when it was made")
        await _git(parent, ["update-ref", _ref(worktree_id, "base"), base])
    except BaseException as exc:            # a cancelled call leaves no half copy either
        if started:
            await _discard_quietly(parent, target, scratch_root)
        if isinstance(exc, (WorkspaceError, OSError)):
            raise WorktreeError(f"the private copy could not be made: {exc}") from exc
        raise
    return WorktreeInfo(path=target, base_commit=base, kind=parent.kind,
                        not_copied=not_copied)


async def resolve_commit(adapter: WorkspaceAdapter, name: str) -> str:
    """The commit id `name` stands for (WorktreeError when there is none)."""
    name = name.strip()
    found = None
    if name and not name.startswith("-"):           # never read as an option
        found = await adapter.git(["rev-parse", "--verify", "-q", f"{name}^{{commit}}"],
                                  timeout=GIT_TIMEOUT_SECONDS, acting=False)
    if found is None or found.exit_code != 0 or not found.stdout.strip():
        raise WorktreeError(f"commit {name!r} does not exist in this repository")
    return found.stdout.strip()


async def keep_commit(adapter: WorkspaceAdapter, worktree_id: str, name: str,
                      commit: str) -> str:
    """Point a ref at `commit`, so git keeps it. Returns the ref."""
    ref = _ref(worktree_id, name)
    await _git(adapter, ["update-ref", ref, commit])
    return ref


# -- what changed in a copy ----------------------------------------------------------------


async def worktree_diff(copy: WorkspaceAdapter, base_commit: str, *, patch: bool = False,
                        max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                        max_patch_bytes: int = 8_000_000) -> WorktreeDiff:
    """What the copy holds that `base_commit` does not, new files included.
    Tree against tree, so no filter runs and nothing is converted."""
    try:
        now = await _snapshot_tree(copy, max_file_bytes=max_file_bytes)
        files = await _names_between(copy, base_commit, now.tree)
        stat = text = ""
        if files:
            stat = (await _git(copy, ["diff-tree", "-r", "--stat", *_PLAIN_DIFF, base_commit,
                                      now.tree])).stdout_bytes.decode("utf-8", "replace")
            if patch:
                text = await patch_between(copy, base_commit, now.tree,
                                           max_bytes=max_patch_bytes)
        left = await _not_included(copy, now)
    except (WorkspaceError, OSError) as exc:
        raise WorktreeError(f"the private copy could not be read: {exc}") from exc
    return WorktreeDiff(base_commit=base_commit, tree=now.tree, has_changes=bool(files),
                        diff_stat=stat.strip(), files_changed=files, patch=text,
                        not_included=left)


async def patch_between(adapter: WorkspaceAdapter, old: str, new: str,
                        paths: list[str] | None = None, *, max_bytes: int) -> str:
    """The diff from one tree to another, to be read, not applied: text that
    is not UTF-8 is shown with replacement characters. `paths`: only these."""
    only = ["--", *paths] if paths else []
    try:
        shown = await adapter.git([LITERAL_PATHSPECS, "diff-tree", "-r", "-p", *_PLAIN_DIFF,
                                   old, new, *only], timeout=GIT_TIMEOUT_SECONDS,
                                  max_output_bytes=max_bytes, acting=False)
    except (WorkspaceError, OSError) as exc:
        raise WorktreeError(f"the changes could not be read: {exc}") from exc
    if shown.exit_code != 0 and not shown.truncated:
        raise WorktreeError(f"the changes could not be read: {shown.stderr.strip()[-300:]}")
    text = shown.stdout_bytes.decode("utf-8", "replace")
    if shown.truncated:
        text += "\n[the rest of this diff is not shown: it is too long]\n"
    return text


async def _not_included(copy: WorkspaceAdapter, snapshot: _Snapshot) -> list[dict]:
    """What is in the copy and no snapshot of it can hold: a repository the
    helper made or cloned there, a file too large. A submodule counts only
    when the helper filled it in: a new worktree has just its empty folder."""
    rows = snapshot.not_checkpointed
    nested = [row["path"] for row in rows if row["reason"] == REASON_NESTED]
    if not nested:
        return list(rows)
    listed = await _git(copy, ["ls-tree", "-r", "-z", "--full-tree", snapshot.tree])
    submodules = {record.partition("\t")[2] for record in _split_z(listed.stdout_bytes)
                  if record.startswith(_GITLINK)}
    filled = {path for path, info in zip(nested, await copy.stat_paths(nested))
              if info.get("has_git")}
    return [row for row in rows if row["path"] not in submodules or row["path"] in filled]


async def _ignored_files(copy: WorkspaceAdapter) -> list[str]:
    """Files and folders in the copy that git ignores. The copy started with
    none, so the helper (or a command it ran) made every one of them."""
    found = await copy.git(["ls-files", "-z", "-o", "-i", "--exclude-standard",
                            "--directory"], timeout=GIT_TIMEOUT_SECONDS, acting=False)
    return _split_z(found.stdout_bytes) if found.exit_code == 0 else []


# -- merging a copy back -------------------------------------------------------------------


@dataclass(frozen=True)
class _Side:
    """One file in one state; `mode` _ABSENT: it is not there."""
    mode: str
    sha: str

    @property
    def absent(self) -> bool:
        return self.mode == _ABSENT


_NOTHING = _Side(_ABSENT, "")


@dataclass
class _Plan:
    helper_changed: bool = False        # anything at all since `base`
    write: dict[str, _Side] = field(default_factory=dict)
    delete: list[str] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    left_out: list[dict] = field(default_factory=list)

    def conflict(self, path: str, reason: str) -> None:
        self.conflicts.append({"path": path, "reason": reason})


async def _changes(adapter: WorkspaceAdapter, old: str, new: str
                   ) -> dict[str, tuple[_Side, _Side]]:
    """path -> (before, after) for every file that differs between two trees."""
    raw = await _git(adapter, ["diff-tree", "-r", "-z", "--raw", "--no-abbrev",
                               "--no-commit-id", "--no-renames", "--no-ext-diff",
                               "--no-textconv", old, new])
    records = _split_z(raw.stdout_bytes)
    out: dict[str, tuple[_Side, _Side]] = {}
    for i in range(0, len(records) - 1, 2):
        before_mode, after_mode, before, after, _status = records[i].lstrip(":").split(" ")
        out[records[i + 1]] = (
            _NOTHING if before_mode == _ABSENT else _Side(before_mode, before),
            _NOTHING if after_mode == _ABSENT else _Side(after_mode, after))
    return out


async def _merged_text(parent: WorkspaceAdapter, base: _Side, mine: _Side, yours: _Side
                       ) -> tuple[_Side | None, str]:
    """(the merged file, "") or (None, why it cannot be merged)."""
    if not all(side.mode in _FILE_MODES for side in (base, mine, yours)):
        return None, "both sides changed it, and it is not a plain file on both"
    mode = mine.mode if mine.mode != base.mode else yours.mode
    if mine.sha == yours.sha or yours.sha == base.sha:
        return _Side(mode, mine.sha), ""       # only the execute bit differs on one side
    if mine.sha == base.sha:
        return _Side(mode, yours.sha), ""
    texts = []
    for side in (yours, base, mine):
        size = int((await _git(parent, ["cat-file", "-s", side.sha])).stdout.strip())
        if size > MERGE_MAX_FILE_BYTES:
            return None, "both sides changed it, and it is too large to merge line by line"
        # Room above the file's own size: on a GPU instance the wrapper's
        # marks count as output too.
        texts.append((await _git(parent, ["cat-file", "blob", side.sha],
                                 max_output_bytes=size + 65536)).stdout_bytes)
    # On this machine, in a private folder, for a remote workspace too: the
    # merge is a function of three texts, and needs nothing of the instance.
    folder = tempfile.mkdtemp(prefix="manifold-merge-")
    try:
        for name, text in zip(("yours", "base", "mine"), texts):
            Path(folder, name).write_bytes(text)
        merged = await LocalExecutor().run(
            git_argv(["merge-file", "-p", "-q", "yours", "base", "mine"],
                     git=which_with_fallback("git") or "git"),
            cwd=folder, timeout=GIT_TIMEOUT_SECONDS, env=GIT_ENV,
            max_output_bytes=sum(map(len, texts)) + 65536)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if merged.exit_code != 0 or merged.timed_out or merged.truncated:
        text = merged.exit_code is not None and 0 < merged.exit_code < 128
        return None, ("both sides changed the same lines" if text else
                      "both sides changed it, and it could not be merged as text")
    stored = await _git(parent, ["hash-object", "-w", "--stdin"], stdin=merged.stdout_bytes)
    return _Side(mode, stored.stdout.strip()), ""


async def _plan(parent: WorkspaceAdapter, base_commit: str, mine_tree: str,
                yours: _Snapshot) -> _Plan:
    """What bringing base -> mine into `yours` would write and delete, and
    every reason it cannot. Changes no file."""
    changed = await _changes(parent, base_commit, mine_tree)
    plan = _Plan(helper_changed=bool(changed))
    theirs = await _changes(parent, base_commit, yours.tree)
    nested = {row["path"] for row in yours.not_checkpointed if row["reason"] == REASON_NESTED}
    submodules = {path for path, sides in {**changed, **theirs}.items()
                  if _GITLINK in (sides[0].mode, sides[1].mode)}
    for path, (base, mine) in sorted(changed.items()):
        now = theirs[path][1] if path in theirs else base
        if _under_any(path, submodules):
            plan.left_out.append({"path": path, "reason": REASON_SUBMODULE})
        elif _under_any(path, nested):
            plan.conflict(path, "it is inside another git repository in this folder")
        elif now == mine:
            continue                                    # the folder has it already
        elif now == base:
            if mine.absent:
                plan.delete.append(path)
            else:
                plan.write[path] = mine
        elif mine.absent:
            plan.conflict(path, "the helper deleted it, and it was changed here since")
        elif now.absent:
            plan.conflict(path, "the helper changed it, and it was deleted here since")
        elif base.absent:
            plan.conflict(path, "both sides added it, with different content")
        else:
            merged, why = await _merged_text(parent, base, mine, now)
            if merged is None:
                plan.conflict(path, why)
            elif merged != now:
                plan.write[path] = merged
    await _check_places(parent, plan, yours)
    return plan


async def _check_places(parent: WorkspaceAdapter, plan: _Plan, yours: _Snapshot) -> None:
    """Turn a write into a conflict when something the snapshot does not
    hold is already in its place: an ignored or too large file, a folder,
    or a file where a folder must go."""
    if not plan.write:
        return
    listed = await _git(parent, ["ls-tree", "-r", "-z", "--name-only", "--full-tree",
                                 yours.tree])
    held = set(_split_z(listed.stdout_bytes))
    leaving = set(plan.delete)
    new = [path for path in plan.write if path not in held]
    for path, info in zip(new, await parent.stat_paths(new)):
        kind = info.get("t")
        why = None
        if info.get("git_dir"):
            why = "it is inside a git directory"
        elif kind == "dir":
            if not await _only_leaving(parent, path, held, leaving):
                why = "a folder with that name is already here"
        elif kind == "blocked":
            parts = path.split("/")
            above = {"/".join(parts[:i]) for i in range(1, len(parts))}
            if not above & leaving:
                why = "a file is already here where its folder must go"
        elif kind != "missing":
            why = ("a file with that name is already here (git ignores it, it is too "
                   "large, or it may not be read)")
        if why is not None:
            del plan.write[path]
            plan.conflict(path, why)


async def _only_leaving(parent: WorkspaceAdapter, folder: str, held: set[str],
                        leaving: set[str]) -> bool:
    """Would the merge's own deletions empty `folder`? Files git ignores
    count: they would stay, and so would the folder."""
    inside = {name for name in held if name.startswith(folder + "/")}
    others = await _git(parent, [LITERAL_PATHSPECS, "ls-files", "-z", "-o", "--", folder])
    return bool(inside) and not (inside | set(_split_z(others.stdout_bytes))) - leaving


async def _sides_now(adapter: WorkspaceAdapter, paths: list[str]) -> dict[str, _Side]:
    """What is on disk at each path at this moment."""
    infos = dict(zip(paths, await adapter.stat_paths(paths)))
    out = {path: _NOTHING for path in paths}
    regular = [(path, "100755" if info.get("x") else "100644")
               for path, info in infos.items() if info.get("t") == "file"]
    links = {path: info["target"] for path, info in infos.items() if info.get("t") == "link"}
    if regular and isinstance(adapter, LocalWorkspaceAdapter):
        for path, got in await _read_into_store(adapter, regular, infos, capped=set(),
                                                max_file_bytes=0):
            if got["t"] == "file":
                out[path] = _Side(got["mode"], got["sha"])
            elif got["t"] == "link":
                links[path] = got["target"]
    elif regular:
        for mode, sha, path in await _hash_by_name(adapter, regular):
            out[path] = _Side(mode, sha)
    for path, target in links.items():
        stored = await _git(adapter, ["hash-object", "-w", "--stdin"], stdin=target)
        out[path] = _Side("120000", stored.stdout.strip())
    return out


async def _changed_meanwhile(parent: WorkspaceAdapter, plan: _Plan, tree: str) -> list[str]:
    """The planned paths that are no longer as the snapshot `tree` has them.
    Planning takes a moment, and the folder is the person's own: a file
    they saved meanwhile must not be overwritten by a merge of its old text."""
    paths = [*plan.write, *plan.delete]
    listed = await _git(parent, ["ls-tree", "-r", "-z", "--full-tree", tree])
    wanted = dict.fromkeys(paths, _NOTHING)
    for record in _split_z(listed.stdout_bytes):
        meta, _, path = record.partition("\t")
        if path in wanted:
            mode, _kind, sha = meta.split(" ")
            wanted[path] = _Side(mode, sha)
    now = await _sides_now(parent, paths)
    return [path for path in paths if now[path] != wanted[path]]


async def _tree_with(adapter: WorkspaceAdapter, tree: str, plan: _Plan) -> str:
    async with temp_index(adapter) as env:
        await _git(adapter, ["read-tree", tree], env=env)
        if plan.delete:
            await _git(adapter, ["update-index", "-z", "--force-remove", "--stdin"], env=env,
                       stdin=b"".join(_enc(path) + b"\0" for path in plan.delete))
        if plan.write:
            await _git(adapter, ["update-index", "-z", "--add", "--replace", "--index-info"],
                       env=env, stdin=b"".join(
                           f"{side.mode} {side.sha}\t".encode() + _enc(path) + b"\0"
                           for path, side in plan.write.items()))
        return (await _git(adapter, ["write-tree"], env=env)).stdout.strip()


async def integrate_worktree(parent: WorkspaceAdapter, copy: WorkspaceAdapter,
                             base_commit: str, *, session_id: str, step_index: int,
                             tree: str | None = None,
                             progress: RollbackProgress | None = None,
                             max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                             ) -> IntegrationResult:
    """Merge what the copy changed since `base_commit` into the folder.

    `tree`: merge exactly this earlier state of the copy (what a person
    approved), not what it holds now. The safety checkpoint is stored under
    `session_id` and `step_index`, as `progress.safety`. Raises
    WorktreeError only while no file has been changed.
    """
    progress = progress if progress is not None else RollbackProgress()
    progress.action, progress.verb = "merge", "written"
    try:
        problem = await copy_problem(parent)
        if problem is not None:
            raise WorktreeError(f"nothing was merged, because it could not be undone: "
                                f"{problem}")
        mine = await _snapshot_tree(copy, max_file_bytes=max_file_bytes)
        mine_tree = tree or mine.tree
        yours = await _snapshot_tree(parent, max_file_bytes=max_file_bytes)
        plan = await _plan(parent, base_commit, mine_tree, yours)
        ignored = await _ignored_files(copy)
        left_out = await _not_included(copy, mine) + plan.left_out

        def answer(outcome: str, **more) -> IntegrationResult:
            return IntegrationResult(**{
                "outcome": outcome, "files_changed": [], "conflicts": plan.conflicts,
                "left_out": left_out, "ignored": ignored[:IGNORED_SHOWN],
                "ignored_count": len(ignored), "errors": [], "tree": mine_tree,
                "checkpoint": None, "integrated_commit": None,
                "helper_changed": plan.helper_changed, **more})

        if plan.conflicts:
            return answer("conflict")
        if not plan.helper_changed:
            return answer("nothing")
        merged = (await _git(parent, ["commit-tree", mine_tree, "-p", base_commit, "-m",
                                      "manifold: a private copy, as it was merged"],
                             env=MANIFOLD_GIT_IDENTITY)).stdout.strip()
        if not plan.write and not plan.delete:
            await keep_commit(parent, _id_of(copy.root), f"merged/{merged}", merged)
            return answer("nothing", integrated_commit=merged)
        target = await _tree_with(parent, yours.tree, plan)
        files = await _names_between(parent, yours.tree, target)
        for path in await _changed_meanwhile(parent, plan, yours.tree):
            plan.conflict(path, "it was changed here while the merge was being prepared; "
                                "try again")
        if plan.conflicts:
            return answer("conflict")
        progress.safety = await store_checkpoint(parent, yours, session_id, step_index,
                                                 kind="pre_integrate")
    except (WorkspaceError, OSError) as exc:
        if isinstance(exc, WorkspaceUnavailable):
            raise WorktreeError(f"nothing was merged: the workspace cannot be reached "
                                f"({exc})") from exc
        raise WorktreeError(f"nothing was merged: {exc}") from exc

    result = await apply_tree(parent, target, progress)
    outcome = rollback_outcome(result)
    wrote = set(result["restored_files"]) | set(result["removed_files"])
    left_out += [{"path": path, "reason": REASON_IGNORED_KEPT}
                 for path in result["kept_ignored"]]
    if outcome == "done":
        try:
            await keep_commit(parent, _id_of(copy.root), f"merged/{merged}", merged)
        except (WorkspaceError, OSError):
            logger.warning("the merge of %s is done, but its ref could not be written",
                           copy.root, exc_info=True)
    return answer(outcome, files_changed=[row for row in files if row["path"] in wrote],
                  errors=result["errors"], checkpoint=result["safety_checkpoint"],
                  integrated_commit=merged if outcome == "done" else None)


# -- removing a copy -----------------------------------------------------------------------


def _check_removable(kind: str, path: str, scratch_root: Path) -> None:
    if kind == "local":
        base = (Path(scratch_root).resolve() / "worktrees").resolve()
        if Path(path).resolve().parent != base:
            raise WorktreeError(f"refusing to remove a folder outside {base}: {path}")
    elif posixpath.dirname(posixpath.normpath(path)) != REMOTE_WORKTREE_BASE:
        raise WorktreeError(f"refusing to remove a folder outside {REMOTE_WORKTREE_BASE}")
    _id_of(path)


def _delete_folder(path: str) -> None:
    """rmtree that also gets past read-only folders (a Go module cache)."""
    def writable_and_again(func, name, _exc):
        for folder in (os.path.dirname(name), name):
            if os.path.isdir(folder) and not os.path.islink(folder):
                os.chmod(folder, 0o700)
        func(name)
    shutil.rmtree(path, onerror=writable_and_again)


async def remove_worktree(parent: WorkspaceAdapter, worktree_path: str, *,
                          scratch_root: Path) -> None:
    """Delete a copy, git's record of it and its refs. Returns only when the
    folder is gone; anything else is a WorktreeError. Safe to repeat."""
    _check_removable(parent.kind, worktree_path, scratch_root)

    async def git_forgets(args: list[str]) -> str:
        # The repository may be gone or moved by now. The copy is ours to
        # delete all the same; what git remembers of it then does not matter.
        try:
            return (await parent.git(args, timeout=COPY_TIMEOUT_SECONDS)).stdout
        except (WorkspaceError, OSError) as exc:
            if parent.kind != "local":
                raise
            logger.info("git could not forget %s: %s", worktree_path, exc)
            return ""

    removal = ["worktree", "remove", "--force", worktree_path]
    try:
        await git_forgets(removal)
        if parent.kind == "local":
            if os.path.lexists(worktree_path):
                await asyncio.to_thread(_delete_folder, worktree_path)
                await git_forgets(removal)      # its folder is gone: only the record is left
        else:
            gone = await parent.shell(f"rm -rf -- {shlex.quote(worktree_path)}",
                                      timeout=COPY_TIMEOUT_SECONDS)
            if gone.exit_code != 0:
                raise WorktreeError(f"the private copy at {worktree_path} could not be "
                                    f"deleted: {gone.stderr.strip()[-300:]}")
            await git_forgets(removal)
        worktree_id = _id_of(worktree_path)
        refs = await git_forgets(["for-each-ref", "--format=%(refname)",
                                  f"{WORKTREE_REF_PREFIX}/{worktree_id}/"])
        for ref in refs.split():
            if ref != _ref(worktree_id, "discarded"):        # save_unmerged's
                await git_forgets(["update-ref", "-d", ref])
    except (WorkspaceError, OSError) as exc:
        raise WorktreeError(f"the private copy at {worktree_path} could not be deleted: "
                            f"{exc}") from exc


async def _discard_quietly(parent: WorkspaceAdapter, path: str, scratch_root: Path) -> None:
    try:
        await remove_worktree(parent, path, scratch_root=scratch_root)
    except Exception:
        logger.warning("a private copy that failed to start was left at %s", path,
                       exc_info=True)


async def save_unmerged(copy: WorkspaceAdapter, base_commit: str, *,
                        max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES
                        ) -> str | None:
    """Before a copy is thrown away: a commit holding its work, kept under a
    ref that outlives it, or None when it holds nothing new. WorktreeError
    when that cannot be told, or the copy holds something no commit can (a
    repository of its own, a huge file): then the copy must stay."""
    if copy.kind == "local" and not os.path.isdir(copy.root):
        return None                             # somebody deleted it already
    try:
        now = await _snapshot_tree(copy, max_file_bytes=max_file_bytes)
        left = await _not_included(copy, now)
        if left:
            raise WorktreeError("it holds work that cannot be saved first: " + ", ".join(
                f"{display_name(row['path'])} ({row['reason']})" for row in left[:10]))
        if not await _names_between(copy, base_commit, now.tree):
            return None
        saved = (await _git(copy, ["commit-tree", now.tree, "-p", base_commit, "-m",
                                   "manifold: a helper's work that was not merged"],
                            env=MANIFOLD_GIT_IDENTITY)).stdout.strip()
        await keep_commit(copy, _id_of(copy.root), "discarded", saved)
        return saved
    except (WorkspaceError, OSError) as exc:
        raise WorktreeError(f"its work could not be saved first: {exc}") from exc
