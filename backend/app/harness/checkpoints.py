"""Git shadow-ref checkpoints and exact rollback for harness workspaces (Phase 119).

Before the first mutating tool call of an agent step, the runtime snapshots
the whole working tree (tracked files, plus untracked files that are not
ignored) into a commit that only a ref under
`refs/manifold/checkpoints/<session>/<step>` points at. A rollback writes a
chosen snapshot's bytes back, after first snapshotting the current state, so
the rollback itself can be undone ("rollback saves before it destroys").

How, and why this way (DESIGN section 6, revised after review):
- Snapshots are built with plumbing against a TEMPORARY index inside the git
  dir (`GIT_INDEX_FILE`), never the user's real index, and hashed with
  `hash-object --no-filters`. `git add`, `checkout`, `checkout-index`,
  `restore` and `stash` are never used: they apply clean/smudge/process
  filters, which a repository's config can point at any program.
- In a local workspace, the bytes a checkpoint stores never come from a
  name: Manifold opens each file itself, never following a symlink, and
  git stores a private copy of the bytes of the file that was opened
  (review round 21, "Storing file bytes" below). git still reads some
  files by name: the .gitignore files while it lists untracked files, and
  changed tracked files for git_status and git_diff's worktree mode
  (DECISIONS rounds 21-23, found and not fixed).
- Rollback writes blob bytes exactly as stored (no eol or autocrlf
  conversion) through the workspace jail, unlinks without following
  symlinks, and never deletes an ignored file.
- Every call goes through `adapter.git(...)`, which carries the hardened
  prefix and environment (workspace.GIT_HARDENING_ARGS / GIT_ENV). Path
  output is always read with -z; diffs always pass --no-renames (rename
  detection hid deleted files in a probe), --no-ext-diff and --no-textconv.
- Available only when the workspace root IS the top level of the
  repository the adapter pinned (workspace.GitPin): from a subdirectory git
  reports top-relative paths and shows files outside the jail.
- A git directory inside the root under another name (`.gitdata`, a bare
  mirror) is listed by git as untracked files. It is never copied into a
  snapshot, and a rollback never writes or removes anything in it (review
  round 4: copying it grew every checkpoint, and a rollback once deleted
  the objects of the user's own commits).
- A file or folder that this user may not read is left out, and the
  checkpoint says so in its commit message (_NOT_SAVED). Containers run as
  root, and safetensors gives a model file to its owner alone: one such file
  used to end checkpoints, git_status and git_diff for the whole session
  (Phase 192). A rollback never touches what the checkpoint could not save.

The git_status / git_diff / changes_since helpers at the bottom are the
read-only views the git tools and the per-step reminder use. They
neutralise every filter driver the repository defines before running.

What this module must never do: run a repository-configured program, touch
HEAD, the real index, a branch or the stash, delete an ignored file,
overwrite content it has not first saved in the safety checkpoint, or
`git init` anything.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import os
import posixpath
import re
import secrets
import shutil
import stat
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.db import HARNESS_CHECKPOINT_KINDS
from app.harness.context_engine import display_name
from app.harness.workspace import (
    GIT_MAX_OUTPUT_BYTES,
    LITERAL_PATHSPECS,
    MANIFOLD_GIT_IDENTITY,
    ExecResult,
    GitPinBroken,
    LocalWorkspaceAdapter,
    OutcomeUnknown,
    WorkspaceAdapter,
    WorkspaceError,
    WorkspaceUnavailable,
    _split_z,
    open_local_root,
    is_within,
)

DEFAULT_CHECKPOINT_MAX_FILE_BYTES = 52_428_800   # harness.checkpoint_max_file_bytes
CHECKPOINT_REF_PREFIX = "refs/manifold/checkpoints"
GIT_TIMEOUT_SECONDS = 120.0
# How many blob bytes one `cat-file --batch` round trip may carry during a
# rollback. Bounds memory (and, remotely, one JSON request) per batch.
RESTORE_BATCH_BYTES = 32 * 1024 * 1024
# How many file bytes, and files, a local snapshot copies into its private
# temp folder before one `hash-object` call stores them. Bounds the temp
# folder; a single larger file is a batch of its own (_read_into_store).
SNAPSHOT_COPY_BATCH_BYTES = 64 * 1024 * 1024
SNAPSHOT_COPY_BATCH_FILES = 1000
# A file is remembered as read (`seen`) only when it had not been changed for
# this long: a change right after the reading could carry the same time. FAT
# counts in steps of 2 seconds.
SETTLED_SECONDS = 3.0

# Reasons path_coverage and create_checkpoint use, verbatim, so the
# approval preview can say exactly why a write is not undoable.
REASON_IGNORED = "ignored"
REASON_NESTED = "nested repository"
REASON_TOO_LARGE = "too large to checkpoint"
# A git directory inside the root under another name (`.gitdata`, a bare
# mirror): git lists its files as untracked, but a checkpoint never copies
# them and a rollback never writes or removes them (review round 4, conf14).
REASON_GIT_DIR = "git directory"
REASON_UNREADABLE = "this user may not read it"

# The line of a checkpoint's commit message that lists what was there and could
# not be saved: a JSON list of paths. A rollback to it reads the list.
_NOT_SAVED = "Not saved: "
# What git says on stderr while it lists untracked files.
_CLOSED_FOLDER = re.compile(r"^warning: could not open directory '(.+?)/?': "
                            r"Permission denied$", re.MULTILINE)

_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_SHA = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


class CheckpointError(WorkspaceError):
    """A checkpoint or rollback could not be done; the message says what
    did and did not happen."""


# -- small helpers ----------------------------------------------------------------------


def _enc(path: str) -> bytes:
    return path.encode("utf-8", "surrogateescape")


def _c_quote(raw: bytes) -> bytes:
    """C-style quote one path for `hash-object --stdin-paths`.

    That reader unquotes a line starting with '"' and strips a trailing CR,
    so an unquoted name beginning with a quote or ending in CR would be
    hashed as a DIFFERENT path. Quoting every name makes all of them
    unambiguous, newlines included, in one call.
    """
    out = bytearray(b'"')
    for byte in raw:
        if byte in (0x22, 0x5C):          # " and \
            out += b"\\" + bytes([byte])
        elif byte < 0x20 or byte == 0x7F:
            out += b"\\%03o" % byte
        else:
            out.append(byte)
    out += b'"'
    return bytes(out)


def _subcommand(args: list[str]) -> str:
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if args[i] == "-c" else 1
    return args[i] if i < len(args) else "git"


# git subcommands that only read. On a remote workspace a link that drops
# during one of them is plain "unavailable": nothing can have changed, so it
# must never be reported as "may have taken effect" (review round 2, conf5).
_READ_ONLY_GIT = frozenset({"rev-parse", "ls-files", "ls-tree", "check-ignore",
                            "diff-index", "diff-tree", "status", "cat-file"})


def _reads_only(args: list[str]) -> bool:
    name = _subcommand(args)
    if name == "hash-object":
        return "-w" not in args     # without -w it only computes a hash
    return name in _READ_ONLY_GIT


async def _git(adapter: WorkspaceAdapter, args: list[str], *,
               env: dict[str, str] | None = None, stdin: bytes | None = None,
               ok_codes: tuple[int, ...] = (0,),
               max_output_bytes: int = GIT_MAX_OUTPUT_BYTES) -> ExecResult:
    """One git call that must succeed; anything else is a CheckpointError."""
    try:
        result = await adapter.git(args, env=env, stdin=stdin,
                                   timeout=GIT_TIMEOUT_SECONDS,
                                   max_output_bytes=max_output_bytes,
                                   acting=not _reads_only(args))
    except OSError as exc:
        raise CheckpointError(f"git could not run: {exc}") from exc
    name = _subcommand(args)
    if result.timed_out:
        raise CheckpointError(f"git {name} timed out")
    if result.truncated:
        raise CheckpointError(f"git {name} produced more output than Manifold buffers")
    if result.exit_code not in ok_codes:
        detail = result.stderr.strip()[-500:]
        raise CheckpointError(f"git {name} failed (exit {result.exit_code}): {detail}")
    return result


def _check_ids(session_id: str, step_index: int) -> None:
    if not _ID.fullmatch(session_id or ""):
        raise CheckpointError(f"not a usable session id for a ref: {session_id!r}")
    if not isinstance(step_index, int) or step_index < 0:
        raise CheckpointError(f"not a step index: {step_index!r}")


def _rel_of(adapter: WorkspaceAdapter, real: str) -> str:
    rel = posixpath.relpath(real, adapter.root)
    return "." if rel == "." else rel


async def _head_commit(adapter: WorkspaceAdapter) -> str | None:
    """HEAD's commit, or None for a repository with no commits yet."""
    result = await _git(adapter, ["rev-parse", "--verify", "-q", "HEAD^{commit}"],
                        ok_codes=(0, 1))
    return result.stdout.strip() if result.exit_code == 0 else None


# -- availability and per-path coverage --------------------------------------------------


async def checkpoint_support(adapter: WorkspaceAdapter) -> tuple[bool, str | None]:
    """(ok, reason). Checkpoints work only when the root is the top level
    of the repository the adapter pinned (workspace.GitPin), and that
    repository is still the one <root>/.git leads to. A remote that cannot
    be reached raises WorkspaceUnavailable: "unreachable" is not the same
    fact as "not a repository"."""
    if adapter.kind == "none" or adapter.root is None:
        return False, "this session has no workspace"
    try:
        pin = await adapter.verify_git_pin()
    except GitPinBroken as exc:
        return False, str(exc)
    except OSError:
        return False, "git is not installed on this machine"
    if pin.work_tree is None:
        return False, pin.reason or "not a git repository"
    if pin.work_tree != adapter.root:
        return False, (f"workspace root is not the repository top level (repo at "
                       f"{display_name(pin.work_tree)})")
    return True, None


async def path_coverage(adapter: WorkspaceAdapter, path: str, *,
                        max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                        new_size: int | None = None) -> tuple[bool, str | None]:
    """(covered, reason): could a rollback undo a write to `path`?

    Call only when checkpoint_support() is ok. Not covered, with the exact
    reason, when the path is inside a nested repository or submodule, or
    is not tracked in HEAD and is either ignored or (before or after the
    write, `new_size`) larger than `max_file_bytes`, or when this user may
    not read what is there. A check that cannot be
    completed answers "not covered": unknown is never "safe".
    """
    real = await adapter.resolve(path)
    rel = _rel_of(adapter, real)
    if rel == ".":
        return False, "the workspace root itself is not a file"
    parts = rel.split("/")
    ancestors = ["/".join(parts[:i]) for i in range(1, len(parts))]
    if ancestors:
        for ancestor, info in zip(ancestors, await adapter.stat_paths(ancestors)):
            if info.get("t") == "dir" and info.get("has_git"):
                return False, REASON_NESTED
        staged = await adapter.git([LITERAL_PATHSPECS, "ls-files", "-z", "-s",
                                    "--", *ancestors],
                                   timeout=GIT_TIMEOUT_SECONDS, acting=False)
        if staged.exit_code != 0 or staged.truncated:
            return False, "could not determine checkpoint coverage"
        wanted = set(ancestors)
        for record in _split_z(staged.stdout_bytes):
            meta, _, entry = record.partition("\t")
            if meta.split(" ")[0] == "160000" and entry in wanted:
                return False, REASON_NESTED
    info = (await adapter.stat_paths([rel]))[0]
    if _closed(info):
        return False, REASON_UNREADABLE
    listed = await adapter.git([LITERAL_PATHSPECS, "ls-tree", "-z", "--name-only",
                                "HEAD", "--", rel],
                               timeout=GIT_TIMEOUT_SECONDS, acting=False)
    if listed.exit_code == 0 and rel in _split_z(listed.stdout_bytes):
        return True, None   # tracked in HEAD: always snapshotted, whatever its size
    ignored = await adapter.git(["check-ignore", "-q", "--no-index", "--", rel],
                                timeout=GIT_TIMEOUT_SECONDS, acting=False)
    if ignored.exit_code == 0:
        return False, REASON_IGNORED
    if ignored.exit_code != 1:
        return False, "could not determine checkpoint coverage"
    sizes = [new_size]
    if info.get("t") == "file":
        sizes.append(info.get("size"))
    if any(size is not None and size > max_file_bytes for size in sizes):
        return False, REASON_TOO_LARGE
    return True, None


def _closed(info: dict) -> bool:
    """Of stat_paths: may this user not read what is there?"""
    return info.get("t") == "closed" or bool(info.get("closed"))


# -- building a snapshot tree ----------------------------------------------------------


@dataclass
class _Snapshot:
    tree: str
    base: str | None
    not_checkpointed: list[dict]


@contextlib.asynccontextmanager
async def temp_index(adapter: WorkspaceAdapter):
    """The environment that makes git use a temporary index of ours, inside
    the git dir, deleted on the way out. The user's real index is never
    read or written through it."""
    gitdir_out = await _git(adapter, ["rev-parse", "--absolute-git-dir"])
    gitdir = await adapter.realpath(gitdir_out.stdout.rstrip("\n"))
    # Absolute, inside the git dir: never relative to $HOME, which on a
    # remote box would not expand inside an env value.
    index = posixpath.join(gitdir, f"manifold-index-{secrets.token_hex(4)}")
    try:
        yield {"GIT_INDEX_FILE": index}
    finally:
        for leftover in (index, index + ".lock"):
            try:
                await adapter.remove_git_temp(leftover)
            except (WorkspaceError, OSError):
                pass


async def _snapshot_tree(adapter: WorkspaceAdapter, *, max_file_bytes: int,
                         seen: dict | None = None) -> _Snapshot:
    """Write the current working tree into a tree object, through a temp
    index. Never touches the real index, HEAD or any file in the tree.

    `seen` (local workspaces, Phase 578): what the caller's earlier snapshots
    read, {path: (_identity, sha)}, added to here. A file that is still the
    same is opened but not read again."""
    if not seen:
        return await _take_snapshot(adapter, max_file_bytes=max_file_bytes, seen=seen)
    try:
        return await _take_snapshot(adapter, max_file_bytes=max_file_bytes, seen=seen)
    except CheckpointError:
        # What was stored then can be gone: `git prune` takes what no commit has.
        seen.clear()
        return await _take_snapshot(adapter, max_file_bytes=max_file_bytes, seen=seen)


async def _take_snapshot(adapter: WorkspaceAdapter, *, max_file_bytes: int,
                         seen: dict | None) -> _Snapshot:
    async with temp_index(adapter) as env:
        base = await _head_commit(adapter)
        await _git(adapter, ["read-tree", base] if base else ["read-tree", "--empty"],
                   env=env)
        staged = await _git(adapter, ["ls-files", "-z", "-s"], env=env)
        cached: dict[str, str] = {}
        for record in _split_z(staged.stdout_bytes):
            meta, _, path = record.partition("\t")
            cached[path] = meta.split(" ")[0]
        listed = await _git(        # in English, for _CLOSED_FOLDER
            adapter, ["ls-files", "-z", "-o", "--exclude-standard"],
            env={**env, "LC_ALL": "C"})
        others = _split_z(listed.stdout_bytes)
        untracked = [p for p in others if not p.endswith("/")]
        not_checkpointed: list[dict] = [
            {"path": p.rstrip("/"), "reason": REASON_NESTED}
            for p in others if p.endswith("/")]   # an untracked nested repository
        closed = set(_CLOSED_FOLDER.findall(listed.stderr))

        candidates = list(cached) + untracked
        infos = dict(zip(candidates, await adapter.stat_paths(candidates)))
        # git lists the files of a git dir inside the root under another
        # name (`.gitdata`, a bare mirror, this snapshot's own temp index)
        # as untracked: they are never copied into a checkpoint. A tracked
        # file in one keeps HEAD's entry. One not_checkpointed row each.
        prefixes = await _in_root_git_dirs(adapter)
        skipped_git: set[str] = set()

        def inside_git_dir(path: str) -> bool:
            found = infos[path].get("git_dir") or _prefix_of(path, prefixes)
            if found:
                skipped_git.add(found)
            return bool(found)

        cached = {p: m for p, m in cached.items() if not inside_git_dir(p)}
        untracked = [p for p in untracked if not inside_git_dir(p)]
        not_checkpointed += [{"path": d, "reason": REASON_GIT_DIR}
                             for d in sorted(skipped_git)]
        remove: list[str] = []
        regular: list[tuple[str, str]] = []        # (path, mode)
        links: list[tuple[str, bytes]] = []        # (path, link target)
        for path, mode in cached.items():
            if mode == "160000":
                # A submodule or gitlink: HEAD's entry stays as it is; its
                # own files belong to its own repository.
                not_checkpointed.append({"path": path, "reason": REASON_NESTED})
                continue
            info = infos[path]
            kind = info.get("t")
            if _closed(info):
                closed.add(path)           # HEAD's entry stays, as above
            elif kind == "file":
                regular.append((path, "100755" if info.get("x") else "100644"))
            elif kind == "link":
                links.append((path, info["target"]))
            else:
                # Gone, beyond a symlinked directory (git's own view of
                # that is "deleted"), replaced by a directory, or no
                # longer a file at all.
                remove.append(path)
        for path in untracked:
            info = infos[path]
            kind = info.get("t")
            if _closed(info):
                closed.add(path)
            elif kind == "file":
                if info.get("size", 0) > max_file_bytes:
                    not_checkpointed.append({"path": path, "reason": REASON_TOO_LARGE})
                    continue
                regular.append((path, "100755" if info.get("x") else "100644"))
            elif kind == "link":
                links.append((path, info["target"]))
            # Anything else vanished or changed type since git listed it.

        records: list[tuple[str, str, str]] = []
        if regular and isinstance(adapter, LocalWorkspaceAdapter):
            # The lstat above only sorted the paths. What a file IS gets
            # decided again by the open that reads it (review round 21).
            capped = set(untracked)        # the size limit is for untracked files
            for path, got in await _read_into_store(adapter, regular, infos,
                                                    capped=capped, seen=seen,
                                                    max_file_bytes=max_file_bytes):
                if got["t"] == "file":
                    records.append((got["mode"], got["sha"], path))
                elif got["t"] == "link":
                    links.append((path, got["target"]))
                elif got["t"] == "too_large":
                    not_checkpointed.append({"path": path, "reason": REASON_TOO_LARGE})
                elif got["t"] == "closed":
                    closed.add(path)
                elif path in cached:
                    remove.append(path)    # no file there now: as if the lstat said so
        elif regular:
            records += await _hash_by_name(adapter, regular)
        if remove:
            await _git(adapter, ["update-index", "-z", "--force-remove", "--stdin"],
                       env=env, stdin=b"".join(_enc(p) + b"\0" for p in remove))
        for path, target in links:
            hashed = await _git(adapter, ["hash-object", "-w", "--stdin"], stdin=target)
            records.append(("120000", hashed.stdout.strip(), path))
        if records:
            await _git(adapter, ["update-index", "-z", "--add", "--replace",
                                 "--index-info"], env=env,
                       stdin=b"".join(f"{mode} {sha}\t".encode() + _enc(path) + b"\0"
                                      for mode, sha, path in records))
        tree = (await _git(adapter, ["write-tree"], env=env)).stdout.strip()
        not_checkpointed += [{"path": path, "reason": REASON_UNREADABLE}
                             for path in sorted(closed)]
        return _Snapshot(tree=tree, base=base, not_checkpointed=not_checkpointed)


async def _in_root_git_dirs(adapter: WorkspaceAdapter) -> list[str]:
    """Root-relative paths of the pinned git dir and common dir that lie
    inside the root under another name than `.git` (`.gitdata`, `.bare`)."""
    out = []
    for directory in await adapter.git_dirs():
        if directory != adapter.root and is_within(directory, adapter.root):
            out.append(posixpath.relpath(directory, adapter.root))
    return out


def _prefix_of(path: str, prefixes) -> str | None:
    """The prefix (a root-relative folder) `path` is in, or None."""
    for prefix in prefixes:
        if path == prefix or path.startswith(prefix + "/"):
            return prefix
    return None


# -- storing file bytes -----------------------------------------------------------------
#
# The class of bug here is "check by path, then use by path" (review round
# 21). The snapshot lstats every path, and `git hash-object --stdin-paths`
# then opens the same NAME again, and open() follows a symlink, in the last
# component or in any folder on the way. Code in another session's Docker
# container (which sees only the repository) could swap a file for a symlink
# to a host file in between, and the host file's bytes were stored in the
# checkpoint. So for a local workspace git is never given a workspace path:
# Manifold opens each file itself without following any symlink, and git
# stores a private copy of the bytes of the file that was opened.
#
# A remote workspace still hashes by name, on the box. There nothing the
# race could reach is out of the racer's own reach: the model's commands
# run on the box, unsandboxed, as the same user as Manifold's git, so any
# file a followed link leads to they could read directly.


async def _hash_by_name(adapter: WorkspaceAdapter,
                        regular: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """(mode, sha, path) records, git reading each file by its name."""
    hashed = await _git(adapter, ["hash-object", "-w", "--no-filters", "--stdin-paths"],
                        stdin=b"".join(_c_quote(_enc(p)) + b"\n" for p, _ in regular))
    shas = hashed.stdout.split()
    if len(shas) != len(regular):
        raise CheckpointError(f"git hash-object returned {len(shas)} ids "
                              f"for {len(regular)} files")
    return [(mode, sha, path) for (path, mode), sha in zip(regular, shas)]


# Errors that mean "there is no file at this name now": it is missing, or a
# folder on the way is missing, a file, or a symlink (O_NOFOLLOW refuses it;
# macOS says ENOTDIR, Linux ELOOP). An unreadable file must never be recorded
# as deleted, since a rollback to that checkpoint would remove it: a permission
# refused is told apart ("closed"), and any other error fails the checkpoint.
_NO_FILE_HERE = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)


def _identity(info: os.stat_result) -> tuple:
    """What changes whenever a file's bytes do. The system sets the ctime by
    itself, and no program can put it back."""
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _open_parent(root_fd: int, parts: list[str]) -> int | None:
    """The folder that holds parts[-1], reached from the root one folder at
    a time with O_NOFOLLOW, so no symlink anywhere on the way is ever
    followed. None when there is no such folder (git's own view of what is
    beyond a symlink: deleted). The caller closes it."""
    dir_fd = os.dup(root_fd)
    for part in parts[:-1]:
        try:
            next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno in _NO_FILE_HERE:
                return None
            raise
        finally:
            os.close(dir_fd)
        dir_fd = next_fd
    return dir_fd


def _copy_one(dir_fd: int, part: str, dest: str, cap: int | None,
              known: tuple | None = None) -> dict:
    """Copy the file `part` of the open folder `dir_fd` to `dest` (a new file
    in our private temp folder), never following a symlink.

    Returns what the open found: {"t": "file", "x", "identity"} (copied;
    `identity` None when it must be read again next time),
    {"t": "file", "x", "sha"} (not copied: the open file is still the one of
    `known`, an earlier (identity, sha)),
    {"t": "link", "target": bytes}, {"t": "too_large"} (only when `cap` is
    set) or {"t": "gone"} (no regular file or symlink there)."""
    name = os.fsencode(part)
    try:
        # O_NONBLOCK: a FIFO swapped in must not hang the snapshot.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            # A symlink now: record it as one, by its target text.
            return {"t": "link", "target": os.readlink(name, dir_fd=dir_fd)}
        if exc.errno in _NO_FILE_HERE:
            return {"t": "gone"}
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return {"t": "gone"}       # a folder, FIFO or device now: no file
        if cap is not None and info.st_size > cap:
            return {"t": "too_large"}
        identity, now = _identity(info), time.time_ns()
        if known and known[0] == identity:
            return {"t": "file", "x": bool(info.st_mode & 0o111), "sha": known[1]}
        copied = 0
        with open(dest, "xb") as out:
            while True:
                chunk = os.read(fd, 1 << 20)
                if not chunk:
                    break
                copied += len(chunk)
                if cap is not None and copied > cap:
                    return {"t": "too_large"}  # it grew while being read
                out.write(chunk)
        settled = (_identity(os.fstat(fd)) == identity
                   and now - max(info.st_mtime_ns, info.st_ctime_ns)
                   > SETTLED_SECONDS * 1e9)
        return {"t": "file", "x": bool(info.st_mode & 0o111),
                "identity": identity if settled else None}
    finally:
        os.close(fd)


def _copy_batch(root: str, root_id: tuple[int, int], batch: list[str],
                folder: str, capped: set[str], cap: int,
                seen: dict | None = None) -> list[dict]:
    """_copy_one for each path of `batch`, into `folder`/<index>. Runs in a
    thread: it is all blocking file I/O. The root opened must be the pinned
    folder `root_id`: O_NOFOLLOW alone missed a folder above the root
    swapped for a symlink (review round 23)."""
    try:
        root_fd = open_local_root(root, root_id)
    except OSError as exc:
        raise CheckpointError(f"could not open the workspace root: "
                              f"{exc.strerror or exc}") from exc
    parent, inside = None, None     # the open folder of the path before, and its parts
    try:
        found = []
        for i, rel in enumerate(batch):
            parts = rel.split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise CheckpointError(f"git listed an unexpected path: {display_name(rel)}")
            try:
                if parent is None or parts[:-1] != inside:
                    if parent is not None:
                        os.close(parent)
                        parent = None
                    parent, inside = _open_parent(root_fd, parts), parts[:-1]
                if parent is None:
                    found.append({"t": "gone"})
                    continue
                found.append(_copy_one(parent, parts[-1], os.path.join(folder, str(i)),
                                       cap if rel in capped else None,
                                       (seen or {}).get(rel)))
            except PermissionError:
                # macOS refuses some folders that os.access calls readable.
                found.append({"t": "closed"})
            except OSError as exc:
                # The checkpoint fails, naming the file (as git did before).
                raise CheckpointError(f"could not copy {display_name(rel)} for the "
                                      f"checkpoint: {exc.strerror or exc}") from exc
        return found
    finally:
        if parent is not None:
            os.close(parent)
        os.close(root_fd)


def _copy_batches(paths: list[str], infos: dict[str, dict]) -> list[list[str]]:
    """Split `paths` by the sizes the lstat saw (only to bound the temp
    folder; a size that changed since does not matter here)."""
    batches: list[list[str]] = []
    current: list[str] = []
    size = 0
    for path in paths:
        grows = infos[path].get("size") or 0
        if current and (size + grows > SNAPSHOT_COPY_BATCH_BYTES
                        or len(current) >= SNAPSHOT_COPY_BATCH_FILES):
            batches.append(current)
            current, size = [], 0
        current.append(path)
        size += grows
    if current:
        batches.append(current)
    return batches


async def _read_into_store(adapter: LocalWorkspaceAdapter,
                           regular: list[tuple[str, str]], infos: dict[str, dict], *,
                           capped: set[str], max_file_bytes: int,
                           seen: dict | None = None) -> list[tuple[str, dict]]:
    """Store the files the lstat judged regular, each read through a
    descriptor opened without following any symlink (_copy_one), and say
    per path what the open found. A stored file comes back as
    {"t": "file", "mode", "sha"}; the mode is the open file's own."""
    out: list[tuple[str, dict]] = []
    root_id = adapter.root_identity()
    for batch in _copy_batches([path for path, _ in regular], infos):
        # A private folder (0700, ours alone, outside every mount a
        # container gets): nothing can swap a name in it under git.
        folder = tempfile.mkdtemp(prefix="manifold-checkpoint-")
        try:
            found = await asyncio.to_thread(_copy_batch, adapter.root, root_id,
                                            batch, folder, capped, max_file_bytes, seen)
            copied = [i for i, got in enumerate(found)
                      if got["t"] == "file" and "sha" not in got]
            if copied:
                hashed = await _git(
                    adapter, ["hash-object", "-w", "--no-filters", "--stdin-paths"],
                    stdin=b"".join(_c_quote(_enc(os.path.join(folder, str(i)))) + b"\n"
                                   for i in copied))
                shas = hashed.stdout.split()
                if len(shas) != len(copied):
                    raise CheckpointError(f"git hash-object returned {len(shas)} ids "
                                          f"for {len(copied)} files")
                for i, sha in zip(copied, shas):
                    found[i]["sha"] = sha
                    if seen is not None and found[i]["identity"]:
                        seen[batch[i]] = (found[i]["identity"], sha)
            for got in found:
                if got["t"] == "file":
                    got["mode"] = "100755" if got["x"] else "100644"
            out += list(zip(batch, found))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    return out


async def _create_ref(adapter: WorkspaceAdapter, session_id: str,
                      step_index: int, commit: str) -> str:
    """refs/manifold/checkpoints/<session>/<step>, or <step>-<n> when taken.

    `update-ref <ref> <new> ""` creates the ref only if it does not exist,
    atomically, so two checkpoints of one step can never overwrite each
    other.
    """
    base_ref = f"{CHECKPOINT_REF_PREFIX}/{session_id}/{step_index}"
    for n in range(1000):
        ref = base_ref if n == 0 else f"{base_ref}-{n}"
        result = await adapter.git(["update-ref", ref, commit, ""],
                                   timeout=GIT_TIMEOUT_SECONDS)
        if result.exit_code == 0:
            return ref
        exists = await adapter.git(["rev-parse", "--verify", "-q", ref],
                                   timeout=GIT_TIMEOUT_SECONDS, acting=False)
        if exists.exit_code != 0:
            raise CheckpointError(f"git update-ref {ref} failed: "
                                  f"{result.stderr.strip()[-300:]}")
    raise CheckpointError(f"too many checkpoints for step {step_index}")


async def _names_between(adapter: WorkspaceAdapter, old: str | None,
                         new: str) -> list[dict]:
    """[{status, path}] from tree (or commit) `old` to `new`; with no
    `old`, every file in `new` counts as added."""
    args = ["diff-tree", "-r", "-z", "--no-commit-id", "--name-status",
            "--no-renames", "--no-ext-diff", "--no-textconv"]
    args += [old, new] if old else ["--root", new]
    records = _split_z((await _git(adapter, args)).stdout_bytes)
    return [{"status": records[i], "path": records[i + 1]}
            for i in range(0, len(records) - 1, 2)]


# -- create / rollback -------------------------------------------------------------------


async def create_checkpoint(adapter: WorkspaceAdapter, session_id: str,
                            step_index: int, *, kind: str = "auto",
                            previous_commit: str | None = None,
                            max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                            seen: dict | None = None) -> dict:
    """Snapshot the working tree under a shadow ref. `seen`: _snapshot_tree.

    Returns {git_ref, base_commit, commit_sha, files_changed,
    not_checkpointed, kind}. `files_changed` is relative to
    `previous_commit` (the session's previous checkpoint) or to HEAD for
    the first one; `not_checkpointed` lists [{path, reason}] the snapshot
    could not hold (nested repositories, oversized untracked files, what
    this user may not read).
    """
    _check_ids(session_id, step_index)
    if kind not in HARNESS_CHECKPOINT_KINDS:
        raise CheckpointError(f"unknown checkpoint kind {kind!r}")
    snapshot = await _snapshot_tree(adapter, max_file_bytes=max_file_bytes, seen=seen)
    return await store_checkpoint(adapter, snapshot, session_id, step_index, kind=kind,
                                  previous_commit=previous_commit)


async def store_checkpoint(adapter: WorkspaceAdapter, snapshot: _Snapshot,
                           session_id: str, step_index: int, *, kind: str,
                           previous_commit: str | None = None) -> dict:
    """create_checkpoint's second half: a snapshot already taken becomes a
    commit with a shadow ref (worktree.py plans a merge on the snapshot
    first, and stores it only when it goes ahead)."""
    _check_ids(session_id, step_index)
    args = ["commit-tree", snapshot.tree]
    if snapshot.base:
        args += ["-p", snapshot.base]
    message = f"manifold harness checkpoint {session_id} step {step_index}\n"
    not_saved = [row["path"] for row in snapshot.not_checkpointed
                 if row["reason"] in (REASON_TOO_LARGE, REASON_UNREADABLE)]
    if not_saved:
        message += f"\n{_NOT_SAVED}{json.dumps(not_saved)}\n"
    # By stdin: the list can be longer than one argument may be.
    commit = (await _git(adapter, [*args, "-F", "-"], env=MANIFOLD_GIT_IDENTITY,
                         stdin=message.encode())).stdout.strip()
    ref = await _create_ref(adapter, session_id, step_index, commit)
    files_changed = await _names_between(adapter, previous_commit or snapshot.base,
                                         commit)
    return {
        "git_ref": ref,
        "base_commit": snapshot.base,
        "commit_sha": commit,
        "files_changed": files_changed,
        "not_checkpointed": snapshot.not_checkpointed,
        "kind": kind,
    }


@dataclass(frozen=True)
class _Entry:
    mode: str
    type: str          # blob | commit (a gitlink) | tree
    sha: str
    size: int | None
    path: str


async def _ls_tree(adapter: WorkspaceAdapter, commit: str) -> dict[str, _Entry]:
    result = await _git(adapter, ["ls-tree", "-r", "-z", "-l", "--full-tree", commit])
    entries: dict[str, _Entry] = {}
    for record in _split_z(result.stdout_bytes):
        meta, _, path = record.partition("\t")
        mode, kind, sha, size = meta.split()
        entries[path] = _Entry(mode, kind, sha, None if size == "-" else int(size), path)
    return entries


async def _read_blobs(adapter: WorkspaceAdapter, entries: list[_Entry]) -> dict[str, bytes]:
    """Blob bytes for each entry's sha, in one `cat-file --batch` call
    (which applies no filters)."""
    shas = list(dict.fromkeys(e.sha for e in entries))
    expected = sum((e.size or 0) for e in entries) + 128 * len(shas) + 4096
    result = await _git(adapter, ["cat-file", "--batch"],
                        stdin="".join(s + "\n" for s in shas).encode(),
                        max_output_bytes=max(expected, 1 << 20))
    data = result.stdout_bytes
    blobs: dict[str, bytes] = {}
    pos = 0
    while pos < len(data):
        newline = data.index(b"\n", pos)
        header = data[pos:newline].decode("ascii", "replace").split()
        pos = newline + 1
        if len(header) == 2 and header[1] == "missing":
            raise CheckpointError(f"object {header[0]} is missing from the repository")
        sha, size = header[0], int(header[2])
        blobs[sha] = data[pos:pos + size]
        pos += size + 1
    return blobs


def _batches(entries: list[_Entry]) -> list[list[_Entry]]:
    batches: list[list[_Entry]] = []
    current: list[_Entry] = []
    size = 0
    for entry in entries:
        if current and size + (entry.size or 0) > RESTORE_BATCH_BYTES:
            batches.append(current)
            current, size = [], 0
        current.append(entry)
        size += entry.size or 0
    if current:
        batches.append(current)
    return batches


@dataclass
class RollbackProgress:
    """What a rollback has done so far. Filled in as it goes, so a failure
    part way still reports every change made before it (conf13 of the
    phase 119 review: the API used to say "nothing was changed" after files
    had already been restored).

    A caller may pass its own instance to rollback_to: if the rollback is
    cancelled (CancelledError carries no result), the caller still knows
    the safety checkpoint and every change made so far (review round 2,
    conf15)."""

    restored: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    # Paths whose write failed after it may already have changed the file:
    # a replace unlinks the old file first, so a full disk (or any error
    # after that) can leave the file missing or partly written (review
    # round 2, conf13). Never "unchanged".
    uncertain: list[str] = field(default_factory=list)
    kept_ignored: list[str] = field(default_factory=list)
    skipped_nested: list[str] = field(default_factory=list)
    # In-root git dirs whose files the target or the current state hold: a
    # rollback never writes or removes anything in one (review round 4).
    skipped_git_dirs: list[str] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    # Set just before the first call that can change a file, and put back
    # when that call provably never went out (_never_sent). Until then a
    # failure provably changed nothing.
    writes_started: bool = False
    # The safety checkpoint, once it exists (create_checkpoint's dict).
    safety: dict | None = None
    # Called with it before the first file is changed: whoever keeps the
    # record of checkpoints writes it then, not when all is over. When this
    # fails, nothing is changed.
    on_saved: Callable[[dict], None] | None = None
    # What is writing, for the sentences in `errors`: a rollback restores
    # files, a merge of a helper's work (worktree.py) writes them.
    action: str = "rollback"
    verb: str = "restored"

    def saved(self, safety: dict) -> None:
        self.safety = safety
        if self.on_saved is None:
            return
        try:
            self.on_saved(safety)
        except Exception as exc:  # noqa: BLE001 - whatever it is, no file was touched
            raise CheckpointError(f"the state before could not be recorded, so nothing "
                                  f"was changed ({exc})") from exc


def _never_sent(exc: BaseException) -> bool:
    """Did this workspace failure stop a request BEFORE it went out?

    A plain WorkspaceUnavailable means exactly that (round 2 made it so):
    the instance is not connected, the mount guard failed or lost the
    link, the command could not be started. Then no file of the batch can
    have changed. OutcomeUnknown (the request went out, then the link
    dropped), any other WorkspaceError (the remote program failed part
    way), OSError and a cancel all may come after a partial write (review
    round 3, conf13: a batch that was never sent was reported as "partly
    rolled back", its files as "may have been changed")."""
    return isinstance(exc, WorkspaceUnavailable) and not isinstance(exc, OutcomeUnknown)


def _write_failure_may_have_changed(result: dict) -> bool:
    """Did a failed restore write possibly change the file?

    `os_error` is raised by the write itself, which (with replace=True)
    first unlinks the old file and then creates the new one: the error can
    come after the unlink. Unless the workspace says the target was left
    untouched (`changed: False`), the file may now be missing or partly
    written. The other errors (`refused`, `blocked`, `is_directory`, ...)
    are decided before anything is touched."""
    return result.get("error") == "os_error" and result.get("changed") is not False


async def _restore(adapter: WorkspaceAdapter, entries: list[_Entry],
                   progress: RollbackProgress, *, final: bool) -> list[_Entry]:
    """Write each entry's exact bytes, adding each restored path to
    `progress.restored` as its batch lands. Returns the entries blocked by
    something a later removal may clear: a file or symlink where a parent
    directory must go, or a directory where the file must go."""
    blocked: list[_Entry] = []
    for batch in _batches(entries):
        blobs = await _read_blobs(adapter, batch)
        wire = [{"path": e.path, "data": blobs[e.sha], "mode": e.mode} for e in batch]
        before = progress.writes_started
        progress.writes_started = True
        try:
            results = await adapter.write_entries(wire, replace=True)
        except BaseException as exc:
            if _never_sent(exc):
                # Refused before it went out: nothing of this batch changed.
                progress.writes_started = before
                raise
            # The link dropped (or the call was cancelled) mid-batch: any
            # file of this batch may have been written. Earlier batches are
            # already recorded and later ones never started (conf13/conf15).
            progress.uncertain.extend(e.path for e in batch)
            raise
        for entry, result in zip(batch, results):
            detail = result.get("detail") or result.get("error")
            if result.get("ok"):
                progress.restored.append(entry.path)
            elif not final and result.get("error") in ("blocked", "is_directory"):
                blocked.append(entry)
            elif _write_failure_may_have_changed(result):
                progress.uncertain.append(entry.path)
                progress.errors.append({"path": entry.path, "error": (
                    f"not {progress.verb}: {detail}. The write failed part way, so this "
                    f"file may now be missing or partly written; the safety checkpoint "
                    f"holds it as it was before the {progress.action}")})
            else:
                progress.errors.append({"path": entry.path,
                                        "error": f"not {progress.verb}: {detail}"})
    return blocked


def _under_any(path: str, roots: set[str]) -> bool:
    return any(path == r or path.startswith(r + "/") for r in roots)


# What a rollback that stopped after it started writing knows, exactly:
# every write or removal batch is recorded when it returns, and a batch the
# failure cut is listed whole as "may have been changed" (uncertain).
def _stopped_known(progress: RollbackProgress) -> str:
    return (f"the files listed as {progress.verb} or removed were changed, the files "
            f"listed as may have been changed were being written or removed when "
            f"it stopped, every other file is as it was, and the safety checkpoint "
            f"holds the state from before the {progress.action}")


def _stopped_text(exc: BaseException, progress: RollbackProgress) -> str:
    """The `errors` entry of a rollback that a workspace failure stopped
    after its safety checkpoint."""
    if not progress.writes_started:
        return (f"the {progress.action} stopped before changing any file ({exc}); the "
                f"workspace is as it was")
    return f"the {progress.action} stopped part way ({exc}): {_stopped_known(progress)}"


def one_step_back(checkpoints: list[dict]) -> dict | None:
    """The checkpoint that the next "undo" goes back to, of a session's rows
    from the oldest to the newest. None: nothing is left to undo.

    A rollback saves the state it leaves as the newest checkpoint. Going back
    to the newest one again would only bring that state back, so what a
    rollback has undone counts no more, unless somebody took it back."""
    line: list[dict] = []               # what can be undone, the newest last
    before: dict[str, list[dict]] = {}  # the same at the time of each rollback
    for row in checkpoints:
        if row["kind"] != "pre_rollback":
            line = [*line, row]
            continue
        before[row["id"]] = line
        target = row.get("rolled_back_to")
        if target in before:
            line = before[target]
        else:
            ids = [earlier["id"] for earlier in line]
            line = line[:ids.index(target)] if target in ids else line
    return line[-1] if line else None


async def rollback_to(adapter: WorkspaceAdapter, target_commit: str,
                      session_id: str, step_index: int, *,
                      max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                      progress: RollbackProgress | None = None) -> dict:
    """Put the working tree back to `target_commit`'s snapshot.

    1. Snapshot the current state first (kind "pre_rollback"); if that
       fails, nothing is touched and this raises (CheckpointError, or
       WorkspaceUnavailable when the workspace cannot be reached).
    2. Restore every file whose bytes or mode differ, exactly.
    3. Remove files the snapshot did not have, EXCEPT ignored ones (checked
       after step 2, so a restored .gitignore applies), never following a
       symlink; then remove directories left empty.
    Steps 2 and 3 carry on past individual failures; every one is listed.
    A path the safety snapshot could not hold (too large, nested repo) is
    never overwritten, because that could not be undone.

    Once the safety checkpoint exists this NEVER raises a workspace error:
    if the workspace fails part way (a dropped SSH link, a failing mount
    guard), the result says what was done so far, has `incomplete: True`
    and one general error saying where it stopped. The caller must still
    record the safety checkpoint: it is how the rollback is undone.

    `progress` (optional) is filled in as the rollback goes, for a caller
    that must report what happened even if this is cancelled
    (interrupted_rollback_result).

    Nothing inside a git directory (under any name: `.gitdata`, a bare
    mirror) is ever restored or removed, even from a checkpoint taken
    before snapshots left them out; those are listed in skipped_git_dirs.

    Returns {ok, incomplete, writes_started, restored_files, removed_files,
    uncertain_files, kept_ignored, skipped_nested, skipped_git_dirs, errors,
    safety_checkpoint}. rollback_outcome() reads it.
    """
    _check_ids(session_id, step_index)
    if not _SHA.fullmatch(target_commit or ""):
        raise CheckpointError(f"not a commit id: {target_commit!r}")
    progress = progress if progress is not None else RollbackProgress()
    await _git(adapter, ["rev-parse", "--verify", "-q", f"{target_commit}^{{commit}}"])
    try:
        safety = await create_checkpoint(adapter, session_id, step_index,
                                         kind="pre_rollback",
                                         max_file_bytes=max_file_bytes)
    except (WorkspaceError, OSError) as exc:
        if isinstance(exc, WorkspaceUnavailable):
            raise
        raise CheckpointError(f"rollback refused: the safety checkpoint of the "
                              f"current state failed, so nothing was changed ({exc})") from exc
    progress.saved(safety)

    return await apply_tree(adapter, target_commit, progress)


async def apply_tree(adapter: WorkspaceAdapter, target: str,
                     progress: RollbackProgress) -> dict:
    """Make the working tree `target` (a commit or a tree id), the current
    state being saved already in `progress.safety`. Never raises a
    workspace error: the result says how far it got (rollback_outcome)."""
    incomplete = False
    try:
        await _apply_rollback(adapter, target, progress.safety, progress)
    except (WorkspaceError, OSError) as exc:
        incomplete = True
        progress.errors.append({"path": None, "error": _stopped_text(exc, progress)})
    return _result_of(progress, incomplete=incomplete)


def _result_of(progress: RollbackProgress, *, incomplete: bool) -> dict:
    return {
        "ok": not progress.errors,
        "incomplete": incomplete,
        "writes_started": progress.writes_started,
        "restored_files": sorted(progress.restored),
        "removed_files": sorted(progress.removed),
        "uncertain_files": sorted(progress.uncertain),
        "kept_ignored": list(progress.kept_ignored),
        "skipped_nested": sorted(progress.skipped_nested),
        "skipped_git_dirs": sorted(progress.skipped_git_dirs),
        "errors": list(progress.errors),
        "safety_checkpoint": progress.safety,
    }


def interrupted_rollback_result(progress: RollbackProgress) -> dict | None:
    """The result of a rollback that was CANCELLED part way (rollback_to
    never returned), built from the progress it made; None when it was
    cancelled before its safety checkpoint existed (then nothing changed).

    A cancel can land while a file operation is still running in a thread
    or on the instance; that batch's files are listed as uncertain (they
    may or may not have changed). The result is incomplete and its general
    error says what is known."""
    if progress.safety is None:
        return None
    if progress.writes_started:
        stopped = (f"the {progress.action} was interrupted part way: "
                   f"{_stopped_known(progress)}")
    else:
        stopped = (f"the {progress.action} was interrupted before it changed any file; "
                   f"the workspace is as it was")
    result = _result_of(progress, incomplete=True)
    result["errors"].append({"path": None, "error": stopped})
    result["ok"] = False
    return result


def rollback_outcome(result: dict) -> str:
    """How far a rollback got, from rollback_to's result. ONE truth table
    for every sentence about a rollback (the git_rollback tool's headline,
    the note every sharing session reads, the routes' `performed`), so they
    can never disagree again (review round 2, conf2: the note said "partly
    rolled back" while the tool said it stopped before changing anything).

    - "done": no problem at all; the workspace matches the checkpoint.
    - "partial": some files were changed (restored, removed, or a failed
      write may have changed them), and some problem remains.
    - "unknown": it stopped part way after it had started writing, and no
      change was confirmed: files may or may not have changed.
    - "unchanged": nothing was changed, for certain: every problem was a
      refusal decided before anything was touched, or it stopped before
      its first write.
    """
    if not result.get("errors"):
        return "done"
    if (result.get("restored_files") or result.get("removed_files")
            or result.get("uncertain_files")):
        return "partial"
    # An older result without writes_started cannot prove nothing changed.
    if result.get("incomplete") and result.get("writes_started", True):
        return "unknown"
    return "unchanged"


async def _not_saved_in(adapter: WorkspaceAdapter, target: str) -> set[str]:
    """What the checkpoint `target` says was there and not saved. A plain tree
    (a merge's target) and a checkpoint from before Phase 192 say nothing."""
    said = await _git(adapter, ["cat-file", "-p", target])
    for line in said.stdout.split("\n"):
        if line.startswith(_NOT_SAVED):
            try:
                return set(json.loads(line.removeprefix(_NOT_SAVED)))
            except ValueError:
                break
    return set()


async def _apply_rollback(adapter: WorkspaceAdapter, target_commit: str, safety: dict,
                          progress: RollbackProgress) -> None:
    """Steps 2 and 3 of rollback_to, recording each change in `progress`
    as it happens. May raise a workspace error part way; rollback_to turns
    that into an incomplete result."""
    target = await _ls_tree(adapter, target_commit)
    current = await _ls_tree(adapter, safety["commit_sha"])
    nested = {e.path for e in target.values() if e.type == "commit"}
    nested |= {e.path for e in current.values() if e.type == "commit"}
    nested |= {n["path"] for n in safety["not_checkpointed"]
               if n["reason"] == REASON_NESTED}
    unsaved = {n["path"]: n["reason"] for n in safety["not_checkpointed"]
               if n["reason"] not in (REASON_NESTED, REASON_GIT_DIR)}
    never_saved = await _not_saved_in(adapter, target_commit)
    progress.skipped_nested = sorted(nested)

    # Never anything in a git directory: the ones the safety snapshot left
    # out, the pinned ones inside the root, and (asked of the workspace
    # itself) any path that sits in one now, which an older checkpoint may
    # still hold (snapshots before round 4 copied `.gitdata/*`).
    git_dirs = {n["path"] for n in safety["not_checkpointed"]
                if n["reason"] == REASON_GIT_DIR}
    git_dirs.update(await _in_root_git_dirs(adapter))
    differing = [p for p, e in target.items() if e.type == "blob" and (
        p not in current or (current[p].mode, current[p].sha) != (e.mode, e.sha))]
    leaving = [p for p, e in current.items() if e.type != "commit" and p not in target]
    asked = [p for p in differing + leaving if not _prefix_of(p, git_dirs)]
    for path, info in zip(asked, await adapter.stat_paths(asked) if asked else []):
        if info.get("git_dir"):
            git_dirs.add(info["git_dir"])
    touched_git = {_prefix_of(p, git_dirs) for p in differing + leaving}
    progress.skipped_git_dirs = sorted(d for d in touched_git if d)

    errors = progress.errors
    to_restore: list[_Entry] = []
    for path, entry in sorted(target.items()):
        if entry.type != "blob":
            continue
        now = current.get(path)
        if now is not None and (now.mode, now.sha) == (entry.mode, entry.sha):
            continue
        if _prefix_of(path, git_dirs):
            continue                   # listed in skipped_git_dirs
        behind = _prefix_of(path, unsaved)
        if behind:
            errors.append({"path": path, "error": (
                f"not {progress.verb}: the current file is not in the safety checkpoint "
                f"({unsaved[behind]}), so overwriting it could not be undone")})
            continue
        if _prefix_of(path, never_saved):
            errors.append({"path": path, "error": (
                f"not {progress.verb}: this checkpoint could not read it, so what it "
                f"held then is not known")})
            continue
        if _under_any(path, nested):
            errors.append({"path": path, "error": (
                f"not {progress.verb}: it is inside a nested repository, which "
                f"checkpoints do not cover")})
            continue
        to_restore.append(entry)

    # A path the safety snapshot does not hold but which exists on disk was
    # left out of it (ignored now, or appeared mid-snapshot). Overwriting it
    # would destroy bytes no checkpoint has, so it is left alone and listed.
    fresh = [e for e in to_restore if e.path not in current]
    if fresh:
        occupied = {e.path for e, info in zip(fresh, await adapter.stat_paths(
            [e.path for e in fresh])) if info.get("t") in ("file", "link", "other", "closed")}
        for path in sorted(occupied):
            errors.append({"path": path, "error": (
                f"not {progress.verb}: a file is already there that the safety checkpoint "
                f"did not save (it is ignored), so overwriting it could not be undone")})
        to_restore = [e for e in to_restore if e.path not in occupied]

    blocked = await _restore(adapter, to_restore, progress, final=False)

    candidates = sorted(p for p, e in current.items()
                        if e.type != "commit" and p not in target
                        and not _under_any(p, nested) and not _prefix_of(p, git_dirs))
    for path in sorted({_prefix_of(p, never_saved) for p in candidates} - {None}):
        errors.append({"path": path, "error": (
            "not removed: it was there when this checkpoint was taken, which "
            "could not save it")})
    candidates = [p for p in candidates if not _prefix_of(p, never_saved)]
    if candidates:
        check = await adapter.git(["check-ignore", "-z", "--stdin", "--no-index"],
                                  stdin=b"".join(_enc(p) + b"\0" for p in candidates),
                                  timeout=GIT_TIMEOUT_SECONDS, acting=False)
        if check.exit_code in (0, 1) and not check.truncated:
            ignored = set(_split_z(check.stdout_bytes))
        else:
            # Cannot tell which are ignored, so remove none of them.
            ignored = set(candidates)
            errors.append({"path": None, "error": (
                f"could not check which files are ignored (git check-ignore exit "
                f"{check.exit_code}); no file was removed")})
        progress.kept_ignored = [p for p in candidates if p in ignored]
        doomed = [p for p in candidates if p not in ignored]
        if doomed:
            before = progress.writes_started
            progress.writes_started = True
            try:
                removals = await adapter.remove_entries(doomed)
            except BaseException as exc:
                if _never_sent(exc):
                    progress.writes_started = before    # nothing was removed
                    raise
                # As for a write batch: any of these may have been removed.
                progress.uncertain.extend(doomed)
                raise
            for path, result in zip(doomed, removals):
                if result.get("ok"):
                    if not result.get("already_gone"):
                        progress.removed.append(path)
                else:
                    errors.append({"path": path, "error": (
                        f"not removed: {result.get('detail') or result.get('error')}")})
            parents = sorted({posixpath.dirname(p) for p in progress.removed if "/" in p})
            if parents:
                await adapter.remove_empty_dirs(parents)

    if blocked:
        await _restore(adapter, blocked, progress, final=True)


# -- read-only views for the git tools and the reminder --------------------------------


async def filter_neutralizers(adapter: WorkspaceAdapter) -> list[str]:
    """`-c` options that turn every filter driver the repository's config
    defines into `cat` (DESIGN 20.1).

    `git status` and `git diff` run a file's clean filter when its stat
    data changed, and the driver is whatever the config says. A driver
    name that `-c` cannot express safely (it contains "=") makes this
    refuse instead of running git with that driver live.
    """
    result = await adapter.git(["config", "-z", "--name-only", "--get-regexp",
                                r"^filter\."], timeout=30.0, acting=False)
    if result.exit_code == 1:
        return []
    if result.exit_code != 0:
        raise CheckpointError(f"could not read the repository's filter config: "
                              f"{result.stderr.strip()[:300]}")
    names: set[str] = set()
    for key in _split_z(result.stdout_bytes):
        key = key.split("\n", 1)[0]
        if not key.startswith("filter.") or key.count(".") < 2:
            continue
        names.add(key[len("filter."):key.rfind(".")])
    out: list[str] = []
    for name in sorted(names):
        if "=" in name or "\n" in name or not name:
            raise CheckpointError(f"the repository defines a filter driver named "
                                  f"{name!r}, which Manifold cannot neutralise; "
                                  f"refusing to run git status/diff on it")
        out += ["-c", f"filter.{name}.clean=cat", "-c", f"filter.{name}.smudge=cat",
                "-c", f"filter.{name}.process=", "-c", f"filter.{name}.required=false"]
    return out


async def git_status(adapter: WorkspaceAdapter) -> dict:
    """The working tree status: {branch, entries: [{xy, path}], text}.

    Never rewrites the real index (GIT_OPTIONAL_LOCKS=0) and never runs a
    filter, hook or fsmonitor. Submodule contents are not inspected
    (--ignore-submodules=dirty): that would run git inside each one under
    its own config.
    """
    neutral = await filter_neutralizers(adapter)
    result = await _git(adapter, [*neutral, "status", "--porcelain=v1", "-z", "-b",
                                  "--untracked-files=normal", "--no-renames",
                                  "--ignore-submodules=dirty"])
    branch = None
    entries: list[dict] = []
    for record in _split_z(result.stdout_bytes):
        if record.startswith("## "):
            branch = record[3:]
        elif len(record) > 3:
            entries.append({"xy": record[:2], "path": record[3:]})
    lines = ([f"## {branch}"] if branch is not None else [])
    # The text lists names the way git lists an unusual one (display_name),
    # so two different names never look the same; `entries` keeps the real
    # names for callers that act on them (review round 5, conf14).
    lines += [f"{e['xy']} {display_name(e['path'])}" for e in entries]
    return {"branch": branch, "entries": entries, "text": "\n".join(lines)}


async def git_diff(adapter: WorkspaceAdapter, *, path: str | None = None,
                   staged: bool = False, commit: str | None = None,
                   max_output_bytes: int = 8_000_000,
                   max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                   ) -> ExecResult:
    """A unified diff, never through an external diff or textconv.

    - no commit: the tracked working tree against HEAD (`staged`: the
      index against HEAD), what `git diff HEAD` / `git diff --cached` show;
    - commit (a checkpoint): the CURRENT snapshot against that commit, tree
      to tree. Comparing the worktree to a checkpoint directly would show
      untracked files the checkpoint captured as deleted.

    Plumbing (`diff-index`), not porcelain `git diff`: the porcelain
    refreshes and REWRITES the user's real index when files are
    stat-dirty, even with GIT_OPTIONAL_LOCKS=0 (probed). diff-index never
    writes it. Filter drivers are neutralised because hashing a stat-dirty
    worktree file runs its clean filter.
    """
    rel = None
    if path:
        rel = _rel_of(adapter, await adapter.resolve(path))
    spec = ["--", rel] if rel and rel != "." else []
    flags = ["--no-ext-diff", "--no-textconv", "--no-renames", "--no-color"]
    if commit:
        if not _SHA.fullmatch(commit):
            raise CheckpointError(f"not a commit id: {commit!r}")
        snapshot = await _snapshot_tree(adapter, max_file_bytes=max_file_bytes)
        return await adapter.git([LITERAL_PATHSPECS, "diff-tree", "-r", "-p", *flags,
                                  commit, snapshot.tree, *spec],
                                 timeout=GIT_TIMEOUT_SECONDS,
                                 max_output_bytes=max_output_bytes)
    neutral = await filter_neutralizers(adapter)
    base = await _head_commit(adapter) or await _empty_tree(adapter)
    args = [*neutral, LITERAL_PATHSPECS, "diff-index", "-p", *flags,
            "--ignore-submodules=dirty"]
    if staged:
        args.append("--cached")
    args.append(base)
    return await adapter.git(args + spec, timeout=GIT_TIMEOUT_SECONDS,
                             max_output_bytes=max_output_bytes)


async def _empty_tree(adapter: WorkspaceAdapter) -> str:
    """The empty tree's id in this repository's hash (nothing is written)."""
    return (await _git(adapter, ["hash-object", "-t", "tree", "--stdin"],
                       stdin=b"")).stdout.strip()


async def changes_since(adapter: WorkspaceAdapter, commit: str, *,
                        max_file_bytes: int = DEFAULT_CHECKPOINT_MAX_FILE_BYTES,
                        seen: dict | None = None) -> list[dict]:
    """[{status, path}] between a checkpoint commit and the working tree now
    (untracked files included). For the per-step reminder's git delta.
    Costs a snapshot, like a checkpoint, minus the ref (`seen`: _snapshot_tree)."""
    if not _SHA.fullmatch(commit or ""):
        raise CheckpointError(f"not a commit id: {commit!r}")
    snapshot = await _snapshot_tree(adapter, max_file_bytes=max_file_bytes, seen=seen)
    return await _names_between(adapter, commit, snapshot.tree)
