"""Isolated git worktree lifecycle for parallel swarm subagents (Phase 120).

Every mutating coding subagent runs in its own detached git worktree so N
parallel workers can edit, test, and iterate without clobbering one another
or dirtying the coordinator's working tree.

Security & safety invariants:
- No shell interpolation for local repos (strict argv via create_subprocess_exec);
  strict shlex.quote for remote GPU repos over ManagedConnection.
- Always passes `-c core.hooksPath=/dev/null` so untrusted repo hooks cannot
  execute during worktree creation, diffing, or integration.
- `worktree_diff()` uses a temporary `GIT_INDEX_FILE` so tracked edits AND
  newly created untracked files are captured without mutating the repo's
  real index or creating commits.
- `integrate_diff()` checkpoints the parent workspace first (when checkpoints
  are supported) and runs `git apply --check` before modifying any parent file;
  conflicts are refused cleanly with zero partial corruption.
- Worktree paths are confined strictly to `<scratch_root>/worktrees/<id>`
  (local) or `/workspace/ephemeral/manifold-worktrees/<id>` (remote GPU).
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.harness.checkpoints import checkpoint_support, create_checkpoint

logger = logging.getLogger("manifold.harness.worktree")

REMOTE_WORKTREE_BASE = "/workspace/ephemeral/manifold-worktrees"
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")
_GIT_TIMEOUT = 60.0


class WorktreeError(RuntimeError):
    """A git worktree operation failed or was refused cleanly."""


@dataclass(frozen=True)
class WorktreeInfo:
    path: str
    base_commit: str
    kind: str  # "local" | "remote_gpu"


@dataclass(frozen=True)
class WorktreeDiff:
    base_commit: str
    has_changes: bool
    diff_stat: str
    files_changed: list[dict]
    patch: str


@dataclass(frozen=True)
class IntegrationResult:
    applied: bool
    files_changed: list[dict]
    checkpoint_id: str | None
    conflicts: list[str]
    detail: str


def _validate_id(subagent_id: str) -> str:
    if not _SAFE_ID_RE.match(subagent_id):
        raise WorktreeError(f"invalid subagent id for worktree: {subagent_id!r}")
    return subagent_id


def local_worktree_dir(scratch_root: Path, subagent_id: str) -> Path:
    _validate_id(subagent_id)
    base = (Path(scratch_root).resolve() / "worktrees").resolve()
    target = (base / subagent_id).resolve()
    if target.parent != base:
        raise WorktreeError("worktree path escapes scratch worktrees directory")
    return target


def remote_worktree_dir(subagent_id: str) -> str:
    _validate_id(subagent_id)
    return posixpath.join(REMOTE_WORKTREE_BASE, subagent_id)


async def _run_local_git(
    cwd: str | Path,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    stdin_bytes: bytes | None = None,
    timeout: float = _GIT_TIMEOUT,
) -> tuple[int, str, str]:
    full_env = dict(os.environ)
    full_env["GIT_TERMINAL_PROMPT"] = "0"
    if env:
        full_env.update(env)
    proc = await asyncio.create_subprocess_exec(
        "git", "-c", "core.hooksPath=/dev/null", *args,
        cwd=str(cwd),
        env=full_env,
        stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes), timeout=timeout
        )
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise WorktreeError(f"git {args[0]} timed out after {timeout}s")
    return (
        int(proc.returncode or 0),
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


async def _run_remote_git(
    conn: Any,
    cwd: str,
    args: list[str],
    *,
    env: dict[str, str] | None = None,
    stdin_text: str | None = None,
    timeout: float = _GIT_TIMEOUT,
) -> tuple[int, str, str]:
    exports = ["GIT_TERMINAL_PROMPT=0"]
    if env:
        for k, v in env.items():
            exports.append(f"{k}={shlex.quote(str(v))}")
    cmd_parts = ["git", "-c", "core.hooksPath=/dev/null", *args]
    shell_cmd = (
        f"cd {shlex.quote(cwd)} && "
        + " ".join(exports)
        + " "
        + " ".join(shlex.quote(a) for a in cmd_parts)
    )
    if stdin_text is not None:
        res = await conn.run(shell_cmd, input=stdin_text, timeout=timeout)
    else:
        res = await conn.run(shell_cmd, timeout=timeout)
    return int(res.exit_status or 0), str(res.stdout or ""), str(res.stderr or "")


def _parse_name_status(text: str) -> list[dict]:
    files: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        status = parts[0]
        path = parts[-1] if len(parts) >= 2 else line
        files.append({"status": status, "path": path})
    return files


def _extract_conflict_files(stderr: str) -> list[str]:
    conflicts: list[str] = []
    for line in stderr.splitlines():
        low = line.lower()
        if "patch does not apply" in low or "already exists" in low or "conflict" in low:
            m = re.search(r"error:\s*([^:]+):", line)
            if m:
                path = m.group(1).strip()
                if path not in conflicts:
                    conflicts.append(path)
    return conflicts


# -- public lifecycle ---------------------------------------------------------


async def create_worktree(
    *,
    workspace_kind: str,
    parent_root: str,
    subagent_id: str,
    scratch_root: Path,
    connection: Any = None,
    base_commit: str | None = None,
) -> WorktreeInfo:
    """Create a detached git worktree from parent_root's HEAD (or explicit base_commit)."""
    _validate_id(subagent_id)
    ref_target = (base_commit or "HEAD").strip()
    if workspace_kind == "local":
        rc, head, err = await _run_local_git(
            parent_root, ["rev-parse", "--verify", f"{ref_target}^{{commit}}"]
        )
        if rc != 0 or not head.strip():
            raise WorktreeError(
                f"parent workspace is not a git repository or commit {ref_target!r} "
                f"does not exist ({err.strip() or 'rev-parse failed'})"
            )
        resolved_commit = head.strip()
        target = local_worktree_dir(scratch_root, subagent_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise WorktreeError(f"worktree directory already exists: {target}")
        rc, _, err = await _run_local_git(
            parent_root,
            ["worktree", "add", "--detach", str(target), resolved_commit],
        )
        if rc != 0:
            raise WorktreeError(f"git worktree add failed: {err.strip()}")
        return WorktreeInfo(
            path=str(target.resolve()), base_commit=resolved_commit, kind="local"
        )

    if workspace_kind == "remote_gpu":
        if connection is None:
            raise WorktreeError("remote GPU instance is not connected")
        rc, head, err = await _run_remote_git(
            connection, parent_root, ["rev-parse", "--verify", f"{ref_target}^{{commit}}"]
        )
        if rc != 0 or not head.strip():
            raise WorktreeError(
                f"remote workspace is not a git repository or commit {ref_target!r} "
                f"does not exist ({err.strip() or 'rev-parse failed'})"
            )
        resolved_commit = head.strip()
        target_str = remote_worktree_dir(subagent_id)
        mk = await connection.run(
            f"mkdir -p {shlex.quote(REMOTE_WORKTREE_BASE)}", timeout=30.0
        )
        if int(mk.exit_status or 0) != 0:
            raise WorktreeError(
                f"could not create remote worktree base: {mk.stderr or ''}"
            )
        rc, _, err = await _run_remote_git(
            connection,
            parent_root,
            ["worktree", "add", "--detach", target_str, resolved_commit],
        )
        if rc != 0:
            raise WorktreeError(f"remote git worktree add failed: {err.strip()}")
        return WorktreeInfo(
            path=target_str, base_commit=base_commit, kind="remote_gpu"
        )

    raise WorktreeError(
        f"git worktree isolation is not supported for workspace_kind={workspace_kind!r}"
    )


async def worktree_diff(
    *,
    workspace_kind: str,
    worktree_path: str,
    base_commit: str,
    connection: Any = None,
) -> WorktreeDiff:
    """Compute tracked + untracked diff of a worktree against `base_commit`
    using a temporary GIT_INDEX_FILE (leaves the real index untouched)."""
    if workspace_kind == "local":
        if not Path(worktree_path).is_dir():
            return WorktreeDiff(base_commit, False, "", [], "")
        tmp_fd, tmp_index = tempfile.mkstemp(prefix="manifold-wt-idx-")
        os.close(tmp_fd)
        try:
            os.unlink(tmp_index)
            env = {"GIT_INDEX_FILE": tmp_index}
            rc, _, err = await _run_local_git(
                worktree_path, ["read-tree", base_commit], env=env
            )
            if rc != 0:
                raise WorktreeError(f"git read-tree failed: {err.strip()}")
            rc, _, err = await _run_local_git(
                worktree_path, ["add", "-A"], env=env
            )
            if rc != 0:
                raise WorktreeError(f"git add -A failed: {err.strip()}")
            _, ns_out, _ = await _run_local_git(
                worktree_path,
                ["diff", "--cached", "--name-status", base_commit],
                env=env,
            )
            _, stat_out, _ = await _run_local_git(
                worktree_path,
                ["diff", "--cached", "--stat", base_commit],
                env=env,
            )
            _, patch_out, _ = await _run_local_git(
                worktree_path,
                ["diff", "--cached", "--binary", base_commit],
                env=env,
            )
            files = _parse_name_status(ns_out)
            return WorktreeDiff(
                base_commit=base_commit,
                has_changes=bool(files or patch_out.strip()),
                diff_stat=stat_out.strip(),
                files_changed=files,
                patch=patch_out,
            )
        finally:
            try:
                os.unlink(tmp_index)
            except FileNotFoundError:
                pass

    if workspace_kind == "remote_gpu":
        if connection is None:
            raise WorktreeError("remote GPU instance is not connected")
        # Remote temporary index file cleaned up via shell trap.
        script = (
            f"set -e; "
            f"IDX=$(mktemp /tmp/manifold-wt-idx-XXXXXX); "
            f"rm -f \"$IDX\"; "
            f"trap 'rm -f \"$IDX\"' EXIT; "
            f"cd {shlex.quote(worktree_path)}; "
            f"GIT_INDEX_FILE=\"$IDX\" git -c core.hooksPath=/dev/null read-tree {shlex.quote(base_commit)}; "
            f"GIT_INDEX_FILE=\"$IDX\" git -c core.hooksPath=/dev/null add -A; "
            f"echo '___MANIFOLD_NS___'; "
            f"GIT_INDEX_FILE=\"$IDX\" git -c core.hooksPath=/dev/null diff --cached --name-status {shlex.quote(base_commit)}; "
            f"echo '___MANIFOLD_STAT___'; "
            f"GIT_INDEX_FILE=\"$IDX\" git -c core.hooksPath=/dev/null diff --cached --stat {shlex.quote(base_commit)}; "
            f"echo '___MANIFOLD_PATCH___'; "
            f"GIT_INDEX_FILE=\"$IDX\" git -c core.hooksPath=/dev/null diff --cached --binary {shlex.quote(base_commit)}"
        )
        res = await connection.run(script, timeout=_GIT_TIMEOUT)
        if int(res.exit_status or 0) != 0:
            raise WorktreeError(
                f"remote worktree diff failed: {(res.stderr or '').strip()}"
            )
        out = str(res.stdout or "")
        try:
            _, rest = out.split("___MANIFOLD_NS___\n", 1)
            ns_part, rest = rest.split("___MANIFOLD_STAT___\n", 1)
            stat_part, patch_part = rest.split("___MANIFOLD_PATCH___\n", 1)
        except ValueError as exc:
            raise WorktreeError("malformed remote worktree diff output") from exc
        files = _parse_name_status(ns_part)
        return WorktreeDiff(
            base_commit=base_commit,
            has_changes=bool(files or patch_part.strip()),
            diff_stat=stat_part.strip(),
            files_changed=files,
            patch=patch_part,
        )

    raise WorktreeError(f"unsupported workspace_kind: {workspace_kind!r}")


async def integrate_diff(
    *,
    workspace_kind: str,
    parent_root: str,
    worktree_path: str,
    base_commit: str,
    strategy: str = "apply_check",
    parent_adapter: Any = None,
    parent_session_id: str | None = None,
    db: Any = None,
    connection: Any = None,
) -> IntegrationResult:
    """Safely integrate a worktree subagent's changes into `parent_root`.

    - Always runs a clean conflict check before modifying any parent file.
    - Checkpoints the parent workspace first when checkpoints are available.
    - Refuses cleanly (`applied=False`) on any conflict, leaving parent files
      untouched.
    """
    if strategy not in ("apply_check", "cherry_pick"):
        raise WorktreeError(
            f"unknown integration strategy {strategy!r}; use 'apply_check' or 'cherry_pick'"
        )
    diff = await worktree_diff(
        workspace_kind=workspace_kind,
        worktree_path=worktree_path,
        base_commit=base_commit,
        connection=connection,
    )
    if not diff.has_changes:
        return IntegrationResult(
            applied=True,
            files_changed=[],
            checkpoint_id=None,
            conflicts=[],
            detail="no changes in subagent worktree to integrate",
        )

    # 1. Pre-flight check BEFORE checkpointing or modifying a single file.
    if workspace_kind == "local":
        rc, _, err = await _run_local_git(
            parent_root,
            ["apply", "--check"],
            stdin_bytes=diff.patch.encode("utf-8"),
        )
    elif workspace_kind == "remote_gpu":
        if connection is None:
            raise WorktreeError("remote GPU instance is not connected")
        rc, _, err = await _run_remote_git(
            connection,
            parent_root,
            ["apply", "--check"],
            stdin_text=diff.patch,
        )
    else:
        raise WorktreeError(f"unsupported workspace_kind: {workspace_kind!r}")

    if rc != 0:
        conflicts = _extract_conflict_files(err) or [
            f["path"] for f in diff.files_changed
        ]
        return IntegrationResult(
            applied=False,
            files_changed=diff.files_changed,
            checkpoint_id=None,
            conflicts=conflicts,
            detail=f"merge conflict detected; parent workspace was not modified ({err.strip()})",
        )

    # 2. Take a safety checkpoint on the parent workspace so integration is undoable.
    checkpoint_id: str | None = None
    if parent_adapter is not None and parent_session_id and db is not None:
        try:
            ok, _ = await checkpoint_support(parent_adapter)
            if ok:
                from app.harness.persistence import new_checkpoint_id

                turns = db.list_harness_turns(parent_session_id)
                step_idx = (turns[-1]["step_index"] + 1) if turns else 0
                ckpt = await create_checkpoint(
                    parent_adapter, parent_session_id, step_idx
                )
                cid = new_checkpoint_id()
                db.add_harness_checkpoint({
                    "id": cid,
                    "session_id": parent_session_id,
                    "step_index": step_idx,
                    "git_ref": ckpt["git_ref"],
                    "base_commit": ckpt["base_commit"],
                    "commit_sha": ckpt["commit_sha"],
                    "files_changed": ckpt["files_changed"],
                    "kind": "auto",
                })
                checkpoint_id = cid
        except Exception:
            logger.warning(
                "pre-integration checkpoint failed for session %s; proceeding "
                "after clean apply --check",
                parent_session_id,
                exc_info=True,
            )

    # 3. Apply changes cleanly.
    if strategy == "cherry_pick" and workspace_kind == "local":
        env = {
            "GIT_AUTHOR_NAME": "Manifold Swarm",
            "GIT_AUTHOR_EMAIL": "swarm@manifold.local",
            "GIT_COMMITTER_NAME": "Manifold Swarm",
            "GIT_COMMITTER_EMAIL": "swarm@manifold.local",
        }
        rc, _, err = await _run_local_git(worktree_path, ["add", "-A"], env=env)
        if rc != 0:
            raise WorktreeError(f"git add in worktree failed: {err.strip()}")
        rc, _, err = await _run_local_git(
            worktree_path, ["commit", "-m", "manifold swarm subagent changes"],
            env=env,
        )
        if rc != 0:
            raise WorktreeError(f"git commit in worktree failed: {err.strip()}")
        rc, sha_out, err = await _run_local_git(worktree_path, ["rev-parse", "HEAD"])
        if rc != 0:
            raise WorktreeError(f"git rev-parse in worktree failed: {err.strip()}")
        rc, _, err = await _run_local_git(
            parent_root, ["cherry-pick", "--no-commit", sha_out.strip()], env=env
        )
        if rc != 0:
            await _run_local_git(parent_root, ["cherry-pick", "--abort"])
            conflicts = _extract_conflict_files(err) or [
                f["path"] for f in diff.files_changed
            ]
            return IntegrationResult(
                applied=False,
                files_changed=diff.files_changed,
                checkpoint_id=checkpoint_id,
                conflicts=conflicts,
                detail=f"cherry-pick conflict aborted cleanly ({err.strip()})",
            )
    elif workspace_kind == "local":
        rc, _, err = await _run_local_git(
            parent_root,
            ["apply"],
            stdin_bytes=diff.patch.encode("utf-8"),
        )
        if rc != 0:
            raise WorktreeError(f"git apply failed after passing --check: {err.strip()}")
    else:
        rc, _, err = await _run_remote_git(
            connection,
            parent_root,
            ["apply"],
            stdin_text=diff.patch,
        )
        if rc != 0:
            raise WorktreeError(
                f"remote git apply failed after passing --check: {err.strip()}"
            )

    return IntegrationResult(
        applied=True,
        files_changed=diff.files_changed,
        checkpoint_id=checkpoint_id,
        conflicts=[],
        detail=f"applied {len(diff.files_changed)} changed file(s) via {strategy}",
    )


async def remove_worktree(
    *,
    workspace_kind: str,
    parent_root: str,
    worktree_path: str,
    scratch_root: Path,
    connection: Any = None,
) -> bool:
    """Remove a worktree directory and prune git metadata. Idempotent."""
    if not worktree_path:
        return False
    if workspace_kind == "local":
        allowed_base = (Path(scratch_root).resolve() / "worktrees").resolve()
        target = Path(worktree_path).resolve()
        if allowed_base not in target.parents:
            raise WorktreeError(
                f"refusing to remove worktree outside {allowed_base}: {target}"
            )
        await _run_local_git(
            parent_root, ["worktree", "remove", "--force", str(target)]
        )
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        await _run_local_git(parent_root, ["worktree", "prune"])
        return True

    if workspace_kind == "remote_gpu":
        if not worktree_path.startswith(REMOTE_WORKTREE_BASE + "/"):
            raise WorktreeError(
                f"refusing to remove remote worktree outside {REMOTE_WORKTREE_BASE}"
            )
        if connection is None:
            return False
        await _run_remote_git(
            connection,
            parent_root,
            ["worktree", "remove", "--force", worktree_path],
        )
        await connection.run(f"rm -rf -- {shlex.quote(worktree_path)}", timeout=30.0)
        await _run_remote_git(connection, parent_root, ["worktree", "prune"])
        return True

    return False
