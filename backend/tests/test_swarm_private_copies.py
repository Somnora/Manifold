"""Phase 134: a coding helper's private copy, and merging it back.

Each scenario goes through the real SwarmOrchestrator and HarnessRuntime. The
last part does the main ones again on a "GPU instance" (local bash plays the
box), in one test, because every command there costs a tenth of a second.
Almost every one failed before phase 134: helpers on an instance could never
be merged, text that is not UTF-8 was damaged, unsaved work was not in the
copy, and the user's git index was changed. No spend, no network.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.config import SwarmSettings
from app.harness import HarnessError, SwarmOrchestrator
from app.harness import worktree as worktrees
from app.harness.checkpoints import RollbackProgress
from app.harness.runtime import HarnessRuntime, same_folder
from tests.harness_support import (
    LocalBashConnection,
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    git_test,
    isolate_home,
    make_git_repo,
    wait_run_end,
    wait_until,
)

WHO = {"principal": "owner", "role_level": "admin"}


@dataclass
class Place:
    """A coordinator session on `repo`, with a swarm. `do(...)` stands in
    for what a helper's model does in its copy."""
    runtime: HarnessRuntime
    swarm: SwarmOrchestrator
    repo: Path
    parent: str

    async def helper(self, role: str = "coder", **more) -> tuple[str, Path]:
        """A finished helper that changed nothing: (its id, its copy)."""
        started = await self.swarm.spawn_subagent(
            self.parent, role=role, goal="work", **more, **WHO)
        sid = started["subagent_id"]
        await wait_run_end(self.runtime, sid)
        copy = self.runtime.db.get_harness_subagent(sid)["worktree_path"]
        return sid, Path(copy) if copy else self.repo

    async def merge(self, sid: str, **more) -> dict:
        return await self.swarm.integrate_subagent_diff(sid, **more, **WHO)

    async def summary(self, sid: str) -> dict:
        res = await self.swarm.wait_subagents(self.parent, [sid], timeout_seconds=5, **WHO)
        return res["outcomes"][0]

    def files(self) -> dict[str, bytes]:
        return {str(p.relative_to(self.repo)): p.read_bytes()
                for p in sorted(self.repo.rglob("*"))
                if p.is_file() and ".git" not in p.relative_to(self.repo).parts}

    def git_state(self) -> tuple:
        """What of the user's repository a merge may never change."""
        return (git_test(self.repo, "rev-parse", "HEAD").stdout,
                (self.repo / ".git" / "index").read_bytes(),
                git_test(self.repo, "stash", "list").stdout,
                git_test(self.repo, "branch", "-a").stdout)


@pytest.fixture
async def make_place(tmp_path, monkeypatch):
    places: list[Place] = []

    async def make(files: dict, kind: str = "local", **options) -> Place:
        places.append(await _place(kind, tmp_path, monkeypatch, files, **options))
        return places[-1]

    yield make
    for place in places:
        await place.runtime.stop()
        place.runtime.db.close()


async def _place(kind: str, tmp_path: Path, monkeypatch, files: dict, *, model=None,
                 **runtime_options) -> Place:
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo((tmp_path / "repo"), files).resolve()
    options: dict = {"swarm": SwarmSettings(max_concurrent_subagents=8), **runtime_options}
    request: dict = {"model": "m", "workspace_kind": "local", "workspace_root": str(repo)}
    if kind == "remote":
        conn = LocalBashConnection(tmp_path / "box")
        monkeypatch.setattr(worktrees, "REMOTE_WORKTREE_BASE",
                            str((tmp_path / "copies").resolve()))
        options |= {"connection_for": lambda iid: conn,
                    "remote_allowed_roots": [str(tmp_path.resolve())]}
        request = {"model": "m", "workspace_kind": "remote_gpu", "instance_id": "i-remote",
                   "workspace_root": str(repo)}
    runtime = build_runtime(tmp_path, model or ScriptedModel(
        [Reply(content="done") for _ in range(20)]), **options)
    swarm = runtime.swarm = SwarmOrchestrator(
        runtime=runtime, db=runtime.db, settings=runtime.settings)
    parent = await runtime.create_session(request, principal="owner", role="admin")
    return Place(runtime, swarm, repo, parent["id"])


# == what a copy holds ==========================================================


async def test_a_copy_is_the_folder_as_it_is_now(make_place, monkeypatch):
    place = await make_place({
        "a.txt": "committed\n", "gone.txt": "x\n", ".gitignore": ".env\n"})
    (place.repo / "a.txt").write_text("not saved in git yet\n")
    (place.repo / "new.txt").write_text("new\n")
    (place.repo / "gone.txt").unlink()
    (place.repo / ".env").write_text("SECRET=1\n")
    before = place.git_state()
    _sid, copy = await place.helper()
    assert (copy / "a.txt").read_text() == "not saved in git yet\n"
    assert (copy / "new.txt").read_text() == "new\n"
    assert not (copy / "gone.txt").exists()
    assert not (copy / ".env").exists()             # git ignores it: never copied
    assert place.git_state() == before


async def test_a_second_helper_sees_what_the_first_one_merged(make_place, monkeypatch):
    place = await make_place({"a.txt": "1\n"})
    first, copy = await place.helper()
    (copy / "helper.py").write_text("made by the first\n")
    assert (await place.merge(first))["applied"]
    _second, copy = await place.helper()
    assert (copy / "helper.py").read_text() == "made by the first\n"


async def test_no_copy_from_a_subfolder_of_a_repository(make_place, monkeypatch):
    """git would copy the whole repository, which is more than the session
    was given; a merge then dropped everything outside the subfolder."""
    place = await make_place({"app/a.py": "1\n", "private": "x\n"})
    place.parent = (await place.runtime.create_session(
        {"model": "m", "workspace_kind": "local", "workspace_root": str(place.repo / "app")},
        principal="owner", role="admin"))["id"]
    with pytest.raises(HarnessError) as refused:
        await place.helper()
    assert refused.value.status == 409
    assert "top level" in refused.value.message and "inherit" in refused.value.message
    assert place.runtime.db.list_harness_subagents(parent_session_id=place.parent) == []


# == what a merge brings over ======================================================


async def test_a_merge_brings_every_kind_of_change_exactly(make_place, monkeypatch):
    place = await make_place({
        "latin.txt": b"caf\xe9\r\nold\r\n", "logo.bin": bytes(range(256)), "gone.txt": "x\n",
        "folder/x": "x\n", "file": "x\n", "trailing.txt": "a\n", "same.txt": "same\n"})
    git_test(place.repo, "config", "apply.whitespace", "fix")
    git_test(place.repo, "config", "core.autocrlf", "input")
    (place.repo / "mine.txt").write_text("the user's own new file\n")
    before = place.git_state()
    sid, copy = await place.helper()
    (copy / "latin.txt").write_bytes(b"caf\xe9\r\nnew\r\n")
    (copy / "logo.bin").write_bytes(bytes(reversed(range(256))))
    (copy / "gone.txt").unlink()
    shutil.rmtree(copy / "folder")
    (copy / "folder").write_text("now a file\n")
    (copy / "file").unlink()
    (copy / "file").mkdir()
    (copy / "file" / "inside").write_text("now a folder\n")
    (copy / "trailing.txt").write_text("a   \n\n\n")
    (copy / "gr\u00fc\u00dfe.txt").write_text("name\n")
    (copy / "run.sh").write_text("#!/bin/sh\n")
    (copy / "run.sh").chmod(0o755)
    os.symlink("run.sh", copy / "link")

    changed = {(f["status"], f["path"]) for f in (await place.summary(sid))["files_changed"]}
    assert ("A", "gr\u00fc\u00dfe.txt") in changed and ("D", "gone.txt") in changed
    res = await place.merge(sid)
    assert (res["applied"], res["outcome"], res["conflicts"]) == (True, "done", [])
    assert (place.repo / "latin.txt").read_bytes() == b"caf\xe9\r\nnew\r\n"
    assert (place.repo / "logo.bin").read_bytes() == bytes(reversed(range(256)))
    assert not (place.repo / "gone.txt").exists()
    assert (place.repo / "folder").read_text() == "now a file\n"
    assert (place.repo / "file" / "inside").read_text() == "now a folder\n"
    assert (place.repo / "trailing.txt").read_text() == "a   \n\n\n"
    assert (place.repo / "gr\u00fc\u00dfe.txt").read_text() == "name\n"
    assert os.stat(place.repo / "run.sh").st_mode & 0o111
    assert os.readlink(place.repo / "link") == "run.sh"
    assert (place.repo / "mine.txt").read_text() == "the user's own new file\n"
    assert place.git_state() == before              # nothing staged, nothing committed


async def test_edits_to_different_lines_merge_and_only_new_work_comes_next(make_place, monkeypatch):
    lines = [f"{n}\n" for n in range(1, 10)]
    place = await make_place({"a.txt": "".join(lines)})
    sid, copy = await place.helper()
    (copy / "a.txt").write_text("".join(["helper\n", *lines[1:]]))
    (place.repo / "a.txt").write_text("".join([*lines[:-1], "user\n"]))
    assert (await place.merge(sid))["applied"]
    assert (place.repo / "a.txt").read_text() == "".join(["helper\n", *lines[1:-1], "user\n"])
    assert (await place.summary(sid))["files_changed"] == []

    (copy / "later.txt").write_text("second round\n")
    again = await place.merge(sid)
    assert [f["path"] for f in again["files_changed"]] == ["later.txt"]
    third = await place.merge(sid)
    assert (third["applied"], third["outcome"], third["checkpoint_id"]) == (True, "nothing", None)


async def test_a_conflict_changes_no_file_and_says_why(make_place, monkeypatch):
    place = await make_place({
        "lines.txt": "1\n2\n3\n", "kept.txt": "k\n", "gone.txt": "g\n",
        ".gitignore": "local.cfg\n"})
    sid, copy = await place.helper()
    (copy / "fine.txt").write_text("this one alone would merge\n")
    (copy / "lines.txt").write_text("1\nhelper\n3\n")
    (place.repo / "lines.txt").write_text("1\nuser\n3\n")
    (copy / "kept.txt").unlink()
    (place.repo / "kept.txt").write_text("changed here\n")
    (copy / "gone.txt").write_text("changed there\n")
    (place.repo / "gone.txt").unlink()
    (copy / "both.txt").write_text("helper's\n")
    (place.repo / "both.txt").write_text("user's\n")
    git_test(copy, "add", "-f", "--intent-to-add", ".")
    (copy / ".gitignore").write_text("")
    (copy / "local.cfg").write_text("helper's\n")
    (place.repo / "local.cfg").write_text("the user's, and git ignores it\n")
    before, files = place.git_state(), place.files()

    res = await place.merge(sid)
    reasons = {row["path"]: row["reason"] for row in res["conflict_reasons"]}
    assert (res["applied"], res["outcome"], res["checkpoint_id"]) == (False, "conflict", None)
    assert set(res["conflicts"]) == set(reasons) == {
        "lines.txt", "kept.txt", "gone.txt", "both.txt", "local.cfg"}
    assert "same lines" in reasons["lines.txt"]
    assert "git ignores it" in reasons["local.cfg"]
    assert "+helper" in res["conflict_diff"]
    assert "no file was changed" in res["detail"]
    assert place.files() == files and place.git_state() == before
    assert (await place.summary(sid))["worktree_state"] == "conflict"

    # Once the coordinator has made room, the same helper merges.
    for name in ("lines.txt", "kept.txt"):
        (place.repo / name).write_text({"lines.txt": "1\n2\n3\n", "kept.txt": "k\n"}[name])
    (place.repo / "gone.txt").write_text("g\n")
    (place.repo / "both.txt").unlink()
    (place.repo / "local.cfg").unlink()
    assert (await place.merge(sid))["outcome"] == "done"
    assert (place.repo / "fine.txt").exists()


async def test_what_a_merge_cannot_bring_is_named(make_place, monkeypatch):
    place = await make_place({"a.txt": "1\n", ".gitignore": "*.log\n"})
    sid, copy = await place.helper()
    make_git_repo(copy / "cloned", {"inner.txt": "x\n"})
    (copy / "debug.log").write_text("ignored\n")
    (copy / "a.txt").write_text("2\n")
    res = await place.merge(sid, cleanup_after=True)
    assert res["applied"] and (place.repo / "a.txt").read_text() == "2\n"
    assert not (place.repo / "cloned").exists()
    assert [row["path"].rstrip("/") for row in res["left_out"]] == ["cloned"]
    assert res["ignored_files"] == ["debug.log"]
    # Only this copy has the clone, so it was not deleted although asked to.
    assert res["worktree_state"] == "integrated" and (copy / "cloned" / "inner.txt").exists()


async def test_no_program_from_the_repository_runs(make_place, tmp_path):
    """Looking at a helper's changes used to run the filter and diff
    programs named in the repository's config, with the app's environment."""
    place = await make_place({
        "a.dat": "1\n", ".gitattributes": "*.dat filter=spy diff=spy merge=spy\n"})
    ran = tmp_path / "ran"
    program = f"sh -c 'echo x >> {ran}; cat'"
    for key in ("filter.spy.clean", "filter.spy.smudge", "diff.spy.textconv",
                "diff.spy.command", "merge.spy.driver"):
        git_test(place.repo, "config", key, program)
    hook = place.repo / ".git" / "hooks" / "post-checkout"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text(f"#!/bin/sh\necho hook >> {ran}\n")
    hook.chmod(0o755)
    sid, copy = await place.helper()
    (copy / "a.dat").write_text("2\n")
    await place.summary(sid)
    assert (await place.merge(sid, cleanup_after=True))["worktree_state"] == "cleaned"
    assert (place.repo / "a.dat").read_text() == "2\n"
    assert not ran.exists()


async def test_a_merge_can_be_undone(make_place, monkeypatch):
    place = await make_place({"a.txt": "1\n"})
    (place.repo / "a.txt").write_text("the user's unsaved text\n")
    sid, copy = await place.helper()
    (copy / "a.txt").write_text("helper\n")
    (copy / "b.txt").write_text("new\n")
    res = await place.merge(sid)
    assert (place.repo / "a.txt").read_text() == "helper\n"
    row = place.runtime.db.get_harness_checkpoint(res["checkpoint_id"])
    assert row["kind"] == "pre_integrate" and row["session_id"] == place.parent
    await place.runtime.rollback(place.parent, res["checkpoint_id"],
                                 principal="owner", role="admin")
    assert (place.repo / "a.txt").read_text() == "the user's unsaved text\n"
    assert not (place.repo / "b.txt").exists()


async def test_work_whose_merge_was_undone_counts_as_unmerged(make_place, monkeypatch):
    """It went on counting as merged: merging again said the folder had it
    already, and deleting the copy said there was nothing to save."""
    place = await make_place({"a.txt": "1\n"})
    sid, copy = await place.helper()

    async def state() -> tuple:
        tree = await place.swarm.swarm_tree(place.parent, role_level="admin")
        [node] = tree["tree"]["children"]
        return node["worktree_state"], node["unmerged_files"], node["diff_error"]

    async def undo(checkpoint_id: str) -> str:
        return (await place.runtime.rollback(place.parent, checkpoint_id, principal="owner",
                                             role="admin"))["safety_checkpoint_id"]

    def there() -> list[str]:
        return [name for name in ("b.txt", "c.txt") if (place.repo / name).exists()]

    assert (await place.merge(sid))["detail"] == (
        "Nothing to merge: the helper changed no file since it started.")
    assert await state() == ("active", 0, None)
    (copy / "b.txt").write_text("one\n")
    first = await place.merge(sid)
    (copy / "c.txt").write_text("two\n")
    second = await place.merge(sid)
    assert await state() == ("integrated", 0, None) and there() == ["b.txt", "c.txt"]

    both = await undo(second["checkpoint_id"])
    assert await state() == ("integrated", 1, None) and there() == ["b.txt"]
    await undo(first["checkpoint_id"])
    assert await state() == ("active", 2, None) and there() == []
    # A rollback can be undone too, and then the work is merged again.
    await undo(both)
    assert await state() == ("integrated", 0, None) and there() == ["b.txt", "c.txt"]
    assert (await place.merge(sid))["detail"] == (
        "Nothing to merge: the helper changed no file since its work was last merged.")

    await undo(first["checkpoint_id"])
    res = await place.merge(sid)
    assert res["outcome"] == "done" and there() == ["b.txt", "c.txt"]
    await undo(res["checkpoint_id"])
    [row] = (await place.swarm.cancel_subagent(sid, cleanup_worktree=True, **WHO))["copies"]
    names = git_test(place.repo, "ls-tree", "--name-only", row["saved_commit"]).stdout
    assert names.split() == [b"a.txt", b"b.txt", b"c.txt"]
    refs = git_test(place.repo, "for-each-ref", "--format=%(refname)",
                    "refs/manifold/worktrees").stdout
    assert refs.decode().split() == [f"refs/manifold/worktrees/{sid}/discarded"]


async def test_a_rollback_that_got_part_of_the_way_takes_no_work_for_merged(make_place):
    """Going back to a state that held the merge, one of its files could not
    be written. The helper must not count as merged."""
    place = await make_place({"locked/a.txt": "1\n"})
    sid, copy = await place.helper()
    (copy / "b.txt").write_text("one\n")
    (copy / "locked" / "c.txt").write_text("two\n")
    merged = await place.merge(sid)

    async def roll_to(checkpoint_id: str) -> dict:
        return await place.runtime.rollback(place.parent, checkpoint_id, principal="owner",
                                            role="admin")

    undone = await roll_to(merged["checkpoint_id"])
    (place.repo / "locked").chmod(0o500)
    try:
        back = await roll_to(undone["safety_checkpoint_id"])
    finally:
        (place.repo / "locked").chmod(0o700)
    assert back["errors"] and (place.repo / "b.txt").exists()
    assert not (place.repo / "locked" / "c.txt").exists()
    assert place.runtime.db.get_harness_subagent(sid)["integrated_commit"] is None
    assert (await place.merge(sid))["files_changed_count"] == 1
    assert (place.repo / "locked" / "c.txt").read_text() == "two\n"


@pytest.mark.parametrize("other,same", [
    (("local", None, "{0}/repo"), True), (("local", None, "{0}/repo/inner"), False),
    (("local", None, "{0}"), False), (("none", None, None), False),
    (("remote_gpu", "i-1", "{0}/repo"), False)])
def test_a_checkpoint_speaks_only_for_its_own_repository(tmp_path, other, same):
    """A repository nested in another is not in its checkpoints, so rolling
    the outer one back does not undo a merge into the inner one."""
    (tmp_path / "repo" / "inner").mkdir(parents=True)
    kind, instance, root = other
    key = (kind, instance, root and root.format(tmp_path))
    assert same_folder(("local", None, str(tmp_path / "repo")), key) is same


def test_one_folder_on_gpu_instances():
    disk, shared = "/workspace/ephemeral/repo", "/lambda/nfs/data/repo"
    assert same_folder(("remote_gpu", "i-1", disk), ("remote_gpu", "i-1", disk))
    assert not same_folder(("remote_gpu", "i-1", disk), ("remote_gpu", "i-2", disk))
    assert same_folder(("remote_gpu", "i-1", shared), ("remote_gpu", "i-2", shared))
    assert not same_folder(("remote_gpu", "i-1", shared), ("remote_gpu", "i-1", shared + "/x"))


async def test_another_sessions_rollback_undoes_a_merge_too(make_place, tmp_path):
    """Two sessions on one folder: the second one's checkpoint is older than
    the merge, so rolling back to it takes the merged work away."""
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "own.txt", "content": "x\n"})]),
        Reply(content="done")])
    place = await make_place({"a.txt": "1\n"}, model=model)
    runtime = place.runtime
    other = (await runtime.create_session(
        {"model": "m", "workspace_kind": "local", "workspace_root": str(place.repo),
         "message": "go"}, principal="owner", role="admin"))["id"]
    await wait_run_end(runtime, other)
    [before] = runtime.db.list_harness_checkpoints(other)
    model.push(Reply(content="helper done"))
    sid, copy = await place.helper()
    (copy / "b.txt").write_text("one\n")
    await place.merge(sid)
    await runtime.rollback(other, before["id"], principal="owner", role="admin")
    assert not (place.repo / "b.txt").exists()
    assert runtime.db.get_harness_subagent(sid)["integrated_commit"] is None
    assert (await place.merge(sid))["outcome"] == "done"
    assert (place.repo / "b.txt").exists()
    # How it works is not part of the session's view.
    assert "merged" not in runtime.get(other, role="admin")["checkpoints"][0]


# == a helper's copy ends ============================================================


async def test_cancelling_saves_work_that_was_never_merged(make_place, monkeypatch):
    place = await make_place({"a.txt": "1\n"})
    sid, copy = await place.helper()
    (copy / "idea.txt").write_text("worth keeping\n")
    res = await place.swarm.cancel_subagent(sid, cleanup_worktree=True, **WHO)
    [row] = res["copies"]
    assert row["copy"] == "deleted" and not copy.exists()
    shown = git_test(place.repo, "show", f"{row['saved_commit']}:idea.txt").stdout
    assert shown == b"worth keeping\n"
    refs = git_test(place.repo, "for-each-ref", "--format=%(refname)", "refs/manifold").stdout
    assert refs.decode().split() == [f"refs/manifold/worktrees/{sid}/discarded"]
    assert git_test(place.repo, "worktree", "list").stdout.count(b"\n") == 1
    with pytest.raises(HarnessError, match="copy was deleted"):
        await place.swarm.message_subagent(sid, "go on", **WHO)


async def test_a_copy_that_cannot_be_saved_is_kept(make_place, monkeypatch):
    place = await make_place({"a.txt": "1\n"})
    sid, copy = await place.helper()
    make_git_repo(copy / "cloned", {"inner.txt": "x\n"})
    [row] = (await place.swarm.cancel_subagent(sid, cleanup_worktree=True, **WHO))["copies"]
    assert row["copy"] == "kept" and "cloned" in row["reason"]
    assert (copy / "cloned" / "inner.txt").exists()


async def test_other_worktrees_of_the_repository_are_never_forgotten(make_place, tmp_path, monkeypatch):
    """`git worktree prune` also forgets the user's own worktrees whose
    drive is not connected; it ran every time a helper's copy was removed."""
    place = await make_place({"a.txt": "1\n"})
    drive, away = tmp_path / "drive", tmp_path / "unplugged"
    git_test(place.repo, "worktree", "add", "-q", "--detach", str(drive))
    drive.rename(away)
    sid, _copy = await place.helper()
    await place.swarm.cancel_subagent(sid, cleanup_worktree=True, **WHO)
    away.rename(drive)
    assert git_test(drive, "status", "--porcelain").stdout == b""


async def test_a_spawn_that_is_cancelled_leaves_no_copy(make_place, monkeypatch):
    place = await make_place({"a.txt": "1\n"})
    held, go = asyncio.Event(), asyncio.Event()
    real = worktrees._snapshot_tree

    async def slow(adapter, **more):
        if Path(adapter.root) != place.repo:        # reading the new copy back
            held.set()
            await go.wait()
        return await real(adapter, **more)

    monkeypatch.setattr(worktrees, "_snapshot_tree", slow)
    task = asyncio.create_task(place.helper())
    await asyncio.wait_for(held.wait(), 60)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert git_test(place.repo, "worktree", "list").stdout.count(b"\n") == 1
    assert git_test(place.repo, "for-each-ref", "refs/manifold/worktrees").stdout == b""
    assert place.swarm._active() == 0


# == a merge that is interrupted, or meets another writer ===============================


async def test_a_merge_is_never_cut_in_half(make_place, monkeypatch):
    """The person closes the page (the request is cancelled) while files are
    being written: the merge goes on to its end and is recorded."""
    place = await make_place({"a.txt": "1\n"})
    sid, copy = await place.helper()
    for n in range(5):
        (copy / f"f{n}.txt").write_text(f"{n}\n")
    held, go = asyncio.Event(), asyncio.Event()
    real = worktrees.apply_tree

    async def slow(*args, **more):
        held.set()
        await go.wait()
        return await real(*args, **more)

    monkeypatch.setattr(worktrees, "apply_tree", slow)
    task = asyncio.create_task(place.merge(sid))
    await asyncio.wait_for(held.wait(), 60)
    with pytest.raises(HarnessError) as busy:       # nobody else may write there now
        await place.merge(sid)
    assert busy.value.status == 409 and "merg" in busy.value.message
    task.cancel()
    go.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await wait_until(lambda: (place.runtime.db.get_harness_subagent(sid)["worktree_state"]
                              == "integrated"))
    assert sorted(p.name for p in place.repo.glob("f*.txt")) == [f"f{n}.txt" for n in range(5)]
    assert place.runtime.db.list_harness_checkpoints(place.parent)[-1]["kind"] == "pre_integrate"


async def test_a_file_saved_during_the_merge_is_not_overwritten(make_place, monkeypatch):
    place = await make_place({"a.txt": "1\n", "b.txt": "1\n"})
    sid, copy = await place.helper()
    (copy / "a.txt").write_text("helper\n")
    (copy / "b.txt").write_text("helper\n")
    real = worktrees._plan

    async def and_the_user_saves(*args, **more):
        plan = await real(*args, **more)
        (place.repo / "a.txt").write_text("saved a moment ago\n")
        return plan

    monkeypatch.setattr(worktrees, "_plan", and_the_user_saves)
    res = await place.merge(sid)
    assert res["outcome"] == "conflict" and res["conflicts"] == ["a.txt"]
    assert (place.repo / "a.txt").read_text() == "saved a moment ago\n"
    assert (place.repo / "b.txt").read_text() == "1\n"
    monkeypatch.setattr(worktrees, "_plan", real)


async def test_an_approved_merge_brings_exactly_what_the_card_showed(make_place, tmp_path, monkeypatch):
    place = await make_place({"a.txt": "1\n"})
    sid, copy = await place.helper()
    (copy / "a.txt").write_text("shown\n")
    child, diff = await place.swarm.preview_merge(
        sid, parent_session_id=place.parent, **WHO)
    assert "+shown" in diff.patch and child["id"] == sid
    (copy / "a.txt").write_text("changed after the card\n")
    runtime = place.runtime
    result = await worktrees.integrate_worktree(
        runtime._adapter(runtime.db.get_harness_session(place.parent)),
        runtime._adapter(child), diff.base_commit, session_id=place.parent, step_index=0,
        tree=diff.tree, progress=RollbackProgress())
    assert result.outcome == "done"
    assert (place.repo / "a.txt").read_text() == "shown\n"


# == the coordinator's model does the merging ============================================


def _coordinator_and_helper(payload) -> Reply:
    """One model plays both. The coordinator: spawn, wait, merge, report.
    The helper writes one file."""
    results = [m for m in payload["messages"] if m["role"] == "tool"]
    tools = {tool["function"]["name"] for tool in payload.get("tools") or []}
    if "spawn_subagent" not in tools:
        return Reply(content="wrote it") if results else Reply(tool_calls=[
            call("write_file", {"path": "made.txt", "content": "by the helper\n"})])
    if not results:
        return Reply(tool_calls=[call("spawn_subagent", {"role": "coder", "goal": "go"})])
    # The newest result has the harness's status note behind it.
    helper = json.JSONDecoder().raw_decode(results[0]["content"])[0]["subagent_id"]
    if len(results) == 1:
        return Reply(tool_calls=[call("wait_subagents", {"subagent_ids": [helper]})])
    if len(results) == 2:
        # "strategy" was in the tool's schema until phase 134.
        return Reply(tool_calls=[call("integrate_subagent_diff", {"subagent_id": helper})])
    return Reply(content="reported")


async def _coordinate(place: Place) -> str:
    view = await place.runtime.create_session(
        {"model": "m", "workspace_kind": "local", "workspace_root": str(place.repo),
         "swarm": True, "message": "make the file"}, principal="owner", role="admin")
    return view["id"]


def _tool_turns(place: Place, sid: str) -> list[dict]:
    return [t for t in place.runtime.db.list_harness_turns(sid) if t["role"] == "tool"]


async def test_a_coordinator_merges_and_can_undo_it(make_place, tmp_path, monkeypatch):
    place = await make_place({"a.txt": "1\n"},
                         model=ScriptedModel([_coordinator_and_helper] * 12))
    sid = await _coordinate(place)
    row = await wait_run_end(place.runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    merged = _tool_turns(place, sid)[-1]
    assert merged["tool_name"] == "integrate_subagent_diff" and merged["meta"]["ok"] is True
    assert merged["content"].startswith("Merged") and "made.txt" in merged["content"]
    assert (place.repo / "made.txt").read_text() == "by the helper\n"
    assert place.runtime.db.pending_approvals() == []
    [kept] = [c for c in place.runtime.db.list_harness_checkpoints(sid)
              if c["kind"] == "pre_integrate"]
    await place.runtime.rollback(sid, kept["id"], principal="owner", role="admin")
    assert not (place.repo / "made.txt").exists()


async def test_a_gated_merge_shows_the_diff_before_it_asks(make_place, tmp_path, monkeypatch):
    place = await make_place({"a.txt": "1\n"},
                         model=ScriptedModel([_coordinator_and_helper] * 12),
                         gated_classes=("file_write",))
    runtime = place.runtime
    sid = await _coordinate(place)
    # The helper's own write asks first, then the merge.
    for tool in ("write_file", "integrate_subagent_diff"):
        await wait_until(lambda: runtime.db.pending_approvals())
        [card] = runtime.db.pending_approvals()
        args = card["args"] if isinstance(card["args"], dict) else json.loads(card["args"])
        assert args["tool"] == tool, args
        preview = args["preview"]
        if tool == "integrate_subagent_diff":
            assert "+by the helper" in preview["diff"] and "made.txt" in preview["files"]
            assert preview["helper"].startswith("[coder]")
            assert not (place.repo / "made.txt").exists()
        runtime.db.decide_approval(card["id"], "approved")
        await wait_until(lambda: not any(c["id"] == card["id"]
                                         for c in runtime.db.pending_approvals()))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    assert (place.repo / "made.txt").read_text() == "by the helper\n"


# == on a GPU instance ====================================================================


async def test_a_helper_on_a_gpu_instance_from_start_to_end(make_place, tmp_path):
    """Before phase 134 a helper's work on an instance could never be merged
    (what its copy started from was not recorded)."""
    lines = [f"{n}\n" for n in range(1, 10)]
    place = await make_place({
        "lines.txt": "".join(lines), "latin.txt": b"caf\xe9\r\nold\r\n", "gone.txt": "x\n",
        "a.dat": "1\n", ".gitattributes": "*.dat filter=spy\n"}, "remote")
    ran = tmp_path / "ran"
    for key in ("filter.spy.clean", "filter.spy.smudge"):
        git_test(place.repo, "config", key, f"sh -c 'echo x >> {ran}; cat'")
    (place.repo / "unsaved.txt").write_text("not in git yet\n")
    before = place.git_state()
    sid, copy = await place.helper()
    assert (copy / "unsaved.txt").read_text() == "not in git yet\n"

    (copy / "lines.txt").write_text("".join(["helper\n", *lines[1:]]))
    (place.repo / "lines.txt").write_text("".join([*lines[:-1], "user\n"]))
    (copy / "latin.txt").write_bytes(b"caf\xe9\r\nnew\r\n")
    (copy / "gone.txt").unlink()
    (copy / "a.dat").write_text("2\n")
    (copy / "gr\u00fc\u00dfe.sh").write_text("#!/bin/sh\n")
    (copy / "gr\u00fc\u00dfe.sh").chmod(0o755)
    res = await place.merge(sid)
    assert (res["applied"], res["outcome"]) == (True, "done"), res["detail"]
    assert (place.repo / "lines.txt").read_text() == "".join(["helper\n", *lines[1:-1], "user\n"])
    assert (place.repo / "latin.txt").read_bytes() == b"caf\xe9\r\nnew\r\n"
    assert not (place.repo / "gone.txt").exists()
    assert os.stat(place.repo / "gr\u00fc\u00dfe.sh").st_mode & 0o111
    assert place.git_state() == before and not ran.exists()

    (copy / "lines.txt").write_text("".join(["again\n", *lines[1:]]))
    (place.repo / "lines.txt").write_text("".join(["mine\n", *lines[1:]]))
    files = place.files()
    res = await place.merge(sid)
    assert (res["outcome"], res["conflicts"]) == ("conflict", ["lines.txt"])
    assert "+again" in res["conflict_diff"] and place.files() == files

    [row] = (await place.swarm.cancel_subagent(sid, cleanup_worktree=True, **WHO))["copies"]
    assert row["copy"] == "deleted" and not copy.exists()
    kept = git_test(place.repo, "show", f"{row['saved_commit']}:lines.txt").stdout
    assert kept.startswith(b"again\n")
    assert git_test(place.repo, "worktree", "list").stdout.count(b"\n") == 1
