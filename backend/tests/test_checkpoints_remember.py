"""Phase 578: a running session does not read every file again for each step.

A checkpoint copied and hashed the whole folder, and so did the note on what
changed before each model turn: 2.5 seconds a step with 4,000 files, and no
note at all where one look took longer than its 20 seconds.
"""

import os
import time
from pathlib import Path

import pytest

from app.harness import checkpoints as ck
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import (
    Reply, ScriptedModel, build_runtime, call, git_test, isolate_home, make_git_repo,
    wait_run_end)

SID = "hs_seen"


@pytest.fixture
def repo(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)
    monkeypatch.setattr(ck, "SETTLED_SECONDS", 0)       # the files are new here
    return Path(os.path.realpath(make_git_repo(
        tmp_path / "repo", {f"d/{i}.txt": f"{i}\n" for i in range(20)})))


@pytest.fixture
def read(monkeypatch):
    """How many files each call that stores bytes was given."""
    real, counts = ck._git, []

    async def counting(adapter, args, **kwargs):
        if "--stdin-paths" in args:
            counts.append(kwargs["stdin"].count(b"\n"))
        return await real(adapter, args, **kwargs)
    monkeypatch.setattr(ck, "_git", counting)
    return counts


async def test_only_what_changed_is_read_again(repo, read):
    adapter, seen = LocalWorkspaceAdapter(repo), {}
    first = await ck.create_checkpoint(adapter, SID, 1, seen=seen)
    assert await ck.changes_since(adapter, first["commit_sha"], seen=seen) == []
    assert read == [20]
    (repo / "d/3.txt").write_text("other\n")
    (repo / "new.txt").write_text("new\n")
    (repo / "d/4.txt").unlink()
    (repo / "d/5.txt").chmod(0o755)
    second = await ck.create_checkpoint(adapter, SID, 2, seen=seen,
                                        previous_commit=first["commit_sha"])
    assert read == [20, 3]
    assert {(c["status"], c["path"]) for c in second["files_changed"]} == {
        ("M", "d/3.txt"), ("A", "new.txt"), ("D", "d/4.txt"), ("M", "d/5.txt")}
    # The same tree as somebody finds who reads all of it.
    whole = await ck._snapshot_tree(adapter, max_file_bytes=1 << 20)
    remembered = await ck._snapshot_tree(adapter, max_file_bytes=1 << 20, seen=seen)
    assert whole.tree == remembered.tree
    assert read == [20, 3, 20]


async def test_a_date_that_was_put_back_hides_no_change(repo):
    adapter, seen, file = LocalWorkspaceAdapter(repo), {}, repo / "d/7.txt"
    first = await ck.create_checkpoint(adapter, SID, 1, seen=seen)
    before = file.stat()
    with open(file, "r+") as f:             # the same file, as long as before
        f.write("8")
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (file.stat().st_ino, file.stat().st_size, file.stat().st_mtime_ns) == (
        before.st_ino, before.st_size, before.st_mtime_ns)
    assert await ck.changes_since(adapter, first["commit_sha"], seen=seen) == [
        {"status": "M", "path": "d/7.txt"}]


async def test_a_file_that_has_just_changed_is_not_remembered(repo, read, monkeypatch):
    """Two changes within one tick of the disk's clock carry the same time."""
    monkeypatch.setattr(ck, "SETTLED_SECONDS", 3.0)
    adapter, seen = LocalWorkspaceAdapter(repo), {}
    for _ in range(2):
        await ck._snapshot_tree(adapter, max_file_bytes=1 << 20, seen=seen)
    assert read == [20, 20] and seen == {}
    later = time.time_ns() + int(4e9)
    monkeypatch.setattr(ck.time, "time_ns", lambda: later)
    for _ in range(2):
        await ck._snapshot_tree(adapter, max_file_bytes=1 << 20, seen=seen)
    assert read == [20, 20, 20] and len(seen) == 20


async def test_what_git_threw_away_is_read_and_stored_again(repo, read):
    adapter, seen = LocalWorkspaceAdapter(repo), {}
    first = await ck.create_checkpoint(adapter, SID, 1, seen=seen)
    (repo / "new.txt").write_text("in no commit\n")
    await ck.changes_since(adapter, first["commit_sha"], seen=seen)
    git_test(repo, "prune", "--expire=now")
    second = await ck.create_checkpoint(adapter, SID, 2, seen=seen)
    assert git_test(repo, "show", f"{second['commit_sha']}:new.txt").stdout == b"in no commit\n"
    assert read == [20, 1, 21]


async def test_a_remembered_file_that_became_a_link_is_a_link(repo, tmp_path):
    adapter, seen = LocalWorkspaceAdapter(repo), {}
    await ck.create_checkpoint(adapter, SID, 1, seen=seen)
    outside = tmp_path / "outside.txt"
    outside.write_text("9\n")
    (repo / "d/9.txt").unlink()
    (repo / "d/9.txt").symlink_to(outside)
    second = await ck.create_checkpoint(adapter, SID, 2, seen=seen)
    line = git_test(repo, "ls-tree", second["commit_sha"], "d/9.txt").stdout.decode()
    assert line.startswith("120000 ")


async def test_the_copy_before_a_rollback_reads_everything(repo, read):
    adapter, seen = LocalWorkspaceAdapter(repo), {}
    first = await ck.create_checkpoint(adapter, SID, 1, seen=seen)
    (repo / "d/1.txt").write_text("changed\n")
    assert (await ck.rollback_to(adapter, first["commit_sha"], SID, 2))["ok"]
    assert read[:2] == [20, 20] and (repo / "d/1.txt").read_text() == "1\n"


async def test_a_folder_kept_open_answers_for_its_own_files_only(repo):
    """One folder stays open for the next file of a list; what is refused or
    missing in between must not answer for a neighbour."""
    (repo / "link").symlink_to(repo / "d")
    (repo / "shut").mkdir()
    (repo / "shut/s.txt").write_text("s")
    (repo / "shut").chmod(0)
    paths = ["d/1.txt", "d/2.txt", "shut/s.txt", "shut/t.txt", "d/3.txt", "link/1.txt",
             "none/1.txt", "d/none.txt", "d/1.txt/x", "d/4.txt"]
    try:
        adapter = LocalWorkspaceAdapter(repo)
        await adapter.stat_paths(paths)
        open_before = len(os.listdir("/dev/fd"))
        kinds = [found["t"] for found in await adapter.stat_paths(paths)]
        assert kinds == ["file", "file", "closed", "closed", "file", "blocked",
                         "missing", "missing", "blocked", "file"]
        temp = repo.parent / "copies"
        temp.mkdir()
        got = ck._copy_batch(str(repo), adapter.root_identity(), paths, str(temp), set(), 9)
        assert [found["t"] for found in got] == [
            "file", "file", "closed", "closed", "file", "gone", "gone", "gone", "gone", "file"]
        assert (temp / "4").read_text() == "3\n" and (temp / "9").read_text() == "4\n"
        assert len(os.listdir("/dev/fd")) == open_before
    finally:
        (repo / "shut").chmod(0o755)


async def test_a_session_reads_its_folder_once(repo, read, tmp_path):
    """Both looks of each step: the checkpoint and the note on what changed."""
    runtime = build_runtime(tmp_path, ScriptedModel([
        *(Reply(tool_calls=[call("write_file", {"path": f"new{n}.txt", "content": f"{n}\n"})])
          for n in range(3)),
        Reply(content="done")]))
    admin = {"principal": "root-admin", "role": "admin"}
    try:
        view = await runtime.create_session({
            "model": "scripted", "workspace_kind": "local", "workspace_root": str(repo),
            }, **admin)
        await runtime.send_message(view["id"], "write three files", **admin)
        end = await wait_run_end(runtime, view["id"])
        assert len(runtime.db.list_harness_checkpoints(view["id"])) == 3, end
        # 20 files, then each new one: by the note, or the checkpoint after it.
        assert read[0] == 20 and sum(read) == 23
    finally:
        await runtime.stop()
        runtime.db.close()

