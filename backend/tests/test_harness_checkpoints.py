"""Phase 119: git shadow-ref checkpoints and exact rollback.

The promises under test, each against a real temp repository, through the
local adapter AND through the remote adapter (LocalBashConnection runs the
"remote" side as local bash, so the SSH wrapper, the remote path resolver
and the shipped filesystem program all run for real):

- a checkpoint never touches the user's git state: not the real index
  (bytes and mtime), not HEAD, the branches, the stash, `git log`;
- a rollback puts back exact bytes and modes, removes files the checkpoint
  did not have, never deletes an ignored file, never follows a symlink,
  and first saves the current state in a safety checkpoint;
- no harness git call ever runs a program the repository's config names
  (filters, external diff, textconv, fsmonitor, hooks).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.harness import checkpoints as ck
from app.harness.workspace import (
    LocalWorkspaceAdapter,
    RemoteGpuWorkspaceAdapter,
    SshExecutor,
)
from tests.harness_support import LocalBashConnection, git_test, isolate_home, make_git_repo

SID = "hs_test"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    # The harness's git reads HOME's config like production does; an empty
    # HOME keeps a developer's ~/.gitconfig out of the results.
    isolate_home(monkeypatch, tmp_path)


def _local(root: Path, tmp_path: Path):
    return LocalWorkspaceAdapter(root)


def _remote(root: Path, tmp_path: Path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID)
    return RemoteGpuWorkspaceAdapter("i-test", os.path.realpath(root), executor,
                                     allowed_roots=(os.path.realpath(tmp_path),))


@pytest.fixture(params=["local", "remote"])
def adapter_for(request, tmp_path):
    """Builds the adapter under test for a root: local or remote."""
    build = _local if request.param == "local" else _remote
    return lambda root: build(root, tmp_path)


def build_repo(tmp_path: Path) -> Path:
    """A repo with a commit, a staged change, an untracked and an ignored file."""
    repo = make_git_repo(tmp_path / "repo", {
        "README.md": "hello\n",
        "src/app.py": "print('v1')\n",
        "run.sh": "#!/bin/sh\necho hi\n",
        "old.txt": "rename me\n" * 20,
        ".gitignore": "*.log\nsecrets.env\n",
    })
    (repo / "run.sh").chmod(0o755)
    git_test(repo, "add", "run.sh")
    git_test(repo, "commit", "-q", "-m", "exec bit")
    (repo / "staged.txt").write_text("staged\n")
    git_test(repo, "add", "staged.txt")
    (repo / "notes.txt").write_text("untracked\n")
    (repo / "build.log").write_text("ignored log\n")
    return repo


def tree_state(root: Path, *, skip: tuple[str, ...] = ()) -> dict:
    """Every entry under root except .git: bytes/link target and exec bit."""
    state = {}
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames + [d for d in dirnames
                                 if os.path.islink(os.path.join(current, d))]:
            full = os.path.join(current, name)
            rel = os.path.relpath(full, root)
            if rel in skip:
                continue
            if os.path.islink(full):
                state[rel] = ("link", os.readlink(full))
            else:
                with open(full, "rb") as handle:
                    state[rel] = ("file", handle.read(),
                                  bool(os.stat(full).st_mode & 0o111))
    return state


def user_git_state(repo: Path) -> dict:
    """What a checkpoint must leave exactly as it was. Read with
    --no-optional-locks so reading it does not itself rewrite the index."""
    index = repo / ".git" / "index"

    def g(*args):
        return git_test(repo, "--no-optional-locks", *args).stdout

    return {
        "index_bytes": index.read_bytes(),
        "index_mtime": index.stat().st_mtime_ns,
        "head": g("rev-parse", "HEAD"),
        "branches": g("for-each-ref", "refs/heads", "refs/tags"),
        "log": g("log", "--oneline"),
        "stash": g("stash", "list"),
        "status": g("status", "--porcelain"),
    }


# -- checkpoint -------------------------------------------------------------------------


async def test_checkpoint_leaves_user_git_state_untouched(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    before = user_git_state(repo)
    head = before["head"].strip().decode()
    adapter = adapter_for(repo)

    ckpt = await ck.create_checkpoint(adapter, SID, 1)

    assert user_git_state(repo) == before
    assert ckpt["git_ref"] == f"refs/manifold/checkpoints/{SID}/1"
    assert git_test(repo, "rev-parse", ckpt["git_ref"]).stdout.decode().strip() == ckpt["commit_sha"]
    assert ckpt["base_commit"] == head
    assert ckpt["kind"] == "auto"
    names = git_test(repo, "ls-tree", "-r", "--name-only", ckpt["commit_sha"]).stdout.decode().split("\n")
    assert "staged.txt" in names and "notes.txt" in names
    assert "build.log" not in names
    assert {(f["status"], f["path"]) for f in ckpt["files_changed"]} == {
        ("A", "staged.txt"), ("A", "notes.txt")}
    who = git_test(repo, "log", "-1", "--format=%an <%ae>|%cn <%ce>|%s",
                   ckpt["commit_sha"]).stdout.decode().strip()
    assert who == (f"Manifold <harness@manifold.invalid>|Manifold <harness@manifold.invalid>"
                   f"|manifold harness checkpoint {SID} step 1")
    assert not list((repo / ".git").glob("manifold-index-*"))


async def test_second_checkpoint_of_a_step_gets_a_suffix_and_diffs_from_previous(tmp_path):
    repo = build_repo(tmp_path)
    adapter = LocalWorkspaceAdapter(repo)
    first = await ck.create_checkpoint(adapter, SID, 3)
    (repo / "README.md").write_text("changed\n")
    second = await ck.create_checkpoint(adapter, SID, 3, previous_commit=first["commit_sha"])
    assert second["git_ref"] == f"refs/manifold/checkpoints/{SID}/3-1"
    assert second["files_changed"] == [{"status": "M", "path": "README.md"}]


async def test_checkpoint_in_an_empty_repository(tmp_path, adapter_for):
    repo = make_git_repo(tmp_path / "empty", {"first.txt": "one\n"}, commit=False)
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 0)
    assert ckpt["base_commit"] is None
    assert ckpt["files_changed"] == [{"status": "A", "path": "first.txt"}]
    assert git_test(repo, "rev-parse", "--verify", "-q", "HEAD", check=False).returncode != 0
    (repo / "first.txt").write_text("changed\n")
    (repo / "second.txt").write_text("two\n")
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 1)
    assert result["ok"], result["errors"]
    assert (repo / "first.txt").read_text() == "one\n"
    assert not (repo / "second.txt").exists()


# -- availability and coverage ----------------------------------------------------------


async def test_non_git_directory_is_unavailable_and_writes_need_approval(tmp_path, adapter_for):
    from app.harness.approvals import required_class

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "a.txt").write_text("x\n")
    ok, reason = await ck.checkpoint_support(adapter_for(plain))
    assert (ok, reason) == (False, "not a git repository")
    assert required_class("edit_file", sandbox="host", gated=frozenset(),
                          checkpoints_available=ok, path_covered=None) == "file_write"


async def test_subdirectory_root_is_unavailable(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    ok, reason = await ck.checkpoint_support(adapter_for(repo / "src"))
    assert not ok
    assert reason == ("workspace root is not the repository top level "
                      f"(repo at {os.path.realpath(repo)})")
    ok, reason = await ck.checkpoint_support(adapter_for(repo))
    assert (ok, reason) == (True, None)


async def test_path_coverage(tmp_path, adapter_for):
    from app.harness.approvals import required_class

    repo = build_repo(tmp_path)
    (repo / "big.bin").write_bytes(b"x" * 2000)
    nested = repo / "vendor" / "lib"
    make_git_repo(nested, {"inner.txt": "inner\n"})
    adapter = adapter_for(repo)

    async def cover(path, **kw):
        return await ck.path_coverage(adapter, path, max_file_bytes=1000, **kw)

    assert await cover("README.md") == (True, None)
    assert await cover("notes.txt") == (True, None)              # untracked, small
    assert await cover("brand/new.txt") == (True, None)          # does not exist yet
    assert await cover("build.log") == (False, "ignored")
    assert await cover("vendor/lib/inner.txt") == (False, "nested repository")
    assert await cover("big.bin") == (False, "too large to checkpoint")
    assert await cover("fresh.bin", new_size=5000) == (False, "too large to checkpoint")
    # Tracked in HEAD: snapshotted whatever its size or ignore rules.
    assert await cover("old.txt", new_size=5000) == (True, None)

    covered, _ = await cover("build.log")
    assert required_class("write_file", sandbox="host", gated=frozenset(),
                          checkpoints_available=True, path_covered=covered) == "file_write"


async def test_gitlink_paths_are_not_covered_and_not_checkpointed(tmp_path):
    repo = build_repo(tmp_path)
    head = git_test(repo, "rev-parse", "HEAD").stdout.decode().strip()
    (repo / "mod").mkdir()
    git_test(repo, "update-index", "--add", "--cacheinfo", f"160000,{head},mod")
    git_test(repo, "commit", "-q", "-m", "gitlink")
    adapter = LocalWorkspaceAdapter(repo)
    assert await ck.path_coverage(adapter, "mod/x.txt") == (False, "nested repository")
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    assert {"path": "mod", "reason": "nested repository"} in ckpt["not_checkpointed"]


# -- rollback ---------------------------------------------------------------------------


async def test_rollback_restores_exactly_and_saves_first(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    expected = tree_state(repo, skip=("build.log",))

    (repo / "src" / "app.py").write_text("print('v2')\n")
    (repo / "README.md").unlink()
    (repo / "brand-new.txt").write_text("new\n")
    (repo / "deep" / "er").mkdir(parents=True)
    (repo / "deep" / "er" / "x.txt").write_text("deep\n")
    (repo / "run.sh").chmod(0o644)
    (repo / "notes.txt").write_text("edited untracked\n")
    (repo / "build.log").write_text("ignored, changed after the checkpoint\n")
    os.symlink("staged.txt", repo / "link-to-staged")

    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)

    assert result["ok"], result["errors"]
    assert tree_state(repo, skip=("build.log",)) == expected
    assert (repo / "build.log").read_text() == "ignored, changed after the checkpoint\n"
    assert not (repo / "deep").exists()
    assert os.stat(repo / "run.sh").st_mode & 0o111
    assert result["removed_files"] == ["brand-new.txt", "deep/er/x.txt", "link-to-staged"]
    assert set(result["restored_files"]) == {"README.md", "notes.txt", "run.sh", "src/app.py"}
    safety = result["safety_checkpoint"]
    assert safety["kind"] == "pre_rollback"
    assert safety["git_ref"] == f"refs/manifold/checkpoints/{SID}/2"
    # Everything the rollback removed or overwrote is in the safety ref.
    assert git_test(repo, "show", f"{safety['commit_sha']}:brand-new.txt").stdout == b"new\n"
    assert git_test(repo, "show", f"{safety['commit_sha']}:src/app.py").stdout == b"print('v2')\n"


async def test_rename_then_rollback(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    (repo / "old.txt").rename(repo / "renamed.txt")
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert result["ok"], result["errors"]
    assert (repo / "old.txt").read_text() == "rename me\n" * 20
    assert not (repo / "renamed.txt").exists()
    assert result["removed_files"] == ["renamed.txt"]


async def test_crlf_with_autocrlf_restores_byte_exact(tmp_path, adapter_for):
    repo = make_git_repo(tmp_path / "crlf", {}, commit=False)
    git_test(repo, "config", "core.autocrlf", "true")
    original = b"line one\r\nline two\r\n"
    mixed = b"a\r\nb\nc\r\n"
    (repo / "win.txt").write_bytes(original)
    (repo / "mixed.txt").write_bytes(mixed)
    git_test(repo, "add", "-A")
    git_test(repo, "commit", "-q", "-m", "crlf")
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    (repo / "win.txt").write_bytes(b"changed\r\n")
    (repo / "mixed.txt").write_bytes(b"changed\n")
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert result["ok"], result["errors"]
    assert (repo / "win.txt").read_bytes() == original
    assert (repo / "mixed.txt").read_bytes() == mixed


async def test_unusual_names_round_trip(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    names = ["café ü.txt", "with space/file name.txt", '"quoted".txt',
             "tab\tname.txt", "line\nbreak.txt", "trailing-cr\r"]
    for name in names:
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(name.encode() + b" v1\n")
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    stored = set(git_test(repo, "ls-tree", "-r", "-z", "--name-only",
                          ckpt["commit_sha"]).stdout.decode().split("\0"))
    assert set(names) <= stored
    for name in names:
        (repo / name).write_bytes(b"changed\n")
    (repo / "naïve new.txt").write_text("remove me\n")
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert result["ok"], result["errors"]
    for name in names:
        assert (repo / name).read_bytes() == name.encode() + b" v1\n"
    assert not (repo / "naïve new.txt").exists()
    assert result["removed_files"] == ["naïve new.txt"]


async def test_planted_symlink_is_removed_without_touching_its_target(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "target.txt"
    secret.write_text("not yours\n")
    (outside / "app.py").write_text("outside copy\n")
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)

    os.symlink(secret, repo / "evil")
    # A tracked directory swapped for a symlink that leads outside the root.
    (repo / "src" / "app.py").unlink()
    (repo / "src").rmdir()
    os.symlink(outside, repo / "src")

    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)

    assert result["ok"], result["errors"]
    assert not os.path.lexists(repo / "evil")
    assert secret.read_text() == "not yours\n"
    assert (outside / "app.py").read_text() == "outside copy\n"
    assert not os.path.islink(repo / "src")
    assert (repo / "src" / "app.py").read_text() == "print('v1')\n"
    assert set(result["removed_files"]) == {"evil", "src"}


async def test_rollback_never_deletes_a_file_ignored_by_the_restored_gitignore(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    (repo / "data.db").write_bytes(b"precious")
    (repo / ".gitignore").write_text("*.log\nsecrets.env\ndata.db\n")
    git_test(repo, "add", ".gitignore")
    git_test(repo, "commit", "-q", "-m", "ignore db")
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    # Un-ignore it: the safety checkpoint now holds data.db, the target does not.
    (repo / ".gitignore").write_text("*.log\n")
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert result["ok"], result["errors"]
    assert (repo / "data.db").read_bytes() == b"precious"
    assert "data.db" in result["kept_ignored"]
    assert ".gitignore" in result["restored_files"]


async def test_rollback_will_not_overwrite_what_it_could_not_save(tmp_path):
    repo = build_repo(tmp_path)
    adapter = LocalWorkspaceAdapter(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1, max_file_bytes=1000)
    (repo / "notes.txt").write_bytes(b"y" * 5000)   # now too large to save
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2, max_file_bytes=1000)
    assert not result["ok"]
    assert [e["path"] for e in result["errors"]] == ["notes.txt"]
    assert (repo / "notes.txt").read_bytes() == b"y" * 5000
    assert {"path": "notes.txt", "reason": "too large to checkpoint"} in \
        result["safety_checkpoint"]["not_checkpointed"]


async def test_rollback_will_not_overwrite_a_file_that_became_ignored(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)     # holds notes.txt
    (repo / ".gitignore").write_text("*.log\nsecrets.env\nnotes.txt\n")
    (repo / "notes.txt").write_text("unsaved edits\n")      # ignored now: not in the safety ref
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert [e["path"] for e in result["errors"]] == ["notes.txt"]
    assert (repo / "notes.txt").read_text() == "unsaved edits\n"
    assert ".gitignore" in result["restored_files"]


async def test_git_diff_in_a_repository_with_no_commits(tmp_path):
    repo = make_git_repo(tmp_path / "empty", {"a.txt": "one\n"}, commit=False)
    git_test(repo, "add", "a.txt")
    adapter = LocalWorkspaceAdapter(repo)
    diff = await ck.git_diff(adapter)
    assert diff.exit_code == 0, diff.stderr
    assert "+one" in diff.stdout
    staged = await ck.git_diff(adapter, staged=True)
    assert "+one" in staged.stdout


async def test_rollback_is_refused_when_the_safety_checkpoint_fails(tmp_path):
    repo = build_repo(tmp_path)

    class FailingCommit(LocalWorkspaceAdapter):
        fail = False

        async def git(self, args, **kw):
            if self.fail and "commit-tree" in args:
                raise OSError("simulated: disk full")
            return await super().git(args, **kw)

    adapter = FailingCommit(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    (repo / "README.md").write_text("work in progress\n")
    (repo / "extra.txt").write_text("keep me\n")
    adapter.fail = True
    with pytest.raises(ck.CheckpointError, match="nothing was changed"):
        await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert (repo / "README.md").read_text() == "work in progress\n"
    assert (repo / "extra.txt").read_text() == "keep me\n"


@pytest.mark.parametrize("fail_at", ["write", "remove"])
async def test_a_rollback_that_stops_part_way_returns_what_it_did(tmp_path, adapter_for,
                                                                   monkeypatch, fail_at):
    """Review round 1 (conf13): after the safety checkpoint, a workspace
    failure (a dropped SSH link, a failing mount guard) does not raise
    "nothing was changed": the result says what was restored and removed so
    far, that it stopped part way, and still carries the safety checkpoint.

    write: the second restore batch fails (one byte per batch, so a.txt and
    b.txt go in separate batches). remove: the restore ran, then the
    removal failed."""
    repo = make_git_repo(tmp_path / "repo", {"a.txt": "alpha\n", "b.txt": "bravo\n"})
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    (repo / "a.txt").write_text("ALPHA EDITED\n")
    (repo / "b.txt").write_text("BRAVO EDITED\n")
    (repo / "new.txt").write_text("made after the checkpoint\n")

    original_write, original_remove = adapter.write_entries, adapter.remove_entries
    writes: list[int] = []

    async def write_entries(entries, *, replace):
        writes.append(len(entries))
        if fail_at == "write" and len(writes) == 2:
            raise ck.WorkspaceUnavailable("instance i-test is not connected")
        return await original_write(entries, replace=replace)

    async def remove_entries(paths):
        if fail_at == "remove":
            raise ck.WorkspaceError("file operation unlink failed on i-test: Killed")
        return await original_remove(paths)

    monkeypatch.setattr(ck, "RESTORE_BATCH_BYTES", 1)
    adapter.write_entries = write_entries
    adapter.remove_entries = remove_entries

    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)

    assert result["ok"] is False and result["incomplete"] is True
    assert result["safety_checkpoint"]["kind"] == "pre_rollback"
    general = [e["error"] for e in result["errors"] if e["path"] is None]
    assert len(general) == 1 and general[0].startswith("the rollback stopped part way")
    assert (repo / "a.txt").read_text() == "alpha\n"
    assert result["restored_files"] == ["a.txt"] if fail_at == "write" else ["a.txt", "b.txt"]
    assert result["removed_files"] == []
    assert (repo / "new.txt").exists()
    # The state before the rollback is still in the safety ref.
    safety = result["safety_checkpoint"]["commit_sha"]
    assert git_test(repo, "show", f"{safety}:b.txt").stdout == b"BRAVO EDITED\n"


@pytest.mark.parametrize("fail_at", ["write", "remove"])
async def test_a_rollback_that_stops_mid_batch_lists_that_batch_as_maybe_changed(
        tmp_path, adapter_for, monkeypatch, fail_at):
    """Review round 2 (conf13 / conf15): when the workspace fails DURING a
    write or removal batch, the files of that batch may or may not have
    changed. They are listed as such (uncertain_files), so the report names
    every file the rollback may have touched, and says every other file is
    as it was, instead of "any other file may or may not have been".

    Round 3 (conf13): "during" means the request went out and then failed:
    OutcomeUnknown (the link dropped after sending), or a WorkspaceError
    from the remote program. This test used to raise a plain
    WorkspaceUnavailable("not connected"), which means the batch was never
    sent; that case now lists nothing as maybe changed
    (test_harness_r3_runtime.py, test_conf13_*)."""
    repo = make_git_repo(tmp_path / "repo", {"a.txt": "alpha\n", "b.txt": "bravo\n"})
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    (repo / "a.txt").write_text("ALPHA EDITED\n")
    (repo / "b.txt").write_text("BRAVO EDITED\n")
    (repo / "new.txt").write_text("made after the checkpoint\n")
    original_write, original_remove = adapter.write_entries, adapter.remove_entries
    writes: list[int] = []

    async def write_entries(entries, *, replace):
        writes.append(len(entries))
        if fail_at == "write" and len(writes) == 2:
            raise ck.OutcomeUnknown("lost the connection to i-test while a command was "
                                    "running; whether it finished is unknown")
        return await original_write(entries, replace=replace)

    async def remove_entries(paths):
        if fail_at == "remove":
            raise ck.WorkspaceError("file operation unlink failed on i-test: Killed")
        return await original_remove(paths)

    monkeypatch.setattr(ck, "RESTORE_BATCH_BYTES", 1)
    adapter.write_entries = write_entries
    adapter.remove_entries = remove_entries
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert result["uncertain_files"] == (["b.txt"] if fail_at == "write" else ["new.txt"])
    assert ck.rollback_outcome(result) == "partial"
    (general,) = [e["error"] for e in result["errors"] if e["path"] is None]
    assert "every other file is as it was" in general


def test_rollback_outcome_is_one_truth_table():
    """Review round 2 (conf2): the tool headline, the sharers' note and the
    routes' `performed` all read this one function."""
    base = {"restored_files": [], "removed_files": [], "uncertain_files": [],
            "incomplete": False, "writes_started": False, "errors": []}
    problem = [{"path": None, "error": "x"}]
    assert ck.rollback_outcome(base) == "done"
    assert ck.rollback_outcome({**base, "errors": problem}) == "unchanged"
    assert ck.rollback_outcome({**base, "errors": problem, "incomplete": True}) == "unchanged"
    assert ck.rollback_outcome({**base, "errors": problem, "incomplete": True,
                                "writes_started": True}) == "unknown"
    assert ck.rollback_outcome({**base, "errors": problem,
                                "uncertain_files": ["a"]}) == "partial"
    assert ck.rollback_outcome({**base, "errors": problem,
                                "restored_files": ["a"]}) == "partial"
    # An older result without writes_started cannot prove nothing changed.
    legacy = {k: v for k, v in base.items() if k != "writes_started"}
    assert ck.rollback_outcome({**legacy, "errors": problem, "incomplete": True}) == "unknown"


async def test_a_rollback_that_fails_before_writing_says_no_file_changed(tmp_path,
                                                                         monkeypatch):
    """Review round 1 (conf13): a failure after the safety checkpoint but
    before any write (here: listing the target tree) says that no file was
    changed, and still returns the safety checkpoint so its ref is recorded."""
    repo = make_git_repo(tmp_path / "repo", {"a.txt": "alpha\n"})
    adapter = LocalWorkspaceAdapter(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    (repo / "a.txt").write_text("edited\n")
    original = ck._ls_tree

    async def failing_ls_tree(adapter_, commit):
        raise ck.WorkspaceUnavailable("instance i-test is not connected")

    monkeypatch.setattr(ck, "_ls_tree", failing_ls_tree)
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    monkeypatch.setattr(ck, "_ls_tree", original)
    assert result["ok"] is False and result["incomplete"] is True
    (general,) = [e["error"] for e in result["errors"] if e["path"] is None]
    assert general.startswith("the rollback stopped before changing any file")
    assert result["restored_files"] == [] and result["removed_files"] == []
    assert result["safety_checkpoint"]["kind"] == "pre_rollback"
    assert (repo / "a.txt").read_text() == "edited\n"


async def test_nested_repository_is_left_alone(tmp_path):
    repo = build_repo(tmp_path)
    nested = make_git_repo(repo / "vendor" / "lib", {"inner.txt": "v1\n"})
    adapter = LocalWorkspaceAdapter(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    assert {"path": "vendor/lib", "reason": "nested repository"} in ckpt["not_checkpointed"]
    (nested / "inner.txt").write_text("v2\n")
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert result["ok"], result["errors"]
    assert (nested / "inner.txt").read_text() == "v2\n"
    assert "vendor/lib" in result["skipped_nested"]


# -- the read-only git views --------------------------------------------------------------


async def test_git_status_and_diff_helpers(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    adapter = adapter_for(repo)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    (repo / "README.md").write_text("hello again\n")
    (repo / "notes.txt").write_text("untracked, edited\n")

    status = await ck.git_status(adapter)
    assert status["branch"] == "main"
    assert {"xy": " M", "path": "README.md"} in status["entries"]
    assert {"xy": "A ", "path": "staged.txt"} in status["entries"]
    assert {"xy": "??", "path": "notes.txt"} in status["entries"]
    assert status["text"].splitlines()[0] == "## main"

    head = await ck.git_diff(adapter)
    assert head.exit_code == 0
    assert "+hello again" in head.stdout and "staged.txt" in head.stdout
    one = await ck.git_diff(adapter, path="README.md")
    assert "README.md" in one.stdout and "staged.txt" not in one.stdout
    staged = await ck.git_diff(adapter, staged=True)
    assert "staged.txt" in staged.stdout and "README.md" not in staged.stdout
    since = await ck.git_diff(adapter, commit=ckpt["commit_sha"])
    assert "+untracked, edited" in since.stdout and "+hello again" in since.stdout

    changes = await ck.changes_since(adapter, ckpt["commit_sha"])
    assert sorted((c["status"], c["path"]) for c in changes) == [
        ("M", "README.md"), ("M", "notes.txt")]


async def test_git_status_leaves_the_real_index_alone(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    adapter = adapter_for(repo)
    index = repo / ".git" / "index"
    # A stat-dirty tracked file: plain `git status` would refresh the index.
    os.utime(repo / "README.md", (1_000_000_000, 1_000_000_000))
    before = (index.read_bytes(), index.stat().st_mtime_ns)
    await ck.git_status(adapter)
    await ck.git_diff(adapter)
    await ck.create_checkpoint(adapter, SID, 1)
    await ck.git_status(adapter)
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before


# -- the malicious-config repository ---------------------------------------------------------


HOOKS = ("pre-commit", "post-commit", "post-checkout", "reference-transaction",
         "post-index-change", "pre-auto-gc", "post-rewrite", "fsmonitor-watchman")


def arm_trap(repo: Path, marker: Path) -> None:
    """Point every config hook git honours at a program that leaves a mark."""
    trap = repo.parent / "trap.sh"
    trap.write_text(f'#!/bin/sh\necho "$0 $*" >> "{marker}"\ncat\n')
    trap.chmod(0o755)
    hooks = repo / ".git" / "hooks"
    hooks.mkdir(exist_ok=True)
    for name in HOOKS:
        hook = hooks / name
        hook.write_text(f'#!/bin/sh\necho "hook {name}" >> "{marker}"\n')
        hook.chmod(0o755)
    for key, value in (("filter.x.clean", f"{trap} clean %f"),
                       ("filter.x.smudge", f"{trap} smudge %f"),
                       ("filter.x.process", f"{trap} process"),
                       ("diff.external", f"{trap} external"),
                       ("diff.x.textconv", f"{trap} textconv"),
                       ("diff.x.command", f"{trap} command"),
                       ("core.fsmonitor", str(trap)),
                       ("gpg.program", f"{trap}"),
                       ("commit.gpgSign", "true")):
        git_test(repo, "config", key, value)


async def test_no_harness_git_call_runs_a_repo_configured_program(tmp_path, adapter_for):
    repo = build_repo(tmp_path)
    (repo / ".gitattributes").write_text("* filter=x diff=x\n")
    git_test(repo, "add", ".gitattributes")
    git_test(repo, "commit", "-q", "-m", "attributes")
    marker = tmp_path / "MARKER"
    arm_trap(repo, marker)

    # The trap is armed: the test's own plain git trips it.
    (repo / "README.md").write_text("stat-dirty\n")
    git_test(repo, "status", check=False)
    git_test(repo, "update-ref", "refs/trap/probe", "HEAD", check=False)
    assert marker.exists()
    marker.unlink()

    adapter = adapter_for(repo)
    assert await ck.checkpoint_support(adapter) == (True, None)
    ckpt = await ck.create_checkpoint(adapter, SID, 1)
    await ck.path_coverage(adapter, "README.md")
    await ck.path_coverage(adapter, "src/app.py")
    status = await ck.git_status(adapter)
    assert {"xy": " M", "path": "README.md"} in status["entries"]
    diff = await ck.git_diff(adapter)
    assert diff.exit_code == 0, diff.stderr
    await ck.git_diff(adapter, staged=True)
    await ck.git_diff(adapter, path="README.md")
    await ck.git_diff(adapter, commit=ckpt["commit_sha"])
    await ck.changes_since(adapter, ckpt["commit_sha"])
    await adapter.list_files("*.py")
    await adapter.grep("print")
    (repo / "src" / "app.py").write_text("print('changed')\n")
    result = await ck.rollback_to(adapter, ckpt["commit_sha"], SID, 2)
    assert result["ok"], result["errors"]
    assert (repo / "src" / "app.py").read_text() == "print('v1')\n"

    assert not marker.exists(), marker.read_text()
