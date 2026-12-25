"""Phase 119, review round 21: a checkpoint never follows a symlink swapped
in after the snapshot looked at the path.

The class is "check by path, then use by path". The snapshot used to lstat
each path (stat_paths) and then let `git hash-object --stdin-paths` open the
same NAME again, and open() follows a symlink, in the last component or in
any folder on the way. Code in another session's Docker container (which
sees only the repository) could swap an untracked file for a symlink to a
host file in that window: the host file's bytes were stored as a regular
file in the checkpoint, readable from .git/objects, and a rollback wrote
them into the workspace.

Now a local snapshot opens each file itself, one folder at a time from the
root with O_NOFOLLOW, checks the open file is a regular file and copies
THAT file's bytes for git to store. What was checked is what is stored.
"""

from __future__ import annotations

import asyncio
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from app.harness import checkpoints as ck
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import git_test, isolate_home, make_git_repo

SID = "hs_r21"
SECRET = "HOST-SECRET-BYTES\n"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    """A repo with one commit, and a 'host' secret outside it."""
    root = _real(make_git_repo(tmp_path / "repo", {"a.txt": "a\n", "d/y.txt": "tracked\n"}))
    secret = _real(tmp_path) / "outside" / "id_ed25519"
    secret.parent.mkdir()
    secret.write_text(SECRET)
    (secret.parent / "y.txt").write_text(SECRET)      # for the folder swap
    return root, secret


def _secret_sha(root: Path, secret: Path) -> str:
    # Computes the id only; nothing is written to the object store.
    return git_test(root, "hash-object", "--no-filters", str(secret)).stdout.decode().strip()


def _in_store(root: Path, sha: str) -> bool:
    return git_test(root, "cat-file", "-e", sha, check=False).returncode == 0


def _ls(root: Path, commit: str) -> dict[str, tuple[str, str]]:
    out = git_test(root, "ls-tree", "-r", "-z", commit).stdout.decode()
    entries = {}
    for record in filter(None, out.split("\0")):
        meta, _, path = record.partition("\t")
        mode, _kind, sha = meta.split()
        entries[path] = (mode, sha)
    return entries


class SwapAfterStat(LocalWorkspaceAdapter):
    """Runs `swap` right after the snapshot's lstat of every path: the
    window a concurrent writer races for, made deterministic."""

    def __init__(self, root, swap):
        super().__init__(root)
        self._swap = swap

    async def stat_paths(self, rel_paths):
        infos = await super().stat_paths(rel_paths)
        if self._swap is not None:
            swap, self._swap = self._swap, None
            swap()
        return infos


async def test_a_file_swapped_for_a_symlink_after_its_lstat_is_never_followed(tmp_path):
    root, secret = _setup(tmp_path)
    (root / "x").write_text("harmless\n")             # untracked, a regular file

    def swap():
        (root / "x").unlink()
        os.symlink(secret, root / "x")

    adapter = SwapAfterStat(root, swap)
    cp = await ck.create_checkpoint(adapter, SID, 1)
    entries = _ls(root, cp["commit_sha"])
    # What is there now is a symlink, so it is recorded as one: its target
    # text, never the bytes it points at.
    assert entries["x"][0] == "120000", entries
    target = git_test(root, "cat-file", "blob", entries["x"][1]).stdout.decode()
    assert target == str(secret)
    assert not _in_store(root, _secret_sha(root, secret)), \
        "the host file's bytes were written into the repository's object store"


async def test_a_folder_swapped_for_a_symlink_after_the_lstat_is_never_followed(tmp_path):
    root, secret = _setup(tmp_path)
    (root / "d" / "y.txt").write_text("changed\n")    # tracked, dirty

    def swap():
        os.rename(root / "d", tmp_path / "d-moved")
        os.symlink(secret.parent, root / "d")         # d/y.txt now leads outside

    adapter = SwapAfterStat(root, swap)
    cp = await ck.create_checkpoint(adapter, SID, 1)
    entries = _ls(root, cp["commit_sha"])
    # Beyond a symlinked folder there is no file (git's own view): the
    # tracked file is recorded as deleted, never read through the link.
    assert "d/y.txt" not in entries, entries
    assert not _in_store(root, _secret_sha(root, secret))


async def test_a_rollback_never_writes_host_bytes_after_a_swap(tmp_path):
    root, secret = _setup(tmp_path)
    (root / "x").write_text("harmless\n")

    def swap():
        (root / "x").unlink()
        os.symlink(secret, root / "x")

    cp = await ck.create_checkpoint(SwapAfterStat(root, swap), SID, 1)
    (root / "x").unlink()
    (root / "x").write_text("harmless\n")
    await ck.rollback_to(LocalWorkspaceAdapter(root), cp["commit_sha"], SID, 2)
    # The checkpoint held a symlink, so the rollback puts the symlink back:
    # the workspace never gets the host file's bytes as a file of its own.
    assert (root / "x").is_symlink()
    assert not _in_store(root, _secret_sha(root, secret))


async def test_a_real_concurrent_swapper_never_gets_host_bytes_stored(tmp_path):
    """The probe's race, in real time: a thread keeps swapping an untracked
    file between a regular file and a symlink to the secret (as code in a
    container would) while checkpoints are taken. Before the fix the secret
    landed in a checkpoint within a few tries."""
    root, secret = _setup(tmp_path)
    stage = _real(tmp_path) / "stage"
    stage.mkdir()
    target = root / "x"
    target.write_text("harmless\n")
    stop = threading.Event()

    def swapper():
        n = 0
        while not stop.is_set():
            n += 1
            link = stage / f"l{n}"
            os.symlink(secret, link)
            os.replace(link, target)
            reg = stage / f"r{n}"
            reg.write_text("harmless\n")
            os.replace(reg, target)

    thread = threading.Thread(target=swapper, daemon=True)
    adapter = LocalWorkspaceAdapter(root)
    thread.start()
    taken = 0
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and taken < 40:
            taken += 1
            try:
                cp = await ck.create_checkpoint(adapter, SID, taken)
            except (ck.CheckpointError, OSError):
                # A checkpoint that lost the race and failed stores nothing
                # (stat_paths itself can lose it: lstat said "link", then
                # the readlink found a file).
                continue
            mode, sha = _ls(root, cp["commit_sha"]).get("x", (None, None))
            if mode in ("100644", "100755"):
                blob = git_test(root, "cat-file", "blob", sha).stdout.decode()
                assert blob == "harmless\n", f"checkpoint {taken} stored the host file"
    finally:
        stop.set()
        thread.join(5)
    assert taken > 1
    assert not _in_store(root, _secret_sha(root, secret))


# -- ordinary behaviour the safe reader keeps --------------------------------------------


async def test_files_modes_and_links_are_stored_as_before(tmp_path):
    root = _real(make_git_repo(tmp_path / "repo", {"a.txt": "a\n", "run.sh": "echo\n"}))
    (root / "run.sh").chmod(0o755)
    (root / "sub").mkdir()
    (root / "sub" / "new.bin").write_bytes(bytes(range(256)) * 4)
    os.symlink("a.txt", root / "link")
    cp = await ck.create_checkpoint(LocalWorkspaceAdapter(root), SID, 1)
    entries = _ls(root, cp["commit_sha"])
    assert entries["run.sh"][0] == "100755"
    assert entries["a.txt"][0] == "100644"
    assert entries["link"][0] == "120000"
    blob = git_test(root, "cat-file", "blob", entries["sub/new.bin"][1]).stdout
    assert blob == bytes(range(256)) * 4
    # The same ids git itself computes for the files in place.
    for name in ("a.txt", "run.sh", "sub/new.bin"):
        assert entries[name][1] == git_test(
            root, "hash-object", "--no-filters", name).stdout.decode().strip()


async def test_many_files_span_several_copy_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(ck, "SNAPSHOT_COPY_BATCH_FILES", 3)
    monkeypatch.setattr(ck, "SNAPSHOT_COPY_BATCH_BYTES", 10)
    root = _real(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"}))
    for i in range(10):
        (root / f"f{i}.txt").write_text(f"file {i}\n" * (i + 1))
    cp = await ck.create_checkpoint(LocalWorkspaceAdapter(root), SID, 1)
    entries = _ls(root, cp["commit_sha"])
    for i in range(10):
        blob = git_test(root, "cat-file", "blob", entries[f"f{i}.txt"][1]).stdout.decode()
        assert blob == f"file {i}\n" * (i + 1)


async def test_an_untracked_file_that_grew_past_the_limit_after_its_lstat(tmp_path):
    root = _real(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"}))
    (root / "grows.txt").write_text("small\n")
    adapter = SwapAfterStat(root, lambda: (root / "grows.txt").write_text("x" * 5000))
    cp = await ck.create_checkpoint(adapter, SID, 1, max_file_bytes=1000)
    assert "grows.txt" not in _ls(root, cp["commit_sha"])
    assert {"path": "grows.txt", "reason": ck.REASON_TOO_LARGE} in cp["not_checkpointed"]


async def test_a_tracked_file_that_vanished_after_its_lstat_is_recorded_deleted(tmp_path):
    """Before, `hash-object` failed on the missing name and the whole
    checkpoint failed. Now it is what the open found: no file there."""
    root = _real(make_git_repo(tmp_path / "repo", {"a.txt": "a\n", "b.txt": "b\n"}))
    adapter = SwapAfterStat(root, lambda: (root / "b.txt").unlink())
    cp = await ck.create_checkpoint(adapter, SID, 1)
    assert "b.txt" not in _ls(root, cp["commit_sha"])
    assert {"status": "D", "path": "b.txt"} in cp["files_changed"]


async def test_a_file_swapped_for_a_fifo_never_blocks_the_snapshot(tmp_path):
    root = _real(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"}))
    (root / "pipe").write_text("was a file\n")

    def swap():
        (root / "pipe").unlink()
        os.mkfifo(root / "pipe")

    cp = await asyncio.wait_for(
        ck.create_checkpoint(SwapAfterStat(root, swap), SID, 1), timeout=30)
    assert "pipe" not in _ls(root, cp["commit_sha"])
    assert stat.S_ISFIFO(os.lstat(root / "pipe").st_mode)


async def test_an_unreadable_tracked_file_is_never_recorded_as_deleted(tmp_path):
    """A rollback to that checkpoint would then remove it. HEAD's entry stays,
    and the checkpoint names the file (Phase 192: it used to fail instead)."""
    if os.geteuid() == 0:
        pytest.skip("root can read a mode-000 file")
    root = _real(make_git_repo(tmp_path / "repo", {"a.txt": "a\n", "locked.txt": "l\n"}))
    (root / "locked.txt").chmod(0)
    try:
        cp = await ck.create_checkpoint(LocalWorkspaceAdapter(root), SID, 1)
    finally:
        (root / "locked.txt").chmod(0o644)
    assert "locked.txt" in _ls(root, cp["commit_sha"])
    assert cp["not_checkpointed"] == [{"path": "locked.txt",
                                       "reason": ck.REASON_UNREADABLE}]
