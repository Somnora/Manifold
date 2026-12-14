"""Phase 119, review round 21: the file program acts on the folder it checked.

The class is "check by path, then act by path" (TOCTOU). FS_OPS_PROGRAM
walked the folders on the way to a file with lstat, then wrote, unlinked or
removed the FULL path by name. A folder swapped for a symlink in between
(code in a Docker container sees the workspace and can rename inside it)
was followed: write_file and rollbacks wrote or deleted host files outside
the workspace. The local adapter's read_bytes had the same shape on the
read side: realpath, then open the real path by name.

Now every walk opens each folder relative to the one before with
O_DIRECTORY|O_NOFOLLOW, and every last step (stat, readlink, unlink,
symlink, open, rmdir) is done relative to the descriptor of the folder that
was checked. A swap after the walk changes nothing: the descriptor still
names the folder that was looked at.

Every race is forced the same way: a hook swaps the folder `d` for a
symlink to an outside folder right after the program's own walk returned,
in-process for the local adapter and inside the shipped program for the
remote one (over the suite's LocalBashConnection).
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.workspace import (LocalWorkspaceAdapter, RemoteGpuWorkspaceAdapter,
                                   SshExecutor, WorkspaceError)
from tests.harness_support import LocalBashConnection, remote_test_adapter

OUTSIDE_KEYS = "REAL-KEYS\n"
ATTACK = b"ATTACKER-KEY\n"


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    """A workspace root with d/authorized_keys and d/empty/, and an outside
    folder (standing in for ~/.ssh) with the same names."""
    base = Path(os.path.realpath(tmp_path))
    root = base / "repo"
    outside = base / "home-ssh"
    (root / "d" / "empty").mkdir(parents=True)
    (root / "d" / "authorized_keys").write_text("workspace\n")
    (outside / "empty").mkdir(parents=True)
    (outside / "authorized_keys").write_text(OUTSIDE_KEYS)
    return root, outside


def _swap(root: Path, outside: Path) -> None:
    # What a racing container can do inside the root: move the folder
    # aside (still inside the root) and put a symlink in its place.
    os.rename(root / "d", root / "d-moved")
    os.symlink(outside, root / "d")


def _race_local_walk(monkeypatch, root: Path, outside: Path) -> list:
    """Swap `d` right after the in-process program's first walk returns.
    Hooks whichever walk helper the program has (`_all_real_dirs` was the
    rmdirs walk before round 21)."""
    ops = ws._LOCAL_FS_OPS
    fired: list = []
    for name in ("_parent_dir", "_all_real_dirs"):
        original = ops.get(name)
        if original is None:
            continue

        def racing(*args, _original=original):
            out = _original(*args)
            if not fired:
                fired.append(True)
                _swap(root, outside)
            return out

        monkeypatch.setitem(ops, name, racing)
    return fired


# -- the remote program, raced inside the shipped program ---------------------------

_HOOK_WALK = '''
_RACE_FIRED = []
def _race_wrap(original):
    def racing(*args):
        out = original(*args)
        if not _RACE_FIRED:
            _RACE_FIRED.append(1)
            os.rename(ROOT_ + "/d", ROOT_ + "/d-moved")
            os.symlink(OUTSIDE_, ROOT_ + "/d")
        return out
    return racing
for _name in ("_parent_dir", "_all_real_dirs"):
    if _name in globals():
        globals()[_name] = _race_wrap(globals()[_name])
'''

# Turns the symlink `x` into a regular file (or removes it) right after the
# program's own lstat of it said "symlink": readlink then finds no link.
_HOOK_LINK_CHANGES = '''
import os as _real_os
import stat as _stat
_RACE_FIRED = []
def _after_look(result):
    if _RACE_FIRED or not _stat.S_ISLNK(result.st_mode):
        return
    _RACE_FIRED.append(1)
    _real_os.unlink(ROOT_ + "/x")
    if BECOMES_ == "file":
        with open(ROOT_ + "/x", "w") as handle:
            handle.write("now a file\\n")
class _SwapOs(object):
    def __getattr__(self, name):
        return getattr(_real_os, name)
    def lstat(self, *args, **kwargs):
        result = _real_os.lstat(*args, **kwargs)
        _after_look(result)
        return result
    def stat(self, *args, **kwargs):
        result = _real_os.stat(*args, **kwargs)
        if kwargs.get("follow_symlinks", True) is False:
            _after_look(result)
        return result
os = _SwapOs()
'''

_SHIM = '''
import os, sys
args = sys.argv[1:]
if "-c" in args:
    i = args.index("-c")
    program = args[i + 1]
    marker = 'if __name__ == "__main__":'
    if "def op_write" in program and program.count(marker) == 1:
        args[i + 1] = program.replace(marker, HOOK + "\\n" + marker)
os.execv(sys.executable, [sys.executable] + args)
'''


def _racing_remote(tmp_path: Path, root: Path, hook: str, **values):
    """A RemoteGpuWorkspaceAdapter over LocalBashConnection whose `python3`
    runs FS_OPS_PROGRAM with `hook` inserted before main()."""
    adapter, conn = remote_test_adapter(root, Path(os.path.realpath(tmp_path)))
    prelude = "".join(f"{name}_ = {value!r}\n" for name, value in values.items())
    shim = conn.bin / "python3_shim.py"
    shim.write_text(f"HOOK = {prelude + hook!r}\n" + _SHIM)
    wrapper = conn.bin / "python3"
    wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} "
                       f"{shlex.quote(str(shim))} \"$@\"\n")
    wrapper.chmod(0o755)
    return adapter


def _remote_walk_race(tmp_path, root, outside):
    return _racing_remote(tmp_path, root, _HOOK_WALK, ROOT=str(root), OUTSIDE=str(outside))


# =============================================================================
# A: writes, unlinks and rmdirs never act through a folder swapped after the walk
# =============================================================================


@pytest.mark.parametrize("replace", [True, False])
async def test_a_local_write_never_lands_outside_after_a_folder_swap(tmp_path, monkeypatch,
                                                                     replace):
    root, outside = _setup(tmp_path)
    fired = _race_local_walk(monkeypatch, root, outside)
    adapter = LocalWorkspaceAdapter(root)
    result = await adapter.write_entries(
        [{"path": "d/authorized_keys", "data": ATTACK, "mode": "100644"}], replace=replace)
    assert fired, "the race hook never ran"
    assert (outside / "authorized_keys").read_text() == OUTSIDE_KEYS, result
    # It acted on the folder it checked, which the racer moved aside.
    assert result == [{"ok": True}]
    assert (root / "d-moved" / "authorized_keys").read_bytes() == ATTACK


async def test_a_local_new_file_is_created_in_the_folder_that_was_checked(tmp_path,
                                                                          monkeypatch):
    root, outside = _setup(tmp_path)
    fired = _race_local_walk(monkeypatch, root, outside)
    adapter = LocalWorkspaceAdapter(root)
    result = await adapter.write_entries(
        [{"path": "d/new_key", "data": ATTACK, "mode": "100644"}], replace=False)
    assert fired
    assert not (outside / "new_key").exists(), result
    assert (root / "d-moved" / "new_key").read_bytes() == ATTACK


async def test_a_local_symlink_entry_is_made_in_the_folder_that_was_checked(tmp_path,
                                                                            monkeypatch):
    root, outside = _setup(tmp_path)
    fired = _race_local_walk(monkeypatch, root, outside)
    adapter = LocalWorkspaceAdapter(root)
    result = await adapter.write_entries(
        [{"path": "d/authorized_keys", "data": b"elsewhere", "mode": "120000"}],
        replace=True)
    assert fired
    assert (outside / "authorized_keys").read_text() == OUTSIDE_KEYS, result
    assert os.readlink(root / "d-moved" / "authorized_keys") == "elsewhere"


async def test_a_local_unlink_never_removes_outside_after_a_folder_swap(tmp_path,
                                                                        monkeypatch):
    root, outside = _setup(tmp_path)
    fired = _race_local_walk(monkeypatch, root, outside)
    adapter = LocalWorkspaceAdapter(root)
    result = await adapter.remove_entries(["d/authorized_keys"])
    assert fired
    assert (outside / "authorized_keys").read_text() == OUTSIDE_KEYS, result
    assert result == [{"ok": True}]
    assert not (root / "d-moved" / "authorized_keys").exists()


async def test_a_local_rmdirs_never_removes_outside_after_a_folder_swap(tmp_path,
                                                                        monkeypatch):
    root, outside = _setup(tmp_path)
    fired = _race_local_walk(monkeypatch, root, outside)
    adapter = LocalWorkspaceAdapter(root)
    removed = await adapter.remove_empty_dirs(["d/empty"])
    assert fired
    assert (outside / "empty").is_dir(), removed
    assert not (root / "d-moved" / "empty").exists()
    assert removed == ["d/empty"]


@pytest.mark.parametrize("replace", [True, False])
async def test_a_remote_write_never_lands_outside_after_a_folder_swap(tmp_path, replace):
    root, outside = _setup(tmp_path)
    adapter = _remote_walk_race(tmp_path, root, outside)
    result = await adapter.write_entries(
        [{"path": "d/authorized_keys", "data": ATTACK, "mode": "100644"}], replace=replace)
    assert (root / "d").is_symlink(), "the race hook never ran"
    assert (outside / "authorized_keys").read_text() == OUTSIDE_KEYS, result
    assert result == [{"ok": True}]
    assert (root / "d-moved" / "authorized_keys").read_bytes() == ATTACK


async def test_a_remote_unlink_never_removes_outside_after_a_folder_swap(tmp_path):
    root, outside = _setup(tmp_path)
    adapter = _remote_walk_race(tmp_path, root, outside)
    result = await adapter.remove_entries(["d/authorized_keys"])
    assert (root / "d").is_symlink(), "the race hook never ran"
    assert (outside / "authorized_keys").read_text() == OUTSIDE_KEYS, result
    assert not (root / "d-moved" / "authorized_keys").exists()


async def test_a_remote_rmdirs_never_removes_outside_after_a_folder_swap(tmp_path):
    root, outside = _setup(tmp_path)
    adapter = _remote_walk_race(tmp_path, root, outside)
    removed = await adapter.remove_empty_dirs(["d/empty"])
    assert (root / "d").is_symlink(), "the race hook never ran"
    assert (outside / "empty").is_dir(), removed
    assert not (root / "d-moved" / "empty").exists()


# =============================================================================
# B: a symlink that changes between the lstat and the readlink
# =============================================================================


class _LinkChangesOs:
    """`os` for the in-process program: right after the program's own
    no-follow look at `x` says "symlink", `x` becomes `becomes` ("file", or
    "gone")."""

    def __init__(self, root: Path, becomes: str):
        self._root = root
        self._becomes = becomes
        self.fired = False

    def __getattr__(self, name):
        return getattr(os, name)

    def _after_look(self, result):
        import stat as _stat
        if self.fired or not _stat.S_ISLNK(result.st_mode):
            return
        self.fired = True
        os.unlink(self._root / "x")
        if self._becomes == "file":
            (self._root / "x").write_text("now a file\n")

    def lstat(self, *args, **kwargs):
        result = os.lstat(*args, **kwargs)
        self._after_look(result)
        return result

    def stat(self, *args, **kwargs):
        result = os.stat(*args, **kwargs)
        if kwargs.get("follow_symlinks", True) is False:
            self._after_look(result)
        return result


def _link_root(tmp_path: Path) -> Path:
    root = Path(os.path.realpath(tmp_path)) / "repo"
    root.mkdir()
    os.symlink("target", root / "x")
    return root


# A link that turned into a file is "other": something IS there, so it is
# never reported missing (write_file's coverage check reads "missing" as
# "nothing to lose", and a rollback overwrites a path that is missing).
@pytest.mark.parametrize("becomes, expected", [("file", "other"), ("gone", "missing")])
async def test_b_local_stat_survives_a_link_that_changes_before_readlink(
        tmp_path, monkeypatch, becomes, expected):
    root = _link_root(tmp_path)
    fake = _LinkChangesOs(root, becomes)
    monkeypatch.setitem(ws._LOCAL_FS_OPS, "os", fake)
    adapter = LocalWorkspaceAdapter(root)
    result = await adapter.stat_paths(["x"])
    assert fake.fired, "the race hook never ran"
    assert result[0]["t"] == expected, result


@pytest.mark.parametrize("becomes, expected", [("file", "other"), ("gone", "missing")])
async def test_b_remote_stat_survives_a_link_that_changes_before_readlink(
        tmp_path, becomes, expected):
    root = _link_root(tmp_path)
    adapter = _racing_remote(tmp_path, root, _HOOK_LINK_CHANGES, ROOT=str(root),
                             BECOMES=becomes)
    result = await adapter.stat_paths(["x"])
    assert not (root / "x").is_symlink(), "the race hook never ran"
    assert result[0]["t"] == expected, result


# =============================================================================
# C: the local read never follows a folder swapped after the realpath
# =============================================================================


async def test_c_local_read_never_follows_a_folder_swapped_after_resolving(tmp_path,
                                                                           monkeypatch):
    root, outside = _setup(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    original = adapter._facts

    async def racing(paths, *, base, walk=()):
        out = await original(paths, base=base, walk=walk)
        _swap(root, outside)
        return out

    monkeypatch.setattr(adapter, "_facts", racing)
    try:
        data, _ = await adapter.read_bytes("d/authorized_keys", max_bytes=1000)
    except WorkspaceError as exc:
        assert "symlink" in str(exc), exc
    else:
        assert data != OUTSIDE_KEYS.encode(), "read the outside file through the swap"
        pytest.fail(f"expected a refusal, read {data!r}")


async def test_c_local_read_never_follows_a_file_swapped_after_resolving(tmp_path,
                                                                         monkeypatch):
    """The last component was already O_NOFOLLOW; it stays refused."""
    root, outside = _setup(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    original = adapter._facts

    async def racing(paths, *, base, walk=()):
        out = await original(paths, base=base, walk=walk)
        os.unlink(root / "d" / "authorized_keys")
        os.symlink(outside / "authorized_keys", root / "d" / "authorized_keys")
        return out

    monkeypatch.setattr(adapter, "_facts", racing)
    with pytest.raises(WorkspaceError):
        await adapter.read_bytes("d/authorized_keys", max_bytes=1000)


# -- ordinary input: the same answers as before ---------------------------------------


async def test_ordinary_reads_through_an_in_root_symlink_still_work(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "repo"
    (root / "sub" / "deeper").mkdir(parents=True)
    (root / "sub" / "deeper" / "real.txt").write_text("hello\n")
    os.symlink("sub/deeper/real.txt", root / "link.txt")
    os.symlink("sub", root / "linkdir")
    adapter = LocalWorkspaceAdapter(root)
    assert await adapter.read_bytes("sub/deeper/real.txt", max_bytes=100) == (b"hello\n", 6)
    assert await adapter.read_bytes("link.txt", max_bytes=100) == (b"hello\n", 6)
    assert await adapter.read_bytes("linkdir/deeper/real.txt", max_bytes=3) == (b"hel", 6)


async def test_ordinary_read_of_a_fifo_is_refused_without_blocking(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "repo"
    root.mkdir()
    os.mkfifo(root / "pipe")
    adapter = LocalWorkspaceAdapter(root)
    with pytest.raises(WorkspaceError, match="not a regular file"):
        await adapter.read_bytes("pipe", max_bytes=100)


async def test_a_file_that_vanished_after_resolving_reads_as_no_such_file(tmp_path,
                                                                          monkeypatch):
    root = Path(os.path.realpath(tmp_path)) / "repo"
    (root / "d").mkdir(parents=True)
    (root / "d" / "f.txt").write_text("x\n")
    adapter = LocalWorkspaceAdapter(root)
    original = adapter._facts

    async def racing(paths, *, base, walk=()):
        out = await original(paths, base=base, walk=walk)
        (root / "d" / "f.txt").unlink()
        (root / "d").rmdir()
        return out

    monkeypatch.setattr(adapter, "_facts", racing)
    with pytest.raises(WorkspaceError, match="No such file"):
        await adapter.read_bytes("d/f.txt", max_bytes=100)


@pytest.mark.parametrize("remote", [False, True])
async def test_ordinary_writes_unlinks_and_rmdirs_behave_as_before(tmp_path, remote):
    root = Path(os.path.realpath(tmp_path)) / "repo"
    root.mkdir()
    (root / "blocker").write_text("a file\n")
    os.symlink(".", root / "loop")
    if remote:
        adapter, _ = remote_test_adapter(root, Path(os.path.realpath(tmp_path)))
    else:
        adapter = LocalWorkspaceAdapter(root)
    results = await adapter.write_entries([
        {"path": "a/b/c.txt", "data": b"new\n", "mode": "100755"},
        {"path": "a/link", "data": b"b/c.txt", "mode": "120000"},
        {"path": "blocker/x", "data": b"no\n", "mode": None},
        {"path": "loop/x", "data": b"no\n", "mode": None},
        {"path": "a", "data": b"no\n", "mode": None},
    ], replace=False)
    assert results[0] == {"ok": True} and results[1] == {"ok": True}
    assert results[2]["error"] == "blocked" and results[3]["error"] == "blocked"
    assert results[4]["error"] == "is_directory"
    assert (root / "a" / "b" / "c.txt").read_bytes() == b"new\n"
    assert os.stat(root / "a" / "b" / "c.txt").st_mode & 0o777 == 0o755
    assert os.readlink(root / "a" / "link") == "b/c.txt"
    assert not (root / "x").exists()

    stats = await adapter.stat_paths(["a/b/c.txt", "a/link", "a", "nope/x", "blocker/x",
                                      "loop/x"])
    assert stats[0] == {"t": "file", "size": 4, "x": True}
    assert stats[1] == {"t": "link", "target": b"b/c.txt"}
    assert stats[2] == {"t": "dir", "has_git": False}
    assert [s["t"] for s in stats[3:]] == ["missing", "blocked", "blocked"]

    gone = await adapter.remove_entries(["a/link", "a/link", "nope/x", "loop/x", "a/b"])
    assert gone[0] == {"ok": True}
    assert gone[1] == {"ok": True, "already_gone": True}
    assert gone[2] == {"ok": True, "already_gone": True}
    assert gone[3]["error"] == "blocked" and gone[4]["error"] == "is_directory"
    (root / "a" / "b" / "c.txt").unlink()
    assert await adapter.remove_empty_dirs(["a/b", "loop"]) == ["a/b", "a"]
    assert not (root / "a").exists() and (root / "blocker").exists()


async def test_a_nested_repository_is_still_seen_through_has_git(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "repo"
    (root / "nested" / ".git").mkdir(parents=True)
    (root / "gitfile").mkdir()
    (root / "gitfile" / ".git").write_text("gitdir: elsewhere\n")
    adapter = LocalWorkspaceAdapter(root)
    stats = await adapter.stat_paths(["nested", "gitfile"])
    assert stats[0]["t"] == "dir" and stats[0]["has_git"] is True
    assert stats[1]["has_git"] is True


async def test_a_remote_root_reached_through_a_symlink_still_works(tmp_path):
    """The root itself is opened by its name (following a symlink there),
    as the path-based program always did: a box's root may be spelled
    through a link. Only folders BELOW the root are never followed."""
    base = Path(os.path.realpath(tmp_path))
    real_root = base / "real-root"
    real_root.mkdir()
    os.symlink(real_root, base / "root-link")
    conn = LocalBashConnection(base / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-link", session_id="hs_link")
    adapter = RemoteGpuWorkspaceAdapter("i-link", str(base / "root-link"), executor,
                                        allowed_roots=(str(base),))
    result = await adapter.write_entries(
        [{"path": "sub/f.txt", "data": b"ok\n", "mode": "100644"}], replace=False)
    assert result == [{"ok": True}]
    assert (real_root / "sub" / "f.txt").read_bytes() == b"ok\n"


async def test_a_real_concurrent_swapper_never_gets_an_outside_write_or_read(tmp_path):
    """No hook: a thread swaps `d` and a symlink back and forth as fast as
    it can while writes, unlinks and reads run (at most ~3 s). A guard, not
    the reproduction: the window is too small to hit reliably from Python
    (fix20 survived 14910 rounds of this loop); the hooked tests above are
    the deterministic proof."""
    import threading
    import time

    root, outside = _setup(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    stop = threading.Event()

    def swapper():
        while not stop.is_set():
            try:
                os.rename(root / "d", root / "d-moved")
                os.symlink(outside, root / "d")
                os.unlink(root / "d")
                os.rename(root / "d-moved", root / "d")
            except OSError:
                pass

    fds_before = len(os.listdir("/dev/fd"))
    thread = threading.Thread(target=swapper, daemon=True)
    thread.start()
    deadline = time.monotonic() + 3.0
    rounds = 0
    try:
        while time.monotonic() < deadline:
            rounds += 1
            await adapter.write_entries(
                [{"path": "d/authorized_keys", "data": ATTACK, "mode": "100644"}],
                replace=bool(rounds % 2))
            await adapter.remove_entries(["d/authorized_keys"])
            try:
                data, _ = await adapter.read_bytes("d/authorized_keys", max_bytes=100)
            except (WorkspaceError, FileNotFoundError, ws.PathEscape):
                data = None
            assert data != OUTSIDE_KEYS.encode(), f"round {rounds} read the outside file"
            assert (outside / "authorized_keys").read_text() == OUTSIDE_KEYS, (
                f"round {rounds} changed the outside file")
    finally:
        stop.set()
        thread.join()
    assert rounds > 10
    # Every folder descriptor the walks opened was closed again, on every
    # path through them (refused, missing, written, failed).
    assert len(os.listdir("/dev/fd")) <= fds_before + 2


def test_the_local_read_refuses_a_path_that_is_not_below_the_root(tmp_path):
    root = Path(os.path.realpath(tmp_path))
    with pytest.raises(ValueError):
        ws._read_in_root(str(root), str(root), 10)
    with pytest.raises(ValueError):
        ws._read_in_root(str(root / "a"), str(root / "b"), 10)
