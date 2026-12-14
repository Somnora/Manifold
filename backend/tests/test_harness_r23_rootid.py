"""Phase 119, review round 23: the local workspace root is trusted by identity,
never by name.

Round 22 showed that a container of a Docker session on an enclosing root P
can replace a nested session's root P/sub (or any folder between P and it)
with a symlink. Round 22 refused that only in the shell and the Docker
mount. Two holes were left:

- confirmed[1]: the file program (read_file, write_file, stat, unlink,
  rmdirs) opened the root BY NAME, following a symlink there, so a swap
  between the path check and the open read and wrote host files outside
  the workspace.
- confirmed[2]: LocalWorkspaceAdapter and DockerExecutor resolved the stored
  root a SECOND time when they were built (os.path.realpath), so a root that
  was a symlink at that moment rooted the whole session at the link target,
  for the life of the process.

The fix: the root is kept exactly as validated and stored, and pinned once by
identity (st_dev, st_ino), found by opening it from "/" one folder at a time
without following any symlink. Every host-side use compares with the pin; the
file program compares the descriptor it opened (fstat), so the folder it
checked is the folder it uses.

Each race is forced at the exact moment with a monkeypatched hook; nothing
here runs Docker, a model, or anything on the network.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.runtime import HarnessError
from app.harness.workspace import (
    DockerExecutor,
    DockerProbe,
    LocalWorkspaceAdapter,
    WorkspaceError,
    WorkspaceUnavailable,
)
from tests.harness_support import (
    FakeDockerExecutor,
    ScriptedModel,
    build_runtime,
    isolate_home,
    make_git_repo,
)

MOVED = "no longer the folder this session was opened on"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _layout(tmp_path: Path, nested: str = "sub") -> tuple[Path, Path, Path]:
    """(P, the session root P/<nested>, outside). The root and `outside` hold
    the same names, so a followed swap is visible by content."""
    base = Path(os.path.realpath(tmp_path))
    enclosing = base / "P"
    root = enclosing / nested
    root.mkdir(parents=True)
    (root / "target.txt").write_text("decoy\n")
    (root / "gone-dir").mkdir()
    outside = base / "outside"
    outside.mkdir()
    (outside / "target.txt").write_text("SECRET-OUTSIDE\n")
    (outside / "gone-dir").mkdir()
    # Mirror the nesting below the swapped folder, so a swap of an
    # ancestor (P/a for P/a/b) lands on matching names too.
    rest = Path(nested).parts[1:]
    if rest:
        mirror = outside.joinpath(*rest)
        mirror.mkdir(parents=True)
        (mirror / "target.txt").write_text("SECRET-OUTSIDE\n")
        (mirror / "gone-dir").mkdir()
    return enclosing, root, outside


def _swap(folder: Path, outside: Path) -> None:
    """What the enclosing session's container can do: move the folder aside
    (still inside P) and put a symlink in its place."""
    os.rename(folder, folder.with_name(folder.name + ".real"))
    os.symlink(outside, folder)


def _unswap(folder: Path) -> None:
    os.unlink(folder)
    os.rename(folder.with_name(folder.name + ".real"), folder)


def _swap_when_the_root_is_opened(monkeypatch, folder: Path, outside: Path) -> list:
    """Swap `folder` for a symlink just before the file program opens the
    root (inside _parent_dir, after every path check the adapter made), and
    put it back right after: the exact window confirmed[1] names."""
    ops = ws._LOCAL_FS_OPS
    original = ops["_parent_dir"]
    fired: list = []

    def racing(*args):
        fired.append(True)
        _swap(folder, outside)
        try:
            return original(*args)
        finally:
            _unswap(folder)

    monkeypatch.setitem(ops, "_parent_dir", racing)
    return fired


# -- confirmed[1]: the file program opens the root by identity ----------------------


@pytest.mark.parametrize("nested, swapped", [("sub", "sub"), ("a/b", "a")])
async def test_read_never_returns_a_file_through_a_swapped_root(tmp_path, monkeypatch,
                                                                nested, swapped):
    # ("a/b", "a"): the folder ABOVE the root is swapped, which O_NOFOLLOW on
    # the root's own name would not see; the identity check does.
    enclosing, root, outside = _layout(tmp_path, nested)
    adapter = LocalWorkspaceAdapter(str(root))
    await adapter.stat_paths(["target.txt"])          # the pin, as at session start
    fired = _swap_when_the_root_is_opened(monkeypatch, enclosing / swapped, outside)
    try:
        data, _total = await adapter.read_bytes("target.txt", max_bytes=100)
    except WorkspaceError as exc:
        assert MOVED in str(exc), exc
    else:
        assert data == b"decoy\n", f"read through the swapped root: {data!r}"
        pytest.fail("the read went ahead while the root was a symlink")
    assert fired


@pytest.mark.parametrize("nested, swapped", [("sub", "sub"), ("a/b", "a")])
async def test_write_never_lands_outside_through_a_swapped_root(tmp_path, monkeypatch,
                                                                nested, swapped):
    enclosing, root, outside = _layout(tmp_path, nested)
    adapter = LocalWorkspaceAdapter(str(root))
    await adapter.stat_paths(["target.txt"])
    fired = _swap_when_the_root_is_opened(monkeypatch, enclosing / swapped, outside)
    with pytest.raises(WorkspaceError) as refused:
        await adapter.write_text("authorized_keys", "ATTACKER\n")
    assert fired
    assert MOVED in str(refused.value)
    landed = [str(p) for p in outside.rglob("authorized_keys")]
    assert landed == [], f"written outside the workspace: {landed}"
    assert not (root / "authorized_keys").exists()


async def test_stat_unlink_and_rmdirs_never_act_through_a_swapped_root(tmp_path,
                                                                       monkeypatch):
    enclosing, root, outside = _layout(tmp_path)
    adapter = LocalWorkspaceAdapter(str(root))
    await adapter.stat_paths(["target.txt"])
    _swap_when_the_root_is_opened(monkeypatch, root, outside)

    with pytest.raises(WorkspaceUnavailable) as refused:
        await adapter.stat_paths(["target.txt"])
    assert MOVED in str(refused.value)

    [removal] = await adapter.remove_entries(["target.txt"])
    assert removal["ok"] is False and removal["error"] == "os_error", removal
    assert MOVED in removal["detail"]
    assert (outside / "target.txt").read_text() == "SECRET-OUTSIDE\n"

    assert await adapter.remove_empty_dirs(["gone-dir"]) == []
    assert (outside / "gone-dir").is_dir()
    # The workspace's own files were never touched either.
    assert (root / "target.txt").read_text() == "decoy\n"
    assert (root / "gone-dir").is_dir()


async def test_a_different_real_folder_put_in_the_roots_place_is_refused(tmp_path):
    # No symlink at all: the container renames another folder of P into the
    # root's place. The name still resolves to itself; the identity differs.
    enclosing, root, _outside = _layout(tmp_path)
    other = enclosing / "other"
    other.mkdir()
    (other / "target.txt").write_text("OTHER\n")
    adapter = LocalWorkspaceAdapter(str(root))
    await adapter.stat_paths(["target.txt"])
    os.rename(root, enclosing / "sub.old")
    os.rename(other, root)
    with pytest.raises(WorkspaceError) as refused:
        await adapter.read_bytes("target.txt", max_bytes=100)
    assert MOVED in str(refused.value)
    with pytest.raises(WorkspaceUnavailable):
        await adapter.shell("cat target.txt", timeout=10)
    with pytest.raises(WorkspaceUnavailable):
        await adapter.git(["status"])


async def test_git_and_listing_refuse_a_root_that_became_a_symlink(tmp_path):
    enclosing, root, outside = _layout(tmp_path)
    make_git_repo(root)
    adapter = LocalWorkspaceAdapter(str(root))
    await adapter.stat_paths(["target.txt"])
    _swap(root, outside)
    with pytest.raises(WorkspaceUnavailable) as refused:
        await adapter.git(["status"])
    assert MOVED in str(refused.value)
    with pytest.raises(WorkspaceError):
        await adapter.list_files("*")
    with pytest.raises(WorkspaceError):
        await adapter.grep("SECRET")


# -- confirmed[2]: the stored root is never resolved again ---------------------------


async def test_an_adapter_built_while_the_root_is_a_symlink_never_roots_at_its_target(
        tmp_path):
    enclosing, root, outside = _layout(tmp_path)
    _swap(root, outside)
    executor = FakeDockerExecutor(str(root))
    adapter = LocalWorkspaceAdapter(str(root), executor_for_shell=executor)
    _unswap(root)
    assert adapter.root == str(root)
    assert executor.root == str(root)
    await adapter.write_text("authorized_keys", "X\n")
    assert (root / "authorized_keys").read_text() == "X\n"
    assert not (outside / "authorized_keys").exists()


async def test_the_docker_mount_is_the_stored_root_and_checked_by_identity(tmp_path):
    enclosing, root, outside = _layout(tmp_path)
    _swap(root, outside)
    executor = DockerExecutor("img", str(root), docker="/fake/docker")
    _unswap(root)
    argv = executor.container_argv("ls", cwd=str(root), timeout=5, name="n")
    assert f"type=bind,src={root},dst={root}" in argv
    # Another real folder renamed into the root's place: refused.
    other = enclosing / "other"
    other.mkdir()
    os.rename(root, enclosing / "sub.old")
    os.rename(other, root)
    with pytest.raises(WorkspaceUnavailable) as refused:
        executor.container_argv("ls", cwd=str(root), timeout=5, name="n")
    assert "nothing was run" in str(refused.value)


async def test_the_adapter_and_its_docker_executor_share_one_pin(tmp_path):
    _enclosing, root, _outside = _layout(tmp_path)
    executor = FakeDockerExecutor(str(root))
    adapter = LocalWorkspaceAdapter(str(root), executor_for_shell=executor)
    assert adapter.root_identity() == executor.root_pin.identity()
    assert adapter.root_identity() == (os.stat(root).st_dev, os.stat(root).st_ino)


async def test_a_root_swapped_during_session_creation_is_refused(tmp_path):
    base = Path(os.path.realpath(tmp_path))
    enclosing = base / "P"
    root = enclosing / "sub"
    make_git_repo(root)
    outside = base / "outside"
    outside.mkdir()

    async def probe():
        # What a container of a session on P can do while this await runs.
        _swap(root, outside)
        return DockerProbe(True, "/fake/docker", None)

    rt = build_runtime(base, ScriptedModel(), local_roots=(str(enclosing),),
                       local_sandbox="auto", docker_probe=probe)
    with pytest.raises(HarnessError) as refused:
        await rt.create_session({"model": "m", "workspace_kind": "local",
                                 "workspace_root": str(root)},
                                principal="admin", role="admin")
    assert refused.value.status == 409
    assert MOVED in str(refused.value)


async def test_a_rebuilt_adapter_after_a_restart_keeps_the_stored_root(tmp_path):
    base = Path(os.path.realpath(tmp_path))
    enclosing = base / "P"
    root = enclosing / "sub"
    make_git_repo(root)
    outside = base / "outside"
    outside.mkdir()
    rt = build_runtime(base, ScriptedModel(), local_roots=(str(enclosing),),
                       local_sandbox="host")
    view = await rt.create_session({"model": "m", "workspace_kind": "local",
                                    "workspace_root": str(root)},
                                   principal="admin", role="admin")
    session = rt.db.get_harness_session(view["id"])
    rt._adapters.clear()                 # as after a restart
    _swap(root, outside)
    adapter = rt._adapter(session)
    assert adapter.root == str(root)
    with pytest.raises(WorkspaceError):
        await adapter.write_text("authorized_keys", "ATTACKER\n")
    assert not (outside / "authorized_keys").exists()
    _unswap(root)
    await adapter.write_text("notes.txt", "fine\n")
    assert (root / "notes.txt").read_text() == "fine\n"


# -- ordinary input, and the box ------------------------------------------------------


async def test_ordinary_use_of_a_real_root_is_unchanged(tmp_path):
    _enclosing, root, _outside = _layout(tmp_path)
    adapter = LocalWorkspaceAdapter(str(root))
    assert adapter.root == str(root)
    data, total = await adapter.read_bytes("target.txt", max_bytes=100)
    assert data == b"decoy\n" and total == 6
    await adapter.write_text("d/new.txt", "hi\n")
    assert (root / "d" / "new.txt").read_text() == "hi\n"
    [info] = await adapter.stat_paths(["d/new.txt"])
    assert info["t"] == "file"
    result = await adapter.shell("cat target.txt", timeout=10)
    assert result.exit_code == 0 and result.stdout == "decoy\n"


async def test_a_root_spelled_through_a_symlink_is_refused_not_resolved(tmp_path):
    # The runtime always passes the validated real path. A root given
    # through a link is never resolved again (that is confirmed[2]); it is
    # refused at first use instead.
    _enclosing, root, _outside = _layout(tmp_path)
    link = Path(os.path.realpath(tmp_path)) / "link"
    os.symlink(root, link)
    adapter = LocalWorkspaceAdapter(str(link))
    assert adapter.root == str(link)
    with pytest.raises(WorkspaceUnavailable):
        adapter.root_identity()
    with pytest.raises(WorkspaceError):
        await adapter.write_text("x.txt", "x\n")
    assert not (root / "x.txt").exists()


def test_open_local_root_opens_only_the_pinned_folder(tmp_path):
    # For code that walks from the root itself (the checkpoint snapshot
    # copy): the descriptor it gets is the pinned folder, or nothing.
    _enclosing, root, outside = _layout(tmp_path)
    identity = LocalWorkspaceAdapter(str(root)).root_identity()
    fd = ws.open_local_root(str(root), identity)
    try:
        assert (os.fstat(fd).st_dev, os.fstat(fd).st_ino) == identity
    finally:
        os.close(fd)
    _swap(root, outside)
    with pytest.raises(OSError) as refused:
        ws.open_local_root(str(root), identity)
    assert MOVED in str(refused.value)


@pytest.mark.parametrize("given", ["relative/dir", "/a//b", "/a/./b", "/a/../b", "/a/b/",
                                   "/a\x00b"])
def test_a_root_that_is_not_an_absolute_real_path_is_never_pinned(given):
    with pytest.raises(WorkspaceUnavailable):
        LocalWorkspaceAdapter(given).root_identity()


def test_the_checkpoint_copy_opens_only_the_pinned_root(tmp_path, monkeypatch):
    """The snapshot copy opened the root with O_NOFOLLOW only, which misses
    a folder ABOVE the root swapped for a symlink (fix round 23): host
    files from outside would be stored in the checkpoint."""
    import asyncio
    import os

    from app.harness import checkpoints
    from app.harness.workspace import LocalWorkspaceAdapter
    base = tmp_path / "a"
    (base / "b").mkdir(parents=True)
    (base / "b" / "f.txt").write_text("INSIDE\n")
    outside = tmp_path / "outside"
    (outside / "b").mkdir(parents=True)
    (outside / "b" / "f.txt").write_text("SECRET-OUTSIDE\n")
    root = os.path.realpath(base / "b")
    adapter = LocalWorkspaceAdapter(root)
    root_id = adapter.root_identity()
    base.rename(tmp_path / "a-moved")
    (tmp_path / "a").symlink_to(outside)
    folder = tmp_path / "store"
    folder.mkdir()
    with pytest.raises(checkpoints.CheckpointError):
        checkpoints._copy_batch(root, root_id, ["f.txt"], str(folder), set(), 1 << 20)
    assert not any(p.read_bytes() == b"SECRET-OUTSIDE\n"
                   for p in folder.iterdir() if p.is_file())
    del asyncio
