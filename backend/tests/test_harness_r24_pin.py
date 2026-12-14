"""Phase 119, review round 24: the round-23 root pin, made usable without
weakening it.

Round 23 pins a local session's root by identity (st_dev, st_ino), so a
folder swapped in by a container of a session on an enclosing root is never
followed. Round 24 found it too strict and too vague in ordinary use:

- confirmed[0]/[1], contested[2]: a volume that is ejected and mounted again
  (an external drive, a disk image, a network share) comes back with a NEW
  st_dev but the same folder and inode, and the pin refused it for the life
  of the process. Now a stale pin is re-taken when the stored path, walked
  from "/" without following any link, reaches a folder with the SAME inode
  on another device; any other difference is still refused.
- confirmed[3], contested[1]: read_file / write_file / edit_file on a root
  that became a symlink said "resolves outside the workspace" (as if the
  model's path were bad), and the shell's clause blamed a symlink when the
  root was re-created. Both now give one neutral sentence that names the
  way back (the folder returning, or a backend restart).
- contested[3]: a fork pinned whatever folder was at the path at its first
  use; it now shares its parent's pin.
- contested[0]: a .env or research-key vault kept as a symlink put
  Manifold's secrets in a folder a local session could be opened on; the
  link targets are now protected like the data folder.

The remount is simulated by giving the pin the device number the folder
"had before": that is exactly what a remount looks like to the pin. A real
hdiutil run is a probe outside the suite (it needs a disk image mounted).
Nothing here runs Docker, a model, or anything on the network.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.runtime import HarnessError
from app.harness.workspace import (
    DockerExecutor,
    LocalWorkspaceAdapter,
    PathEscape,
    RootPin,
    RootRefused,
    WorkspaceError,
    WorkspaceUnavailable,
    validate_local_root,
)
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    wait_run_end,
)

MOVED = "no longer the folder this session was opened on"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _root(tmp_path: Path, nested: str = "P/sub") -> Path:
    root = Path(os.path.realpath(tmp_path)) / nested
    root.mkdir(parents=True)
    (root / "notes.txt").write_text("hello\n")
    return root


def _identity(path: Path) -> tuple[int, int]:
    info = os.stat(path)
    return info.st_dev, info.st_ino


def _as_if_remounted(pin: RootPin, root: Path) -> tuple[int, int]:
    """Make the pin hold the identity the folder had on its volume's
    previous mount: the same inode, another device number."""
    dev, ino = _identity(root)
    old = (dev + 7, ino)
    pin._identity = old
    return old


# -- confirmed[0], confirmed[1], contested[2]: a remounted volume works again ----------


async def test_a_remounted_volume_is_the_same_folder_for_every_tool(tmp_path):
    root = _root(tmp_path)
    adapter = LocalWorkspaceAdapter(str(root))
    adapter.root_identity()
    _as_if_remounted(adapter.root_pin, root)

    data, _ = await adapter.read_bytes("notes.txt", max_bytes=100)
    assert data == b"hello\n"
    # The pin now holds the folder's identity on the new mount.
    assert adapter.root_identity() == _identity(root)
    await adapter.write_text("new.txt", "hi\n")
    assert (root / "new.txt").read_text() == "hi\n"


@pytest.mark.parametrize("use", ["read", "write", "stat", "shell", "glob"])
async def test_each_use_re_takes_a_pin_left_stale_by_a_remount(tmp_path, use):
    # Each kind of use reaches the pin by its own road (the file program
    # compares a descriptor; the shell and the listing check the name), so
    # each must recover on its own, whichever comes first after the remount.
    root = _root(tmp_path)
    adapter = LocalWorkspaceAdapter(str(root))
    adapter.root_identity()
    _as_if_remounted(adapter.root_pin, root)
    if use == "read":
        assert (await adapter.read_bytes("notes.txt", max_bytes=100))[0] == b"hello\n"
    elif use == "write":
        await adapter.write_text("w.txt", "w\n")
    elif use == "stat":
        [info] = await adapter.stat_paths(["notes.txt"])
        assert info["t"] == "file"
    elif use == "shell":
        result = await adapter.shell("cat notes.txt", timeout=10)
        assert result.exit_code == 0 and result.stdout == "hello\n"
    else:
        found, _ = await adapter.list_files("*.txt")
        assert "notes.txt" in found
    assert adapter.root_pin._identity == _identity(root)


@pytest.mark.parametrize("change", ["other inode, same device",
                                    "other inode, other device"])
async def test_a_different_folder_is_still_refused(tmp_path, change):
    # The round-23 guarantee: only the same inode on another device counts
    # as the same folder remounted. Anything else stays refused, and the
    # pin is left as it was.
    root = _root(tmp_path)
    adapter = LocalWorkspaceAdapter(str(root))
    dev, ino = adapter.root_identity()
    stale = (dev, ino + 1) if change.endswith("same device") else (dev + 7, ino + 1)
    adapter.root_pin._identity = stale
    with pytest.raises(WorkspaceError):
        await adapter.read_bytes("notes.txt", max_bytes=100)
    with pytest.raises(WorkspaceError):
        await adapter.write_text("x.txt", "x\n")
    with pytest.raises(WorkspaceUnavailable, match=MOVED):
        await adapter.shell("true", timeout=10)
    assert not (root / "x.txt").exists()
    assert adapter.root_pin._identity == stale


async def test_a_symlink_is_never_taken_as_a_remount_even_with_the_pinned_inode(tmp_path):
    # The root is swapped for a symlink whose target has the pinned inode
    # (on "another device", as the stale pin says). The walk from "/" never
    # follows the link, so nothing is re-pinned and nothing is read there.
    base = Path(os.path.realpath(tmp_path))
    root = _root(tmp_path)
    outside = base / "outside"
    outside.mkdir()
    (outside / "notes.txt").write_text("SECRET-OUTSIDE\n")
    adapter = LocalWorkspaceAdapter(str(root))
    adapter.root_identity()
    dev, ino = _identity(outside)
    adapter.root_pin._identity = (dev + 7, ino)
    os.rename(root, root.with_name("sub.real"))
    os.symlink(outside, root)
    with pytest.raises(WorkspaceError, match=MOVED):
        await adapter.read_bytes("notes.txt", max_bytes=100)
    with pytest.raises(WorkspaceUnavailable, match=MOVED):
        await adapter.shell("cat notes.txt", timeout=10)
    assert adapter.root_pin._identity == (dev + 7, ino)


async def test_a_session_on_a_remounted_volume_keeps_working(tmp_path):
    # End to end: the cached adapter (and its pin) lives as long as the
    # process, so the remount must be recovered inside it.
    base = Path(os.path.realpath(tmp_path))
    root = base / "P" / "proj"
    make_git_repo(root, {"notes.txt": "hello\n"})
    model = ScriptedModel([
        Reply(tool_calls=[call("read_file", {"path": "notes.txt"})]), Reply(content="ok1"),
        Reply(tool_calls=[call("read_file", {"path": "notes.txt"})]), Reply(content="ok2"),
    ])
    rt = build_runtime(base, model, local_roots=(str(base / "P"),), local_sandbox="host")
    view = await rt.create_session({"model": "m", "workspace_kind": "local",
                                    "workspace_root": str(root)},
                                   principal="admin", role="admin")
    sid = view["id"]
    await rt.send_message(sid, "one", principal="admin", role="admin")
    assert (await wait_run_end(rt, sid))["status"] == "completed"
    _as_if_remounted(rt._adapters[sid].root_pin, root)
    await rt.send_message(sid, "two", principal="admin", role="admin")
    assert (await wait_run_end(rt, sid))["status"] == "completed"
    tool_texts = [m["content"] for m in model.payloads[-1]["messages"]
                  if m.get("role") == "tool"]
    assert len(tool_texts) == 2
    assert "hello" in tool_texts[-1] and MOVED not in tool_texts[-1]


# -- confirmed[3], contested[1]: one truthful refusal sentence ---------------------------


def _swap_for_symlink(folder: Path, outside: Path) -> None:
    os.rename(folder, folder.with_name(folder.name + ".real"))
    os.symlink(outside, folder)


@pytest.mark.parametrize("nested, swapped", [("P/sub", "P/sub"), ("P/a/b", "P/a")])
async def test_read_write_and_resolve_on_a_symlinked_root_give_the_pin_sentence(
        tmp_path, nested, swapped):
    base = Path(os.path.realpath(tmp_path))
    root = _root(tmp_path, nested)
    outside = base / "outside"
    (outside / "b").mkdir(parents=True)
    adapter = LocalWorkspaceAdapter(str(root))
    adapter.root_identity()
    _swap_for_symlink(base / swapped, outside)
    for attempt in (lambda: adapter.read_bytes("notes.txt", max_bytes=100),
                    lambda: adapter.write_text("new.txt", "x\n"),
                    lambda: adapter.resolve("notes.txt")):
        with pytest.raises(WorkspaceUnavailable) as refused:
            await attempt()
        assert MOVED in str(refused.value), str(refused.value)
        assert "resolves outside the workspace" not in str(refused.value)
    assert not (outside / "new.txt").exists() and not (outside / "b" / "new.txt").exists()


async def test_a_path_that_really_leaves_the_workspace_is_still_a_path_escape(tmp_path):
    # Ordinary input is unchanged: with the root where it was, a path that
    # leaves it is the model's mistake and says so.
    root = _root(tmp_path)
    adapter = LocalWorkspaceAdapter(str(root))
    with pytest.raises(PathEscape, match="resolves outside the workspace"):
        await adapter.read_bytes("../escape.txt", max_bytes=100)
    os.symlink("/etc", root / "etc-link")
    with pytest.raises(PathEscape, match="resolves outside the workspace"):
        await adapter.write_text("etc-link/x", "x\n")


async def test_a_re_created_root_is_not_blamed_on_a_symlink_and_names_the_way_back(tmp_path):
    root = _root(tmp_path)
    adapter = LocalWorkspaceAdapter(str(root))
    adapter.root_identity()
    os.rename(root, root.with_name("sub.old"))
    root.mkdir()                                    # re-created: no link anywhere
    texts = []
    for attempt in (lambda: adapter.shell("true", timeout=10),
                    lambda: adapter.git(["status"]),
                    lambda: adapter.list_files("*"),
                    lambda: adapter.read_bytes("notes.txt", max_bytes=9),
                    lambda: adapter.write_text("n.txt", "n\n")):
        with pytest.raises(WorkspaceError) as refused:
            await attempt()
        texts.append(str(refused.value))
    for text in texts:
        assert MOVED in text, text
        assert "symlink" not in text, text
        assert "re-created" in text and "backend restart" in text, text
    # The two places that say it (the file program, and the name check)
    # give the same reason.
    assert ws._LOCAL_FS_OPS["ROOT_MOVED_TEXT"].endswith(ws.ROOT_MOVED_CLAUSE[len("it "):])


# -- contested[3]: a fork shares its parent's pin --------------------------------------


async def _session_with_one_run(tmp_path):
    base = Path(os.path.realpath(tmp_path))
    root = base / "P" / "sub"
    make_git_repo(root)
    rt = build_runtime(base, ScriptedModel([Reply(content="hi")]),
                       local_roots=(str(base / "P"),), local_sandbox="host")
    view = await rt.create_session({"model": "m", "workspace_kind": "local",
                                    "workspace_root": str(root)},
                                   principal="admin", role="admin")
    await rt.send_message(view["id"], "hello", principal="admin", role="admin")
    assert (await wait_run_end(rt, view["id"]))["status"] == "completed"
    return rt, root, view["id"]


def _replace_root(root: Path) -> None:
    os.rename(root, root.with_name("sub.orig"))
    make_git_repo(root)


def _put_original_back(root: Path) -> None:
    os.rename(root, root.with_name("sub.other"))
    os.rename(root.with_name("sub.orig"), root)


async def _write_outcome(rt, sid: str, name: str) -> str:
    try:
        await rt._adapter(rt.db.get_harness_session(sid)).write_text(name, "x\n")
        return "ok"
    except WorkspaceError as exc:
        return "refused" if MOVED in str(exc) else f"other: {exc}"


@pytest.mark.parametrize("order", ["swap then fork", "fork then swap"])
async def test_a_fork_is_refused_exactly_when_its_parent_is(tmp_path, order):
    rt, root, parent = await _session_with_one_run(tmp_path)
    if order == "swap then fork":
        _replace_root(root)
    forked = await rt.fork(parent, 1, principal="admin", role="admin")
    child = forked["session"]["id"]
    if order == "fork then swap":
        _replace_root(root)
    assert await _write_outcome(rt, parent, "p.txt") == "refused"
    assert await _write_outcome(rt, child, "f.txt") == "refused"
    assert not (root / "f.txt").exists()
    _put_original_back(root)
    assert await _write_outcome(rt, parent, "p2.txt") == "ok"
    assert await _write_outcome(rt, child, "f2.txt") == "ok"
    assert (root / "f2.txt").exists()


async def test_a_fork_after_a_restart_pins_the_parent_first_and_shares_it(tmp_path):
    rt, _root_path, parent = await _session_with_one_run(tmp_path)
    rt._adapters.clear()                       # as after a restart
    forked = await rt.fork(parent, 1, principal="admin", role="admin")
    child = forked["session"]["id"]
    assert rt._adapters[child].root_pin is rt._adapters[parent].root_pin
    assert rt._adapters[parent].root_pin._identity is not None


def test_a_docker_fork_adapter_and_its_mount_share_the_given_pin(tmp_path):
    root = _root(tmp_path)
    pin = RootPin(str(root))
    rt = build_runtime(Path(os.path.realpath(tmp_path)), ScriptedModel())
    row = {"id": "s", "workspace_kind": "local", "workspace_root": str(root),
           "sandbox": "docker", "instance_id": None}
    adapter = rt._make_adapter(row, root_pin=pin)
    assert adapter.root_pin is pin
    assert isinstance(adapter._shell_executor, DockerExecutor)
    assert adapter._shell_executor.root_pin is pin
    with pytest.raises(ValueError):
        LocalWorkspaceAdapter(str(root), root_pin=RootPin(str(root.parent)))


# -- contested[0]: the secret files are protected where they really are ----------------


def _dotfiles_layout(tmp_path: Path):
    base = Path(os.path.realpath(tmp_path))
    home = base / "home"
    data = home / "Library" / "Application Support" / "Manifold"
    data.mkdir(parents=True)
    dot = home / "dotfiles"
    dot.mkdir()
    (dot / "manifold.env").write_text("MANIFOLD_API_TOKEN=SEKRIT-TOKEN\n")
    (dot / "research-keys.env").write_text("hf_token=SEKRIT-HF\n")
    return base, home, data, dot


def _validate(path, *, home, data, secret_files):
    return validate_local_root(
        str(path), local_roots=[str(home)], data_dirs=[data],
        backend_dir=str(Path(__file__).resolve().parents[1]), home=str(home),
        secret_files=secret_files)


@pytest.mark.parametrize("linked", ["env", "vault"])
def test_a_root_holding_a_linked_secret_file_is_refused(tmp_path, linked):
    _base, home, data, dot = _dotfiles_layout(tmp_path)
    env, vault = data / ".env", data / "research-keys.env"
    if linked == "env":
        os.symlink(dot / "manifold.env", env)
    else:
        os.symlink(dot / "research-keys.env", vault)
    (dot / "sub").mkdir()
    with pytest.raises(RootRefused) as refused:
        _validate(dot, home=home, data=data, secret_files=[env, vault])
    assert refused.value.status == 409
    assert "SEKRIT" not in refused.value.message
    assert "secrets" in refused.value.message
    # A folder that does not hold the target is still fine.
    assert _validate(dot / "sub", home=home, data=data,
                     secret_files=[env, vault]) == dot / "sub"


def test_unlinked_secret_files_change_nothing(tmp_path):
    _base, home, data, dot = _dotfiles_layout(tmp_path)
    (data / ".env").write_text("X=1\n")
    assert _validate(dot, home=home, data=data,
                     secret_files=[data / ".env", data / "research-keys.env"]) == dot


async def test_the_runtime_refuses_at_creation_and_on_a_later_run(tmp_path):
    base, home, data, dot = _dotfiles_layout(tmp_path)
    env, vault = data / ".env", data / "research-keys.env"
    os.symlink(dot / "manifold.env", env)
    rt = build_runtime(base, ScriptedModel(), local_roots=(str(home),),
                       local_sandbox="host", home=home, secret_files=(env, vault))
    with pytest.raises(HarnessError) as refused:
        await rt.create_session({"model": "m", "workspace_kind": "local",
                                 "workspace_root": str(dot)},
                                principal="admin", role="admin")
    assert refused.value.status == 409 and "secrets" in str(refused.value)
    # A link made after the session was opened is caught when it next runs.
    other = home / "work"
    other.mkdir()
    view = await rt.create_session({"model": "m", "workspace_kind": "local",
                                    "workspace_root": str(other)},
                                   principal="admin", role="admin")
    (other / "vault.env").write_text("hf_token=SEKRIT-HF\n")
    os.symlink(other / "vault.env", vault)
    problem = rt._local_root_problem(rt.db.get_harness_session(view["id"]))
    assert problem is not None and "secrets" in problem and "SEKRIT" not in problem
