"""Phase 119: the workspace jail, executors, root validation and scratch.

The jail tests run twice, through LocalWorkspaceAdapter and through
RemoteGpuWorkspaceAdapter over LocalBashConnection (the "remote" side is
local bash against the same temp dir, with allowed_roots injected), so the
remote resolver and the shipped filesystem program are exercised for real.
Nothing here runs Docker, opens SSH or touches the network.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.workspace import (
    DockerExecutor,
    DockerProbe,
    ExecResult,
    LocalExecutor,
    LocalWorkspaceAdapter,
    NullWorkspace,
    PathEscape,
    ProcessInfo,
    RemoteGpuWorkspaceAdapter,
    RootRefused,
    SshExecutor,
    WorkspaceError,
    WorkspaceUnavailable,
)
from tests.harness_support import LocalBashConnection, isolate_home, make_git_repo

SID = "hs_test"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def remote_adapter(root: Path, tmp_path: Path, **kw) -> RemoteGpuWorkspaceAdapter:
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID)
    return RemoteGpuWorkspaceAdapter("i-test", os.path.realpath(root), executor,
                                     allowed_roots=(os.path.realpath(tmp_path),), **kw)


@pytest.fixture(params=["local", "remote"])
def adapter_for(request, tmp_path):
    if request.param == "local":
        return lambda root, **kw: LocalWorkspaceAdapter(root, **kw)
    return lambda root, **kw: remote_adapter(root, tmp_path, **kw)


@pytest.fixture
def layout(tmp_path):
    """A git repo workspace plus an `outside` folder holding a secret, with
    symlinks leading out of the root and one staying inside."""
    root = make_git_repo(tmp_path / "ws", {"inside.txt": "inside\n", "sub/a.txt": "a\n"})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret\n")
    os.symlink(outside / "secret.txt", root / "link-out")
    os.symlink(outside, root / "dir-out")
    os.symlink("inside.txt", root / "link-in")
    return Path(os.path.realpath(root)), Path(os.path.realpath(outside))


# -- the jail, both adapters ---------------------------------------------------------------


async def test_paths_inside_the_root_resolve_and_read(layout, adapter_for):
    root, _ = layout
    adapter = adapter_for(root)
    assert await adapter.resolve("sub/a.txt") == str(root / "sub" / "a.txt")
    assert await adapter.resolve("sub/../inside.txt") == str(root / "inside.txt")
    assert await adapter.resolve(str(root / "inside.txt")) == str(root / "inside.txt")
    assert await adapter.read_text("inside.txt", max_bytes=1000) == ("inside\n", 7, False)
    # A symlink that stays inside the root may be read through.
    assert (await adapter.read_text("link-in", max_bytes=1000))[0] == "inside\n"
    assert await adapter.exists("sub/a.txt") is True
    assert await adapter.exists("nope.txt") is False


@pytest.mark.parametrize("path", [
    "../outside/secret.txt",
    "sub/../../outside/secret.txt",
    "link-out",
    "dir-out/secret.txt",
    "/etc/passwd",
])
async def test_reads_outside_the_root_are_refused(layout, adapter_for, path):
    root, outside = layout
    adapter = adapter_for(root)
    if path.startswith("/etc"):
        path = str(outside / "secret.txt")   # an absolute path outside the root
    with pytest.raises(PathEscape, match="outside the workspace"):
        await adapter.read_text(path, max_bytes=1000)
    with pytest.raises(PathEscape):
        await adapter.resolve(path)


async def test_writes_never_go_through_symlinks_or_into_directories(layout, adapter_for):
    root, outside = layout
    adapter = adapter_for(root)
    with pytest.raises(PathEscape, match="symlink"):
        await adapter.write_text("link-in", "overwritten\n")
    assert (root / "inside.txt").read_text() == "inside\n"
    with pytest.raises(PathEscape):
        await adapter.write_text("link-out", "overwritten\n")
    with pytest.raises(PathEscape, match="outside the workspace"):
        await adapter.write_text("dir-out/new.txt", "x\n")
    with pytest.raises(PathEscape, match="directory"):
        await adapter.write_text("sub", "x\n")
    assert (outside / "secret.txt").read_text() == "top secret\n"
    assert sorted(os.listdir(outside)) == ["secret.txt"]


@pytest.mark.parametrize("path", [
    ".git/config", ".GIT/config", ".Git/hooks/x", "sub/.git/x", ".git", "g/config",
    "sub/../.gIt/HEAD",
])
async def test_writes_into_git_dirs_are_refused_in_any_case(layout, adapter_for, path):
    root, _ = layout
    os.symlink(".git", root / "g")           # another name for the git dir
    config_before = (root / ".git" / "config").read_bytes()
    adapter = adapter_for(root)
    with pytest.raises(PathEscape):
        await adapter.write_text(path, "[core]\n\tfsmonitor = sh pwn.sh\n")
    assert (root / ".git" / "config").read_bytes() == config_before
    assert not (root / ".git" / "hooks" / "x").exists()


async def test_absolute_path_to_the_git_dir_is_refused(layout, adapter_for):
    root, _ = layout
    adapter = adapter_for(root)
    with pytest.raises(PathEscape):
        await adapter.write_text(str(root / ".git" / "config"), "x")


async def test_writes_create_parents_and_keep_an_existing_mode(layout, adapter_for):
    root, _ = layout
    (root / "tool.sh").write_text("#!/bin/sh\n")
    (root / "tool.sh").chmod(0o755)
    adapter = adapter_for(root)
    await adapter.write_text("new/deeper/file.txt", "héllo\n")
    assert (root / "new" / "deeper" / "file.txt").read_text() == "héllo\n"
    await adapter.write_text("tool.sh", "#!/bin/sh\necho hi\n")
    assert (root / "tool.sh").read_text() == "#!/bin/sh\necho hi\n"
    assert stat.S_IMODE(os.stat(root / "tool.sh").st_mode) == 0o755


async def test_binary_detection(layout, adapter_for):
    root, _ = layout
    (root / "blob.bin").write_bytes(b"\x00\x01\x02" * 10)
    adapter = adapter_for(root)
    text, total, binary = await adapter.read_text("blob.bin", max_bytes=1000)
    assert (total, binary) == (30, True)
    _, total, binary = await adapter.read_text("inside.txt", max_bytes=3)
    assert (total, binary) == (7, False)


async def test_operand_check(layout, adapter_for):
    root, _ = layout
    adapter = adapter_for(root)
    assert await adapter.operand_check(["sub/a.txt", "inside.txt", "link-in", "-"]) == []
    bad = ["../outside/secret.txt", "~/.ssh/id_ed25519", "$HOME/.env", "*.txt",
           "link-out", "dir-out", ".git/config", "/etc/passwd", "`id`", "a[1]",
           "sub/.GIT/x"]
    assert await adapter.operand_check(["inside.txt", *bad]) == bad
    assert await adapter.operand_check(["a.txt", "../inside.txt"], cwd="sub") == []
    assert await adapter.operand_check(["../../outside"], cwd="sub") == ["../../outside"]


async def test_shell_runs_in_the_jailed_cwd(layout, adapter_for):
    root, _ = layout
    adapter = adapter_for(root)
    result = await adapter.shell("pwd; echo out; echo err >&2", cwd="sub", timeout=30)
    assert result.exit_code == 0
    assert result.stdout.splitlines() == [str(root / "sub"), "out"]
    assert result.stderr.strip() == "err"
    with pytest.raises(PathEscape):
        await adapter.shell("pwd", cwd="../outside", timeout=30)
    with pytest.raises(PathEscape):
        await adapter.shell("pwd", cwd="dir-out", timeout=30)


async def test_list_files_is_gitignore_aware(layout, adapter_for):
    root, _ = layout
    (root / ".gitignore").write_text("*.log\n")
    (root / "debug.log").write_text("x\n")
    (root / "sub" / "b.py").write_text("print(1)\n")
    (root / "sub" / "a.txt").unlink()   # tracked but deleted: not listed
    adapter = adapter_for(root)
    files, truncated = await adapter.list_files("*.txt")
    assert (files, truncated) == (["inside.txt"], False)
    files, _ = await adapter.list_files("*", path="sub")
    assert files == ["sub/b.py"]
    files, truncated = await adapter.list_files("*", limit=2)
    assert truncated and len(files) == 2
    assert "debug.log" not in (await adapter.list_files("*"))[0]
    with pytest.raises(PathEscape):
        await adapter.list_files("*", path="dir-out")


async def test_list_files_without_git_walks_and_skips_heavy_dirs(tmp_path, adapter_for):
    root = tmp_path / "plain"
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / "node_modules" / "pkg" / "index.js").write_text("x")
    (root / "src").mkdir()
    (root / "src" / "main.js").write_text("x")
    adapter = adapter_for(root)
    assert await adapter.list_files("**/*.js") == (["src/main.js"], False)


async def test_grep(layout, adapter_for):
    root, _ = layout
    (root / "sub" / "code.py").write_text("def alpha():\n    return 'needle'\n# needle again\n")
    adapter = adapter_for(root)
    matches, truncated, engine = await adapter.grep("needle")
    if isinstance(adapter, LocalWorkspaceAdapter) and not adapter._rg_bin:
        assert engine == "python"
    else:
        assert engine in ("rg", "grep")
    assert sorted(matches) == [("sub/code.py", 2, "    return 'needle'"),
                               ("sub/code.py", 3, "# needle again")]
    assert truncated is False
    matches, truncated, _ = await adapter.grep("needle", max_results=1)
    assert len(matches) == 1 and truncated
    matches, _, _ = await adapter.grep("needle", glob="*.txt")
    assert matches == []
    # Nothing reached through the symlink that leads out.
    assert await adapter.grep("top secret") == ([], False, engine)


async def test_python_grep_fallback_matches_rg(layout):
    root, _ = layout
    (root / "sub" / "code.py").write_text("needle one\nhay\nneedle two\n")
    with_rg = LocalWorkspaceAdapter(root)
    without = LocalWorkspaceAdapter(root, rg_bin=None)
    fast = await with_rg.grep("needle")
    slow = await without.grep("needle")
    assert slow[2] == "python"
    assert sorted(fast[0]) == sorted(slow[0])
    with pytest.raises(WorkspaceError, match="invalid regular expression"):
        await without.grep("(")


# -- remote specifics ------------------------------------------------------------------------


async def test_remote_mount_guard_fails_closed(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    touched: list[str] = []
    # The REAL volumes.mount_guard, with the root treated as a volume: this
    # machine has no `mountpoint`, so the check cannot pass, and every
    # action must refuse rather than run or write.
    adapter = remote_adapter(root, tmp_path, touch_activity=touched.append,
                             volume_for=lambda path: "testfs")
    with pytest.raises(WorkspaceUnavailable, match="/lambda/nfs/testfs is not mounted"):
        await adapter.write_text("new.txt", "x\n")
    with pytest.raises(WorkspaceUnavailable):
        await adapter.shell("touch ran.txt", timeout=30)
    with pytest.raises(WorkspaceUnavailable):
        await adapter.git(["status"])
    assert not (root / "new.txt").exists()
    assert not (root / "ran.txt").exists()
    assert touched and set(touched) == {"i-test"}

    mounted = remote_adapter(root, tmp_path, volume_for=lambda path: "testfs",
                             mount_guard=lambda name: "true")
    await mounted.write_text("new.txt", "x\n")
    assert (root / "new.txt").read_text() == "x\n"


async def test_remote_resolver_never_runs_a_hostile_name(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    name = "x$(touch MARKER)'\"\nPY\ny`touch MARKER2`.txt"
    (root / name).write_text("weird\n")
    adapter = remote_adapter(root, tmp_path)
    assert await adapter.resolve(name) == os.path.realpath(root / name)
    assert (await adapter.read_text(name, max_bytes=100))[0] == "weird\n"
    script = ws.remote_resolve_script([str(root / name)])
    program = script.split(" -c ", 1)[1]
    assert "\nPY\n" not in program.split("fi\n", 1)[0]   # only as an escaped JSON literal
    # The no-python fallback (realpath -m, each path shlex-quoted) too.
    fallback = remote_adapter(root, tmp_path, python_bin="no-such-python-xyz")
    assert await fallback.resolve(name) == os.path.realpath(root / name)
    assert not list(root.glob("MARKER*")) and not list(tmp_path.glob("MARKER*"))


async def test_remote_not_connected_is_unavailable(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    conn = LocalBashConnection(tmp_path / "remote-side")
    conn.connected = False
    executor = SshExecutor(lambda: conn, instance_id="i-gone", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-gone", str(root), executor,
                                        allowed_roots=(str(tmp_path),))
    with pytest.raises(WorkspaceUnavailable, match="i-gone is not connected"):
        await adapter.read_text("a.txt", max_bytes=10)
    gone = SshExecutor(lambda: None, instance_id="i-none")
    with pytest.raises(WorkspaceUnavailable):
        await gone.run("true", cwd="/", timeout=5)


def test_remote_root_must_be_allowed(tmp_path):
    with pytest.raises(PathEscape):
        RemoteGpuWorkspaceAdapter("i", "/etc", SshExecutor(lambda: None, instance_id="i"))
    assert ws.root_allowed("/workspace/ephemeral", ws.DEFAULT_REMOTE_ALLOWED_ROOTS)
    assert ws.root_allowed("/workspace/ephemeral/proj", ws.DEFAULT_REMOTE_ALLOWED_ROOTS)
    assert ws.root_allowed("/lambda/nfs/fs1", ws.DEFAULT_REMOTE_ALLOWED_ROOTS)
    assert not ws.root_allowed("/lambda/nfs", ws.DEFAULT_REMOTE_ALLOWED_ROOTS)
    assert not ws.root_allowed("/workspace/ephemeralX", ws.DEFAULT_REMOTE_ALLOWED_ROOTS)
    assert not ws.root_allowed("/home/ubuntu", ws.DEFAULT_REMOTE_ALLOWED_ROOTS)


async def test_validate_remote_root(tmp_path):
    root = tmp_path / "ws"
    (root / "proj").mkdir(parents=True)
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID)
    allowed = (str(root),)
    assert await ws.validate_remote_root(executor, str(root / "proj"),
                                         allowed_roots=allowed) == str(root / "proj")
    os.symlink(tmp_path, root / "escape")
    with pytest.raises(RootRefused) as refused:
        await ws.validate_remote_root(executor, str(root / "escape"), allowed_roots=allowed)
    assert refused.value.status == 409 and "not under" in refused.value.message
    with pytest.raises(RootRefused, match="does not exist"):
        await ws.validate_remote_root(executor, str(root / "missing"), allowed_roots=allowed)
    with pytest.raises(RootRefused) as refused:
        await ws.validate_remote_root(executor, "relative/path", allowed_roots=allowed)
    assert refused.value.status == 422

    class LaunchRejected(Exception):
        detail = "/lambda/nfs/fs is not mounted. No session was created."

    async def unmounted(path):
        raise LaunchRejected()

    with pytest.raises(RootRefused, match="No session was created"):
        await ws.validate_remote_root(executor, str(root / "proj"), allowed_roots=allowed,
                                      mount_check=unmounted)


# -- executors --------------------------------------------------------------------------------


async def test_scrubbed_env_hides_the_backends_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("MANIFOLD_TEST_SENTINEL_SECRET", "sentinel-7f3a9c")
    monkeypatch.setenv("LAMBDA_API_KEY", "sentinel-lambda-key")
    result = await LocalExecutor().run("env", cwd=str(tmp_path), timeout=30)
    assert result.exit_code == 0
    for leaked in ("MANIFOLD_TEST_SENTINEL_SECRET", "sentinel-7f3a9c",
                   "LAMBDA_API_KEY", "sentinel-lambda-key"):
        assert leaked not in result.stdout
    lines = set(result.stdout.splitlines())
    for expected in ("TERM=dumb", "PAGER=cat", "GIT_PAGER=cat", "GIT_TERMINAL_PROMPT=0",
                     "MANIFOLD_HARNESS=1", "GIT_CONFIG_COUNT=3",
                     "GIT_CONFIG_KEY_0=safe.bareRepository", "GIT_OPTIONAL_LOCKS=0"):
        assert expected in lines
    adapter = LocalWorkspaceAdapter(tmp_path)
    shell = await adapter.shell("env", timeout=30)
    assert "sentinel-7f3a9c" not in shell.stdout


async def test_remote_shell_exports_the_same_fixed_env(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    result = await remote_adapter(root, tmp_path).shell("env", timeout=30)
    lines = set(result.stdout.splitlines())
    assert {"TERM=dumb", "MANIFOLD_HARNESS=1", "GIT_CONFIG_COUNT=3",
            "GIT_CONFIG_VALUE_1=false"} <= lines


async def test_local_executor_stdin_binary_and_exit_codes(tmp_path):
    executor = LocalExecutor()
    payload = b"\x00\x01binary\xff\n" * 3
    result = await executor.run(["cat"], cwd=str(tmp_path), timeout=30, stdin=payload)
    assert result.stdout_bytes == payload
    lines: list[str] = []
    result = await executor.run("echo one; echo two; exit 124", cwd=str(tmp_path),
                                timeout=30, on_output=lines.append)
    assert result.exit_code == 124
    assert result.timed_out is False      # a command's own 124 is not a timeout
    assert lines == ["one\n", "two\n"]
    assert result.stop_confirmed is None


async def test_local_executor_timeout_kills_the_whole_group(tmp_path):
    started = time.monotonic()
    result = await LocalExecutor(kill_grace_seconds=1.0).run(
        "sleep 30 & echo $! > child.pid; wait", cwd=str(tmp_path), timeout=1.0)
    assert result.timed_out is True
    assert result.stop_confirmed is True
    assert time.monotonic() - started < 10
    child = int((tmp_path / "child.pid").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


async def test_local_executor_cancel_records_and_kills(tmp_path):
    infos: list[ProcessInfo] = []
    task = asyncio.create_task(LocalExecutor().run(
        "echo $$ > leader.pid; sleep 30; echo done > finished", cwd=str(tmp_path),
        timeout=60, on_start=infos.append))
    for _ in range(200):
        if (tmp_path / "leader.pid").exists() and infos:
            break
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    info = infos[0]
    assert info.kind == "local" and info.pid and info.pgid == info.pid
    assert info.start_time                    # `ps -o lstart=` text
    assert info.stop_requested and info.stop_confirmed is True
    assert set(info.event_fields()) >= {"pid", "pgid", "start_time", "process_kind"}
    with pytest.raises(ProcessLookupError):
        os.kill(info.pid, 0)
    await asyncio.sleep(0.2)
    assert not (tmp_path / "finished").exists()


async def test_output_cap_keeps_head_and_tail(tmp_path):
    result = await LocalExecutor().run(
        "echo FIRST; head -c 200000 /dev/zero | tr '\\0' x; echo; echo LAST",
        cwd=str(tmp_path), timeout=30, max_output_bytes=1000)
    assert result.truncated is True
    assert result.stdout.startswith("FIRST")
    assert result.stdout.rstrip().endswith("LAST")
    assert "bytes omitted" in result.stdout
    assert len(result.stdout_bytes) < 1100


# -- docker (argv only; Docker is never run) -----------------------------------------------------


class RecordingHost(LocalExecutor):
    """Stands in for the host executor under DockerExecutor: records argv,
    returns a scripted result, or hangs until cancelled."""

    def __init__(self, result: ExecResult | None = None, hang: bool = False):
        super().__init__()
        self.calls: list[list[str]] = []
        self.result = result or ExecResult(exit_code=0, stdout="", stderr="")
        self.hang = hang

    async def run(self, argv, *, cwd, timeout, env=None, stdin=None, on_output=None,
                  on_start=None, max_output_bytes=ws.DEFAULT_MAX_OUTPUT_BYTES):
        if argv[1:3] == ["image", "inspect"]:
            return ExecResult(exit_code=0, stdout="sha256:1\n", stderr="")
        self.calls.append(list(argv))
        if argv[1:2] == ["kill"]:
            return ExecResult(exit_code=0, stdout=argv[2] + "\n", stderr="")
        if on_start is not None:
            on_start(ProcessInfo(kind="local", pid=1234, pgid=1234, start_time="t"))
        if self.hang:
            await asyncio.sleep(3600)
        return self.result


def test_docker_argv_isolates_the_container(tmp_path):
    root = make_git_repo(tmp_path / "repo")
    root = os.path.realpath(root)
    executor = DockerExecutor("python:3.12-slim", root, docker="/fake/bin/docker",
                              uid=501, gid=20)
    argv = executor.container_argv("pytest -q", cwd=root + "/src", timeout=30,
                                   name="manifold-hx-abcd1234")
    assert argv[:3] == ["/fake/bin/docker", "run", "--rm"]
    joined = " ".join(argv)
    assert "--network none" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    rw = argv.index(f"type=bind,src={root},dst={root}")
    ro = argv.index(f"type=bind,src={root}/.git,dst={root}/.git,readonly")
    assert argv[rw - 1] == argv[ro - 1] == "--mount" and ro > rw
    assert argv[argv.index("--user") + 1] == "501:20"
    assert argv[argv.index("-w") + 1] == root + "/src"
    image = argv.index("python:3.12-slim")
    # The login shell first turns off the shell options the image's profile
    # may have turned on (review round 15, conf2), unsets the injection
    # variables and pins the locale on a line of its own (review round 3,
    # conf0), then puts back the absolute-only search paths and the -w
    # folder after the image's profile (review round 8, conf0), then the
    # command. Round 21: `sh -c` records the image's PATH before the login
    # bash runs the profile, and line 2 puts it back in front first; the
    # unset also covers GIT_CONFIG_PARAMETERS.
    # Phase 129: `timeout` is the entrypoint, so the image's own is not
    # used, and `docker run` never downloads an image by itself.
    assert argv[image - 2:image] == ["--entrypoint", "timeout"]
    assert argv[argv.index("--pull") + 1] == "never"
    assert argv[image + 1:] == ["-k", "5", "30",
                                 "sh", "-c",
                                 f'export _hx_image_path="$PATH"; {ws.SANITIZE_REMOTE_PATH}; exec "$@"',
                                 "manifold-hx", "bash", "-lc",
                                 ws.RESET_SHELL_OPTIONS + "; "
                                 "unset RIPGREP_CONFIG_PATH GREP_OPTIONS BASH_ENV ENV "
                                 "CDPATH POSIXLY_CORRECT GIT_CONFIG_PARAMETERS; " + ws.PIN_LOCALE
                                 + "\n" + 'PATH="${_hx_image_path-}:${PATH-}"; unset _hx_image_path; '
                                 + ws.SANITIZE_REMOTE_PATH + "; "
                                 + ws.SANITIZE_REMOTE_LIBRARY_PATH + "; "
                                 # round 20: the git hardening exported again
                                 + "export " + " ".join(
                                     f"{k}={shlex.quote(v)}"
                                     for k, v in ws.SANDBOX_GIT_CONFIG_ENV.items())
                                 + "; builtin cd -- "
                                 + root + "/src || { echo 'manifold: could not return to "
                                 "the command folder after the login profile; nothing "
                                 "was run' >&2; exit 125; }\npytest -q"]
    envs = [argv[i + 1] for i, a in enumerate(argv[:image]) if a == "-e"]
    assert "HOME=/tmp" in envs and "TERM=dumb" in envs and "GIT_CONFIG_COUNT=3" in envs


def test_docker_argv_without_a_git_dir_mounts_only_the_root(tmp_path):
    root = tmp_path / "wt"
    root.mkdir()
    (root / ".git").write_text("gitdir: /elsewhere/.git/worktrees/wt\n")
    argv = DockerExecutor("img", root, docker="/fake/docker").container_argv(
        "ls", cwd=str(root), timeout=5, name="n")
    # The git dir is outside the root (not mounted at all), but the gitfile
    # itself is mounted read-only, so container code cannot point it at a
    # git dir of its own (review round 4, conf5): the root, plus that file.
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "--mount"]
    gitfile = os.path.join(os.path.realpath(root), ".git")
    assert mounts[1:] == [f"type=bind,src={gitfile},dst={gitfile},readonly"]
    with pytest.raises(WorkspaceUnavailable):
        DockerExecutor("img", tmp_path, docker="/fake/docker").container_argv(
            "ls", cwd=str(tmp_path / "a,b"), timeout=5, name="n")


async def test_docker_timeouts_are_truthful_and_cancel_kills_the_container(tmp_path):
    host = RecordingHost(ExecResult(exit_code=124, stdout="", stderr="", duration_ms=30_000))
    executor = DockerExecutor("img", tmp_path, docker="/fake/docker", host=host)
    result = await executor.run("sleep 99", cwd=str(tmp_path), timeout=30)
    assert result.timed_out is True
    assert host.calls[0][0] == "/fake/docker"
    host.result = ExecResult(exit_code=124, stdout="", stderr="", duration_ms=50)
    assert (await executor.run("exit 124", cwd=str(tmp_path), timeout=30)).timed_out is False

    hanging = RecordingHost(hang=True)
    executor = DockerExecutor("img", tmp_path, docker="/fake/docker", host=hanging)
    infos: list[ProcessInfo] = []
    task = asyncio.create_task(executor.run("sleep 99", cwd=str(tmp_path), timeout=30,
                                            on_start=infos.append))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    name = infos[0].container_name
    assert name and name.startswith("manifold-hx-") and infos[0].kind == "docker"
    assert hanging.calls[-1] == ["/fake/docker", "kill", name]
    assert infos[0].stop_confirmed is True


def test_docker_missing_command_text():
    assert ws.docker_missing_command_text(
        "python:3.12-slim", "bash: line 1: pytest: command not found\n") == (
        "Error: 'pytest' is not available in sandbox image python:3.12-slim, and "
        "nothing can be downloaded there (no network). Work with what the image has, or "
        "ask the user to start a new session with another image, or with commands "
        "running directly on this computer.")
    # Docker's own line, when the image lacks the first program it is told
    # to start: without these three nothing can run there at all.
    assert ws.docker_missing_command_text("alpine", (
        'docker: Error response from daemon: failed to create task for container: exec: '
        '"timeout": executable file not found in $PATH: unknown\n')) == (
        "Error: 'timeout' is not available in sandbox image alpine, and Manifold needs it "
        "to run any command there. Ask the user to start a new session with an image that "
        "has timeout, sh and bash, or with commands running directly on this computer.")
    # Round 14: without the shell's own "not found" line nothing is named
    # (it used to name the command's first word).
    assert ws.docker_missing_command_text("img", "") is None


async def test_docker_probe_and_sandbox_choice():
    async def answers(code):
        async def run(argv, timeout):
            assert argv[1:] == ["info"]
            return code
        return run

    missing = await ws.docker_usable(which=lambda name: None)
    assert missing == DockerProbe(False, None, "docker is not installed")
    ready = await ws.docker_usable(which=lambda name: "/fake/docker", run=await answers(0))
    assert ready == DockerProbe(True, "/fake/docker", None)
    down = await ws.docker_usable(which=lambda name: "/fake/docker", run=await answers(1))
    assert not down.usable and "daemon" in down.reason
    slow = await ws.docker_usable(which=lambda name: "/fake/docker", run=await answers(None))
    assert not slow.usable and "did not answer" in slow.reason

    assert ws.choose_local_sandbox("auto", ready) == "docker"
    assert ws.choose_local_sandbox("auto", down) == "host"
    assert ws.choose_local_sandbox("host", ready) == "host"
    assert ws.choose_local_sandbox("docker", ready) == "docker"
    with pytest.raises(RootRefused) as refused:
        ws.choose_local_sandbox("docker", missing)
    assert refused.value.status == 409


# -- SSH executor -----------------------------------------------------------------------------


class _Hang:
    """A stream/process piece that never produces anything until closed."""

    def __init__(self):
        self.closed = asyncio.Event()

    async def read(self, n=-1):
        await self.closed.wait()
        return b""


class HangingProcess:
    def __init__(self):
        self.stdout, self.stderr = _Hang(), _Hang()
        self.stdin = self
        self.exit_status = None

    def write(self, data):
        pass

    def write_eof(self):
        pass

    async def wait(self):
        await self.stdout.closed.wait()
        return self

    def close(self):
        self.stdout.closed.set()
        self.stderr.closed.set()


class RecordingConnection:
    """Records every command; `kill_answers` scripts the stop round trips."""

    def __init__(self, *, pid_found=True, gone=True):
        self.commands: list[str] = []
        self.processes: list[HangingProcess] = []
        self.pid_found, self.gone = pid_found, gone

    def ssh_connection(self):
        return self

    async def create_process(self, command, **kw):
        self.commands.append(command)
        process = HangingProcess()
        self.processes.append(process)
        return process

    async def run(self, command, *, timeout=None):
        self.commands.append(command)
        if '_hx_sig TERM "$p"' in command:
            return (0, "4242\n", "") if self.pid_found else (3, "", "")
        if "_hx_sig KILL 4242" in command:
            if self.gone:
                # As on a real box: once the session is gone, the wrapper
                # writes its end line and exits, which closes the channel.
                for process in self.processes:
                    process.close()
            return 0, ("GONE\n" if self.gone else "ALIVE\n"), ""
        return 0, "", ""


async def _cancel_remote(conn, **kw) -> ProcessInfo:
    slept: list[float] = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID,
                           sleep=fake_sleep, **kw)
    infos: list[ProcessInfo] = []
    task = asyncio.create_task(executor.run("python train.py", cwd="/workspace/ephemeral",
                                            timeout=600, on_start=infos.append))
    while not infos:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    infos[0].slept = slept
    return infos[0]


async def test_ssh_cancel_kills_the_process_group_and_confirms():
    conn = RecordingConnection()
    info = await _cancel_remote(conn)
    wrapper, term, kill = conn.commands
    pidfile = info.pidfile
    assert re.fullmatch(r"\$HOME/\.manifold/harness/hs_test/[0-9a-f]{12}\.pid", pidfile)
    assert "setsid -w bash -c" in wrapper and f'"{pidfile}"' in wrapper
    assert "exec timeout -k 5 600 bash -lc" in wrapper
    # The stop covers the whole session (review round 4, conf6): the group
    # and every process of the session, wherever its own group is.
    assert f'cat "{pidfile}"' in term and '_hx_sig TERM "$p"' in term
    assert "_hx_sig KILL 4242" in kill and "_hx_live 4242" in kill
    assert 'kill -"$1" -- "-$2"' in term and "pgrep -s" in term
    assert info.slept == [3.0]
    assert info.stop_requested and info.stop_confirmed is True
    assert conn.processes[0].stdout.closed.is_set()


async def test_ssh_cancel_without_a_pidfile_is_not_confirmed():
    conn = RecordingConnection(pid_found=False)
    info = await _cancel_remote(conn)
    assert len(conn.commands) == 2           # no KILL without a group to kill
    assert info.stop_confirmed is False
    survivor = await _cancel_remote(RecordingConnection(gone=False))
    assert survivor.stop_confirmed is False


async def test_ssh_cancel_really_stops_the_remote_command(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID,
                           kill_grace_seconds=0.5)
    infos: list[ProcessInfo] = []
    task = asyncio.create_task(executor.run(
        "echo $$ > inner.pid; sleep 30; echo done > finished", cwd=str(root),
        timeout=120, on_start=infos.append))
    for _ in range(300):
        if (root / "inner.pid").exists():
            break
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert infos[0].stop_confirmed is True
    inner = int((root / "inner.pid").read_text())
    for _ in range(100):
        try:
            os.kill(inner, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.02)
    else:
        pytest.fail("the remote command is still running after a confirmed stop")
    assert not (root / "finished").exists()
    assert not list((conn.home / ".manifold" / "harness" / SID).glob("*.pid"))


async def test_ssh_timeouts_and_binary_io(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID)
    own = await executor.run("exit 124", cwd=str(root), timeout=30)
    assert (own.exit_code, own.timed_out) == (124, False)
    slow = await executor.run("sleep 10", cwd=str(root), timeout=1)
    assert slow.timed_out is True and slow.exit_code in (124, 137)
    payload = b"\x00abc\xff\r\n" * 100
    echoed = await executor.run(["cat"], cwd=str(root), timeout=30, stdin=payload)
    assert echoed.stdout_bytes == payload
    (root / "f.bin").write_bytes(b"0123456789")
    assert await executor.read_bytes(str(root / "f.bin"), 4) == (b"0123", 10)


async def test_ssh_without_streaming_exec_falls_back_to_run(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()

    class RunOnly(LocalBashConnection):
        def ssh_connection(self):
            return object()          # connected, but no create_process

    conn = RunOnly(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID)
    result = await executor.run("echo hi; exit 3", cwd=str(root), timeout=30)
    assert (result.exit_code, result.stdout) == (3, "hi\n")
    with pytest.raises(WorkspaceUnavailable, match="cannot send input"):
        await executor.run(["cat"], cwd=str(root), timeout=30, stdin=b"x")


async def test_ssh_executor_runs_over_the_apps_mock_connection():
    from app.connections import MockSSHConnection

    class Managed:            # the slice of ManagedConnection the executor uses
        def __init__(self):
            self.ssh = MockSSHConnection()

        def ssh_connection(self):
            return self.ssh

    managed = Managed()
    executor = SshExecutor(lambda: managed, instance_id="i-mock", session_id=SID)
    result = await executor.run(["git", "status"], cwd="/workspace/ephemeral", timeout=30)
    assert result.exit_code == 0
    assert result.stdout.startswith("mock output of: ")
    assert "setsid -w bash -c" in managed.ssh.commands[0]


# -- root validation (local) ------------------------------------------------------------------


@pytest.fixture
def roots(tmp_path):
    projects = tmp_path / "projects"
    (projects / "app").mkdir(parents=True)
    (projects / "data" / "inner").mkdir(parents=True)
    (projects / "backend" / "app").mkdir(parents=True)
    home = tmp_path / "home"
    (home / "code").mkdir(parents=True)
    (projects / "file.txt").write_text("x")
    return {
        "projects": projects,
        "home": home,
        "kw": dict(local_roots=[str(projects), str(home), str(tmp_path)],
                   data_dirs=[str(projects / "data")],
                   backend_dir=str(projects / "backend"), home=str(home)),
    }


def test_local_root_accepted(roots):
    root = ws.validate_local_root(str(roots["projects"] / "app"), **roots["kw"])
    assert root == (roots["projects"] / "app").resolve()
    assert ws.validate_local_root(str(roots["home"] / "code"), **roots["kw"]) == \
        (roots["home"] / "code").resolve()


@pytest.mark.parametrize("name, expect", [
    ("data", "data folder"),                 # the data dir itself
    ("data/inner", "data folder"),           # inside it
    ("projects-root", "data folder"),        # containing it
    ("backend", "backend"),
    ("backend/app", "backend"),
    ("home", "home folder"),
    ("home-parent", "home folder"),          # contains home
    ("missing", "does not exist"),
    ("file", "not a directory"),
])
def test_local_roots_refused(roots, name, expect):
    projects = roots["projects"]
    path = {
        "data": projects / "data", "data/inner": projects / "data" / "inner",
        "projects-root": projects, "backend": projects / "backend",
        "backend/app": projects / "backend" / "app", "home": roots["home"],
        "home-parent": roots["home"].parent, "missing": projects / "missing",
        "file": projects / "file.txt",
    }[name]
    with pytest.raises(RootRefused) as refused:
        ws.validate_local_root(str(path), **roots["kw"])
    assert refused.value.status == 409
    assert expect in refused.value.message


def test_local_roots_refused_wholesale(roots, tmp_path):
    target = str(roots["projects"] / "app")
    kw = roots["kw"]
    with pytest.raises(RootRefused, match="Local workspaces are off: allow a folder in "
                                          "Settings, or list folders under "
                                          "harness.local_roots in config.yaml"):
        ws.validate_local_root(target, **{**kw, "local_roots": []})
    for flag, words in (("is_windows", "Windows"), ("mock_mode", "mock mode"),
                        ("has_api_token", "API token")):
        value = flag != "has_api_token"
        with pytest.raises(RootRefused, match=words) as refused:
            ws.validate_local_root(target, **kw, **{flag: value})
        assert refused.value.status == 409
    with pytest.raises(RootRefused, match="not under harness.local_roots"):
        ws.validate_local_root(target, **{**kw, "local_roots": [str(roots["home"])]})
    with pytest.raises(RootRefused, match="filesystem root"):
        ws.validate_local_root("/", **{**kw, "local_roots": ["/"]})
    with pytest.raises(RootRefused) as refused:
        ws.validate_local_root(None, **kw)
    assert refused.value.status == 422
    # A symlink cannot smuggle a refused folder in under an allowed name.
    os.symlink(roots["projects"] / "data", roots["projects"] / "innocent")
    with pytest.raises(RootRefused, match="data folder"):
        ws.validate_local_root(str(roots["projects"] / "innocent"), **kw)


# -- scratch -----------------------------------------------------------------------------------


def test_scratch_spill_and_resolve(tmp_path):
    scratch = tmp_path / "harness-scratch"
    own = ws.scratch_dir_for(scratch, "hs_child")
    parent = ws.scratch_dir_for(scratch, "hs_parent")
    name = ws.write_spill(own, 7, "run_shell", "line\n" * 3)
    assert re.fullmatch(r"0007-run_shell-[0-9a-f]{6}\.txt", name)
    assert (own / name).read_text() == "line\n" * 3
    assert stat.S_IMODE(os.stat(own / name).st_mode) == 0o600
    assert re.fullmatch(r"0012-mcp__gh__x_y-[0-9a-f]{6}\.txt",
                        ws.write_spill(own, 12, "mcp__gh__x/y", "x"))
    inherited = ws.write_spill(parent, 3, "grep_search", "from the parent")
    chain = ["hs_child", "hs_parent"]
    assert ws.resolve_scratch(scratch, chain, name) == own / name
    assert ws.resolve_scratch(scratch, chain, "@scratch/" + inherited) == parent / inherited
    with pytest.raises(FileNotFoundError):
        ws.resolve_scratch(scratch, ["hs_child"], inherited)


@pytest.mark.parametrize("bad", ["..", ".", "", "../x", "a/b", "../hs_parent/x.txt",
                                 "@scratch/../x", "x\x00y", "name with space"])
def test_scratch_traversal_refused(tmp_path, bad):
    scratch = tmp_path / "harness-scratch"
    ws.write_spill(ws.scratch_dir_for(scratch, "hs_a"), 1, "t", "x")
    with pytest.raises(PathEscape):
        ws.resolve_scratch(scratch, ["hs_a"], bad)


def test_scratch_symlinks_and_bad_session_ids_refused(tmp_path):
    scratch = tmp_path / "harness-scratch"
    own = ws.scratch_dir_for(scratch, "hs_a")
    own.mkdir(parents=True)
    secret = tmp_path / "secret.txt"
    secret.write_text("no\n")
    os.symlink(secret, own / "0001-t-abcdef.txt")
    with pytest.raises(PathEscape, match="symlink"):
        ws.resolve_scratch(scratch, ["hs_a"], "0001-t-abcdef.txt")
    for bad in ("../hs_a", "a/b", "", "hs a"):
        with pytest.raises(PathEscape):
            ws.scratch_dir_for(scratch, bad)


# -- the small pure pieces -------------------------------------------------------------------


@pytest.mark.parametrize("pattern, path, expected", [
    ("*.py", "src/a.py", True),
    ("*.py", "a.pyc", False),
    ("src/*.py", "src/a.py", True),
    ("src/*.py", "src/x/a.py", False),
    ("**/*.py", "a.py", True),
    ("**/*.py", "x/y/a.py", True),
    ("src/**", "src/x/y.txt", True),
    ("[ab].txt", "b.txt", True),
    ("[!ab].txt", "a.txt", False),
    ("?.md", "x.md", True),
    ("./src/*.py", "src/a.py", True),
])
def test_glob_match(pattern, path, expected):
    assert ws.glob_match(pattern, path) is expected


def test_git_component_and_within_rules():
    assert ws.has_git_component("/r/.GIT/config")
    assert ws.has_git_component("a/.Git")
    assert not ws.has_git_component("a/.github/workflows")
    assert not ws.has_git_component("a/x.git")
    assert ws.is_within("/r/a", "/r") and ws.is_within("/r", "/r")
    assert not ws.is_within("/rx", "/r")


async def test_null_workspace_refuses_everything():
    null = NullWorkspace()
    assert null.describe() == {"kind": "none", "sandbox": "none", "root": None}
    assert await null.is_git_repo() is False
    for call in (null.resolve("a"), null.read_text("a", max_bytes=1),
                 null.write_text("a", "x"), null.list_files("*"), null.grep("x"),
                 null.shell("ls", timeout=1), null.git(["status"]),
                 null.operand_check(["a"]), null.exists("a")):
        with pytest.raises(WorkspaceUnavailable, match="this session has no workspace"):
            await call


def test_reap_leftover_group(tmp_path):
    # An orphaned group leader, as a crashed backend would leave one: a
    # grandchild in its own session whose parent has already exited.
    spawn = ("import os, sys, time\n"
             "pid = os.fork()\n"
             "if pid:\n    print(pid, flush=True)\n    sys.exit(0)\n"
             "os.setsid()\n"
             "null = os.open(os.devnull, os.O_RDWR)\n"
             "for fd in (0, 1, 2):\n    os.dup2(null, fd)\n"
             "time.sleep(60)\n")
    out = subprocess.run([sys.executable, "-c", spawn], capture_output=True, check=True)
    pid = int(out.stdout)
    try:
        started = ws.read_process_start_time(pid)
        assert started
        assert ws.reap_leftover_group(pid=pid, pgid=pid, start_time="Mon Jan  1 00:00:00 1990") \
            == "pid_reused"
        os.kill(pid, 0)                        # a stranger is never killed
        assert ws.reap_leftover_group(pid=pid, pgid=pid, start_time=None) == "unknown"
        assert ws.reap_leftover_group(pid=pid, pgid=pid, start_time=started) == "killed"
        assert ws.reap_leftover_group(pid=pid, pgid=pid, start_time=started) == "not_running"
    finally:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass


def test_scrubbed_path_drops_relative_entries():
    # A "." or relative PATH entry would let a workspace file named `ls`
    # run in place of the real one.
    from app.harness.workspace import scrubbed_env
    env = scrubbed_env({"PATH": ".:bin::/usr/bin:relative/dir", "HOME": "/h"})
    parts = env["PATH"].split(":")
    assert "/usr/bin" in parts
    assert all(p.startswith("/") for p in parts)


def test_remote_and_login_shells_unset_injection_variables():
    from app.harness.workspace import (ENV_INJECTION_VARS, remote_env_exports,
                                       without_injection)
    exports = remote_env_exports()
    # The unset, then the locale pin (review round 3, conf0), come last.
    assert exports.splitlines()[-2:] == ["unset " + " ".join(ENV_INJECTION_VARS),
                                         ws.PIN_LOCALE]
    # The unset and the pin come first, on their own line; the command is
    # on a line of its own after the folder and search paths are put back
    # (review round 8, conf0: line 2, see test_harness_r8_workspace).
    lines = without_injection("ls", cwd="/w").split("\n")
    assert lines[0] == (ws.RESET_SHELL_OPTIONS + "; unset " + " ".join(ENV_INJECTION_VARS)
                        + "; " + ws.PIN_LOCALE)
    assert "builtin cd -- /w ||" in lines[1]
    assert lines[2:] == ["ls"]
    assert "RIPGREP_CONFIG_PATH" in ENV_INJECTION_VARS
