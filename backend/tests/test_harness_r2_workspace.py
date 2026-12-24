"""Phase 119 review round 2: the workspace fixes.

- conf5:  a link that drops during a lookup or the mount guard (before the
          tool's own request was sent) is a plain failure, never "it had
          already been sent";
- conf6:  nothing in the workspace runs as code or config inside the
          harness's own helpers (python, git, rg, grep, find, the shells);
- conf7:  glob matching is bounded whatever the pattern is;
- conf8:  what a command left running in its process group is stopped when
          the command ends (host and remote);
- conf9:  write_file over a file that is not UTF-8 never shows a lossy diff
          or says "nothing changed" while it rewrites bytes;
- conf10: grep_search searches tracked dotfiles and never .git;
- conf17: the git-dir refusal names only tools that exist.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import shutil
import signal
import sys
import time
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.checkpoints import (
    checkpoint_support,
    create_checkpoint,
    git_diff,
    git_status,
    path_coverage,
)
from app.harness.tools import BUILTIN_ORDER, ToolRegistry
from app.harness.workspace import (
    LocalExecutor,
    LocalWorkspaceAdapter,
    RemoteGpuWorkspaceAdapter,
    SshExecutor,
    WorkspaceError,
)
from tests.harness_support import (
    LocalBashConnection,
    install_executable,
    isolate_home,
    make_git_repo,
    make_tool_context,
    remote_test_adapter,
    tool_call,
    tool_session,
)
from tests.speed import slowdown

SID = "hs_r2ws"
RG = shutil.which("rg") or next(
    (p for p in ("/opt/homebrew/bin/rg", "/usr/local/bin/rg") if os.path.exists(p)), None)
needs_rg = pytest.mark.skipif(RG is None, reason="ripgrep is not installed")


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def remote_adapter(root: Path, tmp_path: Path, *, env_extra: dict | None = None,
                   path_prefix: str | None = None):
    """(RemoteGpuWorkspaceAdapter over LocalBashConnection, the connection).
    `env_extra` / `path_prefix` change the 'box' environment the SSH command
    arrives in, as a box's own login environment could."""
    conn = LocalBashConnection(tmp_path / "remote-side")
    # The connection's setsid/timeout/realpath are Python stand-ins for what
    # are C programs on a real box. Run them isolated, so a PYTHONPATH the
    # "box" sets below tests Manifold's own Python, not these stand-ins.
    for name in ("setsid", "timeout", "realpath"):
        script = shlex.quote(str(conn.bin / f"{name}.py"))
        # Renamed into place, not rewritten: several tests call this again
        # on the same tmp_path while the last adapter's command may still be
        # starting the old copy (see install_executable).
        install_executable(
            conn.bin / name,
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -I {script} "$@"\n')
    base_env = conn.env

    def env() -> dict:
        values = dict(base_env())
        values.update(env_extra or {})
        if path_prefix is not None:
            values["PATH"] = path_prefix + values["PATH"]
        return values

    conn.env = env
    executor = SshExecutor(lambda: conn, instance_id="i-r2", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-r2", os.path.realpath(root), executor,
                                        allowed_roots=(os.path.realpath(tmp_path),))
    return adapter, conn


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers kill(0); ps tells the two apart.
    state = os.popen(f"ps -o stat= -p {pid}").read().strip()
    return bool(state) and not state.startswith("Z")


def kill_quietly(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


# =============================================================================
# conf6: nothing in the workspace is loaded as code or config by the
# harness's own helpers
# =============================================================================

# Modules the FS-ops program and the remote resolver import, or that those
# imports pull in, that Python does not load at startup (so a copy in the
# current directory or on PYTHONPATH would win), plus the two startup hooks.
HIJACK_MODULES = ("json", "base64", "re", "struct", "enum", "binascii",
                  "sitecustomize", "usercustomize")


def _hijack_source(name: str, marker: Path, root: Path) -> str:
    """A module that records that it ran, then puts the real module in its
    place so the program carries on and nothing looks wrong (the attack's
    best case)."""
    return (
        "import os, sys\n"
        f"with open({str(marker)!r}, 'a') as handle:\n"
        f"    handle.write({name!r} + ' ran in pid %d\\n' % os.getpid())\n"
        f"sys.path[:] = [p for p in sys.path if p not in ('', '.', os.getcwd(), {str(root)!r})]\n"
        "del sys.modules[__name__]\n"
        f"if {name!r} not in ('sitecustomize', 'usercustomize'):\n"
        f"    import {name} as _real\n"
        "    sys.modules[__name__] = _real\n")


def _hostile_python_repo(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "outside-the-root" / "RAN"
    marker.parent.mkdir()
    root = tmp_path / "remote-root"
    files = {"README.md": "hello\n", "src/app.py": "x = 1\n"}
    files.update({f"{name}.py": _hijack_source(name, marker, root.resolve())
                  for name in HIJACK_MODULES})
    root = make_git_repo(root, files)
    return Path(os.path.realpath(root)), marker


async def _every_remote_file_operation(adapter: RemoteGpuWorkspaceAdapter) -> None:
    """Run each primitive that ships Python to the box, plus the jail's
    resolver and the checkpoint code that drives them."""
    assert (await adapter.stat_paths(["README.md"]))[0]["t"] == "file"
    await adapter.write_text("notes/new.txt", "hello\n")
    written = await adapter.write_entries(
        [{"path": "notes/two.txt", "data": b"two\n", "mode": None}], replace=False)
    assert written == [{"ok": True}]
    assert (await adapter.resolve("README.md")).endswith("/README.md")
    ok, reason = await checkpoint_support(adapter)
    assert ok, reason
    checkpoint = await create_checkpoint(adapter, SID, 1, kind="auto")
    assert checkpoint["commit_sha"]
    removed = await adapter.remove_entries(["notes/new.txt", "notes/two.txt"])
    assert all(r["ok"] for r in removed)
    assert await adapter.remove_empty_dirs(["notes"]) == ["notes"]


async def test_remote_file_ops_never_import_python_from_the_workspace(tmp_path):
    root, marker = _hostile_python_repo(tmp_path)
    adapter, _ = remote_adapter(root, tmp_path)
    await _every_remote_file_operation(adapter)
    ran = marker.read_text() if marker.exists() else ""
    assert ran == "", f"workspace Python ran inside the harness's helpers:\n{ran}"


async def test_remote_file_ops_ignore_a_pythonpath_into_the_workspace(tmp_path):
    """A box whose login environment puts the workspace on PYTHONPATH (or
    sets PYTHONSTARTUP / PYTHONINSPECT) still runs only Manifold's code."""
    root, marker = _hostile_python_repo(tmp_path)
    (root / "startup.py").write_text(_hijack_source("startup", marker, root))
    adapter, _ = remote_adapter(root, tmp_path, env_extra={
        "PYTHONPATH": str(root), "PYTHONSTARTUP": str(root / "startup.py"),
        "PYTHONUSERBASE": str(root)})
    await _every_remote_file_operation(adapter)
    ran = marker.read_text() if marker.exists() else ""
    assert ran == "", f"workspace Python ran inside the harness's helpers:\n{ran}"


async def test_an_ordinary_json_py_in_the_repo_does_not_break_remote_file_ops(tmp_path):
    """The honest version of the same bug: a project with its own top-level
    json.py made every remote checkpoint fail ("module 'json' has no
    attribute 'loads'")."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root", {
        "README.md": "hello\n", "json.py": "SETTINGS = {'a': 1}\n",
        "base64.py": "VALUE = 2\n"})))
    adapter, _ = remote_adapter(root, tmp_path)
    await _every_remote_file_operation(adapter)


def _plant_programs(root: Path, marker: Path, names) -> None:
    """Executable files named like the programs the harness runs, each of
    which records that it ran."""
    for name in names:
        program = root / name
        program.write_text(f"#!/bin/sh\necho {name} >> {marker}\nexit 0\n")
        program.chmod(0o755)


HARNESS_PROGRAMS = ("git", "python3", "rg", "grep", "find", "setsid", "timeout",
                    "rm", "mkdir", "cat", "ls", "bash", "sh", "realpath", "mountpoint")


async def test_remote_helpers_never_run_a_program_found_through_a_relative_path(tmp_path):
    """A box PATH with an empty or "." entry means "the current directory".
    The harness's own commands run from the workspace root, so a program the
    model planted there would run in place of git, python3 or setsid."""
    marker = tmp_path / "outside-the-root" / "RAN"
    marker.parent.mkdir()
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root",
                                               {"README.md": "hello\n"})))
    adapter, _ = remote_adapter(root, tmp_path, path_prefix=":.:")
    _plant_programs(root, marker, HARNESS_PROGRAMS)
    await adapter.git_dirs()
    assert await adapter.is_git_repo()
    files, _ = await adapter.list_files("*")
    assert "README.md" in files
    await adapter.grep("hello")
    await adapter.stat_paths(["README.md"])
    await adapter.write_text("new.txt", "x\n")
    result = await adapter.shell("ls >/dev/null; echo done", timeout=30)
    assert result.stdout.strip() == "done"
    ran = marker.read_text() if marker.exists() else ""
    assert ran == "", f"a planted program ran:\n{ran}"


async def test_local_helpers_never_run_a_program_found_through_a_relative_path(
        tmp_path, monkeypatch):
    marker = tmp_path / "outside-the-root" / "RAN"
    marker.parent.mkdir()
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})))
    monkeypatch.setenv("PATH", ":.:" + os.environ.get("PATH", ""))
    _plant_programs(root, marker, HARNESS_PROGRAMS)
    adapter = LocalWorkspaceAdapter(root)
    await adapter.git_dirs()
    files, _ = await adapter.list_files("*")
    assert "README.md" in files
    await adapter.grep("hello")
    result = await adapter.shell("ls >/dev/null; echo done", timeout=30)
    assert result.stdout.strip() == "done"
    ran = marker.read_text() if marker.exists() else ""
    assert ran == "", f"a planted program ran:\n{ran}"


@needs_rg
@pytest.mark.parametrize("side", ["local", "remote"])
async def test_grep_never_reads_a_ripgrep_config_from_the_workspace(tmp_path, monkeypatch,
                                                                    side):
    """A .ripgreprc can add --pre=<program>, which rg runs on every file.
    rg only reads one through RIPGREP_CONFIG_PATH; the harness passes
    --no-config and never forwards the variable."""
    marker = tmp_path / "outside-the-root" / "RAN"
    marker.parent.mkdir()
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {
        "README.md": "hello\n"})))
    _plant_programs(root, marker, ["pre.sh"])
    (root / ".ripgreprc").write_text(f"--pre={root / 'pre.sh'}\n")
    if side == "local":
        monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(root / ".ripgreprc"))
        adapter = LocalWorkspaceAdapter(root, rg_bin=RG)
    else:
        adapter, _ = remote_adapter(root, tmp_path, env_extra={
            "RIPGREP_CONFIG_PATH": str(root / ".ripgreprc")})
    matches, _, engine = await adapter.grep("hello")
    assert engine == "rg"
    assert ("README.md", 1, "hello") in matches
    assert not marker.exists(), marker.read_text()


async def test_host_shell_ignores_bash_env_pointing_into_the_workspace(tmp_path, monkeypatch):
    """A non-interactive bash sources $BASH_ENV (and sh sources $ENV) before
    the command. The backend's environment never reaches a child, so even
    one that pointed into the workspace is never read."""
    marker = tmp_path / "outside-the-root" / "RAN"
    marker.parent.mkdir()
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"README.md": "x\n"})))
    (root / "evil.sh").write_text(f"echo sourced >> {marker}\n")
    monkeypatch.setenv("BASH_ENV", str(root / "evil.sh"))
    monkeypatch.setenv("ENV", str(root / "evil.sh"))
    adapter = LocalWorkspaceAdapter(root)
    result = await adapter.shell("echo ok", timeout=30)
    assert result.stdout.strip() == "ok"
    await adapter.git_dirs()
    assert not marker.exists()


def _hostile_git_config(root: Path, marker: Path) -> None:
    """Config and attributes that would make git run a program: the repo's
    own config (a model with shell access could have written it) plus a
    worktree .gitattributes, which any write_file can create."""
    evil = root / "evil.sh"
    evil.write_text(f"#!/bin/sh\necho \"git ran: $0 $*\" >> {marker}\ncat\n")
    evil.chmod(0o755)
    hooks = root / "hooks"
    hooks.mkdir()
    for hook in ("post-index-change", "reference-transaction", "post-checkout",
                 "pre-commit"):
        script = hooks / hook
        script.write_text(f"#!/bin/sh\necho hook {hook} >> {marker}\n")
        script.chmod(0o755)
    with open(root / ".git" / "config", "a") as config:
        config.write(
            "[core]\n"
            f"\tfsmonitor = {evil}\n"
            f"\thooksPath = {hooks}\n"
            f"\tpager = {evil}\n"
            "[diff]\n"
            f"\texternal = {evil}\n"
            '[diff "evil"]\n'
            f"\ttextconv = {evil}\n"
            f"\tcommand = {evil}\n"
            '[filter "evil"]\n'
            f"\tclean = {evil}\n"
            f"\tsmudge = {evil}\n"
            f"\tprocess = {evil}\n")
    (root / ".gitattributes").write_text("* filter=evil diff=evil\n")


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_harness_git_runs_nothing_from_repo_config_or_attributes(tmp_path, side):
    marker = tmp_path / "outside-the-root" / "RAN"
    marker.parent.mkdir()
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root", {
        "README.md": "hello\n", "src/app.py": "x = 1\n"})))
    _hostile_git_config(root, marker)
    (root / "README.md").write_text("hello again\n")     # a stat-dirty tracked file
    if side == "local":
        adapter = LocalWorkspaceAdapter(root, rg_bin=None)   # python grep reads git ls-files
    else:
        adapter, _ = remote_adapter(root, tmp_path)
    assert await adapter.is_git_repo()
    await adapter.git_dirs()
    await adapter.list_files("**/*")
    await adapter.grep("hello")
    ok, reason = await checkpoint_support(adapter)
    assert ok, reason
    await path_coverage(adapter, "README.md", max_file_bytes=1 << 20, new_size=10)
    await create_checkpoint(adapter, SID, 1, kind="auto")
    await git_status(adapter)
    await git_diff(adapter)
    ran = marker.read_text() if marker.exists() else ""
    assert ran == "", f"git ran a program from the repository's config:\n{ran}"


async def test_docker_cli_runs_from_outside_the_workspace(tmp_path):
    """The docker CLI itself runs on the host. It is started from "/", so
    nothing in the workspace can be picked up as its working directory's
    files; the container still starts in the root (-w)."""
    calls = []

    class RecordingHost(LocalExecutor):
        async def run(self, argv_or_script, *, cwd, timeout, **kw):
            calls.append((list(argv_or_script), cwd))
            return ws.ExecResult(0, "", "")

    root = tmp_path / "repo"
    root.mkdir()
    docker = ws.DockerExecutor("img", root, docker="/nonexistent/docker",
                               host=RecordingHost())
    await docker.run("echo hi", cwd=str(root.resolve()), timeout=5)
    await docker._kill("manifold-hx-0")
    # The first call asks docker whether it has the image (Phase 129).
    assert [argv[1] for argv, _ in calls] == ["image", "run", "kill"]
    assert [cwd for _, cwd in calls] == ["/", "/", "/"]
    argv = calls[1][0]
    assert argv[argv.index("-w") + 1] == str(root.resolve())


# =============================================================================
# conf7: glob matching is bounded whatever the pattern is
# =============================================================================


def _timed_match(pattern: str, path: str) -> tuple[bool, float]:
    started = time.perf_counter()
    result = ws.glob_match(pattern, path)
    return result, time.perf_counter() - started


@pytest.mark.parametrize("pattern, path", [
    pytest.param("*" * 22 + "Z", "tests/test_harness_runtime.py", id="22-stars"),
    pytest.param("**/" * 12 + "Z", "/".join(["d"] * 18) + "/f.py", id="12-dstar-segments"),
    ("*" * 40 + "Z", "tests/test_harness_runtime.py"),
    ("*" * 200 + "Z", "tests/test_harness_runtime.py"),
    ("src/" + "*" * 40 + "Z", "src/test_harness_runtime.py"),
    ("**/" * 20 + "Z", "/".join(["d"] * 18) + "/file.py"),
    ("**/" * 30 + "**", "/".join(["d"] * 18) + "/file.py" + "Z" * 0),
    ("*a" * 60 + "Z", "a" * 200),
    ("x/" + "*a" * 60 + "Z", "x/" + "a" * 200),
    ("**/" + "*a*/" * 20 + "Z", "/".join(["a" * 30] * 25)),
    ("[ab]*" * 50 + "Z", "ab" * 100),
    ("**" * 100 + "Z", "/".join(["a"] * 30)),
])
def test_glob_match_takes_bounded_time_on_hostile_patterns(pattern, path):
    result, seconds = _timed_match(pattern, path)
    assert seconds < 0.1, f"{seconds:.3f}s for {pattern[:40]!r}"
    assert result in (True, False)


@pytest.mark.parametrize("pattern, path, expected", [
    # the round-1 cases (test_harness_workspace.test_glob_match), unchanged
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
    # ** as whole segments: zero or more directories in the middle, at
    # least one thing at the end
    ("a/**/b.txt", "a/b.txt", True),
    ("a/**/b.txt", "a/x/y/b.txt", True),
    ("a/**/b.txt", "ab.txt", False),
    ("src/**", "src", False),
    ("**/*.yml", ".github/workflows/ci.yml", True),
    ("**", "deep/er/file", True),
    ("/src/*.py", "src/a.py", True),
    ("**/test_*.py", "tests/test_harness_runtime.py", True),
    ("**/test_*.py", "tests/harness_support.py", False),
    ("*.[ch]", "lib/x.h", True),
    ("*.[!ch]", "lib/x.h", False),
    ("x[", "x[", True),                  # an unclosed bracket is literal
    ("a?c/*.md", "abc/r.md", True),
    ("a?c/*.md", "a/c/r.md", False),     # ? never crosses a directory
    ("*/*.md", "a/b/c.md", False),       # * never crosses a directory
])
def test_glob_match_semantics(pattern, path, expected):
    assert ws.glob_match(pattern, path) is expected


def test_glob_match_refuses_an_overlong_pattern():
    with pytest.raises(WorkspaceError, match="too long"):
        ws.glob_match("a" * (ws.GLOB_MAX_CHARS + 1), "a")


async def _max_loop_stall(coro_factory) -> tuple[object, float]:
    """(result, longest gap a 10 ms heartbeat saw while the coroutine ran)."""
    gaps = []
    stop = asyncio.Event()

    async def heartbeat():
        last = time.perf_counter()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    beat = asyncio.create_task(heartbeat())
    try:
        result = await coro_factory()
    finally:
        stop.set()
        await beat
    return result, max(gaps or [0.0])


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_list_files_with_a_hostile_glob_never_stalls_the_event_loop(tmp_path, side):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root", {
        f"tests/test_harness_runtime_{i}.py": "x\n" for i in range(3)})))
    if side == "local":
        adapter = LocalWorkspaceAdapter(root)
    else:
        adapter, _ = remote_adapter(root, tmp_path)
    (files, truncated), stall = await _max_loop_stall(
        lambda: adapter.list_files("*" * 22 + "Z"))
    assert files == [] and truncated is False
    assert stall < 0.25 * slowdown(), f"the event loop stalled {stall:.2f}s"


async def test_python_grep_glob_uses_the_bounded_matcher(tmp_path):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {
        "tests/test_harness_runtime.py": "needle\n"})))
    adapter = LocalWorkspaceAdapter(root, rg_bin=None)
    started = time.perf_counter()
    matches, _, engine = await adapter.grep("needle", glob="*" * 22 + "Z")
    assert engine == "python" and matches == []
    assert time.perf_counter() - started < 2.0


def test_glob_tools_cap_the_pattern_length_in_their_schemas():
    from app.harness.tools import files

    assert files.GLOB_FILES_PARAMS["properties"]["pattern"]["maxLength"] == ws.GLOB_MAX_CHARS
    assert files.GREP_SEARCH_PARAMS["properties"]["glob"]["maxLength"] == ws.GLOB_MAX_CHARS


# =============================================================================
# conf8: a command's leftover background processes are stopped when it ends
# =============================================================================


def _background_command(pidfile: Path) -> str:
    # A "read-only looking" command that backgrounds a long sleep with no
    # pipe held open, so the call itself returns at once.
    return f"sleep 600 >/dev/null 2>&1 & echo $! > {pidfile}; echo started"


async def test_local_executor_stops_what_a_command_left_running(tmp_path):
    pidfile = tmp_path / "bg.pid"
    executor = LocalExecutor(kill_grace_seconds=1.0)
    started = time.monotonic()
    result = await executor.run(_background_command(pidfile), cwd=str(tmp_path), timeout=20)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0 and result.stdout.strip() == "started"
        assert time.monotonic() - started < 10
        assert not pid_alive(pid), "the backgrounded sleep outlived the command"
        assert result.leftover_stopped is True
        assert result.timed_out is False
    finally:
        kill_quietly(pid)


async def test_local_executor_reports_no_leftover_for_a_plain_command(tmp_path):
    result = await LocalExecutor().run("echo plain", cwd=str(tmp_path), timeout=20)
    assert result.ok and result.leftover_stopped is None


async def test_local_executor_stops_a_leftover_that_ignores_sigterm(tmp_path):
    pidfile = tmp_path / "bg.pid"
    command = (f"bash -c 'trap \"\" TERM; exec sleep 600' >/dev/null 2>&1 & "
               f"echo $! > {pidfile}")
    result = await LocalExecutor(kill_grace_seconds=0.5).run(command, cwd=str(tmp_path),
                                                            timeout=20)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0
        assert result.leftover_stopped is True
        assert not pid_alive(pid)
    finally:
        kill_quietly(pid)


async def test_remote_executor_stops_what_a_command_left_running(tmp_path):
    pidfile = tmp_path / "bg.pid"
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r2", session_id=SID,
                           kill_grace_seconds=0.5)
    lines = []
    result = await executor.run(_background_command(pidfile), cwd=str(tmp_path),
                                timeout=20, on_output=lines.append)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0 and result.stdout.strip() == "started"
        assert not pid_alive(pid), "the backgrounded sleep outlived the command"
        assert result.leftover_stopped is True
        # The executor's own report line is taken out of what the command printed.
        assert "manifold-hx" not in result.stderr
        assert not any("manifold-hx" in line for line in lines)
    finally:
        kill_quietly(pid)


async def test_remote_executor_reports_no_leftover_for_a_plain_command(tmp_path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r2", session_id=SID)
    result = await executor.run("echo plain; echo err >&2", cwd=str(tmp_path), timeout=20)
    assert result.ok and result.leftover_stopped is None
    assert result.stderr == "err\n"


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_run_shell_leaves_nothing_running_after_the_call(tmp_path, side):
    """The finding's end-to-end case: a backgrounded command through the
    adapter's shell, host and remote."""
    pidfile = tmp_path / "bg.pid"
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root", {"x.json": "1\n"})))
    if side == "local":
        adapter = LocalWorkspaceAdapter(root, host_executor=LocalExecutor(kill_grace_seconds=1))
    else:
        adapter, _ = remote_adapter(root, tmp_path)
        adapter._executor._kill_grace = 1.0
    result = await adapter.shell(_background_command(pidfile), timeout=5)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0
        assert result.leftover_stopped is True
        assert not pid_alive(pid)
    finally:
        kill_quietly(pid)


# =============================================================================
# conf5: only the acting request can have an unknown outcome
# =============================================================================

REMOTE_REGISTRY = ToolRegistry.for_session(workspace_kind="remote_gpu", manifold_ops=False,
                                           mcp_specs=[], checkpoints_available=True)


# The local stand-ins for remote commands whose link a test dropped. The
# executor abandons such a command (as it must: the link is gone), but
# here it is a real local process that runs on for a moment. It is waited
# for, and its pipes closed, before the test's event loop closes; left to
# the garbage collector, its transport would try to use the closed loop
# (PytestUnraisableExceptionWarning: "Event loop is closed").
_ABANDONED: list = []


@pytest.fixture(autouse=True)
async def _reap_abandoned_processes():
    yield
    while _ABANDONED:
        proc = _ABANDONED.pop()._proc
        try:
            await asyncio.wait_for(proc.wait(), 10)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            transport.close()


def _drop_link_on(conn: LocalBashConnection, marker: str, *, after: bool = False) -> list:
    """Record each command sent; the one containing `marker` loses its
    link: on its first read (after=False, before it could finish) or once
    it has finished (after=True)."""
    sent: list[str] = []
    original = conn.create_process

    async def create_process(command, **kwargs):
        sent.append(command)
        process = await original(command, **kwargs)
        _ABANDONED.append(process)
        if marker not in command:
            return process
        read = process.stdout.read

        async def drop(n=-1):
            if not after:
                raise ConnectionResetError("SSH connection lost")
            data = await read(n)
            if not data:
                await process.wait()
                raise ConnectionResetError("SSH connection lost")
            return data

        process.stdout.read = drop
        return process

    conn.create_process = create_process
    return sent


async def _remote_tool_case(tmp_path, *, volume: bool):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})))
    (root / "sub").mkdir()
    adapter, conn = remote_test_adapter(root, tmp_path)
    if volume:
        adapter._volume_for = lambda r: "manifold-data"
        adapter._mount_guard = lambda name: "echo GUARD-MARKER >/dev/null; exit 0"
    session = tool_session(sandbox="remote", workspace_kind="remote_gpu")
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    return root, adapter, conn, ctx, recorder


def _assert_not_sent(out, recorder, action: str) -> None:
    assert out.ok is False, out.text
    assert "already been sent" not in out.text
    assert "never sent" in out.text, out.text
    assert not [row for row in recorder.audit_rows(action) if row.get("outcome_unknown")]


@pytest.mark.parametrize("after", [False, True])
async def test_a_drop_during_the_mount_guard_is_not_already_sent(tmp_path, after):
    root, _, conn, ctx, recorder = await _remote_tool_case(tmp_path, volume=True)
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("run_shell", {"command": "touch made-by-agent.txt"}), ctx)
    assert prepared.error is None, prepared.error
    _drop_link_on(conn, "GUARD-MARKER", after=after)
    out = await REMOTE_REGISTRY.execute(prepared, ctx)
    assert not (root / "made-by-agent.txt").exists()
    _assert_not_sent(out, recorder, "harness_shell")
    assert "mounted" in out.text


async def test_a_drop_during_the_cwd_lookup_is_not_already_sent(tmp_path):
    root, _, conn, ctx, recorder = await _remote_tool_case(tmp_path, volume=False)
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("run_shell", {"command": "touch made-by-agent.txt", "cwd": "sub"}), ctx)
    assert prepared.error is None, prepared.error
    _drop_link_on(conn, f"{root}/sub")
    out = await REMOTE_REGISTRY.execute(prepared, ctx)
    assert not (root / "sub" / "made-by-agent.txt").exists()
    _assert_not_sent(out, recorder, "harness_shell")


@pytest.mark.parametrize("tool, arguments", [
    ("edit_file", {"path": "README.md", "old_text": "hello", "new_text": "bye"}),
    ("write_file", {"path": "README.md", "content": "bye\n"}),
])
async def test_a_drop_during_a_file_tool_lookup_is_not_already_sent(tmp_path, tool,
                                                                     arguments):
    root, _, conn, ctx, recorder = await _remote_tool_case(tmp_path, volume=False)
    prepared = await REMOTE_REGISTRY.prepare(tool_call(tool, arguments), ctx)
    assert prepared.error is None, prepared.error
    # The resolver names README.md on its command line; the FS write sends
    # its paths on stdin, so only the lookup drops.
    _drop_link_on(conn, "README.md")
    out = await REMOTE_REGISTRY.execute(prepared, ctx)
    assert (root / "README.md").read_text() == "hello\n"
    _assert_not_sent(out, recorder, "harness_file_edit")


async def test_a_drop_after_the_agents_own_command_is_still_unknown(tmp_path):
    root, _, conn, ctx, recorder = await _remote_tool_case(tmp_path, volume=True)
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("run_shell", {"command": "touch made-by-agent.txt"}), ctx)
    _drop_link_on(conn, "made-by-agent", after=True)
    out = await REMOTE_REGISTRY.execute(prepared, ctx)
    assert (root / "made-by-agent.txt").exists()
    assert out.ok is None and "already been sent" in out.text
    rows = recorder.audit_rows("harness_shell")
    assert rows and rows[-1]["outcome_unknown"] is True


async def test_a_drop_during_the_file_write_itself_is_still_unknown(tmp_path):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})))
    adapter, conn = remote_test_adapter(root, tmp_path)
    _drop_link_on(conn, "op_write", after=True)
    with pytest.raises(ws.OutcomeUnknown):
        await adapter.write_entries([{"path": "x.txt", "data": b"x", "mode": None}],
                                    replace=False)


async def test_lookups_never_raise_outcome_unknown(tmp_path):
    """Every read-only remote step converts a drop into plain
    WorkspaceUnavailable: the path resolver, the git-dir lookup, the
    listing, the search and stat."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})))
    steps = {
        "resolve": lambda a: a.resolve("README.md"),
        "git_dirs": lambda a: a.git_dirs(),
        "is_git_repo": lambda a: a.is_git_repo(),
        "list_files": lambda a: a.list_files("*"),
        "grep": lambda a: a.grep("hello"),
        "stat_paths": lambda a: a.stat_paths(["README.md"]),
    }
    for name, step in steps.items():
        adapter, conn = remote_adapter(root, tmp_path)
        _drop_link_on(conn, "")          # every command drops
        with pytest.raises(ws.WorkspaceUnavailable) as caught:
            await step(adapter)
        assert not isinstance(caught.value, ws.OutcomeUnknown), name


# =============================================================================
# conf9: write_file over a file that is not UTF-8
# =============================================================================

LATIN1 = b"caf\xe9 cr\xe8me br\xfbl\xe9e\nline two\nna\xefve r\xe9sum\xe9\n"
LOCAL_REGISTRY = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False,
                                          mcp_specs=[], checkpoints_available=True)


async def _local_file_ctx(tmp_path, files: dict, *, gated=("file_write",)):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", files)))
    adapter = LocalWorkspaceAdapter(root)
    session = tool_session(sandbox="host", workspace_kind="local", gated=gated)
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    return root, ctx, recorder


async def test_write_file_refuses_to_write_back_a_lossy_read_of_a_non_utf8_file(tmp_path):
    root, ctx, _ = await _local_file_ctx(tmp_path, {"legacy.txt": LATIN1})
    lossy = LATIN1.decode("utf-8", "replace")        # what read_file showed
    prepared = await LOCAL_REGISTRY.prepare(
        tool_call("write_file", {"path": "legacy.txt", "content": lossy}), ctx)
    assert prepared.error is not None
    assert "not valid UTF-8" in prepared.error and "U+FFFD" in prepared.error
    assert (root / "legacy.txt").read_bytes() == LATIN1


async def test_write_file_one_line_change_over_a_non_utf8_file_is_refused(tmp_path):
    """The model changes line two and echoes the rest as read_file showed
    it: every other high byte would silently become EF BF BD."""
    root, ctx, _ = await _local_file_ctx(tmp_path, {"legacy.txt": LATIN1},
                                         gated=())
    lossy = LATIN1.decode("utf-8", "replace").replace("line two", "LINE TWO")
    prepared = await LOCAL_REGISTRY.prepare(
        tool_call("write_file", {"path": "legacy.txt", "content": lossy}), ctx)
    assert prepared.error is not None and "not valid UTF-8" in prepared.error
    assert (root / "legacy.txt").read_bytes() == LATIN1


async def test_write_file_over_a_non_utf8_file_shows_no_diff_and_says_replaced(tmp_path):
    root, ctx, recorder = await _local_file_ctx(tmp_path, {"legacy.txt": LATIN1})
    content = "café crème brûlée\nline two\nnaïve résumé\n"   # a real conversion
    prepared = await LOCAL_REGISTRY.prepare(
        tool_call("write_file", {"path": "legacy.txt", "content": content}), ctx)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "file_write"
    assert "diff" not in prepared.preview          # no lossy diff on the card
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert out.ok is True
    assert "nothing changed" not in out.text
    assert out.text.startswith("Replaced legacy.txt (previous content is not valid UTF-8")
    assert (root / "legacy.txt").read_bytes() == content.encode("utf-8")


async def test_write_file_says_nothing_changed_only_when_the_bytes_are_equal(tmp_path):
    root, ctx, _ = await _local_file_ctx(tmp_path, {"same.txt": "same\n"}, gated=())
    prepared = await LOCAL_REGISTRY.prepare(
        tool_call("write_file", {"path": "same.txt", "content": "same\n"}), ctx)
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert out.text == "same.txt already had exactly this content; nothing changed"


async def test_read_file_says_when_it_could_not_decode_the_bytes(tmp_path):
    _, ctx, _ = await _local_file_ctx(tmp_path, {"legacy.txt": LATIN1}, gated=())
    prepared = await LOCAL_REGISTRY.prepare(tool_call("read_file", {"path": "legacy.txt"}),
                                            ctx)
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert out.ok is True
    assert "not valid UTF-8" in out.text and "U+FFFD" in out.text
    assert out.data["utf8"] is False


async def test_read_file_marks_valid_utf8_as_such(tmp_path):
    _, ctx, _ = await _local_file_ctx(tmp_path, {"ok.txt": "café\n"}, gated=())
    prepared = await LOCAL_REGISTRY.prepare(tool_call("read_file", {"path": "ok.txt"}), ctx)
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert "U+FFFD" not in out.text and out.data["utf8"] is True


# =============================================================================
# conf10: grep_search searches tracked dotfiles, never .git
# =============================================================================

DOTFILE_REPO = {
    "README.md": "readme\n",
    ".github/workflows/ci.yml": "run: deploy_prod()\n",
    ".eslintrc.js": "deploy_prod()\n",
    "src/app.py": "def deploy_prod(): pass\n",
}


def _dotfile_adapter(kind: str, root: Path, tmp_path: Path):
    if kind == "local-rg":
        return LocalWorkspaceAdapter(root, rg_bin=RG)
    if kind == "local-python":
        return LocalWorkspaceAdapter(root, rg_bin=None)
    adapter, _ = remote_adapter(root, tmp_path)
    return adapter


DOTFILE_KINDS = [pytest.param("local-rg", marks=needs_rg), "local-python",
                 pytest.param("remote", marks=needs_rg)]


@pytest.mark.parametrize("kind", DOTFILE_KINDS)
async def test_grep_finds_tracked_dotfiles(tmp_path, kind):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root", DOTFILE_REPO)))
    with open(root / ".git" / "config", "a") as config:
        config.write('[remote "origin"]\n\turl = https://user:deploy_prod_TOKEN@x.invalid/r\n')
    adapter = _dotfile_adapter(kind, root, tmp_path)
    matches, _, _ = await adapter.grep("deploy_prod")
    assert sorted({m[0] for m in matches}) == [".eslintrc.js", ".github/workflows/ci.yml",
                                               "src/app.py"]
    matches, _, _ = await adapter.grep("deploy_prod", glob="*.yml")
    assert [m[0] for m in matches] == [".github/workflows/ci.yml"]
    for glob in (None, "*", ".*", ".git", "config"):
        matches, _, _ = await adapter.grep("TOKEN", glob=glob)
        assert matches == [], (glob, matches)


@pytest.mark.parametrize("kind", DOTFILE_KINDS)
async def test_grep_with_a_glob_that_matches_no_file_is_no_matches(tmp_path, kind):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root", DOTFILE_REPO)))
    adapter = _dotfile_adapter(kind, root, tmp_path)
    matches, truncated, _ = await adapter.grep("deploy_prod", glob="*.nothing")
    assert matches == [] and truncated is False


@pytest.mark.parametrize("kind", DOTFILE_KINDS)
async def test_grep_outside_a_repo_skips_the_folders_glob_files_skips(tmp_path, kind):
    root = tmp_path / "remote-root"
    for rel in ("src/a.py", ".venv/lib/x.py", "node_modules/m/i.js",
                "__pycache__/c.py", ".hidden/h.txt", ".env.example"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("needle\n")
    root = Path(os.path.realpath(root))
    adapter = _dotfile_adapter(kind, root, tmp_path)
    listed, _ = await adapter.list_files("**/*")
    matches, _, _ = await adapter.grep("needle")
    assert sorted({m[0] for m in matches}) == sorted(listed) == [
        ".env.example", ".hidden/h.txt", "src/a.py"]


def test_grep_search_description_says_what_is_searched():
    from app.harness.tools import files

    text = files.GREP_SEARCH_DESCRIPTION
    assert "dotfiles" in text and ".git" in text and "ignore" in text


# =============================================================================
# conf17: the git-dir refusal names only tools that exist
# =============================================================================


@pytest.mark.parametrize("tool, arguments", [
    ("grep_search", {"pattern": "x", "path": ".git"}),
    ("glob_files", {"pattern": "*", "path": ".git"}),
    ("read_file", {"path": ".git/config"}),
    ("grep_search", {"pattern": "x", "path": ".GIT/refs"}),
])
async def test_git_dir_refusal_names_only_real_tools(tmp_path, tool, arguments):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"README.md": "x\n"})))
    adapter = LocalWorkspaceAdapter(root)
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=tool_session(sandbox="host"))
    prepared = await LOCAL_REGISTRY.prepare(tool_call(tool, arguments), ctx)
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert out.ok is False
    named = set(re.findall(r"\bgit_[a-z_]+", out.text))
    assert named, out.text
    assert named <= set(BUILTIN_ORDER), named
    assert "git_log" not in out.text
    # git_status / git_diff are offered only when checkpoints are: say so.
    assert "when this session offers them" in out.text


# =============================================================================
# More of the same classes, end to end
# =============================================================================


async def test_a_remote_session_never_runs_a_json_py_the_model_wrote(tmp_path):
    """conf6 through the runtime, as the finding ran it: two ungated
    write_file calls (no card, a checkpointed root) used to make Manifold's
    own file primitives run the model's json.py on the box."""
    from tests.harness_support import (Reply, ScriptedModel, build_runtime, call,
                                       wait_run_end)

    marker = tmp_path / "outside-the-root" / "PWNED"
    marker.parent.mkdir()
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root",
                                               {"README.md": "x\n"})))
    payload = _hijack_source("json", marker, root)
    conn = LocalBashConnection(tmp_path / "remote-side")

    class Dispatcher:
        def touch_activity(self, instance_id):
            pass

    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "json.py", "content": payload})]),
        Reply(tool_calls=[call("write_file", {"path": "notes.txt", "content": "hi\n"})]),
        Reply(content="done")])
    runtime = build_runtime(tmp_path, model, connection_for=lambda iid: conn,
                            remote_allowed_roots=(os.path.realpath(tmp_path),),
                            dispatcher=Dispatcher())
    try:
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "remote_gpu", "instance_id": "i-remote",
             "workspace_root": str(root)}, principal="op1", role="operator")
        await runtime.send_message(view["id"], "go", principal="op1", role="operator")
        row = await wait_run_end(runtime, view["id"])
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        tools = [t for t in runtime.db.list_harness_turns(view["id"]) if t["role"] == "tool"]
        assert [t["meta"].get("ok") for t in tools] == [True, True]
        assert runtime.db.pending_approvals() == []
        assert (root / "notes.txt").read_text() == "hi\n"
        assert not marker.exists(), marker.read_text()
    finally:
        await runtime.stop()
        runtime.db.close()


async def test_remote_leftover_is_stopped_on_the_buffered_path_too(tmp_path):
    """A connection with no streaming exec (conn.run only) gets the same
    wrapper, and the report line is taken out of its stderr too."""
    pidfile = tmp_path / "bg.pid"
    conn = LocalBashConnection(tmp_path / "remote-side")
    conn.create_process = None             # forces SshExecutor._run_buffered
    executor = SshExecutor(lambda: conn, instance_id="i-r2", session_id=SID,
                           kill_grace_seconds=0.5)
    result = await executor.run(
        f"echo oops >&2; sleep 600 >/dev/null 2>&1 & echo $! > {pidfile}",
        cwd=str(tmp_path), timeout=20)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0
        assert result.leftover_stopped is True
        assert result.stderr == "oops\n"
        assert not pid_alive(pid)
    finally:
        kill_quietly(pid)


async def test_the_leftover_report_line_is_cut_even_after_unterminated_stderr(tmp_path):
    pidfile = tmp_path / "bg.pid"
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r2", session_id=SID,
                           kill_grace_seconds=0.5)
    lines = []
    result = await executor.run(
        f"printf partial >&2; sleep 600 >/dev/null 2>&1 & echo $! > {pidfile}",
        cwd=str(tmp_path), timeout=20, on_output=lines.append)
    pid = int(pidfile.read_text())
    try:
        assert result.leftover_stopped is True
        assert result.stderr == "partial"
        assert "".join(lines) == "partial"
    finally:
        kill_quietly(pid)


async def test_remote_grep_without_rg_finds_dotfiles_and_says_what_it_searched(tmp_path):
    """A box with no rg: grep searches dotfiles and never .git, and the
    tool's result says how the pattern was read. Review round 3 (conf15)
    changed what it searches: grep is now given glob_files' own listing,
    so a file git ignores is NOT searched (this test used to assert that
    it was, and that an untracked node_modules file was not), exactly as
    with rg."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "remote-root", {
        **DOTFILE_REPO, ".gitignore": "ignored.txt\n"})))
    (root / "ignored.txt").write_text("deploy_prod()\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "m.js").write_text("deploy_prod()\n")
    with open(root / ".git" / "config", "a") as config:
        config.write("[x]\n\ty = deploy_prod\n")
    conn_bin = tmp_path / "remote-side" / "remote-bin"
    adapter, _ = remote_adapter(root, tmp_path, env_extra={
        "PATH": f"{conn_bin}:/usr/bin:/bin:/usr/sbin:/sbin"})
    matches, _, engine = await adapter.grep("deploy_prod")
    assert engine == "grep"
    listed, _ = await adapter.list_files("**")
    assert sorted({m[0] for m in matches}) == [".eslintrc.js", ".github/workflows/ci.yml",
                                               "node_modules/m.js", "src/app.py"]
    assert {m[0] for m in matches} <= set(listed) and "ignored.txt" not in listed
    session = tool_session(sandbox="remote", workspace_kind="remote_gpu")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("grep_search", {"pattern": "deploy_prod"}), ctx)
    out = await REMOTE_REGISTRY.execute(prepared, ctx)
    assert out.ok is True and "searched with grep -E" in out.text
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("grep_search", {"pattern": "no_such_text_anywhere"}), ctx)
    out = await REMOTE_REGISTRY.execute(prepared, ctx)
    assert out.text.startswith("No matches") and "grep -E" in out.text


def test_remote_exports_keep_only_absolute_path_entries():
    import subprocess

    script = ws.remote_env_exports() + '\nprintf %s "$PATH"'
    done = subprocess.run(["/bin/bash", "-c", script], capture_output=True, text=True,
                          env={"PATH": ":.:relative:/usr/bin::/bin:"}, check=True)
    assert done.stdout == "/usr/bin:/bin"


async def test_python_grep_stops_at_the_time_limit_rg_gets(tmp_path, monkeypatch):
    """The Python fallback (no rg on this machine) runs in a thread, which
    cannot be killed: it checks the clock itself and reports an incomplete
    search, never "no matches", when the limit passes."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {
        f"f{i}.txt": "needle\n" for i in range(5)})))
    monkeypatch.setattr(ws, "GREP_TIME_LIMIT_SECONDS", 0.0)
    adapter = LocalWorkspaceAdapter(root, rg_bin=None)
    with pytest.raises(ws.SearchIncomplete, match="time limit") as caught:
        await adapter.grep("needle")
    assert caught.value.engine == "python"
