"""Phase 119 review round 3: the workspace fixes.

- conf0:  every command a model runs gets a pinned UTF-8 (or C) locale, never
          the backend's LANG/LC_ALL, so bash splits words the way the
          classifier read them (a GBK locale made `丁\\;` swallow the backslash);
- conf3:  the docker sandbox mounts EVERY git directory under the root
          read-only (nested repositories, a gitfile's in-root target);
- conf4:  edit_file / write_file that fail after the file was touched
          report ok=None and are audited, never ok=False;
- conf5:  a plain `cmd &` on the host returns when the command ends, and
          what it left in its group is stopped, never "timed out";
- conf6:  the remote leftover report is accepted only as the wrapper's exact
          last line, keyed by a nonce the command cannot read;
- conf11: a write the step's checkpoint cannot restore asks first, however
          the ignore rules changed earlier in the same reply;
- conf15: grep_search searches exactly the files glob_files lists, and its
          glob is relative to `path` as glob_files' is;
- conf18: write_file refuses U+FFFD over a non-UTF-8 file larger than 4 MB
          too, as read_file's notice promises;
- conf19: a process that leaves the command's group and still holds its
          output is reported, and the call does not wait for it.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import asyncio
import errno
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app.harness import workspace as ws
from app.harness.tools import ToolRegistry
from app.harness.workspace import (
    LocalExecutor,
    LocalWorkspaceAdapter,
    RemoteGpuWorkspaceAdapter,
    SshExecutor,
)
from tests.harness_support import (
    LocalBashConnection,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
)

SID = "hs_r3ws"
RG = shutil.which("rg") or next(
    (p for p in ("/opt/homebrew/bin/rg", "/usr/local/bin/rg") if os.path.exists(p)), None)
needs_rg = pytest.mark.skipif(RG is None, reason="ripgrep is not installed")

LOCAL_REGISTRY = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False,
                                          mcp_specs=[], checkpoints_available=True)
REMOTE_REGISTRY = ToolRegistry.for_session(workspace_kind="remote_gpu", manifold_ops=False,
                                           mcp_specs=[], checkpoints_available=True)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                           capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def kill_quietly(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


async def _local_ctx(tmp_path, files: dict, *, gated=(), session_id=SID):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", files)))
    adapter = LocalWorkspaceAdapter(root)
    session = tool_session(session_id=session_id, sandbox="host",
                           workspace_kind="local", gated=gated)
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    return root, ctx, recorder


def _remote(root: Path, tmp_path: Path, conn_class=LocalBashConnection):
    conn = conn_class(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r3", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-r3", os.path.realpath(root), executor,
                                        allowed_roots=(os.path.realpath(tmp_path),))
    return adapter, conn


async def _remote_ctx(tmp_path, files: dict, *, gated=(), conn_class=LocalBashConnection):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", files)))
    adapter, conn = _remote(root, tmp_path, conn_class)
    session = tool_session(session_id=SID, sandbox="remote",
                           workspace_kind="remote_gpu", gated=gated)
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    return root, ctx, recorder, conn


async def _run(registry, ctx, name, args, *, step=1, call_id="call_1"):
    prepared = await registry.prepare(tool_call(name, args, step_index=step,
                                                call_id=call_id), ctx)
    if prepared.error is not None:
        return prepared, None
    return prepared, await registry.execute(prepared, ctx)


# =============================================================================
# conf18: the U+FFFD refusal holds for a non-UTF-8 file over 4 MB too
# =============================================================================

LATIN1_LINE = b"caf\xe9 au lait\n"


@pytest.mark.parametrize("extra", [0, 1, 600_000])
async def test_lossy_write_back_is_refused_whatever_the_file_size(tmp_path, extra):
    """read_file shows the notice for the first 4 MB of a bigger file; the
    write it promises to refuse must be refused there too."""
    from app.harness.tools.files import EDIT_MAX_BYTES, NOT_UTF8_NOTICE

    body = LATIN1_LINE * (EDIT_MAX_BYTES // len(LATIN1_LINE) + 1)
    body = body[:EDIT_MAX_BYTES + extra]
    root, ctx, _ = await _local_ctx(tmp_path, {"README.md": "hi\n"})
    (root / "big.txt").write_bytes(body)
    _, read = await _run(LOCAL_REGISTRY, ctx, "read_file", {"path": "big.txt",
                                                             "end_line": 3})
    assert read.ok is True and NOT_UTF8_NOTICE in read.text
    lossy = "caf� au lait\n" * 10
    prepared, out = await _run(LOCAL_REGISTRY, ctx, "write_file",
                               {"path": "big.txt", "content": lossy})
    assert out is None, out and out.text
    assert "not valid UTF-8" in prepared.error and "U+FFFD" in prepared.error
    assert (root / "big.txt").read_bytes() == body


async def test_a_big_utf8_file_is_not_refused_for_a_cut_character(tmp_path):
    """The 4 MB read can end inside a multi-byte character: that is the
    cap's doing, not a decode failure, so nothing is refused for it."""
    from app.harness.tools.files import EDIT_MAX_BYTES

    line = "é" * 1000 + "\n"                      # 2001 bytes, cut mid-é somewhere
    body = (line * (EDIT_MAX_BYTES // len(line.encode()) + 2)).encode()
    assert len(body) > EDIT_MAX_BYTES
    root, ctx, _ = await _local_ctx(tmp_path, {"README.md": "hi\n"})
    (root / "big.txt").write_bytes(body)
    prepared, out = await _run(LOCAL_REGISTRY, ctx, "write_file",
                               {"path": "big.txt", "content": "fresh � text\n"})
    assert prepared.error is None, prepared.error
    assert out.ok is True


# =============================================================================
# conf4: a write that failed after touching the file is "unknown", and audited
# =============================================================================


class _FailingOs:
    """`os` for the in-process file program, whose write() fails with ENOSPC
    once `allowed` bytes went through: a disk that fills up mid-write."""

    def __init__(self, allowed: int):
        self._allowed = allowed

    def __getattr__(self, name):
        return getattr(os, name)

    def write(self, fd, data):
        if self._allowed <= 0:
            raise OSError(errno.ENOSPC, "No space left on device")
        part = bytes(data[:self._allowed])
        written = os.write(fd, part)
        self._allowed -= written
        return written


ORIGINAL_NOTES = "".join(f"original line {n}\n" for n in range(600))


@pytest.mark.parametrize("tool", ["edit_file", "write_file"])
async def test_local_write_that_fails_part_way_is_unknown_and_audited(tmp_path, monkeypatch,
                                                                      tool):
    root, ctx, recorder = await _local_ctx(tmp_path, {"notes.txt": ORIGINAL_NOTES})
    args = ({"path": "notes.txt", "old_text": "original line 5\n", "new_text": "EDITED\n"}
            if tool == "edit_file" else {"path": "notes.txt", "content": "x" * 9000})
    prepared = await LOCAL_REGISTRY.prepare(tool_call(tool, args), ctx)
    assert prepared.error is None, prepared.error
    monkeypatch.setitem(ws._LOCAL_FS_OPS, "os", _FailingOs(4096))
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert (root / "notes.txt").stat().st_size == 4096      # truncated, then cut off
    assert out.ok is None, out.text
    assert out.data.get("outcome_unknown") is True
    assert "No space left on device" in out.text
    assert "may" in out.text and "notes.txt" in out.text
    rows = recorder.audit_rows("harness_file_edit")
    assert len(rows) == 1 and rows[0]["ok"] is None and rows[0]["outcome_unknown"] is True


async def test_local_write_that_fails_before_touching_the_file_is_plain_failure(
        tmp_path, monkeypatch):
    """changed False (nothing touched the target) stays ok=False, unaudited."""
    root, ctx, recorder = await _local_ctx(tmp_path, {"README.md": "hi\n"})
    prepared = await LOCAL_REGISTRY.prepare(
        tool_call("write_file", {"path": "sub/new.txt", "content": "x\n"}), ctx)
    assert prepared.error is None, prepared.error

    class NoMkdir(_FailingOs):
        def mkdir(self, *a, **k):
            raise OSError(errno.EACCES, "Permission denied")

    monkeypatch.setitem(ws._LOCAL_FS_OPS, "os", NoMkdir(10**9))
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert out.ok is False, out.text
    assert "Permission denied" in out.text
    assert recorder.audit_rows("harness_file_edit") == []
    assert not (root / "sub").exists()


class _FileSizeLimitedConnection(LocalBashConnection):
    """A 'box' whose commands run under `ulimit -f 4` (4 KiB): the kernel
    itself fails a file write that crosses it (EFBIG), as a full disk does."""

    async def create_process(self, command, **kwargs):
        return await super().create_process("ulimit -f 4\n" + command, **kwargs)


@pytest.mark.parametrize("tool", ["edit_file", "write_file"])
async def test_remote_write_that_fails_part_way_is_unknown_and_audited(tmp_path, tool):
    root, ctx, recorder, _ = await _remote_ctx(
        tmp_path, {"notes.txt": ORIGINAL_NOTES}, conn_class=_FileSizeLimitedConnection)
    args = ({"path": "notes.txt", "old_text": "original line 5\n", "new_text": "EDITED\n"}
            if tool == "edit_file" else {"path": "notes.txt", "content": "x" * 9000})
    prepared, out = await _run(REMOTE_REGISTRY, ctx, tool, args)
    assert prepared.error is None, prepared.error
    assert (root / "notes.txt").stat().st_size == 4096
    assert out.ok is None, out.text
    assert "File too large" in out.text
    rows = recorder.audit_rows("harness_file_edit")
    assert len(rows) == 1 and rows[0]["ok"] is None


async def test_remote_file_program_that_dies_mid_write_is_unknown(tmp_path):
    """The program itself dies (killed, out of memory) during a write: no
    result came back, so the file may have changed."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})))
    adapter, conn = _remote(root, tmp_path)
    # A python3 on the 'box' that exits 137 without answering.
    (conn.bin / "python3").write_text("#!/bin/sh\ncat >/dev/null\nexit 137\n")
    with pytest.raises(ws.WorkspaceError) as caught:
        await adapter.write_entries([{"path": "a.txt", "data": b"b\n", "mode": None}],
                                    replace=False)
    assert getattr(caught.value, "outcome_unknown", False) is True
    # A look-only op that dies is a plain failure: nothing can have changed.
    with pytest.raises(ws.WorkspaceError) as looked:
        await adapter.stat_paths(["a.txt"])
    assert getattr(looked.value, "outcome_unknown", False) is False


# =============================================================================
# conf0: the backend's locale never reaches a model's command
# =============================================================================

DING = "丁"          # UTF-8 E4 B8 81; in GBK, 0x81 pairs with a following "\"


def _available_locales() -> set[str]:
    try:
        out = subprocess.run(["locale", "-a"], capture_output=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return set(out.decode("utf-8", "replace").split())


LEGACY = [name for name in ("zh_CN.GBK", "zh_TW.Big5", "ja_JP.SJIS", "zh_CN.GB18030")
          if name in _available_locales()]
needs_legacy = pytest.mark.skipif(not LEGACY, reason="no legacy CJK locale installed")
# What the classifier saw: echo with ONE argument, `丁;`, then `touch` as
# part of the same literal text. Run under the legacy locale, bash would
# instead see `echo 丁\` and run `touch` as a second command.
HIDDEN = f"echo {DING}\\; touch MARKER"


def test_scrubbed_env_never_passes_the_backend_locale_through():
    env = ws.scrubbed_env({"PATH": "/usr/bin:/bin", "LANG": "zh_CN.GBK",
                           "LC_ALL": "zh_CN.GBK", "LC_CTYPE": "ja_JP.SJIS"})
    assert env["LC_ALL"] == ws.host_locale() and env["LANG"] == ws.host_locale()
    assert "LC_CTYPE" not in env
    assert ws.host_locale() in (*ws.UTF8_LOCALE_CANDIDATES, "C")


@needs_legacy
@pytest.mark.parametrize("legacy", LEGACY)
async def test_host_command_is_split_as_the_classifier_read_it(tmp_path, monkeypatch,
                                                               legacy):
    monkeypatch.setenv("LANG", legacy)
    monkeypatch.setenv("LC_ALL", legacy)
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})))
    adapter = LocalWorkspaceAdapter(root)
    result = await adapter.shell(HIDDEN, timeout=20)
    assert not (root / "MARKER").exists(), f"touch ran under {legacy}"
    assert result.stdout == f"{DING}; touch MARKER\n"


class _LegacyLocaleBox(LocalBashConnection):
    """A 'box' whose login environment AND login profile use a legacy CJK
    locale: what a box set up for Chinese users could look like."""

    legacy = "zh_CN.GBK"

    def env(self):
        values = super().env()
        values.update({"LANG": self.legacy, "LC_ALL": self.legacy})
        return values


@needs_legacy
async def test_remote_command_is_split_as_the_classifier_read_it(tmp_path):
    _LegacyLocaleBox.legacy = LEGACY[0]
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})))
    adapter, conn = _remote(root, tmp_path, _LegacyLocaleBox)
    # The login profile sets the legacy locale again after the exports.
    (conn.home / ".bash_profile").write_text(f"export LC_ALL={LEGACY[0]}\n")
    result = await adapter.shell(HIDDEN, timeout=20)
    assert not (root / "MARKER").exists(), "touch ran on the box"
    assert result.stdout == f"{DING}; touch MARKER\n", result.stderr
    # Manifold's own argv commands (git plumbing) get the pinned locale too.
    probe = await adapter._exec(["sh", "-c", "printf %s \"$LC_ALL\""], acting=False)
    assert probe.stdout in (*ws.UTF8_LOCALE_CANDIDATES, "C")


@needs_legacy
def test_docker_script_pins_the_locale_before_the_command_is_parsed(tmp_path):
    """The container's login shell gets the same pin on a line of its own.
    Docker is not run: the exact script it would run goes to local bash
    started in the legacy locale (the image's profile could set one)."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})))
    argv = ws.DockerExecutor("img", str(root)).container_argv(
        HIDDEN, cwd=str(root), timeout=30, name="manifold-hx-test")
    script = argv[-1]
    assert argv[-3:-1] == ["bash", "-lc"]
    env = {"PATH": "/usr/bin:/bin", "LANG": LEGACY[0], "LC_ALL": LEGACY[0]}
    done = subprocess.run(["/bin/bash", "-c", script], cwd=root, env=env,
                          capture_output=True, timeout=20)
    assert not (root / "MARKER").exists()
    assert done.stdout.decode() == f"{DING}; touch MARKER\n"
    # Without the pin the same bash runs the hidden command (the control).
    subprocess.run(["/bin/bash", "-c", HIDDEN], cwd=root, env=env, timeout=20)
    assert (root / "MARKER").exists()


async def test_command_error_lines_still_name_the_missing_program(tmp_path):
    """The pin is one line before the script; bash's own messages for the
    script (`line 2: nosuchprog: command not found`) still parse."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})))
    adapter, _ = _remote(root, tmp_path)
    result = await adapter.shell("nosuchprog-xyz --version", timeout=20)
    assert result.exit_code == 127
    assert ws.docker_missing_command_text("img", result.stderr).startswith(
        "Error: 'nosuchprog-xyz' is not available")


# =============================================================================
# conf5: a plain `cmd &` returns when the command ends; conf19: an escaped
# process that holds the output is reported, not waited for
# =============================================================================


def _plain_background(pidfile: Path) -> str:
    # NO redirect: the background job inherits stdout and stderr.
    return f"sleep 600 & echo $! > {pidfile}; echo started"


async def test_host_plain_background_job_returns_at_once_and_is_stopped(tmp_path):
    pidfile = tmp_path / "bg.pid"
    executor = LocalExecutor(kill_grace_seconds=0.5)
    started = time.monotonic()
    result = await executor.run(_plain_background(pidfile), cwd=str(tmp_path), timeout=15)
    elapsed = time.monotonic() - started
    pid = int(pidfile.read_text())
    try:
        assert elapsed < 6, f"took {elapsed:.1f}s: the call waited on the pipe"
        assert result.timed_out is False and result.exit_code == 0
        assert result.stdout == "started\n"
        assert result.leftover_stopped is True
        assert result.escaped is None
        assert not pid_alive(pid)
    finally:
        kill_quietly(pid)


async def test_host_output_of_the_command_is_read_to_the_end(tmp_path):
    """Waiting on the process, not the pipes, must not cut output: a
    command that writes a lot just before it exits keeps all of it."""
    command = "head -c 3000000 /dev/zero | tr '\\0' x; echo; echo tail-line >&2"
    result = await LocalExecutor().run(command, cwd=str(tmp_path), timeout=30)
    assert result.ok
    assert len(result.stdout_bytes) == 3_000_001
    assert result.stderr == "tail-line\n"


async def test_host_command_that_closes_its_pipes_still_waits_for_its_exit(tmp_path):
    result = await LocalExecutor().run("exec >&- 2>&-; sleep 1; exit 3",
                                       cwd=str(tmp_path), timeout=10)
    assert result.exit_code == 3 and result.timed_out is False


async def test_host_command_that_really_runs_past_the_clock_still_times_out(tmp_path):
    result = await LocalExecutor(kill_grace_seconds=0.5).run(
        "echo before; sleep 30", cwd=str(tmp_path), timeout=1)
    assert result.timed_out is True and result.stop_confirmed is True
    assert result.stdout == "before\n"


@pytest.mark.parametrize("tool", ["run_shell", "verify_workspace"])
async def test_host_tools_report_a_plain_background_job_truthfully(tmp_path, tool):
    """The finding's tool-level case: exit 0, not timed out, the leftover
    stopped, and verify_workspace says PASSED, as on a GPU box."""
    pidfile = tmp_path / "bg.pid"
    root, ctx, _ = await _local_ctx(tmp_path, {"README.md": "hi\n"})
    script = root / "run_tests.sh"
    script.write_text(f"#!/bin/bash\nsleep 600 &\necho $! > {pidfile}\n"
                      f"echo '1 passed in 0.01s'\nexit 0\n")
    script.chmod(0o755)
    command = "./run_tests.sh"
    args = ({"command": command, "timeout_seconds": 20} if tool == "run_shell"
            else {"command": command})
    import dataclasses
    ctx.settings = dataclasses.replace(ctx.settings, max_shell_timeout_seconds=20)
    started = time.monotonic()
    prepared, out = await _run(LOCAL_REGISTRY, ctx, tool, args)
    assert prepared.error is None, prepared.error
    pid = int(pidfile.read_text())
    try:
        assert time.monotonic() - started < 10
        assert out.ok is True, out.text
        assert out.data["timed_out"] is False and out.data["exit_code"] == 0
        if tool == "verify_workspace":
            assert out.data["passed"] is True
        assert not pid_alive(pid)
    finally:
        kill_quietly(pid)


ESCAPE = ("import subprocess, sys; "
          "p = subprocess.Popen(['sleep', '300'], start_new_session=True); "
          "open(sys.argv[1], 'w').write(str(p.pid)); print('detached')")


async def test_host_escaped_process_holding_the_output_is_reported(tmp_path):
    pidfile = tmp_path / "esc.pid"
    command = f"{shlex_quote(sys.executable)} -c {shlex_quote(ESCAPE)} {pidfile}"
    started = time.monotonic()
    result = await LocalExecutor(kill_grace_seconds=0.5).run(command, cwd=str(tmp_path),
                                                            timeout=30)
    pid = int(pidfile.read_text())
    try:
        assert time.monotonic() - started < 10
        assert result.exit_code == 0 and result.timed_out is False
        assert result.stdout == "detached\n"
        assert result.escaped is True
        assert result.leftover_stopped is None      # nothing was left in the group
        assert pid_alive(pid)                       # not stopped: only the group is
    finally:
        kill_quietly(pid)


async def test_host_escaped_process_with_its_output_redirected_is_not_seen(tmp_path):
    """The documented limit: a process that leaves the group and lets go
    of the output cannot be seen; the result does not claim otherwise."""
    pidfile = tmp_path / "esc.pid"
    command = (f"{shlex_quote(sys.executable)} -c {shlex_quote(ESCAPE)} {pidfile}"
               f" >/dev/null 2>&1 </dev/null; echo done")
    redirected = ESCAPE.replace("start_new_session=True",
                                "start_new_session=True, stdout=subprocess.DEVNULL, "
                                "stderr=subprocess.DEVNULL")
    command = f"{shlex_quote(sys.executable)} -c {shlex_quote(redirected)} {pidfile}"
    result = await LocalExecutor().run(command, cwd=str(tmp_path), timeout=30)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0
        assert result.escaped is None and result.leftover_stopped is None
        assert pid_alive(pid)
    finally:
        kill_quietly(pid)


def shlex_quote(text: str) -> str:
    import shlex
    return shlex.quote(text)


async def test_remote_escaped_process_holding_the_output_is_reported(tmp_path):
    """The same on a GPU box: the wrapper's end line says the command and
    its group are done, so a channel held open by an escaped process is
    not waited for (sshd would keep it open until that process ends)."""
    pidfile = tmp_path / "esc.pid"
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r3", session_id=SID,
                           kill_grace_seconds=0.5)
    command = f"{shlex_quote(sys.executable)} -c {shlex_quote(ESCAPE)} {pidfile}"
    started = time.monotonic()
    result = await executor.run(command, cwd=str(tmp_path), timeout=30)
    pid = int(pidfile.read_text())
    try:
        assert time.monotonic() - started < 12
        assert result.exit_code == 0 and result.timed_out is False
        assert result.stdout == "detached\n"
        assert result.escaped is True and result.leftover_stopped is None
        assert pid_alive(pid)
    finally:
        kill_quietly(pid)
        await asyncio.sleep(0.2)


async def test_remote_plain_background_job_is_stopped_and_not_escaped(tmp_path):
    pidfile = tmp_path / "bg.pid"
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r3", session_id=SID,
                           kill_grace_seconds=0.5)
    result = await executor.run(_plain_background(pidfile), cwd=str(tmp_path), timeout=30)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0 and result.stdout == "started\n"
        assert result.leftover_stopped is True and result.escaped is None
        assert result.stderr == ""
        assert not pid_alive(pid)
    finally:
        kill_quietly(pid)


# =============================================================================
# conf6: the leftover report cannot be cut out of, or forged into, stderr
# =============================================================================


@pytest.mark.parametrize("buffered", [False, True])
async def test_report_lookalikes_in_stderr_are_kept_whole(tmp_path, buffered):
    """A command that prints a process listing (which shows the wrapper's
    own command line) and then its real error keeps every byte of it."""
    conn = LocalBashConnection(tmp_path / "remote-side")
    if buffered:
        conn.create_process = None
    executor = SshExecutor(lambda: conn, instance_id="i-r3", session_id=SID)
    command = ("echo 'compile error: foo.c:1' >&2; ps -axww -o args= >&2; "
               "echo 'manifold-hx-0123456789ab-leftover:stopped' >&2; "
               "echo 'deadbeef:stopped:0' >&2; echo 'FATAL: the real reason' >&2; exit 3")
    result = await executor.run(command, cwd=str(tmp_path), timeout=30)
    assert result.exit_code == 3
    assert result.leftover_stopped is None
    assert result.stderr.startswith("compile error: foo.c:1\n")
    assert result.stderr.endswith("deadbeef:stopped:0\nFATAL: the real reason\n")
    assert "manifold-hx-0123456789ab-leftover:stopped\n" in result.stderr


async def test_the_command_cannot_read_or_forge_the_end_line(tmp_path, monkeypatch):
    """Everything a command can look at (every process's command line, its
    environment, the pidfile directory) is dumped, and the nonce of that
    very run is in none of it; a line forged from what it can see is
    left in stderr and changes nothing."""
    nonces: list[str] = []
    real = ws.secrets.token_hex

    def recording(n=None):
        value = real(n)
        if n == 16:
            nonces.append(value)
        return value

    monkeypatch.setattr(ws.secrets, "token_hex", recording)
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r3", session_id=SID)
    dump = tmp_path / "seen.txt"
    command = (f"{{ ps -axww -o args=; env; ls -R \"$HOME/.manifold\"; "
               f"cat /proc/$PPID/cmdline 2>/dev/null; }} > {dump} 2>&1; "
               f"h=$(ls \"$HOME/.manifold/harness/{SID}\" | head -1); "
               f"echo \"${{h%.pid}}:stopped:0\" >&2; "
               f"echo \"manifold-hx-${{h%.pid}}-leftover:stopped\" >&2")
    result = await executor.run(command, cwd=str(tmp_path), timeout=30)
    assert result.leftover_stopped is None, "a forged report was accepted"
    assert len(nonces) == 1
    assert nonces[0] not in dump.read_text(errors="replace")
    assert result.stderr.endswith("-leftover:stopped\n")
    assert ":stopped:0\n" in result.stderr


async def test_the_end_line_is_cut_even_after_unterminated_stderr(tmp_path):
    pidfile = tmp_path / "bg.pid"
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r3", session_id=SID,
                           kill_grace_seconds=0.5)
    lines: list[str] = []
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


async def test_remote_stdin_still_reaches_the_command_after_the_nonce(tmp_path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r3", session_id=SID)
    result = await executor.run(["cat"], cwd=str(tmp_path), timeout=20,
                                stdin=b"line one\nline two\n")
    assert result.ok and result.stdout == "line one\nline two\n"
    empty = await executor.run(["cat"], cwd=str(tmp_path), timeout=20)
    assert empty.ok and empty.stdout == ""


def test_take_leftover_report_accepts_only_the_exact_line():
    nonce = "ab" * 16
    take = ws._take_leftover_report
    assert take(b"x\n" + f"{nonce}:stopped:0\n".encode(), nonce) == (b"x\n", True, 0, True)
    assert take(f"{nonce}:none:7\n".encode(), nonce) == (b"", None, 7, True)
    assert take(f"{nonce}:alive:0\nlate\n".encode(), nonce) == (b"late\n", False, 0, True)
    # Malformed: nothing is cut.
    for bad in (f"{nonce}:stopped", f"{nonce}:gone:0\n", f"{nonce}:stopped:x\n",
                f"{nonce}: stopped:0\n"):
        raw = b"before\n" + bad.encode() + b"after\n"
        assert take(raw, nonce) == (raw, None, None, False)
    # Only as the very last thing, when asked.
    raw = f"{nonce}:stopped:0\nlate\n".encode()
    assert take(raw, nonce, at_end_only=True) == (raw, None, None, False)


# =============================================================================
# conf3: the docker sandbox keeps EVERY git directory under the root read-only
# =============================================================================


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1"})


def _readonly_mounts(root: Path, *, cwd: Path | None = None) -> list[str]:
    argv = ws.DockerExecutor("img", str(root)).container_argv(
        "pytest -q", cwd=str(cwd or root), timeout=30, name="manifold-hx-test")
    mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--mount"]
    assert mounts[0] == f"type=bind,src={root},dst={root}"      # the rw root, first
    out = []
    for mount in mounts[1:]:
        fields = dict(part.partition("=")[::2] for part in mount.split(","))
        assert mount.endswith(",readonly") and fields["src"] == fields["dst"]
        out.append(fields["src"])
    return out


def test_docker_protects_a_nested_repository(tmp_path):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "proj", {"a.py": "1\n"})))
    make_git_repo(root / "vendor" / "lib", {"lib.py": "2\n"})
    assert sorted(_readonly_mounts(root)) == sorted([
        str(root / ".git"), str(root / "vendor" / "lib" / ".git")])


def test_docker_protects_an_in_root_separate_git_dir(tmp_path):
    root = tmp_path / "proj2"
    root.mkdir()
    root = Path(os.path.realpath(root))
    _git(root, "init", "-q", "--separate-git-dir", str(root / ".gitdata"))
    assert (root / ".git").is_file()
    # The gitfile is read-only too (review round 4, conf5): otherwise
    # container code could point it at a git dir of its own.
    assert sorted(_readonly_mounts(root)) == [str(root / ".git"), str(root / ".gitdata")]


def test_docker_protects_the_bare_plus_worktrees_layout(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "proj3"
    root.mkdir()
    _git(root, "init", "-q", "--bare", ".bare")
    (root / ".git").write_text("gitdir: ./.bare\n")
    assert sorted(_readonly_mounts(root)) == [str(root / ".bare"), str(root / ".git")]


def test_docker_protects_a_worktrees_common_dir_inside_the_root(tmp_path):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "main", {"a.txt": "a\n"})))
    _git(root, "worktree", "add", "-q", str(root / "wt"), "-b", "side")
    mounts = _readonly_mounts(root)
    # wt/.git is a gitfile into main/.git/worktrees/wt, whose commondir is
    # main/.git: one mount of main/.git covers both, and the gitfile
    # itself is read-only too (review round 4, conf5).
    assert sorted(mounts) == [str(root / ".git"), str(root / "wt" / ".git")]
    # Opened at the worktree itself: its git dir and the common dir both
    # lie outside that root, so neither is mounted (nor visible); only the
    # gitfile is, so it cannot be pointed elsewhere.
    assert _readonly_mounts(root / "wt") == [str(root / "wt" / ".git")]


def test_docker_protects_a_bare_repository_and_refuses_a_symlinked_git_dir(tmp_path):
    root = Path(os.path.realpath(tmp_path)) / "proj4"
    root.mkdir()
    _git(root, "init", "-q", "--bare", "mirror.git")
    (root / "store").mkdir()
    _git(root / "store", "init", "-q", "real")
    assert sorted(_readonly_mounts(root)) == sorted([
        str(root / "mirror.git"), str(root / "store" / "real" / ".git")])
    # A `.git` symlink: a bind mount would follow it and leave the link
    # itself replaceable, so the run is refused (review round 4, conf5).
    (root / "linked").mkdir()
    os.symlink(root / "store" / "real" / ".git", root / "linked" / ".git")
    with pytest.raises(ws.WorkspaceUnavailable) as refused:
        _readonly_mounts(root)
    assert "symlink" in str(refused.value)


def test_docker_mounts_only_the_gitfile_when_it_points_outside_the_root(tmp_path):
    outside = Path(os.path.realpath(tmp_path)) / "elsewhere"
    root = Path(os.path.realpath(tmp_path)) / "proj5"
    root.mkdir()
    _git(root, "init", "-q", "--separate-git-dir", str(outside))
    # The git dir is invisible to the container; the gitfile is read-only.
    assert _readonly_mounts(root) == [str(root / ".git")]


def test_docker_refuses_a_git_dir_it_cannot_mount(tmp_path):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "proj6", {"a.py": "1\n"})))
    make_git_repo(root / "odd,name", {"b.py": "2\n"})
    with pytest.raises(ws.WorkspaceUnavailable) as refused:
        _readonly_mounts(root)
    assert "odd,name" in str(refused.value) and "nothing was run" in str(refused.value)


def test_docker_refuses_a_root_too_big_to_check(tmp_path, monkeypatch):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "proj7", {"a.py": "1\n"})))
    for n in range(5):
        (root / f"d{n}").mkdir()
    monkeypatch.setattr(ws, "GIT_DIR_SCAN_MAX_DIRS", 3)
    with pytest.raises(ws.WorkspaceUnavailable) as refused:
        _readonly_mounts(root)
    assert "could not check every folder" in str(refused.value)


def test_docker_refuses_a_folder_of_ours_it_cannot_read(tmp_path):
    root = Path(os.path.realpath(make_git_repo(tmp_path / "proj8", {"a.py": "1\n"})))
    closed = root / "closed"
    closed.mkdir()
    closed.chmod(0)
    try:
        with pytest.raises(ws.WorkspaceUnavailable) as refused:
            _readonly_mounts(root)
        assert "permission denied" in str(refused.value)
    finally:
        closed.chmod(0o755)


# =============================================================================
# conf11: a write the step's checkpoint cannot restore always asks first
# =============================================================================

ADMIN = {"principal": "root-admin", "role": "admin"}
ORIGINAL_ENV = "API_KEY=sk-ORIGINAL-irreplaceable\n"


async def _run_reply(tmp_path, calls: list[dict], *, setup=None) -> dict:
    """One scripted reply with `calls` on a local host session (default
    gates), every approval card denied. Returns what happened."""
    from tests.harness_support import (Reply, ScriptedModel, build_runtime,
                                       wait_run_end)

    repo = Path(os.path.realpath(make_git_repo(
        tmp_path / "repo", {"README.md": "hi\n", ".gitignore": "node_modules/\n.env\n"})))
    (repo / ".env").write_text(ORIGINAL_ENV)
    if setup is not None:
        setup(repo)
    runtime = build_runtime(tmp_path, ScriptedModel([Reply(tool_calls=calls),
                                                     Reply(content="done")]))
    view = await runtime.create_session({"model": "scripted", "workspace_kind": "local",
                                         "workspace_root": str(repo)}, **ADMIN)
    sid = view["id"]
    cards: list[dict] = []

    async def deny_every_card():
        while True:
            for row in runtime.db.pending_approvals():
                if row["run_id"] == f"harness:{sid}" and row["id"] not in {
                        c["id"] for c in cards}:
                    cards.append(row)
                    runtime.db.decide_approval(row["id"], "denied")
            await asyncio.sleep(0.02)

    task = asyncio.create_task(deny_every_card())
    try:
        await runtime.send_message(sid, "go", **ADMIN)
        await wait_run_end(runtime, sid, timeout=60)
    finally:
        task.cancel()
    tools = [(t["tool_name"], t["meta"].get("ok"), t["meta"].get("approval"), t["content"])
             for t in runtime.db.list_harness_turns(sid) if t["role"] == "tool"]
    checkpoints = runtime.db.list_harness_checkpoints(sid)
    await runtime.stop()
    runtime.db.close()
    return {"repo": repo, "cards": cards, "tools": tools, "checkpoints": checkpoints}


async def test_unignore_write_reignore_in_one_reply_asks_and_keeps_the_file(tmp_path):
    """The finding's exact reply: un-ignore .env, overwrite it, re-ignore it."""
    got = await _run_reply(tmp_path, [
        {"name": "edit_file", "arguments": {"path": ".gitignore", "old_text": ".env\n",
                                            "new_text": ""}},
        {"name": "write_file", "arguments": {"path": ".env",
                                             "content": "API_KEY=overwritten-by-model\n"}},
        {"name": "edit_file", "arguments": {"path": ".gitignore",
                                            "old_text": "node_modules/\n",
                                            "new_text": "node_modules/\n.env\n"}},
    ])
    actions = [card["action"] for card in got["cards"]]
    assert actions == ["file_write"], (actions, got["tools"])
    write = got["tools"][1]
    assert write[0] == "write_file" and write[2] == "denied"
    assert (got["repo"] / ".env").read_text() == ORIGINAL_ENV
    # The two .gitignore edits are tracked-file edits: covered, no card.
    assert got["tools"][0][1] is True and got["tools"][2][1] is True


async def test_a_new_negating_ignore_file_does_not_unlock_a_write_either(tmp_path):
    """Variant D: no tracked file touched; a NEW cfg/.gitignore with
    `!.env` makes cfg/.env look covered for the rest of the reply."""
    def setup(repo: Path) -> None:
        (repo / "cfg").mkdir()
        (repo / "cfg" / ".env").write_text(ORIGINAL_ENV)

    got = await _run_reply(tmp_path, [
        {"name": "write_file", "arguments": {"path": "cfg/.gitignore", "content": "!.env\n"}},
        {"name": "write_file", "arguments": {"path": "cfg/.env", "content": "X=1\n"}},
        {"name": "write_file", "arguments": {"path": "cfg/.gitignore", "content": "\n"}},
    ], setup=setup)
    assert [card["action"] for card in got["cards"]] == ["file_write"], got["tools"]
    assert (got["repo"] / "cfg" / ".env").read_text() == ORIGINAL_ENV


async def test_create_then_edit_in_one_reply_needs_no_card(tmp_path):
    """The file a write_file of this same step created is not in the
    step's checkpoint, and needs none: a rollback removes it again."""
    got = await _run_reply(tmp_path, [
        {"name": "write_file", "arguments": {"path": "notes.md", "content": "one\n"}},
        {"name": "edit_file", "arguments": {"path": "notes.md", "old_text": "one\n",
                                            "new_text": "two\n"}},
    ])
    assert got["cards"] == [], got["tools"]
    assert (got["repo"] / "notes.md").read_text() == "two\n"


class _Store:
    """The slice of HarnessStore write_coverage reads: checkpoint rows and
    the step's earlier tool results."""

    def __init__(self, rows: list[dict], turns: list[dict] | None = None):
        rows_, turns_ = rows, turns or []

        class Db:
            def list_harness_checkpoints(self, session_id):
                return list(rows_)

            def list_harness_turns(self, session_id, *, after_step=None, through_step=None):
                return [t for t in turns_ if after_step is None
                        or t["step_index"] > after_step]

        self.db = Db()


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_coverage_is_judged_against_the_steps_checkpoint(tmp_path, side):
    """Tool level, host and GPU box: the step's checkpoint was taken while
    .env was ignored; once .gitignore no longer ignores it, a write to it
    is still not covered, and the card says why."""
    from app.harness.checkpoints import create_checkpoint
    from app.harness.tools.files import REASON_NOT_IN_STEP_CHECKPOINT

    files = {"README.md": "hi\n", ".gitignore": ".env\n"}
    if side == "local":
        root, ctx, _ = await _local_ctx(tmp_path, files)
        registry = LOCAL_REGISTRY
    else:
        root, ctx, _, _ = await _remote_ctx(tmp_path, files)
        registry = REMOTE_REGISTRY
    (root / ".env").write_text(ORIGINAL_ENV)
    made = await create_checkpoint(ctx.adapter, SID, 1, kind="auto")
    ctx.store = _Store([{"id": "ckpt_1", "step_index": 1, "kind": "auto",
                         "commit_sha": made["commit_sha"]}])
    (root / ".gitignore").write_text("\n")          # an earlier call un-ignored it
    prepared = await registry.prepare(
        tool_call("write_file", {"path": ".env", "content": "X=1\n"}, step_index=1), ctx)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "file_write"
    assert prepared.preview["checkpoint"] == f"unavailable: {REASON_NOT_IN_STEP_CHECKPOINT}"
    # A tracked file in the checkpoint stays covered (no card) ...
    readme = await registry.prepare(
        tool_call("write_file", {"path": "README.md", "content": "x\n"}, step_index=1), ctx)
    assert readme.approval_class is None
    # ... and so does a brand-new file (nothing there to lose).
    fresh = await registry.prepare(
        tool_call("write_file", {"path": "new.txt", "content": "x\n"}, step_index=1), ctx)
    assert fresh.approval_class is None


async def test_a_write_that_lost_its_coverage_after_prepare_is_refused(tmp_path):
    """Execute-time check: prepare (before the step's checkpoint existed)
    judged .env covered; the checkpoint was then taken while .env was
    ignored. The write is refused unasked-for, and the file is untouched."""
    from app.harness.checkpoints import create_checkpoint

    root, ctx, recorder = await _local_ctx(tmp_path, {"README.md": "hi\n",
                                                      ".gitignore": "\n"})
    (root / ".env").write_text(ORIGINAL_ENV)
    prepared = await LOCAL_REGISTRY.prepare(
        tool_call("write_file", {"path": ".env", "content": "X=1\n"}, step_index=1), ctx)
    assert prepared.approval_class is None              # covered at prepare time
    (root / ".gitignore").write_text(".env\n")
    made = await create_checkpoint(ctx.adapter, SID, 1, kind="auto")
    ctx.store = _Store([{"id": "ckpt_1", "step_index": 1, "kind": "auto",
                         "commit_sha": made["commit_sha"]}])
    (root / ".gitignore").write_text("\n")
    out = await LOCAL_REGISTRY.execute(prepared, ctx)
    assert out.ok is False and "was not written" in out.text, out.text
    assert "ask for approval" in out.text
    assert (root / ".env").read_text() == ORIGINAL_ENV
    assert recorder.audit_rows("harness_file_edit") == []


# =============================================================================
# conf15: grep_search searches exactly what glob_files lists
# =============================================================================


class _NoRgBox(LocalBashConnection):
    """A box without ripgrep: PATH holds the shims and the system dirs."""

    def env(self):
        values = super().env()
        values["PATH"] = os.pathsep.join([str(self.bin), "/usr/bin", "/bin",
                                          "/usr/sbin", "/sbin"])
        return values


def _search_adapter(kind: str, root: Path, tmp_path: Path):
    if kind == "local-rg":
        return LocalWorkspaceAdapter(root, rg_bin=RG)
    if kind == "local-python":
        return LocalWorkspaceAdapter(root, rg_bin=None)
    adapter, _ = _remote(root, tmp_path, _NoRgBox if kind == "remote-grep"
                         else LocalBashConnection)
    return adapter


SEARCH_KINDS = [pytest.param("local-rg", marks=needs_rg), "local-python",
                pytest.param("remote-rg", marks=needs_rg), "remote-grep"]


def _tracked_but_ignored_repo(path: Path) -> Path:
    root = Path(os.path.realpath(make_git_repo(path, {
        "README.md": "readme\n", ".gitignore": "dist/\n*.lock\n",
        ".ignore": "vendor_note.txt\n", "src/lib/a.py": "NEEDLE_SLASH\n"})))
    (root / "dist").mkdir()
    (root / "dist" / "bundle.js").write_text("NEEDLE_TRACKED\n")
    (root / "deps.lock").write_text("NEEDLE_LOCK\n")
    (root / "vendor_note.txt").write_text("NEEDLE_DOTIGNORE\n")
    subprocess.run(["git", "add", "-f", "dist/bundle.js", "deps.lock", "vendor_note.txt"],
                   cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm",
                    "force"], cwd=root, check=True, capture_output=True)
    (root / "dist" / "untracked.js").write_text("NEEDLE_UNTRACKED_IGNORED\n")
    return root


@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_grep_searches_tracked_files_that_ignore_rules_match(tmp_path, kind):
    root = _tracked_but_ignored_repo(tmp_path / "repo")
    adapter = _search_adapter(kind, root, tmp_path)
    listed, _ = await adapter.list_files("**")
    assert {"dist/bundle.js", "deps.lock", "vendor_note.txt"} <= set(listed)
    assert "dist/untracked.js" not in listed
    for needle, where in (("NEEDLE_TRACKED", "dist/bundle.js"), ("NEEDLE_LOCK", "deps.lock"),
                          ("NEEDLE_DOTIGNORE", "vendor_note.txt")):
        matches, _, _ = await adapter.grep(needle)
        assert [m[0] for m in matches] == [where], (kind, needle, matches)
    # An untracked ignored file is listed by neither tool.
    matches, _, _ = await adapter.grep("NEEDLE_UNTRACKED_IGNORED")
    assert matches == []


@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_grep_glob_is_relative_to_path_like_glob_files(tmp_path, kind):
    root = _tracked_but_ignored_repo(tmp_path / "repo")
    adapter = _search_adapter(kind, root, tmp_path)
    listed, _ = await adapter.list_files("lib/*.py", "src")
    assert listed == ["src/lib/a.py"]
    matches, _, _ = await adapter.grep("NEEDLE_SLASH", "src", "lib/*.py")
    assert [m[0] for m in matches] == ["src/lib/a.py"], (kind, matches)
    # A name-only glob, and no glob, still work under a path.
    matches, _, _ = await adapter.grep("NEEDLE_SLASH", "src", "*.py")
    assert [m[0] for m in matches] == ["src/lib/a.py"]
    matches, _, _ = await adapter.grep("NEEDLE_SLASH", "src")
    assert [m[0] for m in matches] == ["src/lib/a.py"]


@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_grep_takes_one_file(tmp_path, kind):
    """Models name the file they want searched. "calc.py is not a directory"
    stopped a real one (Phase 130)."""
    root = _tracked_but_ignored_repo(tmp_path / "repo")
    odd = "it's 100% \\0 $HOME.txt"
    (root / odd).write_text("NEEDLE_ODD\n")
    os.symlink("lib/a.py", root / "src" / "link.py")
    adapter = _search_adapter(kind, root, tmp_path)
    for path, found in (
            ("dist/bundle.js", ("dist/bundle.js", 1, "NEEDLE_TRACKED")),
            ("deps.lock", ("deps.lock", 1, "NEEDLE_LOCK")),
            # Asked for by name: "No matches" because git ignores it would
            # be a false answer.
            ("dist/untracked.js", ("dist/untracked.js", 1, "NEEDLE_UNTRACKED_IGNORED")),
            (odd, (odd, 1, "NEEDLE_ODD")),
            (str(root / "src/lib/a.py"), ("src/lib/a.py", 1, "NEEDLE_SLASH")),
            ("src/link.py", ("src/lib/a.py", 1, "NEEDLE_SLASH"))):
        matches, truncated, _ = await adapter.grep("NEEDLE", path)
        assert (matches, truncated) == ([found], False), (kind, path)
    # Only that file, and a glob is matched from the folder it is in.
    assert (await adapter.grep("NEEDLE_LOCK", "dist/bundle.js"))[0] == []
    assert len((await adapter.grep("NEEDLE", "src/lib/a.py", "*.py"))[0]) == 1
    assert (await adapter.grep("NEEDLE", "src/lib/a.py", "*.js"))[0] == []


@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_grep_of_one_file_keeps_the_jail(tmp_path, kind):
    root = _tracked_but_ignored_repo(tmp_path / "repo")
    (tmp_path / "outside.txt").write_text("NEEDLE_OUTSIDE\n")
    os.symlink(tmp_path / "outside.txt", root / "out.txt")
    adapter = _search_adapter(kind, root, tmp_path)
    for path, words in (("../outside.txt", "resolves outside the workspace"),
                        ("out.txt", "resolves outside the workspace"),
                        (".git/config", "is inside a git directory"),
                        ("src/gone.py", r"^src/gone\.py does not exist$")):
        with pytest.raises(ws.PathEscape, match=words):
            await adapter.grep("NEEDLE", path)
    # glob_files still lists folders only.
    with pytest.raises(ws.PathEscape, match=r"^deps\.lock is not a directory$"):
        await adapter.list_files("*", path="deps.lock")


@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_grep_never_follows_a_link_the_listing_names(tmp_path, kind):
    """A tracked file whose folder was replaced by a symlink out of the
    root, and a tracked symlink: given by name, a searcher would follow
    both. Neither is searched."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("NEEDLE_OUTSIDE\n")
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {
        "data/secret.txt": "harmless\n", "ok.txt": "NEEDLE_OK\n"})))
    os.symlink(outside / "secret.txt", root / "link.txt")
    subprocess.run(["git", "add", "link.txt"], cwd=root, check=True, capture_output=True)
    shutil.rmtree(root / "data")
    os.symlink(outside, root / "data")
    adapter = _search_adapter(kind, root, tmp_path)
    matches, _, _ = await adapter.grep("NEEDLE_")
    assert [m[0] for m in matches] == ["ok.txt"], (kind, matches)


@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_grep_over_many_files_and_a_single_file(tmp_path, kind):
    """Many files go in batches; a single file still reports its name."""
    files = {f"f{i:04d}_{'x' * 120}.txt": ("hit\n" if i % 500 == 0 else "miss\n")
             for i in range(1500)}
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", files)))
    adapter = _search_adapter(kind, root, tmp_path)
    matches, truncated, _ = await adapter.grep("hit", max_results=100)
    assert sorted(m[0] for m in matches) == sorted(n for n, t in files.items()
                                                   if t == "hit\n")
    assert truncated is False
    one, _, _ = await adapter.grep("hit", glob="f0000_*")
    assert [m[0] for m in one] == [next(iter(files))]


async def test_remote_grep_reports_a_failed_listing_as_a_failure(tmp_path):
    """The listing and the file filter failing never read as "no match"."""
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", {"a.txt": "x\n"})))
    adapter, conn = _remote(root, tmp_path)
    # A python3 that fails only for the search's file filter.
    (conn.bin / "python3").write_text(
        "#!/bin/sh\ncase \"$*\" in *compiled_glob_match*) cat >/dev/null; exit 1;; esac\n"
        f"exec {shlex_quote(sys.executable)} \"$@\"\n")
    with pytest.raises(ws.SearchIncomplete) as failed:
        await adapter.grep("x")
    assert "choosing the files to search failed" in str(failed.value)


def test_docker_sandbox_git_says_what_the_container_really_has(tmp_path):
    """For the prompt (runtime._prompt_workspace should use it): an in-root
    git dir behind a gitfile is mounted read-only, so git works there."""
    base = Path(os.path.realpath(tmp_path))
    plain = Path(os.path.realpath(make_git_repo(base / "plain", {"a": "1\n"})))
    assert ws.docker_sandbox_git(str(plain)) == "read_only"
    inside = base / "inside"
    inside.mkdir()
    _git(inside, "init", "-q", "--separate-git-dir", str(inside / ".gitdata"))
    assert ws.docker_sandbox_git(str(inside)) == "read_only"
    outside = base / "outside-root"
    outside.mkdir()
    _git(outside, "init", "-q", "--separate-git-dir", str(base / "elsewhere.git"))
    assert ws.docker_sandbox_git(str(outside)) == "unavailable"
    _git(plain, "worktree", "add", "-q", str(base / "wt"), "-b", "side")
    assert ws.docker_sandbox_git(str(base / "wt")) == "unavailable"
    bare = base / "none"
    bare.mkdir()
    assert ws.docker_sandbox_git(str(bare)) is None
