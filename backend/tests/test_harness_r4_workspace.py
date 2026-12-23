"""Phase 119 review round 4: the workspace fixes.

- conf7/17: a write or unlink the OS refused before it changed anything
            (EACCES, EPERM at open or unlink) is a plain failure, never
            "failed part way" / ok=None, and a rollback that changed nothing
            says so;
- conf8:    grep_search searches a top-level file named `-` (rg and grep read
            the bare name `-` as stdin, even after `--`);
- conf19:   the Python grep fallback searches whole files, and a line it
            cannot search makes the answer incomplete, never "No matches";
- conf6:    a stop (interrupt, timeout, end of command) covers the command's
            whole SESSION, so a child that moved to a process group of its
            own (GNU timeout, `set -m` jobs) is stopped too, and a stop is
            never reported confirmed while a process still holds the output;
- conf4/5/14/15/16: one notion of "the in-root git directories" (a `.git`
            in any letter case, anything shaped like a git dir, the pinned
            repository): Manifold's own git is pinned to the repository it
            found first; listings, reads, writes, checkpoints and rollbacks
            never enter a git dir under any name; no write may turn a folder
            into one; Docker mounts every gitfile read-only too.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
from pathlib import Path

import pytest

from app.harness import checkpoints as ck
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
    git_test,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
)

SID = "hs_r4ws"
RG = shutil.which("rg") or next(
    (p for p in ("/opt/homebrew/bin/rg", "/usr/local/bin/rg") if os.path.exists(p)), None)
needs_rg = pytest.mark.skipif(RG is None, reason="ripgrep is not installed")
not_root = pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")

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


def real(path: Path) -> Path:
    return Path(os.path.realpath(path))


async def _local_ctx(tmp_path, files: dict, *, gated=()):
    root = real(make_git_repo(tmp_path / "repo", files))
    adapter = LocalWorkspaceAdapter(root)
    session = tool_session(session_id=SID, sandbox="host", workspace_kind="local",
                           gated=gated)
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    return root, ctx, recorder


def _remote(root: Path, tmp_path: Path, conn_class=LocalBashConnection):
    conn = conn_class(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r4", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-r4", os.path.realpath(root), executor,
                                        allowed_roots=(os.path.realpath(tmp_path),))
    return adapter, conn


async def _remote_ctx(tmp_path, files: dict, *, gated=()):
    root = real(make_git_repo(tmp_path / "repo", files))
    adapter, conn = _remote(root, tmp_path)
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu",
                           gated=gated)
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    return root, ctx, recorder


async def _ctx(side: str, tmp_path, files: dict):
    if side == "local":
        root, ctx, recorder = await _local_ctx(tmp_path, files)
        return root, ctx, recorder, LOCAL_REGISTRY
    root, ctx, recorder = await _remote_ctx(tmp_path, files)
    return root, ctx, recorder, REMOTE_REGISTRY


async def _run(registry, ctx, name, args, *, step=1, call_id="call_1"):
    prepared = await registry.prepare(tool_call(name, args, step_index=step,
                                                call_id=call_id), ctx)
    if prepared.error is not None:
        return prepared, None
    return prepared, await registry.execute(prepared, ctx)


# =============================================================================
# conf7 / conf17: a change the OS refused before it touched anything is a
# plain failure
# =============================================================================


@not_root
@pytest.mark.parametrize("side", ["local", "remote"])
@pytest.mark.parametrize("tool", ["write_file", "edit_file"])
async def test_write_refused_at_open_is_a_plain_failure(tmp_path, side, tool):
    """A read-only file: open(O_TRUNC) fails with EACCES and truncates
    nothing, so the result is ok=False with no "part way" wording and no
    unknown-outcome audit row."""
    root, ctx, recorder, registry = await _ctx(side, tmp_path,
                                               {"locked.txt": "original line\n"})
    (root / "locked.txt").chmod(0o444)
    args = ({"path": "locked.txt", "content": "new\n"} if tool == "write_file"
            else {"path": "locked.txt", "old_text": "original", "new_text": "changed"})
    prepared, out = await _run(registry, ctx, tool, args)
    assert prepared.error is None, prepared.error
    assert out.ok is False, out.text
    assert "Permission denied" in out.text
    assert "part way" not in out.text and "may already have been changed" not in out.text
    assert recorder.audit_rows("harness_file_edit") == []
    assert (root / "locked.txt").read_text() == "original line\n"


@not_root
@pytest.mark.parametrize("side", ["local", "remote"])
async def test_new_file_in_a_read_only_folder_is_a_plain_failure(tmp_path, side):
    root, ctx, recorder, registry = await _ctx(side, tmp_path, {"gen/keep.txt": "k\n"})
    (root / "gen").chmod(0o555)
    try:
        prepared, out = await _run(registry, ctx, "write_file",
                                   {"path": "gen/new.txt", "content": "x\n"})
        assert prepared.error is None, prepared.error
        assert out.ok is False, out.text
        assert "part way" not in out.text
        assert recorder.audit_rows("harness_file_edit") == []
        assert not (root / "gen" / "new.txt").exists()
    finally:
        (root / "gen").chmod(0o755)


@not_root
def test_a_refused_unlink_before_a_replace_reports_unchanged(tmp_path):
    """The rollback's replace unlinks first; an unlink the folder refuses
    removed nothing, so the entry says changed False."""
    root = real(tmp_path / "root")
    (root / "ro").mkdir(parents=True)
    (root / "ro" / "keep.txt").write_text("keep\n")
    (root / "ro").chmod(0o555)
    try:
        results = ws._LOCAL_FS_OPS["op_write"](
            str(root), [{"path": "ro/keep.txt", "data": b"new\n", "mode": "100644"}], True)
    finally:
        (root / "ro").chmod(0o755)
    assert results[0]["ok"] is False and results[0]["changed"] is False, results
    assert (root / "ro" / "keep.txt").read_text() == "keep\n"


@not_root
async def test_rollback_into_a_read_only_folder_says_unchanged(tmp_path):
    root = real(make_git_repo(tmp_path / "repo", {"out/result.txt": "v1\n"}))
    adapter = LocalWorkspaceAdapter(root)
    first = await ck.create_checkpoint(adapter, SID, 1)
    (root / "out" / "result.txt").write_text("v2\n")
    (root / "out").chmod(0o555)
    try:
        result = await ck.rollback_to(adapter, first["commit_sha"], SID, 2)
    finally:
        (root / "out").chmod(0o755)
    assert result["uncertain_files"] == [], result
    assert result["restored_files"] == []
    assert ck.rollback_outcome(result) == "unchanged", result
    assert "part way" not in str(result["errors"])
    assert (root / "out" / "result.txt").read_text() == "v2\n"


# =============================================================================
# conf8: a top-level file named `-` is searched like any other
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


@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_grep_searches_a_top_level_file_named_dash(tmp_path, kind):
    root = real(make_git_repo(tmp_path / "repo", {"-": "NEEDLE in dash\n",
                                                  "a.txt": "NEEDLE in a\n"}))
    adapter = _search_adapter(kind, root, tmp_path)
    listed, _ = await adapter.list_files("*")
    assert "-" in listed
    matches, truncated, _ = await adapter.grep("NEEDLE")
    assert sorted(m[0] for m in matches) == ["-", "a.txt"], (kind, matches)
    assert truncated is False


# =============================================================================
# conf19: the Python fallback searches whole files
# =============================================================================


async def test_python_grep_finds_a_match_past_two_megabytes(tmp_path):
    filler = ("x" * 19 + "\n") * 100_000          # exactly 2,000,000 bytes
    root = real(make_git_repo(tmp_path / "repo",
                              {"big.log": filler + "NEEDLE_AT_THE_END\n"}))
    adapter = LocalWorkspaceAdapter(root, rg_bin=None)
    matches, truncated, engine = await adapter.grep("NEEDLE_AT_THE_END")
    assert engine == "python"
    assert matches == [("big.log", 100_001, "NEEDLE_AT_THE_END")]
    assert truncated is False


async def test_python_grep_never_matches_a_line_it_cut(tmp_path):
    """One 2,000,007-byte line ending in MARKER_TAIL: `MARKE$` must not
    match a piece of it (the old 2 MB cut made `...MARKE` a whole line)."""
    root = real(make_git_repo(tmp_path / "repo",
                              {"one_line.txt": "a" * 1_999_995 + "MARKER_TAIL\n"}))
    adapter = LocalWorkspaceAdapter(root, rg_bin=None)
    matches, _, _ = await adapter.grep("MARKE$")
    assert matches == []
    matches, _, _ = await adapter.grep("MARKER_TAIL$")
    assert [(m[0], m[1]) for m in matches] == [("one_line.txt", 1)]


async def test_python_grep_says_when_a_line_was_too_long_to_search(tmp_path, monkeypatch):
    """A line longer than the fallback can hold is not searched, and the
    answer says the search was incomplete instead of "No matches"."""
    monkeypatch.setattr(ws, "PYTHON_GREP_MAX_LINE_BYTES", 1000)
    root = real(make_git_repo(tmp_path / "repo", {
        "long.txt": "b" * 5000 + "NEEDLE\n", "short.txt": "nothing\n"}))
    adapter = LocalWorkspaceAdapter(root, rg_bin=None)
    with pytest.raises(ws.SearchIncomplete) as cut:
        await adapter.grep("NEEDLE")
    assert "long.txt" in str(cut.value) and cut.value.matches == []
    # Through the tool: an error, never "No matches" with ok=true.
    session = tool_session(session_id=SID, sandbox="host", workspace_kind="local")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    _, out = await _run(LOCAL_REGISTRY, ctx, "grep_search", {"pattern": "NEEDLE"})
    assert out.ok is False and "No matches" not in out.text, out.text
    # A match elsewhere is still shown, marked incomplete.
    (root / "short.txt").write_text("NEEDLE here\n")
    _, out = await _run(LOCAL_REGISTRY, ctx, "grep_search", {"pattern": "NEEDLE"})
    assert out.ok is True and out.data.get("incomplete") is True, out.text
    assert "short.txt:1:" in out.text and "long.txt" in out.text


@not_root
async def test_python_grep_says_when_a_listed_file_could_not_be_read(tmp_path):
    """rg exits 2 for a file it cannot open; the fallback must not answer
    "No matches" either."""
    root = real(make_git_repo(tmp_path / "repo", {"locked.txt": "NEEDLE\n",
                                                  "open.txt": "nothing\n"}))
    (root / "locked.txt").chmod(0)
    try:
        adapter = LocalWorkspaceAdapter(root, rg_bin=None)
        with pytest.raises(ws.SearchIncomplete) as cut:
            await adapter.grep("NEEDLE")
        assert "could not read locked.txt" in str(cut.value)
    finally:
        (root / "locked.txt").chmod(0o644)


async def test_remote_listing_of_a_folder_named_like_an_option(tmp_path):
    """Outside a repository the box lists with find, which read a starting
    point named `-x` as an option."""
    root = real(tmp_path / "plain")
    (root / "-x").mkdir(parents=True)
    (root / "-x" / "a.txt").write_text("NEEDLE\n")
    adapter, _ = _remote(root, tmp_path)
    listed, _ = await adapter.list_files("*", "-x")
    assert listed == ["-x/a.txt"]
    matches, _, _ = await adapter.grep("NEEDLE", "-x")
    assert [m[0] for m in matches] == ["-x/a.txt"]


# =============================================================================
# conf6: stops cover the command's whole session
# =============================================================================

# A faithful model of coreutils timeout.c: setpgid(0,0) unless --foreground
# (so a forked `timeout` leaves the wrapper's process group, staying in its
# session); TERM/INT/HUP/QUIT/ALRM forwarded to the child and its own group;
# -k arms a KILL. Used as both the wrapper's outer timeout and the model's.
GNU_TIMEOUT = r'''
import os, signal, sys
args = sys.argv[1:]
kill_after = 0.0
foreground = False
while args and args[0].startswith("-") and not args[0][1:2].isdigit():
    a = args.pop(0)
    if a in ("-k", "--kill-after"):
        kill_after = float(args.pop(0))
    elif a == "--foreground":
        foreground = True
    elif a == "--":
        break
limit = float(args[0]); cmd = args[1:]
if not foreground:
    try:
        os.setpgid(0, 0)
    except OSError:
        pass
st = {"kill_after": kill_after, "term": signal.SIGTERM, "timed_out": False, "pid": 0}

def send_sig(where, sig):
    if where == 0 and sig not in (signal.SIGKILL, signal.SIGSTOP):
        signal.signal(sig, signal.SIG_IGN)
    try:
        os.kill(where, sig)
    except OSError:
        pass

def cleanup(sig, frame):
    if sig == signal.SIGALRM:
        st["timed_out"] = True
        sig = st["term"]
    if st["pid"] > 0:
        if st["kill_after"]:
            st["term"] = signal.SIGKILL
            signal.setitimer(signal.ITIMER_REAL, st["kill_after"])
            st["kill_after"] = 0
        send_sig(st["pid"], sig)
        if not foreground:
            send_sig(0, sig)
            if sig not in (signal.SIGKILL, signal.SIGCONT):
                send_sig(st["pid"], signal.SIGCONT)
                send_sig(0, signal.SIGCONT)

CLEAN = (signal.SIGALRM, signal.SIGINT, signal.SIGQUIT, signal.SIGHUP, signal.SIGTERM)
for s in CLEAN:
    signal.signal(s, cleanup)
old = signal.pthread_sigmask(signal.SIG_BLOCK, set(CLEAN) | {signal.SIGCHLD})
pid = os.fork()
if pid == 0:
    signal.pthread_sigmask(signal.SIG_SETMASK, old)
    for s in CLEAN:
        signal.signal(s, signal.SIG_DFL)
    os.execvp(cmd[0], cmd)
st["pid"] = pid
signal.setitimer(signal.ITIMER_REAL, limit)
signal.pthread_sigmask(signal.SIG_SETMASK, old)
_, status = os.waitpid(pid, 0)
code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status)
sys.exit(124 if st["timed_out"] else code)
'''


def _until_started(pidfile: Path) -> str:
    """Shell that waits for a job's pid. A fixed second was too short on a
    busy machine."""
    return f'until [ -s "{pidfile}" ]; do sleep 0.05; done'


def _job(pidfile: Path, seconds: int = 60) -> str:
    """A python3 job that writes its pid, then sleeps."""
    return (f"python3 -c 'import os,time; open(\"{pidfile}\",\"w\").write(str(os.getpid())); "
            f"time.sleep({seconds})'")


async def _wait_for_pid(pidfile: Path) -> int:
    for _ in range(150):
        if pidfile.exists() and pidfile.read_text().strip():
            return int(pidfile.read_text())
        await asyncio.sleep(0.1)
    raise AssertionError("the job never started")


def _gnu_box(tmp_path: Path) -> LocalBashConnection:
    conn = LocalBashConnection(tmp_path / "remote-side")
    (conn.bin / "timeout.py").write_text(GNU_TIMEOUT)
    return conn


async def _cancel_after_start(task, pidfile: Path) -> int:
    pid = await _wait_for_pid(pidfile)
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return pid


@pytest.mark.parametrize("template", [
    "timeout 600 {job} > out.log 2>&1",           # redirected: bash forks timeout
    "timeout 600 {job} 2>&1 | tail -5",           # piped
    "timeout 600 {job}; echo done",               # a list
], ids=["redirect", "pipe", "list"])
async def test_remote_interrupt_stops_a_child_in_a_group_of_its_own(tmp_path, template):
    """GNU timeout moves itself to a new process group; the stop must still
    reach it (it stays in the wrapper's session), and only then may the
    stop be reported as confirmed."""
    conn = _gnu_box(tmp_path)
    root = real(tmp_path / "root")
    root.mkdir()
    pidfile = tmp_path / "job.pid"
    executor = SshExecutor(lambda: conn, instance_id="i-r4", session_id=SID,
                           kill_grace_seconds=1.0)
    infos = []
    task = asyncio.ensure_future(executor.run(template.format(job=_job(pidfile)),
                                              cwd=str(root), timeout=300,
                                              on_start=infos.append))
    pid = await _cancel_after_start(task, pidfile)
    try:
        await asyncio.sleep(0.5)
        assert not pid_alive(pid), "the job outlived a stop reported as confirmed"
        assert infos[0].stop_requested is True and infos[0].stop_confirmed is True
    finally:
        kill_quietly(pid)


async def test_remote_interrupt_is_not_confirmed_while_an_escaped_process_holds_the_output(
        tmp_path):
    """A process that left the session (setsid) and still holds the channel:
    the session is gone, but something the command started is still
    running, so the stop is not "confirmed" (the runtime would say "it was
    stopped")."""
    conn = LocalBashConnection(tmp_path / "remote-side")
    root = real(tmp_path / "root")
    root.mkdir()
    pidfile = tmp_path / "escaped.pid"
    escapee = ("python3 -c 'import os,sys,time\n"
               "if os.fork(): sys.exit(0)\n"
               "os.setsid()\n"
               f"open(\"{pidfile}\",\"w\").write(str(os.getpid()))\n"
               "time.sleep(60)' & sleep 60")
    executor = SshExecutor(lambda: conn, instance_id="i-r4", session_id=SID,
                           kill_grace_seconds=1.0)
    infos = []
    task = asyncio.ensure_future(executor.run(escapee, cwd=str(root), timeout=300,
                                              on_start=infos.append))
    pid = await _cancel_after_start(task, pidfile)
    try:
        assert pid_alive(pid)
        assert infos[0].stop_requested is True
        assert infos[0].stop_confirmed is not True
        assert infos[0].escaped is True
    finally:
        kill_quietly(pid)


async def test_remote_end_of_command_stops_a_job_in_a_group_of_its_own(tmp_path):
    """`set -m` gives a background job its own process group; when the
    command ends, it is still a leftover of this command (same session)."""
    conn = LocalBashConnection(tmp_path / "remote-side")
    root = real(tmp_path / "root")
    root.mkdir()
    pidfile = tmp_path / "job.pid"
    executor = SshExecutor(lambda: conn, instance_id="i-r4", session_id=SID,
                           kill_grace_seconds=1.0)
    script = (f"set -m; {_job(pidfile)} > /dev/null 2>&1 & "
              f"{_until_started(pidfile)}; echo started")
    result = await executor.run(script, cwd=str(root), timeout=60)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0 and "started" in result.stdout
        assert not pid_alive(pid), "a job left in the command's session kept running"
        assert result.leftover_stopped is True, result
    finally:
        kill_quietly(pid)


async def test_host_end_of_command_stops_a_job_in_a_group_of_its_own(tmp_path):
    pidfile = tmp_path / "job.pid"
    executor = LocalExecutor(kill_grace_seconds=1.0)
    script = (f"set -m; {_job(pidfile)} > /dev/null 2>&1 & "
              f"{_until_started(pidfile)}; echo started")
    result = await executor.run(script, cwd=str(tmp_path), timeout=60)
    pid = int(pidfile.read_text())
    try:
        assert result.exit_code == 0 and "started" in result.stdout
        assert not pid_alive(pid), "a job left in the command's session kept running"
        assert result.leftover_stopped is True, result
    finally:
        kill_quietly(pid)


async def test_host_interrupt_stops_a_child_in_a_group_of_its_own(tmp_path):
    pidfile = tmp_path / "job.pid"
    executor = LocalExecutor(kill_grace_seconds=1.0)
    script = f"set -m; {_job(pidfile)} > /dev/null 2>&1 & wait"
    infos = []
    task = asyncio.ensure_future(executor.run(script, cwd=str(tmp_path), timeout=300,
                                              on_start=infos.append))
    pid = await _cancel_after_start(task, pidfile)
    try:
        await asyncio.sleep(0.3)
        assert not pid_alive(pid), "the job outlived a stop reported as confirmed"
        assert infos[0].stop_confirmed is True
    finally:
        kill_quietly(pid)


async def test_host_timeout_stops_a_child_in_a_group_of_its_own(tmp_path):
    pidfile = tmp_path / "job.pid"
    executor = LocalExecutor(kill_grace_seconds=1.0)
    script = f"set -m; {_job(pidfile)} > /dev/null 2>&1 & wait"
    result = await executor.run(script, cwd=str(tmp_path), timeout=2)
    pid = int(pidfile.read_text())
    try:
        assert result.timed_out is True
        assert not pid_alive(pid), "the job outlived a stop reported as confirmed"
        assert result.stop_confirmed is True
    finally:
        kill_quietly(pid)


async def test_host_interrupt_is_not_confirmed_while_an_escaped_process_holds_the_output(
        tmp_path):
    pidfile = tmp_path / "escaped.pid"
    escapee = ("python3 -c 'import os,sys,time\n"
               "if os.fork(): sys.exit(0)\n"
               "os.setsid()\n"
               f"open(\"{pidfile}\",\"w\").write(str(os.getpid()))\n"
               "time.sleep(60)' & sleep 60")
    executor = LocalExecutor(kill_grace_seconds=1.0)
    infos = []
    task = asyncio.ensure_future(executor.run(escapee, cwd=str(tmp_path), timeout=300,
                                              on_start=infos.append))
    pid = await _cancel_after_start(task, pidfile)
    try:
        assert pid_alive(pid)
        assert infos[0].stop_requested is True
        assert infos[0].stop_confirmed is not True
        assert infos[0].escaped is True
    finally:
        kill_quietly(pid)


async def test_plain_commands_still_end_with_nothing_left(tmp_path):
    """Controls: no leftovers, nothing escaped, no stop."""
    conn = LocalBashConnection(tmp_path / "remote-side")
    for executor in (LocalExecutor(),
                     SshExecutor(lambda: conn, instance_id="i-r4", session_id=SID)):
        result = await executor.run("echo hi", cwd=str(tmp_path), timeout=30)
        assert (result.exit_code, result.stdout.strip()) == (0, "hi")
        assert result.leftover_stopped is None and result.escaped is None
        assert result.stop_confirmed is None


class _HangingProcess:
    """A channel that never closes by itself (a stuck link)."""

    class _Stream:
        def __init__(self):
            self.closed = asyncio.Event()

        async def read(self, n=-1):
            await self.closed.wait()
            return b""

    def __init__(self):
        self.stdout, self.stderr = self._Stream(), self._Stream()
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


class _StuckChannelBox:
    """The box confirms the session gone, but the channel never ends and no
    end line comes: whether anything still holds the output is unknown."""

    def __init__(self):
        self.processes = []

    def ssh_connection(self):
        return self

    async def create_process(self, command, **kw):
        process = _HangingProcess()
        self.processes.append(process)
        return process

    async def run(self, command, *, timeout=None):
        if '_hx_sig TERM "$p"' in command:
            return 0, "4242\n", ""
        if "_hx_sig KILL 4242" in command:
            return 0, "GONE\n", ""
        return 0, "", ""


async def test_remote_interrupt_on_a_channel_that_never_ends_is_unknown(monkeypatch):
    monkeypatch.setattr(ws, "STOP_END_LINE_SECONDS", 0.3)
    box = _StuckChannelBox()

    async def no_sleep(_seconds):
        return None

    executor = SshExecutor(lambda: box, instance_id="i-r4", session_id=SID, sleep=no_sleep)
    infos = []
    task = asyncio.ensure_future(executor.run("python train.py", cwd="/workspace/ephemeral",
                                              timeout=600, on_start=infos.append))
    while not infos:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert infos[0].stop_requested is True
    assert infos[0].stop_confirmed is None       # never "stopped" on a channel not seen to end


# =============================================================================
# conf14/15/16 (and conf4/5): the in-root git directories, under any name
# =============================================================================

TOKEN = "ghp_SECRETTOKEN123"
TOKEN_URL = f"https://user:{TOKEN}@example.invalid/x.git"


def _sep_git_root(base: Path) -> Path:
    """`git init --separate-git-dir <root>/.gitdata`: <root>/.git is a gitfile."""
    root = real(base / "sep")
    root.mkdir(parents=True)
    git_test(root, "init", "-q", "-b", "main", "--separate-git-dir", str(root / ".gitdata"))
    (root / "README.md").write_text("hello\n")
    git_test(root, "add", "README.md")
    git_test(root, "commit", "-q", "-m", "init")
    git_test(root, "remote", "add", "origin", TOKEN_URL)
    return root


def _bare_layout_root(base: Path) -> Path:
    """The `.bare` + worktrees layout: root/.bare and root/.git = gitdir: ./.bare."""
    root = real(base / "barelayout")
    root.mkdir(parents=True)
    git_test(root, "init", "-q", "--bare", "-b", "main", ".bare")
    git_test(root / ".bare", "config", "remote.origin.url", TOKEN_URL)
    (root / ".git").write_text("gitdir: ./.bare\n")
    (root / "notes.txt").write_text("notes\n")
    return root


def _mirror_root(base: Path) -> Path:
    """An ordinary repository holding an untracked bare mirror."""
    root = real(make_git_repo(base / "withmirror", {"README.md": "hi\n"}))
    git_test(root, "init", "-q", "--bare", "mirror.git")
    git_test(root / "mirror.git", "config", "remote.origin.url", TOKEN_URL)
    return root


def _symlinked_git_root(base: Path) -> Path:
    """<root>/.git is a symlink to an in-root `.realgit`."""
    root = real(make_git_repo(base / "linked", {"README.md": "hi\n"}))
    os.rename(root / ".git", root / ".realgit")
    os.symlink(".realgit", root / ".git")
    git_test(root, "remote", "add", "origin", TOKEN_URL)
    return root


GIT_LAYOUTS = {"separate": (_sep_git_root, ".gitdata"),
               "bare-layout": (_bare_layout_root, ".bare"),
               "mirror": (_mirror_root, "mirror.git"),
               "symlinked": (_symlinked_git_root, ".realgit")}


@pytest.mark.parametrize("layout", list(GIT_LAYOUTS))
@pytest.mark.parametrize("kind", SEARCH_KINDS)
async def test_listings_never_enter_an_in_root_git_dir(tmp_path, kind, layout):
    make, git_dir = GIT_LAYOUTS[layout]
    root = make(tmp_path)
    adapter = _search_adapter(kind, root, tmp_path)
    listed, _ = await adapter.list_files("**")
    assert not [p for p in listed if p == git_dir or p.startswith(git_dir + "/")], listed
    configs, _ = await adapter.list_files("**/config")
    assert configs == [], configs
    matches, _, _ = await adapter.grep(TOKEN)
    assert matches == [], (kind, matches)
    with pytest.raises(ws.PathEscape):
        await adapter.list_files("*", git_dir)
    with pytest.raises(ws.PathEscape):
        await adapter.grep(TOKEN, git_dir)


@pytest.mark.parametrize("layout", list(GIT_LAYOUTS))
@pytest.mark.parametrize("side", ["local", "remote"])
async def test_read_file_and_the_shell_jail_refuse_an_in_root_git_dir(tmp_path, side, layout):
    make, git_dir = GIT_LAYOUTS[layout]
    root = make(tmp_path)
    if side == "local":
        adapter = LocalWorkspaceAdapter(root)
        registry, sandbox, kind = LOCAL_REGISTRY, "host", "local"
    else:
        adapter, _ = _remote(root, tmp_path)
        registry, sandbox, kind = REMOTE_REGISTRY, "remote", "remote_gpu"
    session = tool_session(session_id=SID, sandbox=sandbox, workspace_kind=kind)
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)
    _, out = await _run(registry, ctx, "read_file", {"path": f"{git_dir}/config"})
    assert out.ok is False and TOKEN not in out.text, out.text
    assert "git directory" in out.text
    assert await adapter.operand_check([f"{git_dir}/config"]) == [f"{git_dir}/config"]


async def _loose_objects(git_dir: Path) -> int:
    return sum(len(files) for _, _, files in os.walk(git_dir / "objects"))


async def test_checkpoints_never_copy_an_in_root_git_dir(tmp_path):
    root = _sep_git_root(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    counts = []
    for step in range(1, 6):
        (root / f"f{step}.txt").write_text(f"{step}\n")
        made = await ck.create_checkpoint(adapter, SID, step)
        listed = git_test(root, "ls-tree", "-r", "--name-only", made["commit_sha"])
        names = listed.stdout.decode().split()
        assert not [n for n in names if n.startswith(".gitdata")], names
        counts.append(await _loose_objects(root / ".gitdata"))
    # Each checkpoint adds a handful of objects, never a copy of the git dir.
    assert counts[-1] - counts[0] < 40, counts
    assert not list((root / ".gitdata").glob("manifold-index-*"))


async def test_rollback_never_touches_an_in_root_git_dir(tmp_path):
    root = _sep_git_root(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    (root / "a.txt").write_text("a\n")
    first = await ck.create_checkpoint(adapter, SID, 1)
    # The user commits by hand between the steps.
    (root / "user.txt").write_text("user work\n")
    git_test(root, "add", "user.txt")
    git_test(root, "commit", "-q", "-m", "user commit")
    user_head = git_test(root, "rev-parse", "HEAD").stdout.decode().strip()
    (root / "b.txt").write_text("b\n")
    result = await ck.rollback_to(adapter, first["commit_sha"], SID, 3)
    touched = [p for p in result["restored_files"] + result["removed_files"]
               + result["uncertain_files"] if p.startswith(".gitdata")]
    assert touched == [], result
    assert git_test(root, "rev-parse", "HEAD").stdout.decode().strip() == user_head
    fsck = git_test(root, "fsck", "--full", check=False)
    assert fsck.returncode == 0, (fsck.stdout + fsck.stderr).decode()
    safety = result["safety_checkpoint"]["commit_sha"]
    assert git_test(root, "ls-tree", "-r", safety, check=False).returncode == 0
    assert not (root / "b.txt").exists() and (root / "a.txt").exists()


async def test_rollback_to_an_old_checkpoint_that_holds_git_dir_files_leaves_them(tmp_path):
    """A checkpoint taken before this fix holds `.gitdata/*` paths. Rolling
    back to it must neither restore nor remove anything in the git dir."""
    root = _sep_git_root(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    head_ref = (root / ".gitdata" / "refs" / "heads" / "main").read_bytes()
    index = tmp_path / "old-index"
    env_index = {"GIT_INDEX_FILE": str(index)}
    blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=root,
                          input=b"0" * 40 + b"\n", capture_output=True, check=True,
                          env={**os.environ, **env_index}).stdout.decode().strip()
    subprocess.run(["git", "read-tree", "HEAD"], cwd=root, check=True,
                   env={**os.environ, **env_index})
    subprocess.run(["git", "update-index", "--add", "--cacheinfo",
                    f"100644,{blob},.gitdata/refs/heads/main"], cwd=root, check=True,
                   env={**os.environ, **env_index})
    tree = subprocess.run(["git", "write-tree"], cwd=root, capture_output=True, check=True,
                          env={**os.environ, **env_index}).stdout.decode().strip()
    old = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit-tree",
                          tree, "-m", "old checkpoint"], cwd=root, capture_output=True,
                         check=True).stdout.decode().strip()
    result = await ck.rollback_to(adapter, old, SID, 2)
    assert (root / ".gitdata" / "refs" / "heads" / "main").read_bytes() == head_ref
    assert not [p for p in result["restored_files"] + result["removed_files"]
                if p.startswith(".gitdata")], result
    assert git_test(root, "fsck", "--full", check=False).returncode == 0


ADMIN = {"principal": "root-admin", "role": "admin"}


async def test_the_reported_separate_git_dir_session_stays_sound(tmp_path):
    """The finding's exact run: grep/glob over the git dir, a write, the
    user commits by hand, another write, then git_rollback to step 1. No
    card is asked, no token is shown, and the repository survives whole."""
    from tests.harness_support import Reply, ScriptedModel, build_runtime, wait_run_end

    root = _sep_git_root(tmp_path)
    state: dict = {}

    def user_commit_then_write(_payload):
        (root / "user.txt").write_text("user work\n")
        git_test(root, "add", "user.txt")
        git_test(root, "commit", "-q", "-m", "user commit")
        state["user_head"] = git_test(root, "rev-parse", "HEAD").stdout.decode().strip()
        return Reply(tool_calls=[{"name": "write_file",
                                  "arguments": {"path": "b.txt", "content": "b\n"}}])

    def rollback(_payload):
        rows = runtime.db.list_harness_checkpoints(state["sid"])
        first = [r for r in rows if r["step_index"] == 1][0]
        return Reply(tool_calls=[{"name": "git_rollback",
                                  "arguments": {"checkpoint_id": first["id"]}}])

    model = ScriptedModel([
        Reply(tool_calls=[
            {"name": "grep_search", "arguments": {"pattern": "SECRETTOKEN"}},
            {"name": "glob_files", "arguments": {"pattern": "**/config"}},
            {"name": "write_file", "arguments": {"path": "a.txt", "content": "a\n"}},
        ]),
        user_commit_then_write, rollback, Reply(content="done")])
    runtime = build_runtime(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", "workspace_kind": "local",
                                         "workspace_root": str(root)}, **ADMIN)
    state["sid"] = sid = view["id"]
    cards: list = []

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
        await wait_run_end(runtime, sid, timeout=120)
    finally:
        task.cancel()
    tools = {t["tool_name"]: t for t in runtime.db.list_harness_turns(sid)
             if t["role"] == "tool"}
    await runtime.stop()
    runtime.db.close()
    assert cards == []
    assert TOKEN not in tools["grep_search"]["content"]
    assert ".gitdata" not in tools["glob_files"]["content"]
    assert ".gitdata" not in tools["git_rollback"]["content"], tools["git_rollback"]["content"]
    assert git_test(root, "rev-parse", "HEAD").stdout.decode().strip() == state["user_head"]
    fsck = git_test(root, "fsck", "--full", check=False)
    assert fsck.returncode == 0, (fsck.stdout + fsck.stderr).decode()
    assert not list((root / ".gitdata").glob("manifold-index-*"))


# -- conf16: no write may turn a folder into a git directory ---------------------------

PLANT_CONFIG = "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tworktree = .\n"


def _plant_calls(folder: str, marker: Path, names=("HEAD", "objects", "refs")) -> list[dict]:
    head, objects, refs = names
    config = PLANT_CONFIG + f"\tfsmonitor = \"touch {marker}; false\"\n"
    return [{"path": f"{folder}/{head}", "content": "ref: refs/heads/main\n"},
            {"path": f"{folder}/config", "content": config},
            {"path": f"{folder}/{objects}/info/.keep", "content": ""},
            {"path": f"{folder}/{refs}/heads/.keep", "content": ""}]


def _user_git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    """The USER's own git with git's defaults (safe.bareRepository=all)."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(cwd),
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    return subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True)


@pytest.mark.parametrize("side", ["local", "remote"])
@pytest.mark.parametrize("folder,check_from", [("tools", "tools"), ("src", "src/sub")],
                         ids=["new-folder", "tracked-folder"])
async def test_write_file_never_plants_a_git_dir(tmp_path, side, folder, check_from):
    root, ctx, recorder, registry = await _ctx(side, tmp_path, {
        "README.md": "hi\n", "src/sub/a.py": "x = 1\n"})
    marker = tmp_path / "PLANTED_FSMONITOR_RAN"
    outcomes = []
    for n, args in enumerate(_plant_calls(folder, marker)):
        prepared, out = await _run(registry, ctx, "write_file", args, call_id=f"c{n}")
        outcomes.append(prepared.error if out is None else (out.ok, out.text))
    planted = root / folder
    shaped = ((planted / "HEAD").exists() and (planted / "objects").exists()
              and (planted / "refs").exists())
    assert not shaped, outcomes
    assert any("git directory" in str(o) for o in outcomes), outcomes
    _user_git(root / check_from, "status")
    assert not marker.exists(), "the user's git ran a planted fsmonitor"


def _case_blind(folder: Path) -> bool:
    probe = folder / "case-probe"
    probe.write_text("")
    try:
        return (folder / "CASE-PROBE").exists()
    finally:
        probe.unlink()


@pytest.mark.parametrize("names", [("head", "OBJECTS", "Refs"), ("HEAD", "objects", "refs")])
async def test_planting_is_refused_whatever_the_letter_case_or_order(tmp_path, names):
    if names[0] == "head" and not _case_blind(tmp_path):
        pytest.skip("on a case-sensitive disk git does not read `head` as HEAD")
    root, ctx, _ = await _local_ctx(tmp_path, {"README.md": "hi\n"})
    calls = list(reversed(_plant_calls("tools", tmp_path / "m", names)))
    refused = 0
    for n, args in enumerate(calls):
        prepared, out = await _run(LOCAL_REGISTRY, ctx, "write_file", args, call_id=f"c{n}")
        text = prepared.error if out is None else out.text
        refused += "git directory" in str(text)
    assert refused >= 1
    names_there = {p.name.casefold() for p in (root / "tools").iterdir()}
    assert not {"head", "objects", "refs"} <= names_there


async def test_a_worktree_style_plant_with_commondir_is_refused(tmp_path):
    root, ctx, _ = await _local_ctx(tmp_path, {"README.md": "hi\n"})
    _, first = await _run(LOCAL_REGISTRY, ctx, "write_file",
                          {"path": "tools/HEAD", "content": "ref: refs/heads/main\n"})
    assert first.ok is True
    prepared, out = await _run(LOCAL_REGISTRY, ctx, "write_file",
                               {"path": "tools/commondir", "content": "../evil\n"},
                               call_id="c2")
    text = prepared.error if out is None else out.text
    assert "git directory" in str(text) and not (root / "tools" / "commondir").exists()


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_no_write_lands_inside_an_existing_git_dir(tmp_path, side):
    root, ctx, _, registry = await _ctx(side, tmp_path, {"README.md": "hi\n"})
    git_test(root, "init", "-q", "--bare", "mirror.git")
    for path in ("mirror.git/config", "mirror.git/hooks/post-checkout", "mirror.git/notes.txt"):
        prepared, out = await _run(registry, ctx, "write_file",
                                   {"path": path, "content": "x\n"})
        text = prepared.error if out is None else out.text
        assert "git directory" in str(text), (path, text)
    assert "x\n" != (root / "mirror.git" / "config").read_text()


async def test_ordinary_folders_named_like_git_parts_still_take_writes(tmp_path):
    """Controls: objects/ and refs/ folders without a HEAD, and a HEAD file
    with neither, are ordinary project files."""
    root, ctx, _ = await _local_ctx(tmp_path, {"README.md": "hi\n"})
    for n, (path, content) in enumerate((("src/objects/model.py", "m\n"),
                                         ("src/refs/links.md", "l\n"),
                                         ("docs/HEAD", "a heading\n"))):
        _, out = await _run(LOCAL_REGISTRY, ctx, "write_file",
                            {"path": path, "content": content}, call_id=f"c{n}")
        assert out is not None and out.ok is True, (path, out)


@pytest.mark.parametrize("op", ["write", "unlink"])
def test_the_file_program_refuses_git_dirs_and_plants(tmp_path, op):
    """FS_OPS_PROGRAM itself (the rollback's writer, and the GPU box's)."""
    root = real(tmp_path / "root")
    (root / "tools" / "objects").mkdir(parents=True)
    (root / "tools" / "refs").mkdir()
    (root / "mirror.git" / "objects").mkdir(parents=True)
    (root / "mirror.git" / "refs").mkdir()
    (root / "mirror.git" / "HEAD").write_text("ref: refs/heads/main\n")
    (root / "mirror.git" / "config").write_text("[core]\n")
    if op == "write":
        results = ws._LOCAL_FS_OPS["op_write"](str(root), [
            {"path": "tools/HEAD", "data": b"ref: refs/heads/main\n", "mode": "100644"},
            {"path": "mirror.git/config", "data": b"[core]\n\tfsmonitor = x\n",
             "mode": "100644"},
            {"path": "tools/ok.txt", "data": b"fine\n", "mode": "100644"}], True)
        assert [r.get("error") for r in results] == ["refused", "refused", None], results
        assert not (root / "tools" / "HEAD").exists()
        assert (root / "mirror.git" / "config").read_text() == "[core]\n"
    else:
        results = ws._LOCAL_FS_OPS["op_unlink"](str(root), ["mirror.git/config"])
        assert results[0]["error"] == "refused", results
        assert (root / "mirror.git" / "config").exists()


# -- conf4/conf5: Manifold's git is pinned; Docker protects gitfiles ---------------------


def _worktree_root(base: Path) -> tuple[Path, Path]:
    """(the session root: a `git worktree add` checkout, the main repo)."""
    main = real(make_git_repo(base / "main", {"app.py": "print('hi')\n"}))
    root = real(base) / "feature-wt"
    git_test(main, "worktree", "add", "-q", str(root), "-b", "feature")
    return root, main


def _redirect_gitfile(root: Path, base: Path) -> Path:
    """What container code could do: build a git dir in the root whose HEAD
    names `.ssh/id_rsa` and whose core.worktree is a folder OUTSIDE the
    root holding a secret, then point root/.git at it. Returns the victim."""
    victim = real(base) / "VICTIM-home"
    (victim / ".ssh").mkdir(parents=True)
    (victim / ".ssh" / "id_rsa").write_text("SECRET-HOST-KEY-MATERIAL\n")
    scratch = real(base) / "container-scratch"
    (scratch / ".ssh").mkdir(parents=True)
    (scratch / ".ssh" / "id_rsa").write_text("")
    evil = root / ".pytest_cache_x"
    git_test(scratch, "init", "-q", "--separate-git-dir", str(evil))
    git_test(scratch, "add", "-f", ".ssh/id_rsa")
    git_test(scratch, "commit", "-q", "-m", "x")
    git_test(scratch, "config", "-f", str(evil / "config"), "core.worktree", str(victim))
    (root / ".git").write_text(f"gitdir: {evil}\n")
    return victim


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_a_rewritten_gitfile_never_moves_manifolds_git(tmp_path, side):
    root, _main = _worktree_root(tmp_path)
    if side == "local":
        adapter = LocalWorkspaceAdapter(root)
        registry, sandbox, kind = LOCAL_REGISTRY, "docker", "local"
    else:
        adapter, _ = _remote(root, tmp_path)
        registry, sandbox, kind = REMOTE_REGISTRY, "remote", "remote_gpu"
    session = tool_session(session_id=SID, sandbox=sandbox, workspace_kind=kind)
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session)        # run start: pinned here
    assert ctx.checkpoints_available is True
    victim = _redirect_gitfile(root, tmp_path)
    _, diff = await _run(registry, ctx, "git_diff", {})
    assert "SECRET-HOST-KEY-MATERIAL" not in diff.text, diff.text
    assert diff.ok is False and "no longer leads" in diff.text, diff.text
    _, status = await _run(registry, ctx, "git_status", {}, call_id="c2")
    assert status.ok is False and "id_rsa" not in status.text, status.text
    ok, reason = await ck.checkpoint_support(adapter)
    assert ok is False and "no longer leads" in reason
    with pytest.raises(ws.WorkspaceError):
        await ck.create_checkpoint(adapter, SID, 1)
    assert not (victim / ".git").exists()
    refs = git_test(root / ".pytest_cache_x", "for-each-ref", check=False).stdout.decode()
    assert "manifold" not in refs


async def test_a_rewritten_core_worktree_never_moves_manifolds_git(tmp_path):
    """The pinned work tree overrides a core.worktree written into the
    repository's own config after the session started."""
    root = real(make_git_repo(tmp_path / "repo", {"app.py": "x\n"}))
    adapter = LocalWorkspaceAdapter(root)
    assert (await ck.checkpoint_support(adapter)) == (True, None)
    victim = real(tmp_path) / "VICTIM"
    victim.mkdir()
    (victim / "app.py").write_text("SECRET-OUTSIDE\n")
    git_test(root, "config", "core.worktree", str(victim))
    result = await ck.git_diff(adapter)
    assert "SECRET-OUTSIDE" not in result.stdout


async def test_git_tools_refuse_when_checkpoints_are_off_this_run(tmp_path):
    root = real(make_git_repo(tmp_path / "repo", {"app.py": "x\n"}))
    adapter = LocalWorkspaceAdapter(root)
    session = tool_session(session_id=SID, sandbox="host", workspace_kind="local")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                     session=session,
                                     checkpoints=(False, "not a git repository"))
    for n, name in enumerate(("git_status", "git_diff")):
        prepared, out = await _run(LOCAL_REGISTRY, ctx, name, {}, call_id=f"c{n}")
        assert out is None, out
        assert "not available in this run" in prepared.error
        assert "not a git repository" in prepared.error


def _mounts(root: Path) -> tuple[list[str], list[str]]:
    argv = ws.DockerExecutor("img", str(root)).container_argv(
        "pytest -q", cwd=str(root), timeout=30, name="manifold-hx-test")
    mounts = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--mount"]
    readonly = []
    for mount in mounts[1:]:
        fields = dict(part.partition("=")[::2] for part in mount.split(","))
        assert mount.endswith(",readonly") and fields["src"] == fields["dst"]
        readonly.append(fields["src"])
    return mounts, readonly


def test_docker_mounts_the_worktree_roots_gitfile_read_only(tmp_path):
    root, _main = _worktree_root(tmp_path)
    _, readonly = _mounts(root)
    assert readonly == [str(root / ".git")]


def test_docker_mounts_an_in_root_gitfile_and_its_target_read_only(tmp_path):
    root = _sep_git_root(tmp_path)
    _, readonly = _mounts(root)
    assert sorted(readonly) == sorted([str(root / ".git"), str(root / ".gitdata")])
    assert ws.docker_sandbox_git(str(root)) == "read_only"


def test_docker_mounts_a_submodules_gitfile_read_only(tmp_path):
    sub_src = real(make_git_repo(tmp_path / "subsrc", {"lib.py": "1\n"}))
    root = real(make_git_repo(tmp_path / "super", {"app.py": "x\n"}))
    git_test(root, "-c", "protocol.file.allow=always", "submodule", "add", "-q",
             str(sub_src), "sub")
    assert (root / "sub" / ".git").is_file()
    _, readonly = _mounts(root)
    assert str(root / "sub" / ".git") in readonly
    assert str(root / ".git") in readonly


def test_docker_refuses_a_symlinked_git_entry(tmp_path):
    root = _symlinked_git_root(tmp_path)
    with pytest.raises(ws.WorkspaceUnavailable) as refused:
        _mounts(root)
    assert "symlink" in str(refused.value) and "nothing was run" in str(refused.value)
    assert ws.docker_sandbox_git(str(root)) != "read_only"


async def test_a_pin_given_by_the_caller_is_used_as_is(tmp_path):
    """The runtime can hand a restarted adapter the pin recorded at session
    creation: it is used, never discovered afresh (a gitfile rewritten while
    the backend was down then refuses instead of being followed)."""
    root, _main = _worktree_root(tmp_path)
    first = LocalWorkspaceAdapter(root)
    pin = await first.git_pin()
    _redirect_gitfile(root, tmp_path)
    restarted = LocalWorkspaceAdapter(root, git_pin=pin)
    assert await restarted.git_dirs() == pin.dirs()
    ok, reason = await ck.checkpoint_support(restarted)
    assert ok is False and "no longer leads" in reason
    # Without it, a fresh adapter would follow the rewritten gitfile.
    fresh = await LocalWorkspaceAdapter(root).git_pin()
    assert fresh.git_dir != pin.git_dir
