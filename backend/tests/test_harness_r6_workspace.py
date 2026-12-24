"""Phase 119 review round 6: the workspace fixes.

conf0      Docker: a path the host calls "outside the workspace" can lead back
           into it inside the container (a recursive start above the root,
           `/proc/self/cwd`, a symlink in the workspace that leaves it), so
           such a path is not "the container's own file".
conf1      Host: an interrupt during the output settle after a command ended
           never claims everything was stopped while a detached process
           still held the output.
conf2      Host: a command whose own process had already exited keeps its
           exit code when the interrupt lands before the executor's poll.
conf3/11   GPU box: a command the stop's cancel file kept from starting is
           reported as never started, never as "exited with exit code 125".
cont0      The host/box card reason keeps DESIGN 20.3's prefix "reads outside
           the workspace: <arg>" and adds the true cause.
cont1      The root refusal for a work tree kept inside a bare repository
           says what works instead.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import subprocess
import sys
import time

import pytest

from app.harness import workspace as ws
from app.harness.tools import shell as shell_tools
from app.harness.workspace import LocalExecutor, RemoteGpuWorkspaceAdapter, SshExecutor
from tests.harness_support import (
    LocalBashConnection,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
)
from tests.test_harness_r5_workspace import (
    REMOTE_REGISTRY,
    _bare_with_worktree,
    _ctx_for,
    _mirror_repo,
    _shell,
    _validate_local,
    assert_asks,
    assert_free,
    kill_quietly,
    pid_alive,
    real,
)

SID = "hs_r6ws"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


async def _until(predicate, seconds=20.0, step=0.01):
    deadline = time.monotonic() + seconds
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting"
        await asyncio.sleep(step)


def _value(chunks: list[str], key: str) -> int:
    text = "".join(chunks)
    return int(text.split(f"{key}=", 1)[1].split("\n", 1)[0])


# =============================================================================
# conf0: Docker, a path that leads back into the workspace in the container
# =============================================================================


async def test_docker_a_path_that_leads_back_into_the_workspace_asks(tmp_path):
    """The container mounts the root at its own path, so `..` and `/` hold
    the workspace there, and /proc/self/cwd IS the workspace. The host
    resolves all of these outside the root; in Docker they used to be free
    as "the container's own file" and read .git/config unasked."""
    root = _mirror_repo(tmp_path)
    os.symlink("/proc/self/cwd/.git", root / "gitlink")   # leaves the root on the host
    ctx, registry, _ = await _ctx_for("docker", root, tmp_path)
    for command, cwd in (("grep -rn url ..", None), ("grep -rn url /", None),
                         ("rg -n url ..", None), (f"rg -n url {root.parent}", None),
                         ("grep -rn url ../..", "src"),
                         ("cat /proc/self/cwd/.git/config", None),
                         ("cat /proc/self/cwd/vendor/deps.git/config", None),
                         ("cat /proc/1/cwd/.git/config", None),
                         ("grep -rn url /proc/self/cwd", None),
                         (f"cat /proc/self/root{root}/.git/config", None),
                         ("cat /dev/fd/3", None),
                         ("cd /proc/self/cwd && cat .git/config", None),
                         ("cat gitlink/config", None)):
        prepared = await _shell(registry, ctx, command, cwd=cwd)
        assert_asks(prepared, (command, cwd))
    # Round 7: every outside path asks in Docker, as on the host (the
    # lead-back rule was got around twice), so the container's own files
    # ask too. Everything ordinary inside the workspace stays free.
    for command, cwd in (("cat /etc/os-release ../x", None), ("ls ..", None),
                         ("grep -rn x /usr/lib/python3", None)):
        assert_asks(await _shell(registry, ctx, command, cwd=cwd), (command, cwd))
    for command, cwd in (("cat src/app.py", None), ("grep -rn url src", None),
                         ("rg -n url src", None), ("grep -rn x .", "src")):
        assert_free(await _shell(registry, ctx, command, cwd=cwd), (command, cwd))


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_the_same_paths_still_ask_on_the_host_and_a_box(tmp_path, side):
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    for command in ("grep -rn url ..", "cat /proc/self/cwd/.git/config",
                    "cat /etc/os-release"):
        prepared = await _shell(registry, ctx, command)
        assert_asks(prepared, command)
        assert any(r.startswith("reads outside the workspace: ")
                   for r in prepared.risk.reasons), prepared.risk


# =============================================================================
# conf1 / conf2: the host's interrupt says only what it saw
# =============================================================================


def _detached_then_job(seconds_after: float) -> str:
    """A command that starts a detached process holding its stdout (setsid)
    and an ordinary background job, prints both pids, and exits 0."""
    detach = shlex.quote(sys.executable) + " -c " + shlex.quote(
        "import os, time; os.setsid(); time.sleep(40)")
    return (f"{detach} & echo det=$!; sleep 40 & echo job=$!; "
            f"sleep {seconds_after}; exit 0")


async def test_an_interrupt_during_the_output_settle_reports_the_detached_process(tmp_path):
    executor = LocalExecutor(kill_grace_seconds=1.0)
    infos: list = []
    chunks: list[str] = []
    task = asyncio.ensure_future(executor.run(
        _detached_then_job(0.2), cwd=str(tmp_path), timeout=60,
        on_start=infos.append, on_output=chunks.append))
    await _until(lambda: "job=" in "".join(chunks) and "det=" in "".join(chunks))
    detached, job = _value(chunks, "det"), _value(chunks, "job")
    try:
        # The command exits, its job is stopped as a leftover, and the
        # executor then waits (up to 2 s) for the output the detached
        # process still holds. Interrupt in that wait.
        await _until(lambda: not pid_alive(job))
        await asyncio.sleep(0.3)
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        info = infos[0]
        assert info.ended_before_stop is True and info.exit_code_before_stop == 0
        assert pid_alive(detached)
        assert info.escaped is True and info.stop_confirmed is not True, info
        note = shell_tools.interrupted_note("host", info)
        assert "may still be running" in note, note
        assert "Everything it left running" not in note, note
    finally:
        kill_quietly(detached)
        kill_quietly(job)


async def test_a_command_that_exited_before_the_executor_noticed_keeps_its_exit_code(
        tmp_path, monkeypatch):
    """A background job holds the pipes, so the exit is seen only at the
    next poll (up to 0.5 s later). An interrupt in that gap used to be
    reported as "stopped while running, may have partly run".

    A newer Python tells of the exit at once, and the gap is a few steps of
    the loop. So wait() does here what the older ones do: it waits for the
    pipes too."""
    executor = LocalExecutor(kill_grace_seconds=1.0)
    infos: list = []
    chunks: list[str] = []

    async def also_for_the_pipes(proc, wait=asyncio.subprocess.Process.wait):
        code = await wait(proc)
        while infos and proc.pid == infos[0].pid and pid_alive(_value(chunks, "job")):
            await asyncio.sleep(0.01)
        return code
    monkeypatch.setattr(asyncio.subprocess.Process, "wait", also_for_the_pipes)
    built = tmp_path / "built.txt"
    task = asyncio.ensure_future(executor.run(
        f"sleep 40 & echo job=$!; sleep 1.2; echo built > {built}; exit 3",
        cwd=str(tmp_path), timeout=60, on_start=infos.append, on_output=chunks.append))
    await _until(lambda: "job=" in "".join(chunks))
    job = _value(chunks, "job")
    try:
        leader = infos[0].pid
        await _until(lambda: not pid_alive(leader), step=0.005)
        await asyncio.sleep(0.02)            # the reaped exit reaches asyncio
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        info = infos[0]
        assert built.exists()
        assert info.ended_before_stop is True and info.exit_code_before_stop == 3, info
        assert info.stop_confirmed is True and not pid_alive(job)
        note = shell_tools.interrupted_note("host", info)
        assert "exit code 3" in note, note
    finally:
        kill_quietly(job)


def test_the_stopped_sentence_hedges_a_detached_process():
    info = ws.ProcessInfo(kind="local", pid=1, pgid=1)
    info.ended_before_stop, info.exit_code_before_stop = True, 0
    info.stop_confirmed = True
    note = shell_tools.interrupted_note("host", info)
    assert "except any process that detached" in note, note


async def test_a_stop_of_a_session_that_is_already_gone_signals_nothing(tmp_path,
                                                                       monkeypatch):
    """Once the command's own process has exited and its session is empty,
    its id may be reused by an unrelated process: nothing is signalled."""
    executor = LocalExecutor(kill_grace_seconds=0.5)
    proc = await asyncio.create_subprocess_exec("/bin/sh", "-c", "exit 0",
                                                start_new_session=True)
    await proc.wait()
    sent: list = []
    monkeypatch.setattr(ws, "_signal_session", lambda sid, sig: sent.append((sid, sig)))
    assert await executor._stop_session(proc, proc.pid) is True
    assert sent == []


# =============================================================================
# conf3 / conf11: a command the cancel file kept from starting never started
# =============================================================================


class _StopReadsLate(LocalBashConnection):
    """A loaded box: the stop's read of the pidfile waits until the pidfile
    exists (and 0.1 s more), and removing a pidfile takes a second. That
    forces an order the code allows: the stop's cancel file, then the new
    session's pidfile and its look for the cancel file (it refuses), then
    the stop's read, which finds the session's first process gone."""

    def __init__(self, workdir):
        super().__init__(workdir)
        cat = self.bin / "cat"
        cat.write_text(
            '#!/bin/sh\n'
            'case "$1" in *.pid) n=0; while [ ! -s "$1" ] && [ $n -lt 500 ]; do '
            'sleep 0.01; n=$((n+1)); done; sleep 0.1;; esac\n'
            'exec /bin/cat "$@"\n')
        cat.chmod(0o755)
        rm = self.bin / "rm"
        rm.write_text('#!/bin/sh\ncase "$*" in *.pid*) sleep 1;; esac\nexec /bin/rm "$@"\n')
        rm.chmod(0o755)


async def test_a_command_the_cancel_file_kept_from_starting_claims_nothing_it_cannot_know(
        tmp_path):
    root = real(make_git_repo(tmp_path / "repo"))
    conn = _StopReadsLate(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r6", session_id=SID,
                           kill_grace_seconds=0.5)
    adapter = RemoteGpuWorkspaceAdapter("i-r6", str(root), executor,
                                        allowed_roots=(str(real(tmp_path)),))
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu",
                           gated=())
    ctx, recorder = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                            session=session)
    marker = tmp_path / "ran.txt"
    prepared = await REMOTE_REGISTRY.prepare(
        tool_call("run_shell", {"command": f"echo ran > {marker}; sleep 30"}), ctx)
    assert prepared.error is None
    task = asyncio.ensure_future(REMOTE_REGISTRY.execute(prepared, ctx))
    await _until(lambda: bool(recorder.starts) or task.done(), step=0.001)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    info = recorder.starts[-1]
    assert not marker.exists(), "the command ran"
    assert info.exit_code_before_stop is None, info
    # Round 14: the `.refused` mark could also have been written by a
    # command that ran, so the result does not say "never started": the
    # runtime's generic wording applies (ok false at a confirmed stop: the
    # command did not finish; ok null only when its process had already
    # exited with no exit code kept), and the audit row
    # records no `started` fact (the 125 is still never kept as an exit code).
    text = REMOTE_REGISTRY.interrupted_text(prepared)
    assert text is None, text
    assert prepared.extra.get("interrupted_ok") is None
    rows = recorder.audit_rows("harness_shell")
    assert rows and rows[-1].get("ok") is None and "started" not in rows[-1], rows
    # The wrapper removes its marker with the pidfile.
    await _until(lambda: not list((conn.home / ".manifold").rglob("*.refused")))


def _run_wrapper(conn, command: str, nonce: str) -> subprocess.CompletedProcess:
    return subprocess.run(["/bin/bash", "-c", command], env=conn.env(),
                          input=f"{nonce}\n".encode(), capture_output=True, timeout=30)


def test_the_wrapper_says_when_the_cancel_file_kept_the_command_from_starting(tmp_path):
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-r6", session_id=SID)
    marker = tmp_path / "ran.txt"
    nonce = "0123456789abcdef"
    folder = conn.home / ".manifold" / "harness" / SID
    folder.mkdir(parents=True)
    (folder / "abc123.pid.cancel").write_text("")
    command = executor.wrap(f"echo ran > {marker}", cwd=str(tmp_path), timeout=20,
                            env=None, handle="abc123")
    done = _run_wrapper(conn, command, nonce)
    assert done.returncode == 125 and not marker.exists()
    _, status, code = ws._read_end_line(done.stderr, nonce)
    assert (status, code) == (b"cancelled", 125), done.stderr
    assert sorted(p.name for p in folder.iterdir()) == []
    # A command that exits 125 by itself is not "cancelled".
    done = _run_wrapper(conn, executor.wrap("exit 125", cwd=str(tmp_path), timeout=20,
                                            env=None, handle="def456"), nonce)
    assert done.returncode == 125
    _, status, code = ws._read_end_line(done.stderr, nonce)
    assert (status, code) == (b"none", 125), done.stderr


def test_the_note_for_a_command_that_never_started_on_a_box():
    info = ws.ProcessInfo(kind="remote", pidfile="x")
    info.never_started = True
    info.ended_before_stop = True          # the stop found its first process gone
    info.stop_confirmed = True
    assert shell_tools.interrupted_note("remote", info) == \
        shell_tools.TEXT_NEVER_STARTED_REMOTE


# =============================================================================
# cont0: the host/box reason keeps the 20.3 prefix and says the true cause
# =============================================================================


@pytest.mark.parametrize("side", ["local", "remote"])
async def test_the_outside_reason_names_the_true_cause(tmp_path, side):
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    expected = {
        "cat .git/config":
            "reads outside the workspace: .git/config (a git directory)",
        "cat src/*.py":
            "reads outside the workspace: src/*.py "
            "(a glob or expansion: cannot tell what it reads)",
        "cat link/../README.md":
            "reads outside the workspace: link/../README.md "
            "(`..` after a symlink: cannot tell what it reads)",
        "cat ../outside.txt": "reads outside the workspace: ../outside.txt",
    }
    for command, reason in expected.items():
        prepared = await _shell(registry, ctx, command)
        assert prepared.risk.reasons == [reason], (command, prepared.risk.reasons)


async def test_docker_reasons_say_the_cause_too(tmp_path):
    # Round 7: Docker uses the host's words (one table for every sandbox).
    root = _mirror_repo(tmp_path)
    ctx, registry, _ = await _ctx_for("docker", root, tmp_path)
    expected = {
        "cat .git/config": "reads outside the workspace: .git/config (a git directory)",
        "cat src/*.py": "reads outside the workspace: src/*.py "
                        "(a glob or expansion: cannot tell what it reads)",
        "cat link/../README.md":
            "reads outside the workspace: link/../README.md "
            "(`..` after a symlink: cannot tell what it reads)",
    }
    for command, reason in expected.items():
        prepared = await _shell(registry, ctx, command)
        assert prepared.risk.reasons == [reason], (command, prepared.risk.reasons)


# =============================================================================
# cont1: the root refusal says what works
# =============================================================================


def test_the_refusal_for_a_work_tree_inside_a_bare_repository_says_what_works(tmp_path):
    allowed = real(tmp_path) / "work"
    allowed.mkdir()
    bare, worktree = _bare_with_worktree(allowed)
    with pytest.raises(ws.RootRefused) as inside:
        _validate_local(worktree, allowed, tmp_path)
    message = inside.value.message
    assert "open a work tree of the repository instead" not in message, message
    assert "outside" in message and str(bare) in message, message
    # A root that IS a git directory keeps the old advice.
    with pytest.raises(ws.RootRefused) as itself:
        _validate_local(bare, allowed, tmp_path)
    assert "open a work tree of the repository instead" in itself.value.message
