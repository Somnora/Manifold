"""Cancelling jobs in any state, including running servers.

Field gap (distill-loop test): /tasks/{id}/cancel only accepted auto-managed
jobs, so a vllm-serve started from the Jobs page could not be stopped
through Manifold at all - the documented serve-then-train flow required a
manual `docker stop` over SSH.
"""

import pytest

from app.connections import ConnectionState
from app.dispatcher import Dispatcher
from app.lambda_api import MockLambdaClient
from app.orchestrator import LaunchRejected, Orchestrator
from app.task_queue import SQLiteTaskQueue
from tests.conftest import make_settings, mock_connect_fn


class StopConn:
    def __init__(self):
        self.commands: list[str] = []
        self.state = ConnectionState.CONNECTED

    async def run(self, command, **kwargs):
        self.commands.append(command)
        return 0, "", ""


@pytest.fixture
def rig(tmp_path, db):
    settings = make_settings(tmp_path)
    orch = Orchestrator(settings, MockLambdaClient(), db,
                        connect_fn=mock_connect_fn)
    queue = SQLiteTaskQueue(db)
    d = Dispatcher(settings, orch, queue, {}, db, MockLambdaClient())
    return d, orch, queue


async def test_cancel_queued_manual_task(rig):
    d, _, queue = rig
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    result = await d.cancel_task(task_id)
    assert result == {"cancelled": task_id}
    task = queue.get(task_id)
    assert task["status"] == "failed"
    assert task["error"] == "cancelled by user"


async def test_the_launch_of_a_cancelled_deploy_is_named(rig):
    """It went on without a word, and its GPU came up for nobody (Phase 248)."""
    d, orch, queue = rig
    launch = orch.db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=129)
    first, second = [queue.enqueue(template="vllm-serve", parameters={},
                                   target_launch_id=launch) for _ in range(2)]
    status = orch.db.get_launch(launch)["status"]
    assert await d.cancel_task(first) == {"cancelled": first, "launch": {
        "id": launch, "status": status, "instance_id": None}}
    assert orch.db.get_launch(launch)["status"] == status       # said, not ended
    orch.db.update_launch(launch, status="failed")
    assert await d.cancel_task(second) == {"cancelled": second}


async def test_cancel_running_task_stops_the_container(rig):
    d, orch, queue = rig
    task_id = queue.enqueue(template="vllm-serve", parameters={})
    queue.mark_running(task_id, "i-serve")
    conn = StopConn()
    orch.connections["i-serve"] = conn

    result = await d.cancel_task(task_id)
    assert result == {"cancelled": task_id}
    # The stop command covers a live container (rm -f) AND a job still in
    # image-pull (pkill of the docker client, self-match-proof brackets).
    stop = conn.commands[0]
    assert f"docker rm -f manifold-task-{task_id}" in stop
    assert f"pkill -f '[m]anifold-task-{task_id}'" in stop
    # Task is still 'running' until the container's death settles it through
    # the normal funnel - which now labels it as a user cancel.
    assert queue.get(task_id)["status"] == "running"
    d._finish_task(task_id, exit_code=137, output_paths=[],
                   error="container exited 137")
    task = queue.get(task_id)
    assert task["status"] == "failed"
    assert task["error"] == "cancelled by user"
    log = " ".join(r["line"] for r in queue.get_logs(task_id))
    assert "stop requested by user" in log


async def test_cancel_running_without_connection_is_409(rig):
    d, _, queue = rig
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-gone")
    with pytest.raises(LaunchRejected) as exc:
        await d.cancel_task(task_id)
    assert exc.value.status_code == 409


async def test_cancel_finished_task_is_409(rig):
    d, _, queue = rig
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-x")
    queue.mark_finished(task_id, exit_code=0, output_paths=[])
    with pytest.raises(LaunchRejected) as exc:
        await d.cancel_task(task_id)
    assert exc.value.status_code == 409


async def test_cancel_unknown_task_is_404(rig):
    d, _, _ = rig
    with pytest.raises(LaunchRejected) as exc:
        await d.cancel_task("nope")
    assert exc.value.status_code == 404


async def test_uncancelled_failures_keep_their_real_error(rig):
    # The cancel label must ONLY apply to jobs the user actually stopped.
    d, _, queue = rig
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-x")
    d._finish_task(task_id, exit_code=1, output_paths=[],
                   error="container exited 1")
    assert queue.get(task_id)["error"] == "container exited 1"


async def test_stop_does_not_wait_out_a_task_that_lost_its_cancel(rig):
    """Python 3.11's asyncio.wait_for (inside ManagedConnection.run)
    returns the command's result and drops a cancel that lands just as
    the command finishes. A dispatched task then carried on (the GPU
    preflight slept its poll interval), and stop() waited it out: the
    backend's shutdown took 5 seconds and the test harness's lifespan
    timeout failed about one run in four of tests/test_premerge_bridge.
    stop() now cancels again until the task is done."""
    import asyncio
    d, _, _ = rig

    async def loses_one_cancel():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            pass                 # what 3.11's wait_for does in that race
        await asyncio.sleep(30)

    task = asyncio.create_task(loses_one_cancel())
    await asyncio.sleep(0)
    d._dispatching["t-lost-cancel"] = task
    loop = asyncio.get_running_loop()
    started = loop.time()
    await asyncio.wait_for(d.stop(), timeout=5)
    assert loop.time() - started < 2
    assert task.cancelled()


async def test_stop_lets_the_secret_env_file_removal_finish(rig):
    """Review, round three. stop()'s repeated cancel (above) also landed
    inside the dispatched task's `finally`, where _remove_secret_file runs
    `rm -f` over SSH on the job's 0600 env-file of secrets. The second
    cancel aborted the rm and left the file on the box. A task in that
    step is now left to finish it; one that lost its cancel anywhere else
    is still cancelled again."""
    import asyncio
    d, _, _ = rig

    class SlowConn(StopConn):
        """An SSH round trip of 0.3 s, like a real box far away."""

        def __init__(self):
            super().__init__()
            self.finished: list[str] = []

        async def run(self, command, **kwargs):
            self.commands.append(command)
            await asyncio.sleep(0.3)
            self.finished.append(command)
            return 0, "", ""

    conn = SlowConn()

    async def dispatched():
        # The shape of _run_task: the job, then the finally that removes
        # the secret env-file from the box.
        try:
            await asyncio.sleep(30)          # the job, or its image pull
        finally:
            await d._remove_secret_file(conn, "/tmp/manifold-secret-x.env")

    task = asyncio.create_task(dispatched())
    await asyncio.sleep(0)
    d._dispatching["t-secret"] = task
    await asyncio.wait_for(d.stop(), timeout=5)
    assert conn.finished == ["rm -f /tmp/manifold-secret-x.env"]
    assert task.cancelled()
    assert d._cleaning_up == set()


# -- the stop against the real wrapper, in a real shell ---------------------------
#
# Phase 118 review, round two. The stop (stop_task_command) SIGTERMs the
# job's wrapper shell too: its pkill pattern matches the container name in
# that shell's command line. Killed outright, the wrapper never killed its
# `tail -F`, which still held the session's stdout, so the stream never
# ended and the stopped task stayed 'running' for as long as the backend
# ran. The mock SSH connection cannot show this (it ends a stream on
# `docker rm -f` by fiat), so these run the REAL wrapper and the REAL stop
# in bash, with a stand-in docker on PATH and a pipe where the SSH channel
# would be. No network, nothing outside tmp_path.

import asyncio
import os
import shutil
import signal
import subprocess
import uuid

from app.dispatcher import stop_task_command, wrap_remote_command

needs_a_shell = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("bash", "pkill", "nohup", "tail")),
    reason="needs bash, pkill, nohup and tail")

FAKE_DOCKER = """#!/bin/bash
# A stand-in docker CLI. `run` is a container that runs until `rm -f`
# removes it. Nothing here touches the network.
state={state}
case "$1" in
  run)
    name=""; prev=""
    for arg in "$@"; do
      [ "$prev" = "--name" ] && name="$arg"
      prev="$arg"
    done
    echo "container $name started"
    touch "$state/$name.running"
    while [ -f "$state/$name.running" ]; do sleep 0.1; done
    exit 137 ;;
  rm)
    rm -f "$state/$3.running" ;;
esac
"""


def fake_docker_env(tmp_path) -> tuple[dict, object]:
    """(environment with the stand-in docker first on PATH, its state dir)."""
    bin_dir, state = tmp_path / "bin", tmp_path / "state"
    bin_dir.mkdir()
    state.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER.format(state=state))
    docker.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    return env, state


class _LocalStderr:
    def __init__(self, stream):
        self._stream = stream

    async def read(self) -> str:
        return (await self._stream.read()).decode()


class LocalProcess:
    """What Dispatcher._stream_run reads from an asyncssh process, over a
    local bash process instead."""

    def __init__(self, proc):
        self._proc = proc
        self.stdout = self._lines()
        self.stderr = _LocalStderr(proc.stderr)
        self.exit_status = None

    async def _lines(self):
        async for raw in self._proc.stdout:
            yield raw.decode()

    async def wait(self):
        code = await self._proc.wait()
        # asyncssh reports a process killed by a signal as no exit status.
        self.exit_status = code if code >= 0 else None


class LocalNode:
    """A connected node whose commands run in a local bash. Each streamed
    command gets its own session (as sshd gives it), so cleanup() can end
    everything it left behind, a stray tail included."""

    def __init__(self, env: dict):
        self.env = env
        self.state = ConnectionState.CONNECTED
        self.commands: list[str] = []
        self._sessions: list[int] = []

    def ssh_connection(self):
        return self

    async def create_process(self, command):
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=self.env, start_new_session=True)
        self._sessions.append(proc.pid)
        return LocalProcess(proc)

    async def run(self, command, timeout=None):
        self.commands.append(command)
        proc = await asyncio.create_subprocess_exec(
            "bash", "-c", command, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=self.env)
        out, err = await asyncio.wait_for(proc.communicate(), 30)
        return proc.returncode, out.decode(), err.decode()

    async def sftp_write_private(self, path, data):
        pass

    async def close(self):
        pass

    def cleanup(self) -> None:
        for pgid in self._sessions:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


async def container_started(state, task_id: str, timeout=10.0) -> None:
    marker = state / f"manifold-task-{task_id}.running"
    for _ in range(int(timeout / 0.05)):
        if marker.exists():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("the stand-in container never started")


def real_wrapper(tmp_path, task_id: str) -> tuple[str, str]:
    """(the wrapped command for a job, its log path), as dispatch builds
    them, around a docker command naming the job's container."""
    log = tmp_path / "task-logs" / f"{task_id}.log"
    wrapped = wrap_remote_command(
        f"docker run --rm --name manifold-task-{task_id} img", str(log),
        ensure_dirs=[str(log.parent)], require_mount=None)
    return wrapped, str(log)


@needs_a_shell
def test_the_stop_ends_the_real_wrappers_stream(tmp_path):
    env, state = fake_docker_env(tmp_path)
    task_id = uuid.uuid4().hex[:12]
    wrapped, log = real_wrapper(tmp_path, task_id)
    job = subprocess.Popen(["bash", "-c", wrapped], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, env=env,
                           start_new_session=True)
    try:
        asyncio.run(container_started(state, task_id))
        subprocess.run(["bash", "-c", stop_task_command(task_id)], env=env,
                       timeout=30, check=False)
        # The stream must END: without the wrapper's TERM trap the shell
        # died, its tail kept stdout open, and this timed out.
        out, _ = job.communicate(timeout=15)
        # Either is a real code (round three): 143, the wrapper's own, when
        # the stop's pkill took the runner before it wrote anything; 137,
        # the container's (killed by `docker rm -f`), when the runner wrote
        # that first. Which one is a race on the box.
        assert job.returncode in (137, 143)
        assert f"container manifold-task-{task_id} started" in out.decode()
        left = subprocess.run(["pgrep", "-f", log], capture_output=True,
                              text=True)
        assert left.stdout.strip() == "", "a process is still on the log"
    finally:
        try:
            os.killpg(job.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


@needs_a_shell
async def test_a_cancelled_running_job_settles_over_the_real_wrapper(
        rig, tmp_path):
    """cancel_task on a running job, end to end: the stop reaches the
    node, the job's stream ends, and the task settles 'cancelled by user'
    instead of streaming forever."""
    d, orch, queue = rig
    env, state = fake_docker_env(tmp_path)
    node = LocalNode(env)
    orch.connections["i-local"] = node
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-local")
    wrapped, log = real_wrapper(tmp_path, task_id)
    attempt = asyncio.create_task(d._run_attempts(
        queue.get(task_id), task_id, "i-local", node, wrapped, None, log,
        []))
    try:
        await container_started(state, task_id)
        await d.cancel_task(task_id)
        done, _ = await asyncio.wait({attempt}, timeout=15)
        assert done, "the cancelled job's stream never ended"
        row = queue.get(task_id)
        assert row["status"] == "failed"
        assert row["error"] == "cancelled by user"
        # The wrapper's TERM (143), or the container's SIGKILL (137) when
        # its runner wrote that first: both said as they are.
        assert row["exit_code"] in (137, 143)
    finally:
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)
        node.cleanup()


# -- a stop that lands after the container already ended (round three) -----------
#
# The wrapper waits up to ~3 s after the exit file appears (the rest of
# its `sleep 2` poll, then a `sleep 1`). A stop landing in that window
# (a cancel, or a cluster group's stop because a sibling failed at the
# same moment) ran the TERM trap, which exited 143 without reading the
# file: a job that had exited 0, or crashed with 3, was recorded as 143.

QUICK_DOCKER = """#!/bin/bash
# A stand-in docker CLI whose container ends on its own at once, with the
# code given. `rm -f` then finds nothing to remove. No network.
case "$1" in
  run) echo "container ran"; exit {code} ;;
  rm) exit 0 ;;
esac
"""


def quick_docker_env(tmp_path, code: int) -> dict:
    """An environment whose docker's container exits `code` at once."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(QUICK_DOCKER.format(code=code))
    docker.chmod(0o755)
    return dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")


async def exit_file_written(log: str, timeout=10.0) -> str:
    """The code the job's runner wrote to its exit file, once it has. The
    wrapper is then in its window: at least its `sleep 1` is still ahead."""
    exit_file = log.rsplit(".", 1)[0] + ".exit"
    for _ in range(int(timeout / 0.02)):
        if os.path.exists(exit_file):
            text = open(exit_file).read().strip()
            if text:
                return text
        await asyncio.sleep(0.02)
    raise AssertionError("the runner never wrote the exit file")


@needs_a_shell
@pytest.mark.parametrize("code", [0, 3])
def test_a_stop_after_the_container_ended_keeps_its_code(tmp_path, code):
    env = quick_docker_env(tmp_path, code)
    task_id = uuid.uuid4().hex[:12]
    wrapped, log = real_wrapper(tmp_path, task_id)
    job = subprocess.Popen(["bash", "-c", wrapped], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, env=env,
                           start_new_session=True)
    try:
        assert asyncio.run(exit_file_written(log)) == str(code)
        subprocess.run(["bash", "-c", stop_task_command(task_id)], env=env,
                       timeout=30, check=False)
        out, _ = job.communicate(timeout=15)
        assert job.returncode == code       # the container's own, not 143
        assert "container ran" in out.decode()
    finally:
        try:
            os.killpg(job.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


@needs_a_shell
@pytest.mark.parametrize("code", [0, 3])
async def test_a_cancel_after_the_container_ended_records_its_code(
        rig, tmp_path, code):
    """cancel_task end to end, landing in that window: the row keeps the
    container's code; the error still says it was cancelled."""
    d, orch, queue = rig
    node = LocalNode(quick_docker_env(tmp_path, code))
    orch.connections["i-local"] = node
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-local")
    wrapped, log = real_wrapper(tmp_path, task_id)
    attempt = asyncio.create_task(d._run_attempts(
        queue.get(task_id), task_id, "i-local", node, wrapped, None, log,
        []))
    try:
        assert await exit_file_written(log) == str(code)
        await d.cancel_task(task_id)
        done, _ = await asyncio.wait({attempt}, timeout=15)
        assert done, "the cancelled job's stream never ended"
        row = queue.get(task_id)
        assert row["exit_code"] == code
        assert row["status"] == "failed"
        assert row["error"] == "cancelled by user"
        logs = " ".join(r["line"] for r in queue.get_logs(task_id))
        assert f"[manifold] exited {code};" in logs
    finally:
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)
        node.cleanup()
