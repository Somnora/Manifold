"""How work on an instance ended is known also when its disk is full.

Phase 188, seen on a real Ubuntu: a job filled the disk and exited 3. The file
for its exit code was made, nothing fitted into it, and the job was recorded as
succeeded. A log folder that could not be written left a job "running" for good.

A disk that is really full needs root to make, so these tests do not have one.
They show what the answer rests on: the room for the code is taken before the
work begins, and without the file nobody says 0."""

import os
import subprocess

import pytest

from app import detached as det
from app.dispatcher import CANNOT_LOG, CANNOT_LOG_EXIT, wrap_remote_command
from tests.harness_support import LocalBashConnection
from tests.test_cancel import LocalNode, needs_a_shell, rig  # noqa: F401 - a fixture
from tests.test_detached import ended

pytestmark = needs_a_shell
as_root = pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")


def job(tmp_path, command: str) -> str:
    logs = tmp_path / "task-logs"
    return wrap_remote_command(command, str(logs / "t.log"),
                               ensure_dirs=[str(logs)], require_mount=None)


def run(wrapped: str):
    return subprocess.run(["bash", "-c", wrapped], capture_output=True, text=True,
                          timeout=30)


def test_the_room_for_a_jobs_code_is_taken_before_it_starts(tmp_path):
    logs = tmp_path / "task-logs"
    done = run(job(tmp_path, f"ls -i {logs}/t.code; wc -c < {logs}/t.code; exit 137"))
    inode, size = done.stdout.split()[0], int(done.stdout.split()[-1])
    assert done.returncode == 137
    kept = (logs / "t.exit").stat()
    # Written over in place: the same file, and not a byte longer.
    assert (str(kept.st_ino), kept.st_size) == (inode, size)
    assert (logs / "t.exit").read_text().strip() == "137"
    assert sorted(p.name for p in logs.iterdir()) == ["t.exit", "t.log"]


@as_root
def test_a_job_whose_exit_file_cannot_be_made_has_its_code(tmp_path):
    logs = tmp_path / "task-logs"
    try:
        done = run(job(tmp_path, f"echo hello; chmod 555 {logs}; exit 3"))
    finally:
        logs.chmod(0o755)
    assert (done.returncode, done.stdout) == (3, "hello\n")
    assert not (logs / "t.exit").exists()


@as_root
async def test_a_job_whose_log_cannot_be_written_does_not_run(rig, tmp_path):   # noqa: F811
    logs = tmp_path / "task-logs"
    logs.mkdir()
    logs.chmod(0o555)
    d, orch, queue = rig
    node = LocalNode(dict(os.environ))
    orch.connections["i-local"] = node
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-local")
    try:
        await d._run_attempts(queue.get(task_id), task_id, "i-local", node,
                              job(tmp_path, f"touch {tmp_path}/ran"), None,
                              f"{logs}/t.log", ["/an/output"])
    finally:
        logs.chmod(0o755)
        node.cleanup()
    row = queue.get(task_id)
    assert (row["status"], row["exit_code"]) == ("failed", CANNOT_LOG_EXIT)
    assert "did not run" in row["error"] and "ermission denied" in row["error"]
    assert not (tmp_path / "ran").exists() and not row["output_paths"]


@pytest.mark.parametrize("code", [CANNOT_LOG_EXIT, 78])
async def test_a_container_may_exit_with_these_numbers_too(rig, tmp_path, code):   # noqa: F811
    d, orch, queue = rig
    node = LocalNode(dict(os.environ))
    orch.connections["i-local"] = node
    task_id = queue.enqueue(template="gpu-smoke", parameters={})
    queue.mark_running(task_id, "i-local")
    try:
        await d._run_attempts(
            queue.get(task_id), task_id, "i-local", node,
            job(tmp_path, f"echo '{CANNOT_LOG}'; exit {code}"), None, "t.log", [])
    finally:
        node.cleanup()
    assert queue.get(task_id)["error"].startswith(f"container exited {code}. Its log ")


async def test_the_same_for_commands(tmp_path):
    conn = LocalBashConnection(tmp_path)
    handle, at = det.new_handle(), "$HOME/.manifold/detached"
    look = f'ls -i {at}/*.code; wc -c < "$(ls {at}/*.code)"; exit 4'

    async def chunks():
        yield look.encode()
    await conn.sftp_write(det.upload_sftp_path(handle), chunks())
    await conn.run(det.launch_line(handle))
    state, code, log = await ended(conn, handle)
    kept = conn.home / f".manifold/detached/{handle}.exit"
    assert (state, code) == ("exited", 4)
    assert (str(kept.stat().st_ino), kept.stat().st_size) == (
        log.split()[0], int(log.split()[-1]))
    assert not kept.with_suffix(".code").exists()


@pytest.mark.parametrize("line", [
    lambda handle: det.probe_line(handle),
    lambda handle: det.pids_alive_line({handle: 999_999_999})])
async def test_an_empty_exit_file_is_no_exit_code(tmp_path, line):
    """One from before, or from a disk that took nothing at all: the command
    has ended, and how is not known."""
    conn = LocalBashConnection(tmp_path)
    handle = det.new_handle()
    folder = conn.home / ".manifold/detached"
    folder.mkdir(parents=True)
    (folder / f"{handle}.exit").touch()
    (folder / f"{handle}.pid").write_text("999999999")
    _code, stdout, _err = await conn.run(line(handle))
    assert "VANISHED" in stdout and "EXIT" not in stdout


async def test_a_waited_for_command_whose_code_cannot_be_kept_is_not_a_success(tmp_path):
    conn = LocalBashConnection(tmp_path)
    handle = det.new_handle()
    command = f'rm "$HOME/.manifold/detached/{handle}.code"; ' \
              f'mkdir "$HOME/.manifold/detached/{handle}.code"; exit 3'
    got = det.parse_run(handle, *await conn.run(det.run_line(handle, command, 20)))
    assert got.exit_code is None, "nobody knows it"
