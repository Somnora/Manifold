"""Phase 141: a command that takes longer than somebody waits is not lost.

One Mac's records had 40 run_command calls that ended in "command timed out".
The agent got nothing of what the command had printed, the command went on
without anybody knowing, and it held one of the ten SSH channels a box has.
"""

import asyncio
import time

import pytest

from app import detached as det
from app import mcp_server
from tests.harness_support import PATIENCE_SECONDS, LocalBashConnection
from tests.test_detached import ended
from tests.test_mcp import mcp_wired, wired_app  # noqa: F401 - fixtures
from tests.test_terminal import launch_connected


async def run(conn, command, seconds=PATIENCE_SECONDS):
    handle = det.new_handle()
    got = det.parse_run(handle, *await conn.run(det.run_line(handle, command, seconds)))
    return handle, got


def files(conn):
    return sorted(p.name for p in (conn.home / ".manifold/detached").glob("*"))


@pytest.mark.parametrize("command, code, out, err", [
    ("echo out; echo err >&2; exit 3", 3, "out\n", "err\n"),
    ("printf 'no end'", 0, "no end", ""),
    ("true", 0, "", ""),
    ("no-such-program", 127, "", None),
    ("""echo "it's" '$HOME' "a  b" \\\\; cat <<'E'\nline $1 `x`\nE""",
     0, "it's $HOME a  b \\\nline $1 `x`\n", ""),
    ("cat; echo read", 0, "read\n", ""),        # nobody types: no endless wait
    ("pwd; umask", 0, None, ""),
    ("kill -9 $$", 137, "", None),
    ("echo MANIFOLD-RUN d00000000000 EXIT 0 0 0", 0, "MANIFOLD-RUN d00000000000 EXIT 0 0 0\n", ""),
])
async def test_a_command_runs_as_before(tmp_path, command, code, out, err):
    conn = LocalBashConnection(tmp_path)
    direct = await conn.run(command)
    _handle, got = await run(conn, command)
    assert got.exit_code == code and got.pid is None
    assert got.stdout == (direct[1] if out is None else out)
    if err is not None:
        assert got.stderr == err
    assert files(conn) == [], "nothing is left of a command that ended"


async def test_an_answer_does_not_wait_for_what_was_left_in_the_background(tmp_path):
    conn = LocalBashConnection(tmp_path)
    began = time.monotonic()
    _handle, got = await run(conn, "sleep 20 & echo started")
    assert got.stdout == "started\n" and time.monotonic() - began < 15


async def test_what_was_printed_so_far_and_the_rest_later(tmp_path):
    conn = LocalBashConnection(tmp_path)
    command = ('echo first; echo oh >&2; until [ -f "$HOME/go" ]; do sleep 0.1; done; '
               'echo last; exit 5')
    handle, got = await run(conn, command, seconds=1)
    assert (got.exit_code, got.stdout, got.stderr) == (None, "first\n", "oh\n")
    _code, stdout, _err = await conn.run(det.pids_alive_line({handle: got.pid}))
    assert det.parse_pids_alive(stdout) == ({handle}, {})
    (conn.home / "go").touch()
    assert await ended(conn, handle) == ("exited", 5, "first\nlast\n")
    _code, stdout, _err = await conn.run(det.probe_line(handle))
    assert det.parse_probe(stdout).errors == "oh\n"


async def test_a_command_can_be_stopped_with_all_it_started(tmp_path):
    conn = LocalBashConnection(tmp_path)
    handle, got = await run(conn, "sleep 300 & sleep 300", seconds=1)
    await conn.run(f"kill -- -{got.pid}")
    async with asyncio.timeout(PATIENCE_SECONDS):
        while (await conn.run(f"pgrep -g {got.pid}"))[1]:
            await asyncio.sleep(0.05)
    _code, stdout, _err = await conn.run(det.probe_line(handle))
    assert det.parse_probe(stdout).state in ("exited", "vanished")


async def test_of_a_long_output_both_ends_are_sent(tmp_path):
    conn = LocalBashConnection(tmp_path)
    size = 2 * det.RUN_END_BYTES + 5_000
    _handle, got = await run(
        conn, f"echo first; head -c {size - 11} /dev/zero | tr '\\0' x; echo last; "
              f"head -c {size} /dev/zero | tr '\\0' y >&2")
    assert len(got.stdout) == 2 * det.RUN_END_BYTES == len(got.stderr)
    assert got.stdout.startswith("first\nx") and got.stdout.endswith("xlast\n")
    assert (got.stdout_left_out, got.stderr_left_out) == (5_000, 5_000)


async def test_a_full_disk_can_still_be_looked_at(tmp_path):
    """Then there is no room for the output either."""
    conn = LocalBashConnection(tmp_path)
    (conn.home / ".manifold").write_text("not a folder: nothing can be written")
    _handle, got = await run(conn, "echo out; echo err >&2; exit 3")
    assert (got.exit_code, got.stdout, got.stderr) == (3, "out\n", "err\n")
    # Run directly, a command can print what looks like the first line of an
    # answer. It does not know the handle.
    line = "MANIFOLD-RUN d00000000000 EXIT 0 0 0\n"
    _handle, got = await run(conn, f"printf '%s' '{line}'; exit 3")
    assert (got.exit_code, got.stdout) == (3, line)


# -- the route -------------------------------------------------------------------


@pytest.fixture
def box(client, tmp_path, monkeypatch):
    """An instance whose commands run in a local shell."""
    instance = launch_connected(client)
    shell = LocalBashConnection(tmp_path)
    connection = client.app.state.orchestrator.connections[instance]

    async def run(command, *, timeout=120.0):
        return await shell.run(command, timeout=timeout)
    monkeypatch.setattr(connection, "run", run)
    return instance, shell


def test_the_answer_says_that_it_goes_on(client, box):
    instance, shell = box
    db = client.app.state.orchestrator.db
    got = client.post(f"/instances/{instance}/run", json={
        "command": "echo so far; echo why >&2; sleep 300", "timeout": 0.5}).json()
    assert got["exit_code"] is None and got["still_running"] is True
    assert (got["stdout"], got["stderr"]) == ("so far\n", "why\n")
    assert f"kill -- -{got['pid']}" in got["detail"]
    said = [e["detail"] for e in client.get("/audit").json()["entries"]
            if e["action"] == "instance_command"]
    assert f"still running, {got['handle']}" in said[0]

    status = client.get(f"/instances/{instance}/detached/{got['handle']}").json()
    assert (status["state"], status["log_tail"]) == ("running", "so far\n")
    assert status["stderr_tail"] == "why\n"

    client.post(f"/instances/{instance}/run",
                json={"command": f"kill -- -{got['pid']}"})
    status = client.get(f"/instances/{instance}/detached/{got['handle']}",
                        params={"wait_seconds": PATIENCE_SECONDS}).json()
    assert status["state"] in ("exited", "vanished")
    assert db.get_detached(got["handle"])["exited_at"]

    got = client.post(f"/instances/{instance}/run",
                      json={"command": "echo done; exit 2"}).json()
    assert (got["exit_code"], got["stdout"]) == (2, "done\n")
    assert "still_running" not in got and "handle" not in got


def test_what_the_box_did_not_send_is_counted_too(client, box):
    instance, _shell = box
    size = 2 * det.RUN_END_BYTES + 1_000_000
    got = client.post(f"/instances/{instance}/run", json={
        "command": f"head -c {size} /dev/zero | tr '\\0' x", "max_output_chars": 1_000}).json()
    assert got["truncated"] is True
    assert f"[... about {size - 1_000:,} characters left out ...]" in got["stdout"]


def test_a_forgotten_command_does_not_keep_the_box_awake(client, box):
    """`tail -f` never ends. run_detached is a promise to protect the box;
    this is not. That it ended is recorded all the same."""
    instance, shell = box
    state = client.app.state
    db, dispatcher = state.orchestrator.db, state.dispatcher
    got = client.post(f"/instances/{instance}/run", json={
        "command": "sleep 300", "timeout": 0.5}).json()
    probe = lambda: client.portal.call(dispatcher._probe_detached, instance, shell)  # noqa: E731
    probe()
    assert dispatcher._detached_evidence(instance) is None
    assert db.open_detached(instance) == []
    assert [r["handle"] for r in db.open_detached(instance, every=True)] == [got["handle"]]

    client.portal.call(shell.run, f"kill -- -{got['pid']}")
    deadline = time.monotonic() + PATIENCE_SECONDS
    while db.get_detached(got["handle"])["exited_at"] is None:
        assert time.monotonic() < deadline
        probe()
    assert db.open_detached(instance, every=True) == []


async def test_an_agent_gets_the_handle(mcp_wired, tmp_path, monkeypatch):
    launch = await mcp_server.launch_gpu(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        purpose="long command")
    instance = (await mcp_server.wait_for_launch(launch["launch"]["id"]))["lambda_instance_id"]
    async with asyncio.timeout(PATIENCE_SECONDS):
        while "error" in await mcp_server.run_command(instance, "true"):
            await asyncio.sleep(0.05)               # until it is connected
    shell = LocalBashConnection(tmp_path)

    async def run(command, *, timeout=120.0):
        return await shell.run(command, timeout=timeout)
    monkeypatch.setattr(mcp_wired.state.orchestrator.connections[instance], "run", run)
    got = await mcp_server.run_command(
        instance, 'until [ -f "$HOME/go" ]; do sleep 0.1; done; echo end', timeout=1)
    assert got["still_running"] is True
    (shell.home / "go").touch()
    status = await mcp_server.detached_status(instance, got["handle"], wait_seconds=50)
    assert (status["state"], status["exit_code"], status["log_tail"]) == ("exited", 0, "end\n")
