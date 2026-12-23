"""Phase 140: waiting for remote work is one call.

One Mac's records had 346 calls of wait_for_launch for 69 launches, up to 24
in a row, because each could last 50 seconds. For commands there was nothing
to wait with, so agents slept in run_command: 31 chains of up to 26 calls.
"""

import asyncio
import json
import time

import httpx
import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import Implementation

from app import detached as det
from app import mcp_server
from tests.harness_support import PATIENCE_SECONDS, LocalBashConnection
from tests.test_detached import begin, ended
from tests.test_mcp import mcp_wired, wired_app  # noqa: F401 - fixtures


class Backend:
    """Answers GET with what `says(number of the request, its parameters)`
    returns: a dict, or an exception to raise."""

    def __init__(self, monkeypatch, says):
        self.asked: list[dict] = []
        self.audited: list[dict] = []

        def handle(request):
            if request.url.path == "/audit/agent":
                self.audited.append(json.loads(request.content))
                return httpx.Response(201, json={})
            if request.url.path == "/health":
                return httpx.Response(200, json={})
            self.asked.append(dict(request.url.params))
            answer = says(len(self.asked), self.asked[-1])
            if isinstance(answer, Exception):
                raise answer
            return httpx.Response(200, json=answer)

        monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
            transport=httpx.MockTransport(handle), base_url="http://manifold.test"))


async def call_as(client_name: str, tool: str, **arguments) -> dict:
    """A tool call as a client of this name makes it, over a real session."""
    async with create_connected_server_and_client_session(
            mcp_server.mcp._mcp_server,
            client_info=Implementation(name=client_name, version="1")) as session:
        answer = await session.call_tool(tool, arguments)
    return json.loads(answer.content[0].text)


# -- how long one call lasts ---------------------------------------------------


@pytest.mark.parametrize("client, setting, longest", [
    ("claude-code", None, 1500),
    ("claude-code", "120000", 110),         # its user allows a call two minutes
    ("claude-code", "nonsense", 1500),
    ("codex-mcp-client", None, 50),
    ("claude-ai", None, 50),
])
async def test_a_call_lasts_as_long_as_its_client_lets_it(
        monkeypatch, client, setting, longest):
    monkeypatch.delenv("MCP_TOOL_TIMEOUT", raising=False)
    if setting:
        monkeypatch.setenv("MCP_TOOL_TIMEOUT", setting)
    monkeypatch.setattr(mcp_server, "PARK_SECONDS", 1e9)
    backend = Backend(monkeypatch, lambda n, asked: {"settled": True, "status": "active"})
    await call_as(client, "wait_for_launch", launch_id="l-1")
    assert float(backend.asked[0]["timeout"]) == pytest.approx(longest, abs=1)
    await call_as(client, "wait_for_launch", launch_id="l-1", timeout=7)
    assert float(backend.asked[1]["timeout"]) == pytest.approx(7, abs=1)


async def test_a_long_wait_is_many_requests_and_one_audit_row(monkeypatch):
    """The backend holds a request 300 seconds at most, and it may restart."""
    monkeypatch.setattr(mcp_server, "PARK_SECONDS", 0.01)
    slept = []
    real_sleep = asyncio.sleep

    async def sleep(seconds):
        slept.append(seconds)
        await real_sleep(0)
    monkeypatch.setattr(mcp_server.asyncio, "sleep", sleep)
    answers = [{"settled": False, "status": "booting", "error": "attempt 1 failed"},
               httpx.ReadTimeout("restarting"),
               {"settled": False, "status": "booting"},
               {"settled": True, "status": "active", "error": None}]
    backend = Backend(monkeypatch, lambda n, asked: answers[n - 1])
    got = await mcp_server.wait_for_launch("l-1")
    assert got["status"] == "active" and len(backend.asked) == 4
    assert [row["result"] for row in backend.audited] == ["ok"]
    # An app that answers at once instead of waiting is not asked at once again.
    assert slept and min(slept) > 1


async def test_a_refusal_ends_a_wait(monkeypatch):
    backend = Backend(monkeypatch, lambda n, asked: {})
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(
            201 if request.method == "POST" else 404,
            json={"detail": "task t-1 not found"})),
        base_url="http://manifold.test"))
    for wait in (mcp_server.stream_job_logs, mcp_server.stream_task_events,
                 mcp_server.harness_wait_events, mcp_server.wait_for_launch):
        assert (await wait("t-1"))["error"] == "task t-1 not found"
    assert "error" in await mcp_server.detached_status("i-1", "d1", wait_seconds=40)
    assert not backend.asked


# -- jobs ------------------------------------------------------------------------


async def test_a_job_is_waited_for_and_read_once(mcp_wired):
    db = mcp_wired.state.orchestrator.db
    task = db.create_task(template="gpu-smoke", parameters={})
    db._execute("UPDATE tasks SET status = 'running' WHERE id = ?", (task,))
    for n in range(130):
        db.append_task_log(task, f"step {n}")

    got = await mcp_server.stream_job_logs(task, max_seconds=0)
    assert (got["settled"], got["status"]) == (False, "running")
    assert [line["line"] for line in got["lines"]] == [f"step {n}" for n in range(30, 130)]
    assert (got["lines_left_out"], got["next_after"]) == (30, 129)

    waiting = asyncio.create_task(mcp_server.stream_job_logs(
        task, max_seconds=PATIENCE_SECONDS, after=got["next_after"]))
    await asyncio.sleep(0.3)
    assert not waiting.done()
    db.append_task_log(task, "the end")
    db._execute("UPDATE tasks SET status = 'failed', exit_code = 3 WHERE id = ?", (task,))
    got = await asyncio.wait_for(waiting, PATIENCE_SECONDS)
    assert (got["settled"], got["status"], got["exit_code"]) == (True, "failed", 3)
    assert [line["line"] for line in got["lines"]] == ["the end"]
    assert (got["count"], got["lines_left_out"], got["next_after"]) == (1, 0, 130)

    got = await mcp_server.stream_job_logs(task, after=130)
    assert (got["lines"], got["lines_left_out"], got["next_after"]) == ([], 0, 130)
    events = await mcp_server.stream_task_events(task)
    assert events["settled"] is True and events["count"] == len(events["events"])


async def test_the_app_holds_the_request_until_the_job_has_ended(mcp_wired):
    """Otherwise a waiting bridge would ask every two seconds."""
    db = mcp_wired.state.orchestrator.db
    task = db.create_task(template="gpu-smoke", parameters={})
    db._execute("UPDATE tasks SET status = 'running' WHERE id = ?", (task,))
    db.append_task_log(task, "first")
    db.append_task_log(task, "second")

    async def ask(**params):
        began = time.monotonic()
        answer = await mcp_server._http().get(f"/tasks/{task}/logs", params=params,
                                              timeout=PATIENCE_SECONDS + 10)
        return answer.json(), time.monotonic() - began

    got, took = await ask(wait_seconds=0.5)
    assert not got["settled"] and took >= 0.5
    waiting = asyncio.create_task(ask(wait_seconds=PATIENCE_SECONDS, after=0))
    await asyncio.sleep(0.3)
    db._execute("UPDATE tasks SET status = 'succeeded' WHERE id = ?", (task,))
    got, took = await waiting
    assert got["settled"] and took < PATIENCE_SECONDS
    assert [line["line"] for line in got["lines"]] == ["second"]
    # Without a `tail` too, and what was always there is the same.
    assert [line["seq"] for line in (await ask())[0]["lines"]] == [0, 1]


# -- detached commands -------------------------------------------------------------


class Link:
    """A ManagedConnection's two questions, over a local shell."""

    def __init__(self, tmp_path):
        self.shell = LocalBashConnection(tmp_path)
        self.up = True
        self.asked = 0

    def ssh_connection(self):
        return self.shell if self.up else None

    async def run(self, command, **kwargs):
        self.asked += 1
        return await self.shell.run(command, **kwargs)


async def test_waiting_ends_with_the_command(tmp_path, db, monkeypatch):
    monkeypatch.setattr(det, "WAIT_POLL_SECONDS", 0.05)
    link = Link(tmp_path)
    got = await begin(link.shell, db, 'until [ -f "$HOME/go" ]; do sleep 0.1; done; exit 4')

    async def wait(seconds, connection=lambda: link):
        began = time.monotonic()
        await det.wait_until_ended(connection, got["handle"], got["pid"], seconds)
        return time.monotonic() - began

    assert await wait(0.3) >= 0.3               # it runs: all the time there is
    assert await wait(60, lambda: None) < 5     # no such instance any more
    link.up = False                             # down for a moment
    waiting = asyncio.create_task(wait(PATIENCE_SECONDS))
    await asyncio.sleep(0.2)
    (link.shell.home / "go").touch()
    assert (await ended(link.shell, got["handle"]))[:2] == ("exited", 4)
    assert not waiting.done()
    link.up = True
    assert await waiting < PATIENCE_SECONDS


async def test_only_what_is_new_in_a_log_is_read(tmp_path, db):
    conn = LocalBashConnection(tmp_path)
    got = await begin(conn, db, "echo one; echo two")
    await ended(conn, got["handle"])
    log = conn.home / ".manifold/detached" / f"{got['handle']}.log"

    async def read(after):
        _code, stdout, _err = await conn.run(det.probe_line(got["handle"], after))
        assert len(stdout) < det.LOG_READ_BYTES + 100      # what the box sent
        return det.parse_probe(stdout, after)

    first = await read(0)
    assert (first.log, first.log_bytes) == ("one\ntwo\n", 8)
    assert (await read(8)).log == ""
    with log.open("a") as file:
        file.write("three\n")
    assert (await read(8))[2:4] == ("three\n", 14)
    # More than an answer has room for: the newest, and how much is missing.
    with log.open("a") as file:
        file.writelines(f"line {n}\n" for n in range(50_000))
    much = await read(14)
    lines = much.log.splitlines()
    assert lines[-1] == "line 49999" and len(lines) == det.LOG_TAIL_LINES + 1
    missing = much.log_bytes - 14 - sum(len(line) + 1 for line in lines[1:])
    assert lines[0].startswith(f"[about {missing:,} bytes of new output")
    assert len((await read(0)).log.splitlines()) == det.LOG_TAIL_LINES
    # Emptied since then: from its start, not nothing for ever.
    log.write_text("again\n")
    assert (await read(much.log_bytes))[2:4] == ("again\n", 6)
    log.unlink()
    assert (await read(0))[:3] == ("exited", 0, "")


def test_a_progress_bar_is_its_last_state():
    bar = "".join(f"\r{n}%|####| {n}/100" for n in range(101))
    assert det.log_end(f"start\n{bar}\ndone\n") == "start\n100%|####| 100/100\ndone\n"
    assert det.log_end(bar + "\r") == "100%|####| 100/100"
    # One line without an end is not shown whole either.
    assert det.log_end("x" * 20_000) == "x" * det.LOG_TAIL_CHARS
    assert det.log_end("") == ""


async def test_an_agent_waits_for_a_detached_command(mcp_wired, monkeypatch):
    monkeypatch.setattr(det, "WAIT_POLL_SECONDS", 0.05)
    launch = await mcp_server.launch_gpu(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        purpose="waiting test")
    instance = (await mcp_server.wait_for_launch(launch["launch"]["id"]))["lambda_instance_id"]
    db = mcp_wired.state.orchestrator.db
    async with asyncio.timeout(PATIENCE_SECONDS):
        while "handle" not in (got := await mcp_server.run_detached(instance, "sleep 9", "x")):
            await asyncio.sleep(0.05)               # until it is connected
    began = time.monotonic()
    status = await mcp_server.detached_status(instance, got["handle"], wait_seconds=0.5)
    assert status["state"] == "running" and time.monotonic() - began >= 0.5
    assert "command" not in status and "next_after" in status
    # The app holds the request; it is not the bridge asking again.
    began = time.monotonic()
    held = await mcp_server._http().get(
        f"/instances/{instance}/detached/{got['handle']}", params={"wait_seconds": 0.5})
    assert held.json()["state"] == "running" and time.monotonic() - began >= 0.5
    # The stand-in box never ends anything; its registry can.
    db.finish_detached(got["handle"], 0)
    mcp_wired.state.orchestrator.connections.pop(instance)
    status = await mcp_server.detached_status(instance, got["handle"], wait_seconds=40)
    assert (status["state"], status["exit_code"]) == ("exited", 0)
