"""An agent that looks at the same log every few seconds is told how one call
waits for the end (Phase 477)."""

import pytest

from app import mcp_server
from app.asked_again import MOST, WITHIN_SECONDS, AskedAgain, advice
from tests.harness_support import LocalBashConnection
from tests.test_detached import start
from tests.test_terminal import launch_connected

LOOK = "grep -c step train.log; tail -c 200 train.log"


def test_only_what_came_lately_counts():
    now = [0.0]
    again = AskedAgain(lambda: now[0])
    assert [again.times("i-1", LOOK) for _ in range(3)] == [1, 2, 3]
    assert again.times("i-2", LOOK) == 1 and again.times("i-1", "ls") == 1
    now[0] = WITHIN_SECONDS + 1
    assert again.times("i-1", LOOK) == 1


def test_it_does_not_remember_everything():
    again = AskedAgain()
    for n in range(3 * MOST):
        again.times("i-1", f"cat file-{n}")
    assert len(again._seen) == MOST
    assert again.times("i-1", f"cat file-{3 * MOST - 1}") == 2


def test_the_one_that_the_command_names_is_the_one_to_wait_for():
    rows = [{"instance_id": "i-1", "handle": "d00000000001"},
            {"instance_id": "i-1", "handle": "d00000000002"}]
    assert 'handle="d00000000002"' in advice(3, LOOK, rows, None)
    assert 'handle="d00000000001"' in advice(
        3, "tail ~/.manifold/detached/d00000000001.log", rows, None)


@pytest.fixture
def look(client, tmp_path, monkeypatch):
    """look(command) -> the answer of a machine whose commands run here."""
    instance = launch_connected(client)
    shell = LocalBashConnection(tmp_path)
    connection = client.app.state.orchestrator.connections[instance]

    async def run(command, *, timeout=120.0):
        return await shell.run(command, timeout=timeout)

    def ask(command=LOOK):
        with monkeypatch.context() as patch:
            patch.setattr(connection, "run", run)
            answer = client.post(f"/instances/{instance}/run", json={"command": command})
        assert answer.status_code == 200, answer.text
        return answer.json()
    ask.instance = instance
    return ask


def test_the_third_look_at_running_work_says_how_to_wait(client, look):
    started = start(client, look.instance)
    call = f'detached_status(instance_id="{look.instance}", handle="{started["handle"]}", '
    assert started["to_wait"].startswith(call)
    assert ["hint" in look() for _ in range(2)] == [False, False]
    assert call in look()["hint"]
    assert "hint" not in look("nvidia-smi")
    # Once it has ended there is nothing to wait for.
    client.app.state.orchestrator.db.finish_detached(started["handle"], 0)
    assert "hint" not in look()


def test_a_job_can_be_waited_for_and_a_server_cannot(client, look):
    queue = client.app.state.queue
    db = client.app.state.orchestrator.db

    def running(template):
        task = queue.enqueue(template=template, parameters={})
        db._execute("UPDATE tasks SET status = 'running', instance_id = ? WHERE id = ?",
                    (look.instance, task))
        return task
    running("vllm-serve")
    assert ["hint" in look() for _ in range(4)] == [False] * 4
    job = running("gpu-smoke")
    assert f'stream_job_logs(task_id="{job}")' in look()["hint"]


@pytest.mark.parametrize("client_waits, asked, told", [
    (1500.0, 45.0, True),       # Claude Code, asked for in small pieces
    (1500.0, None, False),
    (50.0, 45.0, False),        # another client: that is nearly all it can wait
])
async def test_an_agent_that_waits_in_small_pieces_is_told(
        monkeypatch, client_waits, asked, told):
    async def not_yet(*args, **more):
        return {"settled": False, "status": "booting"}
    monkeypatch.setattr(mcp_server, "_wait", not_yet)
    monkeypatch.setattr(mcp_server, "_call_seconds", lambda: client_waits)
    answer = await mcp_server.wait_for_launch("l-1", timeout=asked)
    assert ("up to 1500 seconds" in answer.get("hint", "")) is told
