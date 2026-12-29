"""A job queued with stop_server stops the server that leaves it no GPU memory (Phase 408).
Since Phase 406 such a job waits until somebody stops the server; a chain that ran over
night waited at its training until the idle timeout ended the machine."""

import pytest
from fastapi.testclient import TestClient

from app import mcp_server
from app.lambda_api import MockLambdaClient
from app.main import create_app
from tests.conftest import make_settings, mock_connect_fn
from tests.test_premerge_dispatcher import templates  # noqa: F401 - a fixture
from tests.test_room_on_the_gpu import MODEL, queued, rig, running, why  # noqa: F401
from tests.test_safety_hook import launch_and_wait, wait_connected


@pytest.fixture
def full(rig, monkeypatch):  # noqa: F811
    """The rig, with nvidia-smi saying that 1 GB is free."""
    rig.conn = rig.connect("i-1", [(0, "1000", "")])
    rig.ready = True

    async def model_ready(*_, **__):
        return {"ready": rig.ready}
    monkeypatch.setattr(rig.dispatcher, "model_ready", model_ready)
    return rig


def training(rig, **what) -> str:  # noqa: F811
    return queued(rig, "axolotl-finetune", target_instance_id="i-1", stop_server=True, **what)


async def tick(rig, job) -> str | None:  # noqa: F811
    """One round of the task loop, without sending what was picked."""
    await rig.dispatcher._look_at_the_gpus()
    said = why(rig, job)
    rig.dispatcher._make_room()
    for stop in list(rig.dispatcher._background):
        await stop
    return said


def stops(rig) -> list[str]:  # noqa: F811
    return [c for c in rig.conn.commands if "nvidia-smi" not in c]


async def test_the_server_is_stopped_and_the_job_starts(full):
    server = running(full, "vllm-serve", MODEL)
    job = training(full)
    assert await tick(full, job) == f"job {server} (vllm-serve) on i-1 is being stopped for it"
    [stop] = stops(full)
    assert server in stop
    said = [line["line"] for line in full.queue.get_logs(server)]
    assert said == [f"[manifold] job {job} (axolotl-finetune) needs its GPU memory and was "
                    f"queued with stop_server"]
    await tick(full, job)
    assert len(stops(full)) == 1                    # asked once, not at every look
    full.dispatcher._finish_task(server, exit_code=137, output_paths=[])
    assert full.queue.get(server)["error"] == "cancelled by user"
    assert why(full, job) is None


@pytest.mark.parametrize("what", ["not asked for", "loading", "room", "small share"])
async def test_no_server_is_stopped(full, what):
    values = {**MODEL, "extra_args": "--gpu-memory-utilization 0.5"} if what == "small share" else MODEL
    running(full, "vllm-serve", values)
    full.ready = what != "loading"
    if what == "room":
        full.conn.script = [(0, "22500", "")]
    job = (training(full) if what != "not asked for" else
           queued(full, "axolotl-finetune", target_instance_id="i-1"))
    said = await tick(full, job)
    assert stops(full) == []
    assert (said is None) is (what in ("room", "small share"))


async def test_not_while_another_job_asks_it(full):
    """The jobs that come after the training do not count: they wait for it."""
    server = running(full, "vllm-serve", MODEL)
    asks = queued(full, "llm-judge", target_instance_id="i-1")
    job = training(full)
    after = queued(full, "lora-merge", target_instance_id="i-1", depends_on=[job])
    last = queued(full, "llm-eval", target_instance_id="i-1", depends_on=[after])
    assert await tick(full, job) == (
        f"i-1 runs job {server} (vllm-serve), which is stopped for it after "
        f"job {asks} (llm-judge)")
    full.queue.mark_running(asks, "i-1")
    assert "llm-judge" in await tick(full, job)
    assert stops(full) == []
    full.queue.mark_finished(asks, exit_code=0, output_paths=[], error=None)
    assert "is being stopped for it" in await tick(full, job)
    assert full.queue.get(last)["status"] == "queued"


async def test_not_before_the_jobs_it_runs_after(full):
    running(full, "vllm-serve", MODEL)
    asks = queued(full, "llm-synthesize", target_instance_id="i-1")
    job = training(full, depends_on=[asks])
    assert "it runs after" in await tick(full, job)
    assert stops(full) == []


async def test_the_server_of_somebody_else_stays(full):
    server = queued(full, "vllm-serve", MODEL, created_by="ana")
    full.queue.mark_running(server, "i-1")
    job = training(full, created_by="ben")
    await tick(full, job)
    assert stops(full) == []
    said = why(full, job)
    assert said.startswith(f"i-1 runs job {server} (vllm-serve), which could not be stopped for it")
    assert "ana" in said


async def test_a_stop_that_failed_is_tried_again(full, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(full.dispatcher, "_clock", lambda: now[0])
    running(full, "vllm-serve", MODEL)
    job = training(full)
    await full.dispatcher._look_at_the_gpus()

    answers = full.conn.run

    async def broken(command, **what):
        answer = await answers(command, **what)
        if "docker" in command:
            raise ConnectionError("the network is gone")
        return answer
    monkeypatch.setattr(full.conn, "run", broken)
    await tick(full, job)
    assert "the network is gone" in why(full, job)
    await tick(full, job)
    assert len(stops(full)) == 1
    now[0] += 61
    await tick(full, job)
    assert len(stops(full)) == 2


# == what may ask for it ======================================================================


@pytest.fixture
def client(tmp_path):
    app = create_app(settings=make_settings(tmp_path), lambda_client=MockLambdaClient(),
                     connect_fn=mock_connect_fn)
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("template, values, aimed, taken", [
    ("axolotl-finetune", {"config_path": "c.yaml"}, True, True),
    ("axolotl-finetune", {"config_path": "c.yaml"}, False, False),
    ("gpu-smoke", {}, True, False), ("vllm-serve", MODEL, True, False)])
def test_only_a_job_that_needs_memory_on_a_named_machine(client, template, values, aimed, taken):
    wait_connected(client, machine := launch_and_wait(client))
    reply = client.post("/tasks", json={
        "template": template, "parameters": values, "stop_server": True,
        **({"target_instance_id": machine} if aimed else {})})
    assert reply.status_code == (202 if taken else 422), reply.text
    if taken:
        assert reply.json()["task"]["stop_server"] is True
    else:
        assert "stop_server only counts" in reply.json()["detail"]
        assert client.get("/tasks").json()["tasks"] == []


async def test_an_agent_can_ask_for_it(monkeypatch):
    sent = {}

    async def call(tool, method, path, *, body=None, **_):
        sent.update(body)
        return {}
    monkeypatch.setattr(mcp_server, "_call", call)
    await mcp_server.run_job("axolotl-finetune", {}, target_instance_id="i-1", stop_server=True)
    assert sent["stop_server"] is True
