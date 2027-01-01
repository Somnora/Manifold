"""A job queued with stop_server stops the server that leaves it no GPU memory (Phase 408).
Since Phase 406 such a job waits until somebody stops the server; a chain that ran over
night waited at its training until the idle timeout ended the machine."""

import pytest
from fastapi.testclient import TestClient

from app import mcp_server
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.notifications import NotificationCenter
from app.preferences import PreferenceStore
from tests.conftest import make_settings, mock_connect_fn
from tests.test_premerge_dispatcher import templates  # noqa: F401 - a fixture
from tests.test_room_on_the_gpu import (MODEL, machine, queued, rig, running,  # noqa: F401
                                         why)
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
    assert await tick(full, job) == f"job {server} (vllm-serve) on gpu_1x_a10 is being stopped for it"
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
    share = {"extra_args": "--gpu-memory-utilization 0.5"} if what == "small share" else {}
    running(full, "vllm-serve", {**MODEL, **share})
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
        f"gpu_1x_a10 runs job {server} (vllm-serve), which is stopped for it after "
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
    assert said.startswith(f"gpu_1x_a10 runs job {server} (vllm-serve), which could not be stopped for it")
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


# == who hears about it =======================================================================


@pytest.fixture
def bell(full):
    """What the bell says after a round of the task loop."""
    async def ring(job):
        await tick(full, job)
        full.dispatcher._say_who_waits()
        return [(n["title"], n["body"]) for n in full.db.list_notifications()
                if n["kind"] == "job_waiting" and n["ref"] == job]
    full.dispatcher.notifier = NotificationCenter(
        full.db, PreferenceStore(full.db), sender=lambda *_: None)
    return ring


async def test_the_bell_says_once_that_a_job_waits_for_a_person(full, bell):
    """It failed before Phase 406, and the bell said so. Then it waited in silence."""
    server = running(full, "vllm-serve", MODEL)
    job = queued(full, "axolotl-finetune", target_instance_id="i-1")
    [(title, body)] = await bell(job)
    assert title == "A job waits for you: axolotl-finetune"
    assert f"gpu_1x_a10 runs job {server} (vllm-serve)" in body and "costs money" in body
    assert len(await bell(job)) == 1


async def test_the_job_names_the_server_that_a_person_can_stop(full):
    """Phase 636: its card said only that it waits for that, and the button was on the card
    of the server, behind everything that waited as well."""
    server = running(full, "vllm-serve", MODEL)
    job = queued(full, "axolotl-finetune", target_instance_id="i-1")
    asked = queued(full, "llm-judge", target_instance_id="i-1")
    await tick(full, job)
    named = lambda task: full.dispatcher.stop_to_start(full.queue.get(task))  # noqa: E731
    assert named(job) == []                         # another job still asks that server
    full.queue.mark_running(asked, "i-1")
    full.queue.mark_finished(asked, exit_code=0, output_paths=[], error=None)
    await tick(full, job)
    assert named(job) == [{"id": server, "template": "vllm-serve", "machine": "gpu_1x_a10"}]
    assert named(server) == []


NEXT = {"model_id": "org/next"}


async def test_the_next_model_waits_for_a_person_too(full, bell):
    """Phase 637: whoever chose another model on the Jobs page while one was running got a
    server for the same port. It waited without an end, and only its card said for what."""
    first, second = running(full, "vllm-serve", MODEL), queued(full, "llamacpp-serve", NEXT)
    full.ready = False                              # the port is taken while it loads as well
    [(title, body)] = await bell(second)
    assert title == "A job waits for you: llamacpp-serve"
    assert (f"gpu_1x_a10 runs job {first} (vllm-serve) on port 8080. This one starts when that "
            f"is stopped") in body
    assert [s["id"] for s in full.dispatcher.stop_to_start(full.queue.get(second))] == [first]
    full.queue.mark_finished(first, exit_code=137, output_paths=[], error="cancelled by user")
    assert why(full, second) is None
    assert full.dispatcher.stop_to_start(full.queue.get(second)) == []


@pytest.mark.parametrize("what", ["asked", "another port", "not a job", "being started"])
async def test_the_next_model_needs_nobody(full, bell, what):
    if what == "not a job":
        full.db.register_endpoint(instance_id="i-1", port=8080, model_id="m", note="", created_by="a")
    elif what == "being started":
        queued(full, "vllm-serve", MODEL)
    else:
        running(full, "vllm-serve", MODEL)
    if what == "asked":
        queued(full, "llm-judge", target_instance_id="i-1")
    second = queued(full, "llamacpp-serve", {**NEXT, "port": 8081 if what == "another port" else 8080})
    assert await bell(second) == []
    assert full.dispatcher.stop_to_start(full.queue.get(second)) == []


async def test_the_next_model_when_every_machine_serves_one(full, bell):
    machine(full, "i-2")
    servers = {running(full, "vllm-serve", MODEL), running(full, "vllm-serve", MODEL, on="i-2")}
    second = queued(full, "vllm-serve", NEXT)
    assert len(await bell(second)) == 1
    assert {s["id"] for s in full.dispatcher.stop_to_start(full.queue.get(second))} == servers


@pytest.mark.parametrize("what", ["loading", "asked", "stop_server", "another machine"])
async def test_the_bell_is_silent_while_it_goes_on_by_itself(full, bell, what):
    running(full, "vllm-serve", MODEL)
    full.ready = what != "loading"
    if what == "asked":
        queued(full, "llm-judge", target_instance_id="i-1")
    if what == "another machine":
        machine(full, "i-2")
        running(full, "whisper-batch", {"input_dir": "a"}, on="i-2")
    job = queued(full, "axolotl-finetune", stop_server=what == "stop_server",
                 target_instance_id=None if what == "another machine" else "i-1")
    assert await bell(job) == []


async def test_the_bell_says_when_a_server_could_not_be_stopped(full, bell):
    server = queued(full, "vllm-serve", MODEL, created_by="ana")
    full.queue.mark_running(server, "i-1")
    job = training(full, created_by="ben")
    assert await bell(job) == []
    [(_, body)] = await bell(job)
    assert "could not be stopped for it" in body


async def test_the_bell_has_the_whole_sentence_of_a_failed_job(full, bell):
    """It ended after 200 characters, before what the log named as the reason."""
    job = running(full, "axolotl-finetune")
    said = "container exited 1. Its log says: ValueError: " + "x" * 200 + " in config.yaml"
    full.dispatcher._finish_task(job, exit_code=1, output_paths=[], error=said)
    [failed] = [n for n in full.db.list_notifications() if n["kind"] == "job_failed"]
    assert failed["body"].endswith(" in config.yaml")


async def test_no_server_is_stopped_on_an_old_answer(full):
    """A server for embeddings leaves room. Asked while another job used that, the
    machine said that too little is free, and the answer counted for a minute."""
    running(full, "vllm-serve", MODEL)
    before = running(full, "whisper-batch", {"input_dir": "a"})
    job = training(full)
    assert f"gpu_1x_a10 runs job {before}" in await tick(full, job)
    full.conn.script = [(0, "22500", "")]
    full.dispatcher._finish_task(before, exit_code=0, output_paths=[])
    assert await tick(full, job) is None
    assert stops(full) == []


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
