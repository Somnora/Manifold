"""A queued job says what it waits for, and nothing that was asked for is
dropped without a word (Phase 191).

On two real machines a job was sent with `instance_id` where the field is
`target_instance_id`. The field was dropped, the job waited for ever, and
nothing said why.
"""

import asyncio
import time

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app import mcp_server
from app.connections import ConnectionState
from app.lambda_api import MockLambdaClient
from app.main import RequestModel, create_app
from tests.conftest import make_settings, mock_connect_fn
from tests.test_parallel_dispatch import wait_task
from tests.test_premerge_dispatcher import Rig, templates  # noqa: F401 - a fixture
from tests.test_safety_hook import launch_and_wait, wait_connected


@pytest.fixture
def rig(tmp_path, db, templates):  # noqa: F811
    return Rig(tmp_path, db, templates)


def queued(rig, template="gpu-smoke", **what) -> str:
    return rig.queue.enqueue(template=template, parameters=what.pop("parameters", {}), **what)


def why(rig, task_id: str) -> str | None:
    rig.dispatcher._pick_dispatchable()
    return rig.dispatcher.waiting_reason(rig.queue.get(task_id))


# == the reasons ==============================================================================


def test_no_instance(rig):
    job = queued(rig)
    assert why(rig, job) == "no machine is connected"
    launch = rig.launch("i-1", filesystem="fs")
    rig.db.update_launch(launch, status="booting")
    conn = rig.connect("i-1")
    assert why(rig, job) == "no machine is ready: gpu_1x_a10 is still being set up"
    rig.db.update_launch(launch, status="active")
    conn.state, conn.last_error = ConnectionState.RECONNECTING, "connection dropped"
    assert why(rig, job) == ("no machine is ready: the connection to gpu_1x_a10 is reconnecting "
                             "(connection dropped)")
    conn.state = ConnectionState.CONNECTED
    assert why(rig, job) is None            # picked


def test_a_machine_whose_setup_stopped_gets_only_jobs_that_name_it(rig):
    """The job went there, Docker was missing, and it failed with every job
    that waited for it, although a good machine was free (Phase 269)."""
    launch = rig.launch("i-1", filesystem="fs")
    rig.connect("i-1")
    rig.db.update_launch(launch, error="Manifold's setup of this machine did not complete")
    job = queued(rig)
    assert why(rig, job) == ("no machine is free for it: the setup of gpu_1x_a10 did not finish, "
                             "so only jobs that name it run there")
    named = queued(rig, target_instance_id="i-1")
    assert [(task["id"], iid) for task, iid, _ in rig.dispatcher._pick_dispatchable()] == [
        (named, "i-1")]
    rig.launch("i-2", filesystem="fs")
    rig.connect("i-2")
    assert (job, "i-2") in [(task["id"], iid)
                            for task, iid, _ in rig.dispatcher._pick_dispatchable()]
    rig.orch.connections.pop("i-2")
    rig.db.update_launch(launch, error=None)        # the setup has reached its end
    rig.queue.mark_finished(named, exit_code=0, output_paths=[])
    assert why(rig, job) is None


def test_every_instance_is_busy(rig):
    for name in ("i-1", "i-2"):
        rig.launch(name, filesystem="fs")
        rig.connect(name)
        rig.queue.mark_running(running := queued(rig), name)
    anywhere, there = queued(rig), queued(rig, target_instance_id="i-2")
    assert why(rig, there) == f"gpu_1x_a10 (...i-2) runs job {running} (gpu-smoke)"
    assert why(rig, anywhere).startswith("no machine is free for it: gpu_1x_a10 (...i-1) runs job ")
    assert why(rig, running) is None        # it is not queued


def test_a_port_that_is_taken_is_named(rig):
    rig.launch("i-1", filesystem="fs")
    rig.connect("i-1")
    model = {"model_id": "Qwen/Qwen3-8B"}
    rig.queue.mark_running(first := queued(rig, "vllm-serve", parameters=model), "i-1")
    second = queued(rig, "vllm-serve", parameters=model, target_instance_id="i-1")
    assert why(rig, second) == (f"gpu_1x_a10 runs job {first} (vllm-serve) on port 8080. "
                                f"This one starts when that is stopped")


def test_a_job_after_another_one(rig):
    rig.launch("i-1", filesystem="fs")
    rig.connect("i-1")
    rig.queue.mark_running(parent := queued(rig), "i-1")
    child = queued(rig, depends_on=[parent])
    assert why(rig, child) == f"it runs after job {parent} (gpu-smoke), which is running"


def test_an_instance_that_an_auto_managed_job_owns(rig):
    auto = dict(auto_manage=True, gpu_type="gpu_1x_a10", region="us-east-1", filesystem="fs")
    first, second = queued(rig, **auto), queued(rig, **auto)
    rig.db.set_task_lifecycle(first, "ready", launch_id=rig.launch("i-1", filesystem="fs"))
    rig.connect("i-1")
    loose = queued(rig)
    assert why(rig, loose) == ("no machine takes jobs that name none: "
                               "gpu_1x_a10 is there for one job only")
    behind = f"jobs on a machine of their own run one at a time, and job {first} (gpu-smoke) is ready"
    assert why(rig, second) == behind
    # It had waited for its GPU when the other one passed it (Phase 276).
    rig.db.set_task_lifecycle(second, "waiting", detail="no gpu_1x_a10 capacity in us-east-1")
    assert why(rig, second) == behind
    rig.db.set_task_lifecycle(first, "done")
    assert why(rig, second) == "no gpu_1x_a10 capacity in us-east-1"


RECORDS = {"input_path": "raw.jsonl", "instruction": "Tag this."}


def _look_and_why(rig, job: str) -> str | None:
    asyncio.run(rig.dispatcher._look_at_models())
    return why(rig, job)


def test_a_job_waits_until_the_model_it_asks_has_loaded(rig, monkeypatch):
    """A first start downloads the engine and the weights. The job gave up on
    that after 5 minutes, with the GPU paid for (Phase 240)."""
    answers = []

    async def model_ready(instance_id, task_id, port, **_):
        answers.append((instance_id, port))
        rig.dispatcher._readiness[task_id] = {"ready": len(answers) > 1}

    monkeypatch.setattr(rig.dispatcher, "model_ready", model_ready)
    rig.launch("i-1", filesystem="fs")
    rig.connect("i-1")
    rig.queue.mark_running(
        server := queued(rig, "vllm-serve", parameters={"model_id": "a/b", "port": 8081}), "i-1")
    asks = queued(rig, "llm-synthesize", parameters={**RECORDS, "port": 8081})
    assert _look_and_why(rig, asks) == (
        f"the model it asks is still loading on gpu_1x_a10: job {server} (vllm-serve)")
    assert _look_and_why(rig, asks) is None         # it answers: picked
    assert answers == [("i-1", 8081)] * 2


@pytest.mark.parametrize("template, parameters", [
    ("llm-synthesize", {**RECORDS, "teacher_base_url": "https://api.example.com/v1"}),
    ("llm-synthesize", {**RECORDS, "port": 9000}),      # nobody serves there: it says so itself
    ("gpu-smoke", {}),
])
def test_no_other_job_waits_for_that_model(rig, template, parameters):
    rig.launch("i-1", filesystem="fs")
    rig.connect("i-1")
    rig.queue.mark_running(queued(rig, "vllm-serve", parameters={"model_id": "a/b"}), "i-1")
    assert _look_and_why(rig, queued(rig, template, parameters=parameters)) is None


def test_it_goes_where_the_model_is(rig):
    """Without a machine in the job it went to the first one, where nobody answers."""
    for name in ("i-1", "i-2"):
        rig.launch(name, filesystem="fs")
        rig.connect(name)
    rig.queue.mark_running(
        server := queued(rig, "vllm-serve", parameters={"model_id": "a/b"}), "i-2")
    asks = queued(rig, "llm-synthesize", parameters=RECORDS)
    assert f"loading on gpu_1x_a10 (...i-2): job {server}" in why(rig, asks)
    rig.dispatcher._readiness[server] = {"ready": True}
    # A model that answers there counts for more than a setup that stopped.
    rig.db._execute("UPDATE launches SET error = 'its setup did not complete' "
                    "WHERE lambda_instance_id = 'i-2'")
    assert [(task["id"], iid) for task, iid, _ in rig.dispatcher._pick_dispatchable()] == [
        (asks, "i-2")]


def test_queued_together_the_server_goes_first(rig):
    """Within one second the queue's order is that of the ids, which is chance."""
    rig.launch("i-1", filesystem="fs")
    rig.connect("i-1")
    asks = queued(rig, "llm-synthesize", parameters=RECORDS)
    server = queued(rig, "vllm-serve", parameters={"model_id": "a/b"})
    assert [task["id"] for task, _, _ in rig.dispatcher._pick_dispatchable()] == [server]
    assert "still loading" in rig.dispatcher.waiting_reason(rig.queue.get(asks))


def test_it_waits_for_a_server_whose_machine_is_still_coming_up(rig):
    """It went to the machine that was idle meanwhile, and failed there."""
    rig.launch("i-idle", filesystem="fs")
    rig.connect("i-idle")
    rig.db.update_launch(launch := rig.launch("i-new", filesystem="fs"), status="booting")
    rig.connect("i-new")
    server = queued(rig, "vllm-serve", parameters={"model_id": "a/b"}, target_instance_id="i-new")
    asks = queued(rig, "llm-synthesize", parameters=RECORDS)
    other = queued(rig, "llm-synthesize", parameters={**RECORDS, "port": 9000})
    assert why(rig, asks) == f"the model it asks has not started yet: job {server} (vllm-serve)"
    assert why(rig, other) is None                  # nobody will serve there
    rig.db.update_launch(launch, status="active")
    assert f"still loading on gpu_1x_a10 (...i-new): job {server}" in why(rig, asks)


def test_it_does_not_wait_for_a_server_that_waits_for_it(rig):
    rig.launch("i-1", filesystem="fs")
    rig.connect("i-1")
    asks = queued(rig, "llm-synthesize", parameters=RECORDS)
    queued(rig, "vllm-serve", parameters={"model_id": "a/b"}, depends_on=[asks])
    assert why(rig, asks) is None


def test_no_gpu_is_launched_for_a_job_that_would_find_no_model_there(client):
    """A machine launched for one job serves nothing: it paid for the boot and
    for 5 minutes of waiting, and failed (Phase 243)."""
    job = {"template": "llm-synthesize", "parameters": RECORDS, "auto_manage": True,
           "gpu_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}
    refused = client.post("/tasks", json=job)
    assert refused.status_code == 422, refused.text
    assert "Nothing was queued" in refused.json()["detail"]
    assert "teacher_base_url" in refused.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []
    elsewhere = {**RECORDS, "teacher_base_url": "https://api.example.com/v1"}
    assert client.post("/tasks", json={**job, "parameters": elsewhere}).status_code == 202


def test_a_long_list_is_cut_and_counted(rig):
    for number in range(5):
        rig.launch(f"i-{number}", filesystem="fs")
        rig.connect(f"i-{number}")
        rig.queue.mark_running(queued(rig), f"i-{number}")
    said = why(rig, queued(rig))
    assert said.count(" runs job ") == 3 and said.endswith("; and 2 more")


# == a machine that is gone ===================================================================


def test_a_job_whose_instance_was_terminated_ends(rig):
    """It stayed queued for ever."""
    launch = rig.launch("i-1", filesystem="fs")
    job = queued(rig, target_instance_id="i-1")
    child = queued(rig, depends_on=[job])
    rig.dispatcher._settle_without_machine()
    assert rig.queue.get(job)["status"] == "queued"     # only not connected yet
    assert why(rig, job) == "Manifold has no connection to gpu_1x_a10"
    rig.db.update_launch(launch, status="terminated")
    rig.dispatcher._settle_without_machine()
    task = rig.queue.get(job)
    assert task["status"] == "failed"
    assert task["error"] == "not started: its instance i-1 was terminated before it started"
    assert rig.queue.get(child)["status"] == "skipped"


@pytest.mark.parametrize("launched_here", [True, False])
async def test_a_job_whose_instance_ended_elsewhere_ends_too(rig, launched_here):
    """In the cloud's own console, say. A machine that was started there as well
    has no launch row to tell of it, and its jobs stayed queued for ever."""
    now = [1000.0]
    rig.dispatcher._clock = lambda: now[0]
    rig.launch("i-1", filesystem="fs")
    if not launched_here:
        rig.db._execute("DELETE FROM launches")
    machine = rig.client.instances["i-1"]
    jobs = [queued(rig, target_instance_id="i-1") for _ in range(2)]

    async def look(*, listed: bool, minutes: float) -> set[str]:
        now[0] += minutes * 60
        if listed:
            rig.client.instances["i-1"] = machine
        else:
            rig.client.instances.pop("i-1", None)
        await rig.orch.instances_with_state()
        rig.dispatcher._settle_without_machine()
        return {rig.queue.get(job)["status"] for job in jobs}

    assert await look(listed=True, minutes=0) == {"queued"}
    assert await look(listed=False, minutes=60) == {"queued"}
    name = rig.db.machine_name("i-1")
    assert why(rig, jobs[0]) == (f"{name} is not in its cloud's list any more; the job ends "
                                 "if that is so for 5 minutes")
    # One list can lack a machine that runs on. The clock begins again.
    assert await look(listed=True, minutes=4) == {"queued"}
    assert await look(listed=False, minutes=4) == {"queued"}
    assert await look(listed=False, minutes=4) == {"queued"}
    assert await look(listed=False, minutes=2) == {"failed"}
    assert rig.queue.get(jobs[1])["error"] == (
        "not started: its instance i-1 has not been in its cloud's list for 5 minutes")


async def test_a_cloud_that_does_not_answer_ends_no_job(rig, monkeypatch):
    now = [1000.0]
    rig.dispatcher._clock = lambda: now[0]
    rig.launch("i-1", filesystem="fs")
    rig.db._execute("DELETE FROM launches")
    job = queued(rig, target_instance_id="i-1")

    async def silent(*args, **kwargs):
        raise ConnectionError("no answer")
    monkeypatch.setattr(rig.client, "list_instances", silent)
    for _ in range(3):
        now[0] += 3600
        await rig.orch.instances_with_state()
        rig.dispatcher._settle_without_machine()
    assert rig.queue.get(job)["status"] == "queued"
    assert why(rig, job) == "Manifold has no connection to machine i-1"


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(settings=make_settings(tmp_path), lambda_client=MockLambdaClient(),
                               connect_fn=mock_connect_fn)) as client:
        yield client


def test_a_job_for_a_machine_that_cannot_run_it_is_refused(client):
    def send(target):
        return client.post("/tasks", json={
            "template": "gpu-smoke", "parameters": {}, "target_instance_id": target})
    answer = send("i-nobody")
    assert answer.status_code == 404 and "knows no instance i-nobody" in answer.text
    there = launch_and_wait(client)
    wait_connected(client, there)
    assert send(there).status_code == 202
    assert client.delete(f"/instances/{there}", params={"force": True}).status_code == 200
    answer = send(there)
    assert answer.status_code == 409 and "is not running any more" in answer.text


def test_a_running_job_whose_machine_does_not_answer(rig):
    """It said "running" for as long as nobody could see it (Phase 265)."""
    rig.launch("i-1", filesystem="fs")
    conn = rig.connect("i-1")
    job = queued(rig)
    rig.queue.mark_running(job, "i-1")
    assert why(rig, job) is None
    conn.state, conn.last_error = ConnectionState.RECONNECTING, "Connection refused"
    conn.no_answer_since = time.monotonic() - 14 * 60 - 5
    unseen = ". Whether the job still runs is not known until it answers"
    assert why(rig, job) == f"gpu_1x_a10 has not answered for 14 min (Connection refused){unseen}"
    conn.no_answer_since, conn.last_error = time.monotonic(), ""
    assert why(rig, job) == f"gpu_1x_a10 has not answered for a moment (no answer){unseen}"
    rig.orch.connections.clear()
    assert why(rig, job) == f"Manifold has no connection to gpu_1x_a10{unseen}"
    rig.queue.mark_finished(job, exit_code=0, output_paths=[])
    assert why(rig, job) is None


def test_who_waits_for_a_job_is_told_too(client):
    """stream_job_logs is what agents wait with."""
    job = client.post("/tasks", json={"template": "gpu-smoke", "parameters": {}}).json()["task"]
    for _ in range(300):
        answer = client.get(f"/tasks/{job['id']}/logs").json()
        if answer["waiting_reason"]:
            break
        time.sleep(0.02)
    assert answer["waiting_reason"] == "no machine is connected" and not answer["settled"]


def test_the_routes_say_it(client):
    job = client.post("/tasks", json={"template": "gpu-smoke", "parameters": {}}).json()["task"]
    said = None
    for _ in range(300):
        if said := client.get(f"/tasks/{job['id']}").json()["waiting_reason"]:
            break
        time.sleep(0.02)
    assert said == "no machine is connected"
    [listed] = client.get("/tasks").json()["tasks"]
    assert listed["waiting_reason"] == said
    wait_connected(client, launch_and_wait(client))
    done = wait_task(client, job["id"], ("succeeded", "failed"))
    assert done["waiting_reason"] is None


# == nothing is dropped =======================================================================


def test_a_field_that_does_not_exist_is_refused(client):
    answer = client.post("/tasks", json={"template": "gpu-smoke", "parameters": {},
                                         "instance_id": "i-1"})
    assert answer.status_code == 422
    [error] = answer.json()["detail"]
    assert error["type"] == "extra_forbidden" and error["loc"] == ["body", "instance_id"]
    assert client.get("/tasks").json()["tasks"] == []


def test_no_request_turns_that_off():
    def below(model):
        for one in model.__subclasses__():
            yield one
            yield from below(one)
    loose = [m.__name__ for m in below(RequestModel) if m.model_config.get("extra") != "forbid"]
    assert loose == []


async def test_a_tool_of_the_bridge_refuses_what_it_does_not_have(monkeypatch):
    """The library drops it and calls the tool: "ok", on another machine."""
    async def never(*args, **options):
        raise AssertionError("the backend was asked")
    monkeypatch.setattr(mcp_server, "_call", never)
    with pytest.raises(ValueError) as refused:
        await mcp_server.mcp.call_tool("terminate_instance", {
            "instance_id": "i-1", "dry_run": True})
    assert "has no argument dry_run, so nothing was done" in str(refused.value)
    assert "It takes: instance_id" in str(refused.value)


def something(schema: dict):
    """A value that fits an argument of a tool."""
    kinds = {o.get("type"): o for o in schema.get("anyOf", [schema])}
    for kind, value in (("string", "x"), ("integer", 1), ("number", 1), ("boolean", True),
                        ("object", {})):
        if kind in kinds:
            return kinds[kind].get("enum", [value])[0]
    return [something(kinds["array"]["items"])]


async def test_the_bridge_sends_no_field_that_the_backend_refuses(client, monkeypatch):
    """Every tool, with every argument it has."""
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/audit/agent" and request.content:
            sent.append((request.method, request.url.path, request.read()))
        return httpx.Response(200, json={})
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://manifold.test"))
    # These read or write files here, or wait.
    aside = {"upload_file", "download_file", "stream_job_logs", "stream_task_events",
             "wait_for_launch", "detached_status", "harness_wait_events"}
    for tool in await mcp_server.mcp.list_tools():
        if tool.name in aside:
            continue
        try:
            await mcp_server.mcp.call_tool(tool.name, {
                name: something(schema)
                for name, schema in tool.inputSchema["properties"].items()})
        except Exception:       # noqa: BLE001 - an empty answer; what was sent counts
            pass
    routes = [r for r in client.app.routes if isinstance(r, APIRoute)]
    checked = 0
    for method, path, body in sent:
        route = next(r for r in routes if method in r.methods and r.path_regex.match(path))
        if route.body_field is None:
            continue
        model = route.body_field.field_info.annotation
        if not (isinstance(model, type) and issubclass(model, RequestModel)):
            continue
        checked += 1
        try:
            model.model_validate_json(body)
        except ValueError as exc:
            unknown = [e["loc"] for e in getattr(exc, "errors", list)()
                       if e["type"] == "extra_forbidden"]
            assert not unknown, (method, path, unknown)
    assert checked >= 25
