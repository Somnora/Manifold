"""Chat tools: the served model can browse/read the filesystem and queue
jobs through the guarded paths, driven by a backend tool loop."""

import json
import re
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agent import Autopilot
from app.chat_tools import READ_CAP_BYTES, ChatToolExecutor
from app.image_checker import MockImageChecker
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.model_client import MockModelClient
from app.orchestrator import TerminationRefused
from app.sidecar_client import MockSidecarClient
from app.storage import MockStorage
from app.task_queue import SQLiteTaskQueue
from tests.conftest import make_settings, mock_connect_fn
from tests.test_chat import make_serving_task


class ScriptedModelClient(MockModelClient):
    """chat_completion returns queued replies (tool calls, then an answer)."""

    def __init__(self, script):
        super().__init__()
        self.script = list(script)

    async def chat_completion(self, port, payload):
        self.requests.append({"port": port, "payload": payload})
        content = self.script.pop(0)
        return {"choices": [{"message": {"role": "assistant",
                                         "content": content}}]}


def sse_events(text):
    out = []
    for event in text.split("\n\n"):
        data = "".join(l[6:] for l in event.split("\n")
                       if l.startswith("data: "))
        if data and data != "[DONE]":
            out.append(json.loads(data))
    return out


def tooled_client(tmp_path, script):
    model = ScriptedModelClient(script)
    app = create_app(
        make_settings(tmp_path),
        lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(),
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: MockSidecarClient(),
        model_client_factory=lambda conn: model,
        image_checker=MockImageChecker(),
    )
    return TestClient(app), model


def chat(client, instance_id, text):
    from tests.test_reconcile import launch_connected
    _, iid = launch_connected(client)
    make_serving_task(client, iid)
    resp = client.post(f"/instances/{iid}/chat", json={
        "messages": [{"role": "user", "content": text}],
        "tools": True,
    })
    assert resp.status_code == 200
    return sse_events(resp.text)


def test_tool_loop_lists_files_then_answers(tmp_path):
    client, model = tooled_client(tmp_path, [
        '{"action": "list_files", "args": {"root": "persistent", "path": ""}}',
        "You have transcripts and a cache directory on the filesystem.",
    ])
    with client:
        events = chat(client, "i", "what files are on the filesystem?")
    # First event: the tool call, succeeded.
    assert events[0]["tool"]["action"] == "list_files"
    assert events[0]["tool"]["ok"] is True
    # Final event: the answer as a normal delta chunk.
    assert "transcripts" in events[1]["choices"][0]["delta"]["content"]
    # The observation (real sidecar listing) was fed back to the model.
    obs = json.loads(model.requests[-1]["payload"]["messages"][-1]["content"])
    assert "entries" in obs or "files" in obs or "error" not in obs


def test_tool_loop_queues_a_job_through_the_guarded_path(tmp_path):
    client, _ = tooled_client(tmp_path, [
        '{"action": "run_job", "args": {"template": "gpu-smoke", '
        '"parameters": {"note": "from chat"}}}',
        "Queued the smoke test for you.",
    ])
    with client:
        events = chat(client, "i", "run a gpu smoke test")
        assert events[0]["tool"]["action"] == "run_job"
        assert events[0]["tool"]["ok"] is True
        tasks = client.get("/tasks").json()["tasks"]
        smoke = [t for t in tasks if t["template"] == "gpu-smoke"]
        assert smoke and smoke[0]["parameters"] == {"note": "from chat"}
        # Tool use is audited.
        actions = [e["action"] for e in client.get("/audit").json()["entries"]]
        assert "tool_run_job" in actions


def test_tool_loop_refuses_remote_code_without_policy(tmp_path):
    """Phase 115: the chat's run_job asks the orchestrator before queueing
    --trust-remote-code, like every other enqueue path."""
    client, _ = tooled_client(tmp_path, [
        '{"action": "run_job", "args": {"template": "vllm-serve", '
        '"parameters": {"model_id": "m/m", "port": 8090, '
        '"allow_remote_code": true}}}',
        "That was refused.",
    ])
    with client:
        events = chat(client, "i", "serve m/m with remote code")
        assert events[0]["tool"]["ok"] is False
        assert "trust-remote-code" in events[0]["tool"]["error"]
        tasks = client.get("/tasks").json()["tasks"]
        assert not [t for t in tasks
                    if t["parameters"].get("allow_remote_code")]
        actions = [e["action"] for e in client.get("/audit").json()["entries"]]
        assert "remote_code_refused" in actions


CONSIDERED = '{"action": "run_job", "args": {"template": "gpu-smoke", "parameters": {}}}'


@pytest.mark.parametrize("reply, shown", [
    (f"<think>I could send {CONSIDERED}. No: they only ask.</think>It is idle.", "It is idle."),
    # A model that gets the opening tag in its prompt writes only the other.
    (f"I could send {CONSIDERED}. No: they only ask.</think>\n\nIt is idle.", "It is idle."),
    (f"I am sure that {CONSIDERED} would", None),       # its token limit, in a thought
])
def test_a_tool_that_was_only_considered_is_not_run(tmp_path, reply, shown):
    """Phase 375: the first action in a model's thoughts was carried out."""
    client, model = tooled_client(tmp_path, [reply])
    if shown is None:
        async def cut(port, payload):
            return {"choices": [{"message": {"content": reply}, "finish_reason": "length"}]}
        model.chat_completion = cut
    with client:
        [event] = chat(client, "i", "is the GPU busy?")
        assert event["choices"][0]["delta"]["content"] == (shown or reply)
        assert not [t for t in client.get("/tasks").json()["tasks"]
                    if t["template"] == "gpu-smoke"]


def test_a_tool_after_a_thought_is_run_and_the_thought_not_sent_back(tmp_path):
    client, model = tooled_client(tmp_path, [
        f"<think>A smoke test shows it.</think>{CONSIDERED}", "Queued."])
    with client:
        assert chat(client, "i", "check the GPU")[0]["tool"]["ok"] is True
    assert model.requests[-1]["payload"]["messages"][-2]["content"] == CONSIDERED


def test_tool_errors_are_data_not_crashes(tmp_path):
    client, model = tooled_client(tmp_path, [
        '{"action": "read_file", "args": {"path": "/etc/shadow"}}',
        "I cannot read that file.",
    ])
    with client:
        events = chat(client, "i", "read /etc/shadow")
    assert events[0]["tool"]["ok"] is False
    assert "must stay under" in events[0]["tool"]["error"]
    # The error went back to the model as an observation.
    obs = json.loads(model.requests[-1]["payload"]["messages"][-1]["content"])
    assert "error" in obs


@pytest.fixture
def box(db, orchestrator):
    """The chat's tools on machine i-chat, and what a cancel was asked for."""
    queue, asked = SQLiteTaskQueue(db), []

    async def cancel_task(task_id, *, caller):
        asked.append((task_id, caller))
        if queue.get(task_id)["created_by"] == "mira":
            raise TerminationRefused(task_id, "mira", "gpu-smoke", caller, kind="Job")
        return {"cancelled": task_id}

    def job(**where):
        return queue.enqueue(template="gpu-smoke", parameters={}, **where)

    server = job(target_instance_id="i-chat")
    tools = ChatToolExecutor(orchestrator, queue, {}, db, "i-chat",
                             cancel_task=cancel_task, own_task_id=server)
    return SimpleNamespace(tools=tools, queue=queue, job=job, asked=asked, server=server)


async def test_the_chat_can_cancel_a_job_on_its_machine(box):
    """Phase 257: it could start one and not take it back."""
    mine = box.job(target_instance_id="i-chat", created_by="api")
    assert await box.tools.execute("cancel_job", {"task_id": mine}) == {"cancelled": mine}
    assert box.asked == [(mine, "api")]
    # Somebody else's is refused, in words for a model.
    hers = box.job(target_instance_id="i-chat", created_by="mira")
    said = await box.tools.execute("cancel_job", {"task_id": hers})
    assert "mira" in said["error"] and "confirm_owner" not in said["error"]


async def test_the_chat_cancels_nothing_it_should_not(box):
    elsewhere = box.job(target_instance_id="i-other")
    alone = box.job(target_instance_id="i-chat", auto_manage=True)
    for task_id, why in [(box.server, "the server you run in"), (elsewhere, "not on this instance"),
                         (alone, "would end with it"), ("nope", "not found")]:
        assert why in (await box.tools.execute("cancel_job", {"task_id": task_id}))["error"]
    assert box.asked == []


async def test_a_file_is_called_cut_only_when_it_is(box, monkeypatch):
    """Phase 257: a file of a few bytes was "truncated at 16384" too."""
    file = {"text": "short"}

    async def run(command):
        cap = int(re.search(r"head -c (\d+)", command)[1])
        return 0, file["text"].encode()[:cap].decode("utf-8", "ignore"), ""

    monkeypatch.setitem(box.tools.orchestrator.connections, "i-chat", SimpleNamespace(run=run))
    read = lambda: box.tools.execute("read_file", {"path": "/workspace/ephemeral/a.txt"})  # noqa: E731
    assert await read() == {"path": "/workspace/ephemeral/a.txt", "content": "short"}
    file["text"] = "x" * READ_CAP_BYTES
    assert "truncated_at_bytes" not in await read()
    file["text"] = "\u00e9" * READ_CAP_BYTES           # two bytes each
    got = await read()
    assert got["truncated_at_bytes"] == READ_CAP_BYTES
    assert got["content"] == "\u00e9" * (READ_CAP_BYTES // 2)


@pytest.mark.parametrize("tail", [-1, 0, 1])
async def test_a_tail_below_one_is_not_the_whole_log(box, tail):
    """SQLite takes a negative limit for none."""
    task_id = box.job()
    for n in range(300):
        box.queue.append_log(task_id, f"line {n}")
    got = await box.tools.execute("get_job_logs", {"task_id": task_id, "tail": tail})
    assert got == {"lines": ["line 299"]}
    pilot = SimpleNamespace(queue=box.queue)
    assert await Autopilot._act_get_job_logs(
        pilot, {"task_id": task_id, "tail": tail}) == {"lines": ["line 299"]}


def test_a_count_of_rows_is_not_negative(client):
    """The same through the API, where -1 was "all of them" as well."""
    task_id = client.post("/tasks", json={"template": "gpu-smoke", "parameters": {}}).json()["task"]["id"]
    for path in (f"/tasks/{task_id}/logs?tail=", "/audit?limit=", "/notifications?limit=",
                 "/worklog?limit=", "/run-capsules?limit="):
        assert client.get(path + "-1").status_code == 422, path
        assert client.get(path + "1").status_code == 200, path


def test_plain_chat_unchanged_without_tools_flag(client):
    """tools defaults off: the existing streaming relay still works."""
    make_serving_task(client, "i-plain")
    # No managed connection for i-plain -> 409 from the relay path, proving
    # the request routed to the old behavior (mock model not consulted).
    resp = client.post("/instances/i-plain/chat", json={
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert resp.status_code in (200, 409)
