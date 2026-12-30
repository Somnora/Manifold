"""Chat with a served model: discovery, SSE relay, and guardrails."""

import json

import pytest

from app.model_client import MockModelClient


def make_serving_task(client, instance_id,
                      model_id="meta-llama/Llama-3.1-8B-Instruct"):
    """Enqueue a vllm-serve task and mark it running on the instance —
    what the dispatcher does when the container is up and serving.

    The app's own dispatcher picks nothing meanwhile. When the instance is a
    connected one it would start the task too, find the port taken by the
    task itself, which is marked as running here, and fail it."""
    app = client.app
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app.state.dispatcher, "_pick_dispatchable", lambda: [])
        resp = client.post("/tasks", json={
            "template": "vllm-serve",
            "parameters": {"model_id": model_id},
        })
        assert resp.status_code == 202
        task_id = resp.json()["task"]["id"]
        app.state.queue.mark_running(task_id, instance_id)
    return task_id


def test_model_endpoint_reports_not_serving(client):
    assert client.get("/instances/whatever/model").json() == {
        "serving": False, "ready": False, "endpoints": []}


def test_model_endpoint_reports_served_model(client):
    task_id = make_serving_task(client, "i-serve")
    body = client.get("/instances/i-serve/model").json()
    assert body["serving"] is True
    assert body["model_id"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert body["port"] == 8080          # host side of the template mapping
    assert body["template"] == "vllm-serve"
    # The jobs-page readiness chip keys its verdict to a specific task card,
    # so the serving response MUST name the task it is reporting on.
    assert body["task_id"] == task_id
    # A different instance is not serving.
    assert client.get("/instances/i-other/model").json() == {
        "serving": False, "ready": False, "endpoints": []}


def test_non_serving_running_task_is_not_a_model(client):
    """A running whisper-batch (no ports) must not be mistaken for a model."""
    resp = client.post("/tasks", json={"template": "whisper-batch",
                                       "parameters": {}})
    client.app.state.queue.mark_running(resp.json()["task"]["id"], "i-whisper")
    assert client.get("/instances/i-whisper/model").json() == {
        "serving": False, "ready": False, "endpoints": []}


def test_chat_409_when_nothing_served(client):
    resp = client.post("/instances/i-none/chat", json={
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert resp.status_code == 409
    assert "vllm-serve" in resp.json()["detail"]


def test_chat_streams_sse_and_audits(tmp_path, mock_client, mock_storage,
                                     mock_sidecar):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from tests.conftest import make_settings, mock_connect_fn
    from tests.test_safety_hook import launch_and_wait, wait_connected

    mock_model = MockModelClient()
    app = create_app(
        make_settings(tmp_path),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: mock_model,
    )
    with TestClient(app) as client:
        instance_id = launch_and_wait(client)
        wait_connected(client, instance_id)
        make_serving_task(client, instance_id)

        with client.stream(
            "POST", f"/instances/{instance_id}/chat",
            json={"messages": [{"role": "user", "content": "ping"}],
                  "temperature": 0.2},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            body = "".join(resp.iter_text())

        # SSE chunks assemble into the mock's reply, terminated by [DONE].
        chunks = [json.loads(l[len("data: "):]) for l in body.splitlines()
                  if l.startswith("data: ") and "[DONE]" not in l]
        text = "".join(c["choices"][0]["delta"].get("content", "")
                       for c in chunks if c["choices"])
        assert text == "Mock reply to: ping"
        # Like a real server, the stream ends with a finish chunk, and then
        # with what it used.
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["usage"]["completion_tokens"] > 0
        assert "data: [DONE]" in body

        # The relay passed model + knobs through to the endpoint.
        sent = mock_model.requests[0]["payload"]
        assert sent["model"] == "meta-llama/Llama-3.1-8B-Instruct"
        assert sent["temperature"] == 0.2
        assert mock_model.requests[0]["port"] == 8080

        # Audited, and counted as activity for idle detection.
        audit = client.get("/audit").json()["entries"]
        assert any(e["action"] == "chat" for e in audit)
        assert instance_id in client.app.state.dispatcher.last_activity


@pytest.fixture
def chatting(tmp_path, mock_client, mock_storage, mock_sidecar):
    """(the scripted model, ask): `ask(**fields)` sends one message and gives
    the events of the answer."""
    from fastapi.testclient import TestClient
    from app.main import create_app
    from tests.conftest import make_settings, mock_connect_fn
    from tests.test_safety_hook import launch_and_wait, wait_connected

    model = MockModelClient()
    app = create_app(
        make_settings(tmp_path), lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage, connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: model)
    with TestClient(app) as client:
        instance_id = launch_and_wait(client)
        wait_connected(client, instance_id)
        make_serving_task(client, instance_id)

        def ask(**fields):
            resp = client.post(f"/instances/{instance_id}/chat", json={
                "messages": [{"role": "user", "content": "ping"}], **fields})
            assert resp.status_code == 200
            return [json.loads(line[6:]) for line in resp.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"]
        yield model, ask


# What vLLM says when the messages and `max_tokens` do not fit together.
TOO_MANY = ("This model's maximum context length is 4096 tokens. However, you "
            "requested 8292 tokens (100 in the messages, 8192 in the completion).")


@pytest.mark.parametrize("tools", [True, False])
def test_an_answer_that_ended_at_the_token_limit_says_so(chatting, tools):
    """The panel ended an answer of more than 1,024 tokens there and said
    nothing, and a model that thought for that long left an empty bubble
    (Phase 335). The panel reads it from `finish_reason`."""
    model, ask = chatting
    model.queue_reply(content="Once upon a", finish_reason="length")
    chunks = ask(tools=tools)
    ends = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
    assert [e for e in ends if e] == ["length"]
    assert model.requests[0]["payload"]["max_tokens"] == 8192


@pytest.mark.parametrize("tools", [True, False])
def test_a_model_with_a_small_window_is_asked_for_what_fits(chatting, tools):
    model, ask = chatting
    model.queue_error(TOO_MANY, status=400,
                      body=json.dumps({"error": {"message": TOO_MANY}}))
    chunks = ask(tools=tools)
    assert not any("error" in c for c in chunks)
    assert [r["payload"]["max_tokens"] for r in model.requests] == [8192, 3980]


@pytest.mark.parametrize("tools", [True, False])
def test_what_the_model_thought_is_not_its_answer(chatting, tools):
    """A server without a reasoning parser leaves it in the text (Phase 375)."""
    model, ask = chatting
    model.queue_reply(content="<think>They greet me.</think>\n\nGood morning.")
    chunks = ask(tools=tools)
    assert "".join(c["choices"][0]["delta"].get("content") or ""
                   for c in chunks if c["choices"]) == "Good morning."


@pytest.mark.parametrize("tools", [True, False])
def test_what_the_server_says_reaches_the_panel(chatting, tools):
    model, ask = chatting
    model.queue_error("model returned 500: out of memory", status=500)
    (chunk,) = ask(tools=tools)
    assert "out of memory" in chunk["error"]


def test_chat_no_connection_409(client):
    """Serving task exists but no managed connection -> clear 409."""
    make_serving_task(client, "i-gone")
    resp = client.post("/instances/i-gone/chat", json={
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert resp.status_code == 409
    assert resp.json()["detail"] == "Manifold has no connection to machine i-gone"
