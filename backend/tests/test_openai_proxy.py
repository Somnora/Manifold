"""OpenAI-compatible /v1 proxy: point any OpenAI client at Manifold and it
talks to a model served on one of your instances."""

import json

import pytest
from fastapi.testclient import TestClient

from app.config import Guardrails
from app.main import create_app
from app.model_client import MockModelClient
from tests.conftest import make_settings, mock_connect_fn, wait_for_launch_status
from tests.test_chat import make_serving_task
from tests.test_safety_hook import launch_and_wait, wait_connected


def serve_model(client, model_id="Qwen/Qwen2.5-7B-Instruct"):
    """Launch an instance, connect it, and mark a vllm-serve job running —
    the state in which a model is reachable through the proxy."""
    instance_id = launch_and_wait(client)
    wait_connected(client, instance_id)
    make_serving_task(client, instance_id, model_id)
    return instance_id


def proxy_app(tmp_path, mock_client, mock_storage, mock_sidecar, *,
              mock_model=None, **settings_overrides):
    return create_app(
        make_settings(tmp_path, **settings_overrides),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=(lambda conn: mock_model) if mock_model else None,
    )


# -- model listing -------------------------------------------------------------------


def test_models_empty_when_nothing_served(client):
    body = client.get("/v1/models").json()
    assert body == {"object": "list", "data": []}


def test_models_lists_served(client):
    serve_model(client, "Qwen/Qwen2.5-7B-Instruct")
    body = client.get("/v1/models").json()
    assert body["object"] == "list"
    ids = [m["id"] for m in body["data"]]
    assert ids == ["Qwen/Qwen2.5-7B-Instruct"]
    assert body["data"][0]["owned_by"].startswith("manifold:")


# -- non-streaming completion (the shape OpenAI clients expect) -----------------------


def test_chat_completion_returns_openai_object(client):
    serve_model(client, "Qwen/Qwen2.5-7B-Instruct")
    resp = client.post("/v1/chat/completions", json={
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"] == "Mock reply to: hello"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert "usage" in body
    # The response reports the actually-served model.
    assert body["model"] == "Qwen/Qwen2.5-7B-Instruct"


def test_params_pass_through_and_model_is_forced(tmp_path, mock_client,
                                                 mock_storage, mock_sidecar):
    mock_model = MockModelClient()
    app = proxy_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                    mock_model=mock_model)
    with TestClient(app) as client:
        serve_model(client, "Qwen/Qwen2.5-7B-Instruct")
        client.post("/v1/chat/completions", json={
            "model": "whatever-the-client-hardcoded",   # lenient single route
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.3, "max_tokens": 64, "top_p": 0.9,
        })
        sent = mock_model.requests[-1]["payload"]
        assert sent["temperature"] == 0.3       # passed through untouched
        assert sent["max_tokens"] == 64
        assert sent["top_p"] == 0.9
        # Model rewritten to what vLLM actually serves, so it accepts it.
        assert sent["model"] == "Qwen/Qwen2.5-7B-Instruct"
        assert "stream" not in sent


# -- streaming -----------------------------------------------------------------------


def test_chat_completion_streams_sse(client):
    serve_model(client, "Qwen/Qwen2.5-7B-Instruct")
    with client.stream("POST", "/v1/chat/completions", json={
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [{"role": "user", "content": "stream please"}],
        "stream": True,
    }) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())
    chunks = [json.loads(l[6:]) for l in body.splitlines()
              if l.startswith("data: ") and "[DONE]" not in l]
    text = "".join(c["choices"][0]["delta"].get("content", "")
                   for c in chunks if c["choices"])
    assert text == "Mock reply to: stream please"
    assert "data: [DONE]" in body


# -- routing -------------------------------------------------------------------------


def test_route_by_instance_id(client):
    instance_id = serve_model(client, "Qwen/Qwen2.5-7B-Instruct")
    resp = client.post("/v1/chat/completions", json={
        "model": instance_id,                    # pin by instance
        "messages": [{"role": "user", "content": "x"}],
    })
    assert resp.status_code == 200


def test_with_nothing_served_only_a_machine_makes_it_worth_asking_again(client):
    """A client sends a request again after a 503. Claude Code did for minutes, and
    then said what it could have said at once (Phase 356)."""
    def ask() -> tuple[int, str]:
        resp = client.post("/v1/chat/completions", json={
            "model": "anything", "messages": [{"role": "user", "content": "x"}]})
        return resp.status_code, resp.json()["error"]["code"]

    assert ask() == (404, "no_model_served")
    launch = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data"}).json()["launch"]["id"]
    assert ask() == (503, "no_model_served")        # it is starting
    wait_for_launch_status(client, launch, ("active",))
    assert ask() == (503, "no_model_served")        # it is on


def test_unknown_model_among_many_is_404(tmp_path, mock_client, mock_storage,
                                         mock_sidecar):
    app = proxy_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                    mock_model=MockModelClient(),
                    guardrails=Guardrails(max_concurrent_instances=2,
                                          max_hourly_spend_usd=4.00))
    with TestClient(app) as client:
        serve_model(client, "Qwen/Qwen2.5-7B-Instruct")
        serve_model(client, "meta-llama/Llama-3.1-8B-Instruct")
        # Two models served: an unknown name can't be resolved leniently.
        resp = client.post("/v1/chat/completions", json={
            "model": "gpt-4o", "messages": [{"role": "user", "content": "x"}],
        })
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "model_not_found"
        # Both real models are named in the error.
        assert "Qwen/Qwen2.5-7B-Instruct" in resp.json()["error"]["message"]


def test_missing_messages_is_400(client):
    serve_model(client)
    resp = client.post("/v1/chat/completions", json={"model": "x"})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "missing_messages"


# -- audit + activity ----------------------------------------------------------------


def test_proxy_use_is_recorded_and_counts_as_activity(client):
    """Since Phase 116 each request is one row in the gateway's own log
    (GET /gateway/metrics), with who asked and what answered, instead of
    one audit row per request: an agent loop makes thousands."""
    instance_id = serve_model(client)
    client.post("/v1/chat/completions", json={
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "messages": [{"role": "user", "content": "x"}],
    })
    rows = client.get("/gateway/metrics").json()["requests"]
    assert rows[0]["protocol"] == "openai_chat"
    assert rows[0]["requested_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert rows[0]["resolved_model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert rows[0]["instance_id"] == instance_id
    assert rows[0]["status_code"] == 200
    assert instance_id in client.app.state.dispatcher.last_activity


# -- optional auth -------------------------------------------------------------------


def test_proxy_key_gates_when_set(tmp_path, mock_client, mock_storage,
                                  mock_sidecar):
    app = proxy_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                    proxy_api_key="s3cret-token")
    with TestClient(app) as client:
        serve_model(client)
        # No / wrong bearer: rejected on both endpoints.
        assert client.get("/v1/models").status_code == 401
        assert client.get(
            "/v1/models", headers={"Authorization": "Bearer nope"}
        ).status_code == 401
        r = client.post("/v1/chat/completions", json={
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "messages": [{"role": "user", "content": "x"}],
        })
        assert r.status_code == 401
        assert r.json()["error"]["type"] == "authentication_error"
        # Correct bearer: allowed.
        ok = client.get("/v1/models",
                        headers={"Authorization": "Bearer s3cret-token"})
        assert ok.status_code == 200


def test_proxy_open_when_no_key(client):
    serve_model(client)
    assert client.get("/v1/models").status_code == 200   # no auth needed
