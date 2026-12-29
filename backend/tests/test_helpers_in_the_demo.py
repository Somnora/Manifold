"""Phase 417, from a walk through all 88 tools of the MCP bridge with a filled demo."""

from fastapi.testclient import TestClient

from tests.harness_support import build_harness_app
from tests.test_openai_proxy import serve_model

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def test_a_helper_gets_an_answer_from_the_made_up_model(tmp_path):
    """The demo's model answered the chat, the gateway and the agent sessions.
    Helpers looked for a real tunnel to it: "No healthy endpoint", and a swarm
    that was "degraded"."""
    with TestClient(build_harness_app(tmp_path, mock=True)) as client:
        serve_model(client, MODEL)
        client.app.state.dispatcher.sync_subagent_endpoints()
        [model] = client.get("/subagents/models").json()["models"]
        assert model["model"] == MODEL and len(model["active_endpoints"]) == 1
        assert client.get("/subagents/swarm/status").json()["health"] == "ok"
        answer = client.post("/subagents/dispatch", json={"model": MODEL, "prompt": "hi"})
        assert answer.status_code == 200, answer.text
        assert answer.json()["choices"][0]["message"]["content"]


def test_an_approval_that_never_was_is_not_said_to_be_decided(client):
    answer = client.post("/approvals/no-such-card", json={"approve": True})
    assert (answer.status_code, answer.json()["detail"]) == (404, "approval no-such-card not found")
