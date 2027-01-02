"""A running embedding server is known as one (Phase 398)."""

from __future__ import annotations

import time

import pytest

from app.dispatcher import EMBEDDINGS_ONLY, agent_readiness_probe
from app.gateway_router import Endpoint, RouteError, default_gateway_config, resolve
from app.model_client import ModelClientError
from tests.test_openai_proxy import serve_model

# What llama-server 1.1.1 says to a chat when it was started for embeddings.
REFUSAL = "model returned 500: the current context does not support logits computation"
INFO = {"data": [{"id": "m"}]}
MODEL = "Qwen/Qwen2.5-7B-Instruct"


class Server:
    """Answers what it is told to: an exception is raised, anything else returned."""

    def __init__(self, with_tools, plain=None, vector=None):
        self.with_tools, self.plain, self.vector, self.asked = with_tools, plain, vector, []

    def _give(self, what, answer):
        self.asked.append(what)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def chat_completion(self, port, payload):
        if payload.get("tools"):
            return self._give("tools", self.with_tools)
        return self._give("chat", self.plain)

    async def embeddings(self, port, payload):
        return self._give("embeddings", self.vector)


def refuses(status=500):
    return ModelClientError(REFUSAL, status=status)


VECTOR = {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
TEXT = {"choices": [{"message": {"content": "Hi"}}]}


async def probe(server, **more):
    return await agent_readiness_probe(server, 8080, INFO, timeout=2.0, max_tokens=8, **more)


async def test_an_embedding_server_says_that_it_never_becomes_agent_ready():
    found = await probe(Server(refuses(), refuses(), VECTOR))
    assert found["gives_embeddings"] is True
    assert found["agent_ready"] is False and found["tool_calling_verified"] is None
    assert found["probe_error"] == EMBEDDINGS_ONLY


async def test_one_that_was_started_for_embeddings_is_not_asked_to_chat():
    """llama-server lets a model like Qwen3-Embedding chat, and it writes nonsense."""
    server = Server(TEXT, TEXT, VECTOR)
    found = await probe(server, embeddings=True)
    assert found["gives_embeddings"] is True and server.asked == ["embeddings"]
    found = await probe(Server(TEXT, TEXT, refuses(501)), embeddings=True)
    assert found["gives_embeddings"] is None and "gave none" in found["probe_error"]


@pytest.mark.parametrize("server, asked", [
    # A chat model that takes no tools, on an engine that gives embeddings too (Ollama).
    (Server(refuses(400), TEXT, VECTOR), ["tools", "chat"]),
    # A classifier, or a server that is broken.
    (Server(refuses(), refuses(), refuses(404)), ["tools", "chat", "embeddings"]),
    (Server(refuses(), refuses(), {"data": []}), ["tools", "chat", "embeddings"]),
    # No answer at all says nothing about the model.
    (Server(ModelClientError("connection refused")), ["tools"]),
    (Server(refuses(), ModelClientError("connection lost"), VECTOR), ["tools", "chat"]),
])
async def test_nothing_else_is_taken_for_one(server, asked):
    found = await probe(server)
    assert found["gives_embeddings"] is None and found["agent_ready"] is False
    assert "the tool-call probe failed" in found["probe_error"]
    assert server.asked == asked


def ep(instance, model, embeds=False):
    return Endpoint(instance_id=instance, port=8080, task_id=f"t-{instance}", model_id=model,
                    template="vllm-serve", ready=True, served=((model, None),),
                    gives_embeddings=embeds)


CHAT, BGE = ep("i-a", "Qwen/Qwen3-8B"), ep("i-b", "BAAI/bge-m3", True)


@pytest.mark.parametrize("embeddings, model", [(False, "Qwen/Qwen3-8B"), (True, "BAAI/bge-m3")])
def test_another_name_still_means_the_only_model_that_can_answer(embeddings, model):
    """Claude Code asks for claude-…, and an embedding model runs beside the chat model."""
    found, = resolve("claude-x", [CHAT, BGE], default_gateway_config(), embeddings=embeddings)
    assert [t.upstream_model for t in found.targets] == [model]


def test_without_a_model_that_can_answer_nothing_is_picked():
    with pytest.raises(RouteError) as refused:
        resolve("claude-x", [BGE], default_gateway_config())
    assert refused.value.status == 404 and "BAAI/bge-m3" in refused.value.message
    # Nobody has asked these two yet, so nothing changes.
    other = ep("i-b", "BAAI/bge-m3")
    with pytest.raises(RouteError):
        resolve("claude-x", [CHAT, other], default_gateway_config())
    assert resolve("claude-x", [other], default_gateway_config(), embeddings=True)


def test_from_the_model_page_to_the_gateway(client, mock_model, monkeypatch):
    async def refuse(port, payload):
        raise refuses()

    monkeypatch.setattr(mock_model, "chat_completion", refuse)
    instance = serve_model(client)
    until = time.monotonic() + 5
    while (seen := client.get(f"/instances/{instance}/model").json()).get("agent_probe") != "done":
        assert time.monotonic() < until, seen
        time.sleep(0.02)
    assert seen["ready"] is True and seen["agent_ready"] is False
    assert seen["gives_embeddings"] is True and seen["probe_error"] == EMBEDDINGS_ONLY

    hello = [{"role": "user", "content": "hi"}]
    said = client.post("/v1/chat/completions", json={"model": MODEL, "messages": hello})
    assert said.status_code == 400 and "/v1/embeddings" in said.json()["error"]["message"]
    said = client.post(f"/instances/{instance}/chat", json={"messages": hello})
    assert said.status_code == 409 and "/v1/embeddings" in said.json()["detail"]
    assert client.post("/v1/embeddings", json={"model": MODEL, "input": "x"}).status_code == 200
    brain, = (b for b in client.get("/brains").json()["brains"] if b["kind"] == "instance")
    assert brain["label"].endswith("(GPU machine, embeddings only)")
    assert brain["gives_embeddings"] is True


def test_how_the_job_was_started_decides(client, mock_model):
    dispatcher, queue = client.app.state.dispatcher, client.app.state.queue
    instance = serve_model(client)
    task = client.get(f"/instances/{instance}/model").json()["task_id"]
    ready, get = dispatcher.model_ready, queue.get
    seen = []

    async def probed():
        queue.get = lambda task_id: {**get(task_id), "parameters": {"embeddings": True}}
        dispatcher._drop_agent_probe(task)
        await ready(instance, task, 8000, agent_probe=True)
        await dispatcher.agent_probe_settled(task)
        seen.append(await ready(instance, task, 8000))

    client.portal.call(probed)
    assert seen[0]["gives_embeddings"] is True and dispatcher.gives_embeddings(task) is True


def test_a_chat_model_is_not_marked(client, mock_model):
    instance = serve_model(client)
    until = time.monotonic() + 5
    while (seen := client.get(f"/instances/{instance}/model").json()).get("agent_probe") != "done":
        assert time.monotonic() < until, seen
        time.sleep(0.02)
    assert seen["agent_ready"] is True and seen["gives_embeddings"] is None
