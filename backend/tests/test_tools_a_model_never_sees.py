"""An agent session on a model that never sees the tools of a request (Phase 390).

The chat templates of Gemma 3, Phi-4, Qwen2.5-VL and others leave the tools out
without a word. The server takes them, so nothing refused, and the session went
on with a model that did not know that it could do anything."""

import asyncio
import json

import httpx
import pytest

from app.brains import ExternalBrainClient
from app.gateway_middleware import estimate_tokens
from app.model_client import ModelClientError
from tests.harness_support import FakeGateway, Reply, ScriptedModel, wait_run_end
from tests.test_chat_templates import gemma_3
from tests.test_harness_runtime import (  # noqa: F401  (fixtures)
    ADMIN, _text_call, local, repo, runtimes, tool_turns)
from tests.test_model_transport import patch_httpx
from tests.test_swarm_limits import WHO, make_swarm  # noqa: F401  (fixture)

HIDDEN = "the model's chat template does not show it any tools"
ASSUMED = "assumed: OpenAI-compatible engine"


class Gemma(ScriptedModel):
    """Counts prompts as its server does: without the tools."""
    asked = 0
    shows = False

    async def tokenize(self, port, payload):
        self.asked += 1
        assert payload["model"] == self.model_id
        return {"count": estimate_tokens(
            payload if self.shows else {"messages": payload["messages"]}), "source": "/tokenize"}


class Llama(Gemma):
    shows = True


class Slow(Gemma):
    async def tokenize(self, port, payload):
        await asyncio.sleep(60)


class Odd(Gemma):
    async def tokenize(self, port, payload):
        return {"count": None}


class Refuses(Gemma):
    async def tokenize(self, port, payload):
        if payload.get("tools"):
            raise ModelClientError("this model has no tools", status=400)
        return {"count": 5}


@pytest.mark.parametrize("model, asks, mode, reason", [
    (Gemma, {}, "fallback", HIDDEN),
    (Llama, {}, "native", ASSUMED),
    # Nobody can tell: a server that refuses tools says so when it gets them.
    (ScriptedModel, {}, "native", ASSUMED),
    (Slow, {}, "native", ASSUMED),
    (Odd, {}, "native", ASSUMED),
    (Refuses, {}, "native", ASSUMED),
    # Who starts the session may know better.
    (Gemma, {"tool_mode": "native"}, "native", "requested"),
])
async def test_a_session_asks_whether_its_model_sees_the_tools(
        tmp_path, runtimes, monkeypatch, model, asks, mode, reason):  # noqa: F811
    monkeypatch.setattr("app.harness.runtime.MODEL_INFO_TIMEOUT_SECONDS", 0.2)
    view = await runtimes(tmp_path, model()).create_session({"model": "m", **asks}, **ADMIN)
    assert (view["tool_mode"], view["tool_mode_reason"]) == (mode, reason)


async def test_an_api_elsewhere_is_not_asked(tmp_path, runtimes):  # noqa: F811
    model = Gemma()
    runtime = runtimes(tmp_path, model, gateway=FakeGateway(model, kind="api"))
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    assert (view["tool_mode"], model.asked) == ("native", 0)


async def test_such_a_session_works_from_start_to_end(tmp_path, repo, runtimes):  # noqa: F811
    """The model writes its call as text and reads the answer as the user's
    words, in a conversation that Gemma 3 does not refuse."""
    model = Gemma([Reply(content=_text_call("read_file", {"path": "README.md"})),
                   Reply(content="The README says hello.")])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "m", **local(repo)}, **ADMIN)
    await runtime.send_message(view["id"], "Read the README.", **ADMIN)
    row = await wait_run_end(runtime, view["id"])
    assert row["status"] == "completed"
    (result,) = tool_turns(runtime, view["id"])
    assert result["meta"]["ok"] is True
    for payload in model.payloads:
        assert "tools" not in payload and gemma_3(payload["messages"]) is None
    assert "read_file" in model.payloads[0]["messages"][0]["content"]
    assert "hello" in model.payloads[1]["messages"][-1]["content"]


async def test_a_helper_on_another_model_is_asked_by_itself(make_swarm):  # noqa: F811
    """It took over how its parent's model calls tools."""
    model = Gemma([Reply(content="done")] * 2)
    runtime, swarm, parent = await make_swarm(model, session={"tool_mode": "native"})
    for wanted, mode in (("other", "fallback"), (None, "native")):
        helper = await swarm.spawn_subagent(parent, role="coder", goal="g", model_ref=wanted, **WHO)
        row = await wait_run_end(runtime, helper["subagent_id"])
        assert row["tool_mode"] == mode, wanted


async def test_a_local_engine_counts_with_an_answer_of_one_token(monkeypatch):
    """MLX, Ollama and LM Studio have no other way to say it."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "H"},
                         "finish_reason": "length"}],
            **({"usage": {"prompt_tokens": 12}} if len(seen) == 1 else {})})

    patch_httpx(monkeypatch, handler)
    brain = ExternalBrainClient("http://127.0.0.1:8080/v1")
    ask = {"model": "m", "messages": [{"role": "user", "content": "Hello."}]}
    assert await brain.count_short_prompt(0, ask) == 12
    assert seen == [{**ask, "max_tokens": 1}]
    assert await brain.count_short_prompt(0, ask) is None
    # Not for /v1/messages/count_tokens, which counts whole conversations.
    assert not hasattr(brain, "tokenize")
