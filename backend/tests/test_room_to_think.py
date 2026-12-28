"""A brain that thinks before it answers (Phase 336).

Autopilot and the config writer asked for at most 2,048 tokens. A server counts
a thought as well, so a model such as Qwen3 on the user's own machine came to
the limit first: Autopilot ended with "unparseable output", and a config of
which the end was missing could pass every check."""

import json

import pytest
from fastapi.testclient import TestClient

from app.frontier import ROOM_TO_THINK
from app.gateway_router import short_answer
from app.model_client import MockModelClient, ModelClientError
from tests.test_autopilot import (ScriptedBrain, build_app, make_brain_instance,
                                  wait_run)
from tests.test_distill_v2 import DATASET, GOOD_CONFIG

ASK = {"model": "m", "messages": [{"role": "user", "content": "Go."}]}
FULL = 2048 + ROOM_TO_THINK
REFUSED = ("This model's maximum context length is 8192 tokens. However, you requested "
           "16484 tokens (100 in the messages, 16384 in the completion).")


async def test_a_thought_does_not_use_up_the_answer():
    model = MockModelClient()
    model.queue_reply(reasoning="Let me think.", content="yes")
    answer = await short_answer(model, 8000, ASK, 2048)
    assert (answer.text, answer.cut) == ("yes", False)
    assert model.requests[0]["payload"]["max_tokens"] == FULL


async def test_a_small_window_is_asked_for_what_fits():
    model = MockModelClient()
    model.queue_error(REFUSED, status=400,
                      body=json.dumps({"error": {"message": REFUSED}}))
    model.queue_reply(content="yes")
    assert (await short_answer(model, 8000, ASK, 2048)).text == "yes"
    assert [r["payload"]["max_tokens"] for r in model.requests] == [FULL, 8076]


async def test_a_model_that_repeats_itself_does_not_fill_the_room():
    model = MockModelClient()
    model.queue_reply(content="again " * 20_000)
    answer = await short_answer(model, 8000, ASK, 2048)
    assert answer.cut and len(answer.text) < 2048 * 5 + 10


async def test_what_a_server_says_in_its_stream_is_an_error():
    class Refuses(MockModelClient):
        async def chat_stream(self, port, payload):
            yield 'data: {"error": {"message": "out of memory", "code": 500}}\n\n'

    with pytest.raises(ModelClientError, match="out of memory"):
        await short_answer(Refuses(), 8000, ASK, 2048)


def test_autopilot_is_told_that_its_reply_was_cut_off(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    class CutFirst(ScriptedBrain):
        async def chat_stream(self, port, payload):
            async for event in super().chat_stream(port, payload):
                yield event
                if len(self.calls) == 1:
                    end = {"choices": [{"delta": {}, "finish_reason": "length"}]}
                    yield f"data: {json.dumps(end)}\n\n"
                    return

    model = CutFirst(['{"thought": "First I will',
                      '{"action": "done", "args": {"summary": "ok"}}'])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, model)
    with TestClient(app) as client:
        brain = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Say ok.", "brain_instance_id": brain}).json()["run"]["id"]
        run = wait_run(client, run_id)
    assert run["status"] == "succeeded", run["error"]
    told = model.calls[-1]["messages"][-1]["content"]
    assert "cut off at its token limit" in told


def test_a_config_that_was_cut_off_is_refused(client, mock_model):
    """The part that came passes every check."""
    client.app.state.brains.resolve = lambda ref: (mock_model, "m", 8000)
    request = {"spec": "tag film shots", "dataset": DATASET, "brain": "api:stub"}
    mock_model.queue_reply(content=GOOD_CONFIG)
    assert client.post("/distill/config", json=request).status_code == 200
    mock_model.queue_reply(content=GOOD_CONFIG, finish_reason="length")
    resp = client.post("/distill/config", json=request)
    assert resp.status_code == 502
    assert "not whole" in resp.json()["detail"]
