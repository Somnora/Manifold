"""A brain that thinks before it answers (Phase 336).

Autopilot and the config writer asked for at most 2,048 tokens. A server counts
a thought as well, so a model such as Qwen3 on the user's own machine came to
the limit first: Autopilot ended with "unparseable output", and a config of
which the end was missing could pass every check."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.config import AutopilotSettings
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


DRAFT = '{"thought": "stop it?", "action": "terminate_instance", "args": {"instance_id": "%s"}}'
DONE = '{"action": "done", "args": {"summary": "nothing to do"}}'


@pytest.mark.parametrize("reply, steps", [
    ("<think>I could send " + DRAFT + " but nobody asked for it.</think>\n\n" + DONE, ["done"]),
    # The opening tag was in the model's prompt, as DeepSeek R1 has it.
    ("I could send " + DRAFT + " but nobody asked for it.\n</think>\n\n" + DONE, ["done"]),
    # It never came to its answer.
    ("<think>I could send " + DRAFT, ["__invalid__", "done"]),
    ("I could send " + DRAFT + " but" + " no" * 5000, ["__invalid__", "done"]),
])
def test_autopilot_does_not_do_what_was_only_considered(
        tmp_path, mock_client, mock_storage, mock_sidecar, reply, steps):
    """The server had no reasoning parser, so the thought stood in the answer, and
    the first action in the text was carried out (Phase 372)."""
    model = ScriptedBrain([])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, model)
    with TestClient(app) as client:
        brain = make_brain_instance(client)
        model.replies = [reply.replace("%s", brain), DONE]
        run_id = client.post("/autopilot/runs", json={
            "goal": "Is all well?", "brain_instance_id": brain}).json()["run"]["id"]
        run = wait_run(client, run_id)
    assert run["status"] == "succeeded", run["error"]
    assert [step["action"] for step in run["steps"]] == steps
    assert {i.status for i in mock_client.instances.values()} == {"active"}
    # Some chat templates refuse a reply with nothing in it (Phase 387).
    assert all(m["content"] for call in model.calls for m in call["messages"])


async def test_a_thought_in_the_text_has_the_room_of_a_thought():
    thought = " ".join(f"{i} is not it, {i * i % 97} may be." for i in range(3000))
    model = MockModelClient()
    model.queue_reply(content=f"<think>{thought}</think>yes")
    answer = await short_answer(model, 8000, ASK, 2048)
    assert len(thought) > 5 * 2048 and (answer.text, answer.cut) == ("yes", False)


def test_a_config_comes_from_the_answer_and_not_from_the_thought(client, mock_model):
    client.app.state.brains.resolve = lambda ref: (mock_model, "m", 8000)
    mock_model.queue_reply(content=(
        "<think>First idea:\n```yaml\nbase_model: nobody/nothing\n```\nNo.</think>\n" + GOOD_CONFIG))
    resp = client.post("/distill/config", json={
        "spec": "tag film shots", "dataset": DATASET, "brain": "api:stub"})
    assert resp.status_code == 200, resp.text
    assert "nobody/nothing" not in resp.text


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


class Slow(ScriptedBrain):
    """Thinks for a while, one piece after the other, and then answers."""

    def __init__(self, replies, pieces, pause, then_silent=False):
        super().__init__(replies)
        self.pieces, self.pause, self.then_silent = pieces, pause, then_silent

    async def chat_stream(self, port, payload):
        for _ in range(self.pieces):
            await asyncio.sleep(self.pause)
            yield 'data: {"choices": [{"delta": {"reasoning_content": "hm"}}]}\n\n'
        if self.then_silent:
            await asyncio.sleep(60)
        async for event in super().chat_stream(port, payload):
            yield event


async def test_a_slow_model_is_not_a_silent_one():
    """Ten times as long as it may be silent, and never silent for that long."""
    answer = await short_answer(Slow(["yes"], pieces=50, pause=0.1), 0, ASK, 2048, silence=0.5)
    assert answer.text == "yes"


@pytest.mark.parametrize("pieces", [0, 3])
async def test_a_silent_one_is_given_up(pieces):
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            short_answer(Slow(["yes"], pieces, 0.01, then_silent=True), 0, ASK, 2048,
                         silence=0.3), 20)


def test_autopilot_waits_for_a_model_that_is_writing(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    model = Slow(['{"action": "done", "args": {"summary": "ok"}}'], pieces=20, pause=0.1)
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, model,
                    autopilot=AutopilotSettings(chat_timeout_seconds=1.0))
    with TestClient(app) as client:
        brain = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Say ok.", "brain_instance_id": brain}).json()["run"]["id"]
        run = wait_run(client, run_id)
    assert (run["status"], run["steps_taken"]) == ("succeeded", 1), run["error"]
