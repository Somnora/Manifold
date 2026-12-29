"""An Autopilot run says how many tokens it used and can be held to a limit
(Phase 453). A paid API bills each of its steps, and only the number of steps
bounded that: with "unlimited" nothing did."""

import json

import pytest
from fastapi.testclient import TestClient

from app.gateway_router import short_answer
from app.model_client import MockModelClient, ModelClientError
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run

LOOK = '{"action": "list_instances", "args": {}}'
DONE = '{"action": "done", "args": {"summary": "ok"}}'
ASK = {"model": "m", "messages": [{"role": "user", "content": "x" * 400}]}


class Counts(ScriptedBrain):
    """Reports 10,000 tokens for each answer when it is asked to, as vLLM does."""

    async def chat_stream(self, port, payload):
        async for event in super().chat_stream(port, payload):
            if "[DONE]" in event and payload["stream_options"]["include_usage"]:
                yield "data: " + json.dumps({"choices": [], "usage": {
                    "prompt_tokens": 9_800, "completion_tokens": 200}}) + "\n\n"
            yield event


@pytest.fixture
def started(tmp_path, mock_client, mock_storage, mock_sidecar):
    """start(model, **request) -> the finished run."""
    def start(model, **request):
        app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, model)
        with TestClient(app) as client:
            made = client.post("/autopilot/runs", json={
                "goal": "Is all well?", "brain_instance_id": make_brain_instance(client),
                **request})
            assert made.status_code == 202, made.text
            run = wait_run(client, made.json()["run"]["id"])
            [listed] = client.get("/autopilot/runs").json()["runs"]
            assert listed["tokens_used"] == run["tokens_used"]
            return run
    return start


def test_a_run_ends_at_its_token_limit(started):
    model = Counts([LOOK] * 9)
    run = started(model, unlimited_steps=True, token_budget=25_000)
    assert (run["status"], run["steps_taken"], len(model.calls)) == ("exhausted", 3, 3)
    assert run["error"] == "token limit (25,000) reached before done: 30,000 used"
    assert (run["tokens_used"], run["tokens_estimated"], run["token_budget"]) == (
        30_000, False, 25_000)


def test_without_a_limit_it_is_only_counted(started):
    run = started(Counts([LOOK, DONE]))
    assert (run["status"], run["tokens_used"], run["token_budget"]) == ("succeeded", 20_000, None)


def test_a_model_that_does_not_count_is_estimated(started):
    run = started(ScriptedBrain([LOOK, DONE]))
    assert run["status"] == "succeeded"
    assert run["tokens_estimated"] is True and run["tokens_used"] > 1000    # the instructions, twice


@pytest.mark.parametrize("error, counted", [
    ({"status": 401}, False), ({"unreachable": True}, False), ({}, True)])
def test_an_answer_that_broke_off_counts_and_a_refusal_does_not(started, error, counted):
    class Fails(ScriptedBrain):
        async def chat_stream(self, port, payload):
            self.calls.append(payload)
            raise ModelClientError("no", **error)
            yield

    class Once(Counts):
        async def chat_stream(self, port, payload):
            if not self.calls:
                self.calls.append(payload)
                raise ModelClientError("no", **error)
            async for event in super().chat_stream(port, payload):
                yield event

    run = started(Fails([]) if error.get("status") else Once([DONE]))
    assert run["tokens_estimated"] is counted
    assert (run["tokens_used"] > 10_000) is counted, run


@pytest.mark.parametrize("budget", [0, -5, "many"])
def test_a_limit_that_is_none_is_refused(started, budget):
    with pytest.raises(AssertionError, match="token_budget"):
        started(Counts([]), token_budget=budget)


async def test_what_was_thought_counts_too():
    model = MockModelClient()
    model.queue_reply(reasoning="w " * 200, content="yes",
                      usage={"prompt_tokens": 0, "completion_tokens": 0})
    answer = await short_answer(model, 8000, ASK, 2048)
    assert answer.estimated and answer.tokens > 200         # 400 characters asked, 400 thought
    model.queue_reply(reasoning="hm", content="yes",
                      usage={"prompt_tokens": 120, "completion_tokens": 30})
    answer = await short_answer(model, 8000, ASK, 2048)
    assert (answer.tokens, answer.estimated) == (150, False)
