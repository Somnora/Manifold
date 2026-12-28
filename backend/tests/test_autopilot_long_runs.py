"""A long Autopilot run makes room in its conversation (Phase 348). A few lists
and logs are more than an ordinary model reads, and the run used to end there."""

import json

from fastapi.testclient import TestClient

from app.agent import LEFT_OUT, REST_REMOVED
from app.gateway_middleware import estimate_tokens
from app.model_client import ModelClientError
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run

LIST = '{"action": "list_templates", "args": {}}'       # about 5,500 tokens each
DONE = '{"action": "done", "args": {"summary": "ok"}}'


class SmallBrain(ScriptedBrain):
    """Refuses what does not fit, in vLLM's words, and stops at a limit."""

    def __init__(self, replies, window):
        super().__init__(replies)
        self.window = window
        self.refused = 0

    async def chat_stream(self, port, payload):
        prompt, asked = estimate_tokens(payload), payload["max_tokens"]
        window = self.window(prompt) if callable(self.window) else self.window
        if prompt + asked > window:
            self.refused += 1
            raise ModelClientError("400", status=400, body=json.dumps({"error": {"message": (
                f"This model's maximum context length is {window} tokens. However, you requested "
                f"{prompt + asked} tokens ({prompt} in the messages, {asked} in the "
                f"completion).")}}))
        if asked < 300:
            yield "data: " + json.dumps({"choices": [
                {"delta": {"content": LIST[:20]}, "finish_reason": "length"}]}) + "\n\n"
            return
        async for event in super().chat_stream(port, payload):
            yield event


def run_with(brain, tmp_path, mock_client, mock_storage, mock_sidecar):
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        on = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Look around.", "brain_instance_id": on}).json()["run"]["id"]
        return wait_run(client, run_id)


def test_older_results_go_and_the_run_goes_on(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    brain = SmallBrain([LIST] * 5 + [DONE], window=16000)
    run = run_with(brain, tmp_path, mock_client, mock_storage, mock_sidecar)
    assert (run["status"], run["steps_taken"]) == ("succeeded", 6), run["error"]
    assert not any(s["action"] == "__brain_error__" for s in run["steps"])
    system, begin, *rest = [m["content"] for m in brain.calls[-1]["messages"]]
    assert "Look around." in system
    assert rest[0::2] == [LIST] * 5                     # what it did stays
    assert rest[1] == LEFT_OUT and "llm-judge" in rest[-1] and REST_REMOVED not in rest[-1]


def test_one_result_that_is_too_long_is_cut(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    brain = SmallBrain([LIST, DONE], window=5000)
    run = run_with(brain, tmp_path, mock_client, mock_storage, mock_sidecar)
    assert run["status"] == "succeeded", run["error"]
    newest = brain.calls[-1]["messages"][-1]["content"]
    assert newest.startswith('{"templates"') and newest.endswith(REST_REMOVED)


def test_an_answer_that_had_no_room_is_asked_for_again(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    """The prompt fits, with a hundred tokens left for the answer."""
    full = []

    def window(prompt):
        if prompt > 11000 and not full:
            full.append(prompt + 100)
        return full[0] if full else 100_000

    brain = SmallBrain([LIST, LIST, DONE], window)
    run = run_with(brain, tmp_path, mock_client, mock_storage, mock_sidecar)
    assert (run["status"], run["steps_taken"]) == ("succeeded", 3), run["error"]
    assert not any(s["action"] == "__invalid__" for s in run["steps"])
    assert brain.calls[-1]["messages"][3]["content"] == LEFT_OUT


def test_a_model_that_reads_too_little_is_named_at_once(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    brain = SmallBrain([DONE], window=600)
    run = run_with(brain, tmp_path, mock_client, mock_storage, mock_sidecar)
    assert (run["status"], run["steps_taken"], brain.refused) == ("failed", 1, 1)
    assert run["error"].startswith("the model reads too little for this run: ")
