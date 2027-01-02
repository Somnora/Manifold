"""A model that gives no answer for a moment (Phase 277).

A session that worked through the night was "failed" for good when its model could
not be reached for half a minute, and at once when a reply broke off. Autopilot gave
up after three tries, two seconds apart.
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from app.gateway_router import RouteError, route_error_from_upstream
from app.model_client import ModelClientError
from app.patience import LOST_ANSWERS, ON_ITS_WAY_SECONDS, PATIENCE_SECONDS, Patience
from tests.harness_support import (EventLog, Reply, ScriptedModel, call, wait_run_end,
                                   wait_until)
from tests.test_autopilot import (ScriptedBrain, build_app, make_brain_instance,
                                  wait_run)
from tests.test_harness_runtime import (ADMIN, local, repo, runtimes, start,  # noqa: F401
                                        turns_of)

DONE = '{"action": "done", "args": {"summary": "finished"}}'


def waits_for(error, patience=None):
    patience = patience or Patience()
    waits = []
    while (wait := patience.wait_after(error)) is not None:
        waits.append(wait)
    return waits


def test_how_long_each_kind_of_failure_is_tried_again():
    not_now = RouteError(503, "busy", "x", retry_after=5)
    waits = waits_for(not_now)
    assert waits[:4] == [5, 10, 20, 30] and max(waits) == 30
    assert PATIENCE_SECONDS <= sum(waits) < PATIENCE_SECONDS + 30
    assert len(waits_for(RouteError(502, "gone", "x", lost=True))) == LOST_ANSWERS
    assert waits_for(RouteError(400, "no", "x")) == []


def test_lost_answers_do_not_use_up_the_patience_for_the_rest():
    patience = Patience()
    for _ in range(LOST_ANSWERS):
        assert patience.wait_after(RouteError(502, "gone", "x", lost=True))
    assert patience.wait_after(RouteError(503, "busy", "x", retry_after=5))


def test_a_model_on_its_way_to_this_computer_uses_up_nothing():
    patience = Patience()
    coming = RouteError(503, "1.5 GB of 6.0 GB so far", "model_loading", retry_after=5,
                        on_its_way=True)
    for _ in range(1000):
        assert patience.wait_after(coming) == ON_ITS_WAY_SECONDS
    assert patience.wait_after(RouteError(503, "busy", "x", retry_after=5)) == 5


@pytest.mark.parametrize("error, again, lost", [
    (ModelClientError("no route", unreachable=True), True, False),
    (ModelClientError("read timeout"), False, True),
    (ModelClientError("crashed", status=500), False, True),
    (ModelClientError("busy", status=503), True, False),
    (ModelClientError("slow down", status=429), True, False),
    (ModelClientError("wrong key", status=401), False, False),
    (ModelClientError("bad request", status=400), False, False),
])
def test_which_failures_may_pass(error, again, lost):
    exc = route_error_from_upstream(error)
    assert (exc.retry_after is not None, exc.lost) == (again, lost)


class AwayFor(ScriptedModel):
    """Cannot be reached for the first `times` requests."""

    def __init__(self, times, replies=()):
        super().__init__(replies)
        self.times = times

    async def _stream(self, payload):
        if self.times:
            self.times -= 1
            raise ModelClientError("no network", unreachable=True)
        async for event in super()._stream(payload):
            yield event


async def test_a_session_goes_on_when_its_model_can_be_reached_again(
        tmp_path, repo, runtimes):  # noqa: F811
    model = AwayFor(12, [Reply(content="here again")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    said = log.of("model_retry", sid)
    assert len(said) == 12 and "no network" in said[0]["message"]
    assert turns_of(runtime, sid)[-1]["content"] == "here again"


async def test_a_session_waits_as_long_as_its_model_is_downloaded(
        tmp_path, repo, runtimes):  # noqa: F811
    """It was given up after ten minutes, in the middle of a download that went well."""
    class Coming(AwayFor):
        async def _stream(self, payload):
            if self.times:
                self.times -= 1
                raise RouteError(503, f"{self.times} GB to come", "model_loading",
                                 retry_after=5, on_its_way=True)
            async for event in super()._stream(payload):
                yield event
    runtime = runtimes(tmp_path, Coming(200, [Reply(content="here now")]))
    log = EventLog(runtime.db)
    sid = await start(runtime, "hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    said = log.of("model_retry", sid)
    assert len(said) == 200 and said[0]["code"] == "model_loading"
    assert sum(each["wait_seconds"] for each in said) > 2 * PATIENCE_SECONDS


async def test_a_reply_that_broke_off_is_asked_for_again(
        tmp_path, repo, runtimes):  # noqa: F811
    broken = Reply(content="I will write", cut=True, tool_calls=[
        call("write_file", {"path": "half.txt", "content": "x"})])
    model = ScriptedModel([broken, Reply(content="the whole answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    # Nothing of the first is kept, and its tool did not run.
    assert [t["content"] for t in turns_of(runtime, sid) if t["role"] == "assistant"] \
        == ["the whole answer"]
    assert not (repo / "half.txt").exists()
    assert model.payloads[0]["messages"] == model.payloads[1]["messages"]


async def test_a_wait_ends_at_once_when_a_person_stops_it(
        tmp_path, repo, runtimes):  # noqa: F811
    model = AwayFor(10_000)
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)

    async def long(seconds):
        await asyncio.sleep(60 if seconds >= 5 else 0.001)

    runtime._sleep = long
    sid = await start(runtime, "hello", **local(repo))
    await wait_until(lambda: log.of("model_retry", sid))
    await runtime.interrupt(sid, **ADMIN)
    row = await wait_run_end(runtime, sid, timeout=10)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_user")


# == Autopilot ===========================================================================


class BrainAwayFor(ScriptedBrain):
    def __init__(self, times, replies, error=None):
        super().__init__(replies)
        self.times = times
        self.error = error or ModelClientError("no network", unreachable=True)

    async def chat_stream(self, port, payload):
        if self.times:
            self.times -= 1
            raise self.error
        async for event in super().chat_stream(port, payload):
            yield event


def autopilot(tmp_path, mock_client, mock_storage, mock_sidecar, brain, seen):
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        runner = app.state.autopilot
        db = app.state.orchestrator.db

        async def quick(seconds):
            seen.append((seconds, [r["error"] for r in db.list_agent_runs()]))
            await asyncio.sleep(0)

        runner._sleep = quick
        run_id = client.post("/autopilot/runs", json={
            "goal": "Anything.", "brain_instance_id": brain_id}).json()["run"]["id"]
        return wait_run(client, run_id)


def test_autopilot_goes_on_when_its_model_can_be_reached_again(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    seen = []
    run = autopilot(tmp_path, mock_client, mock_storage, mock_sidecar,
                    BrainAwayFor(12, [DONE]), seen)
    assert run["status"] == "succeeded"
    assert run["steps_taken"] == 1          # waiting is not a step
    assert "no network" in seen[0][1][0]    # its card said so meanwhile
    assert not run["error"]


def test_autopilot_waits_as_long_as_its_model_is_downloaded(
        tmp_path, mock_client, mock_storage, mock_sidecar, monkeypatch):
    left = [f"m.gguf is still being downloaded, {n} GB of 200 GB so far" for n in range(200)]
    asked = []

    async def coming(self, refs):
        asked.extend(refs)
        return left.pop(0) if left else None
    monkeypatch.setattr("app.brains.BrainRegistry.still_coming", coming)
    seen = []
    run = autopilot(tmp_path, mock_client, mock_storage, mock_sidecar,
                    ScriptedBrain([DONE]), seen)
    assert run["status"] == "succeeded" and run["steps_taken"] == 1 and not run["error"]
    assert sum(s for s, _ in seen) == 200 * ON_ITS_WAY_SECONDS
    assert "waits for its model" in seen[1][1][0] and "1 GB of 200 GB" in seen[1][1][0]
    assert set(asked) == {run["brain_instance_id"]}


def test_autopilot_ends_when_its_model_stays_away(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    seen = []
    run = autopilot(tmp_path, mock_client, mock_storage, mock_sidecar,
                    BrainAwayFor(10_000, []), seen)
    assert run["status"] == "failed" and "no network" in run["error"]
    assert PATIENCE_SECONDS <= sum(s for s, _ in seen) < PATIENCE_SECONDS + 30


def test_autopilot_does_not_wait_for_an_answer_that_was_no(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    seen = []
    no = ModelClientError("wrong key", status=401, body=json.dumps({"error": "wrong key"}))
    run = autopilot(tmp_path, mock_client, mock_storage, mock_sidecar,
                    BrainAwayFor(10_000, [], no), seen)
    assert run["status"] == "failed" and "wrong key" in run["error"]
    assert [s for s, _ in seen] == [2, 2]
