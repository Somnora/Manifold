"""An Autopilot run that stopped before it was done, and goes on (Phase 585).

A run ended with Manifold, and could only be begun again from nothing. After a
kill nobody was told, a question to a person stayed open for good, and what the
run was doing at that moment stood nowhere."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.agent import CLOSED, as_said, limits_to_go_on
from app.brains import BrainRegistry
from app.config import Guardrails
from app.db import Database, utcnow
from app.local_runners import stable_id
from tests.conftest import make_settings
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run
from tests.test_instance_attribution import owner, principal  # noqa: F401 - a fixture


def wait_until(done, seconds=10.0):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.02)


def say(action, **args):
    return json.dumps({"thought": "", "action": action, "args": args})


LAUNCH = say("launch_gpu", instance_type="gpu_1x_a10", region="us-east-1",
             filesystem="manifold-data")
WAIT, DONE = say("wait", seconds=60), say("done", summary="All done.")


@pytest.fixture
def place(tmp_path, mock_client, mock_storage, mock_sidecar):
    """start(goal, *replies, **body) and an app that can be started again on the same data."""
    class Place:
        def __init__(self):
            self.open([])

        def open(self, replies):
            self.brain = ScriptedBrain(replies)
            self.app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                                 self.brain, guardrails=Guardrails(
                                     max_concurrent_instances=3, max_hourly_spend_usd=9.00))
            self.client = TestClient(self.app)
            self.client.__enter__()
            self.db = self.app.state.orchestrator.db

        def close(self):
            self.client.__exit__(None, None, None)

        def start(self, *replies, **body):
            self.brain.replies = list(replies)
            self.on = getattr(self, "on", None) or make_brain_instance(self.client)
            asked = {"goal": "Train the model.", "brain": f"instance:{self.on}",
                     "approve_actions": [], **body}
            got = self.client.post("/autopilot/runs", json=asked)
            assert got.status_code == 202, got.text
            return got.json()["run"]["id"]

        def run(self, run_id):
            return self.client.get(f"/autopilot/runs/{run_id}").json()

        def doing(self, run_id, action):
            wait_until(lambda: (self.run(run_id)["doing"] or {}).get("action") == action)

        def on_again(self, run_id, *replies, **body):
            self.brain.replies = list(replies)
            return self.client.post(f"/autopilot/runs/{run_id}/resume", json=body)

        def killed(self, run_id):
            """What a kill leaves behind: nothing is closed. Then the next start."""
            left = dict(self.db._execute(
                "SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone())
            cards = [a["id"] for a in self.db.pending_approvals()]
            self.close()
            db = Database(str(tmp_path / "test.db"))
            db._execute("DELETE FROM agent_steps WHERE run_id = ? AND seq > ?",
                        (run_id, left["steps_taken"]))
            db._execute("DELETE FROM notifications", ())
            db._execute("UPDATE agent_runs SET status = 'running', finished_at = NULL, "
                        "error = NULL, doing = ?, steps_taken = ? WHERE id = ?",
                        (left["doing"], left["steps_taken"], run_id))
            for card in cards:
                db._execute("UPDATE approvals SET status = 'pending', decided_at = NULL "
                            "WHERE id = ?", (card,))
            db.close()
            self.open([])

        def bell(self):
            return [n for n in self.client.get("/notifications").json()["notifications"]
                    if n["kind"] == "run_finished"]

    it = Place()
    yield it
    it.close()


def test_a_killed_run_is_said_and_goes_on(place):
    run_id = place.start(LAUNCH, WAIT)
    place.doing(run_id, "wait")
    began = place.run(run_id)["doing"]["at"]
    place.killed(run_id)
    run = place.run(run_id)
    assert (run["status"], run["error"], run["doing"]) == ("failed", CLOSED, None)
    assert run["finished_at"] == began       # not when somebody looked again
    assert [s["action"] for s in run["steps"]] == ["launch_gpu", "wait"]
    assert run["steps"][1]["result"]["cut_short"] is True
    [bell] = place.bell()
    assert bell["title"] == "Autopilot run cut short, its machine is still on"
    assert "gpu_1x_a10, $" in bell["body"] and "Resume on the Autopilot page" in bell["body"]

    got = place.on_again(run_id, DONE)
    assert got.status_code == 200, got.text
    run = wait_run(place.client, run_id)
    assert (run["status"], run["summary"], run["steps_taken"]) == ("succeeded", "All done.", 3)
    [asked] = place.brain.calls
    said = asked["messages"]
    assert [m["role"] for m in said] == ["system", "user", "assistant", "user",
                                         "assistant", "user"]
    assert json.loads(said[2]["content"])["action"] == "launch_gpu"
    assert f"({CLOSED})" in said[-1]["content"] and "look before you act" in said[-1]["content"]


def test_a_question_does_not_outlive_its_run(place):
    run_id = place.start(LAUNCH, approve_actions=["launch_gpu"])
    wait_until(lambda: place.client.get("/approvals/pending").json()["approvals"])
    place.killed(run_id)
    assert place.client.get("/approvals/pending").json()["approvals"] == []
    [step] = place.run(run_id)["steps"]
    assert "Nothing was done" in step["result"]["error"]
    # The approvals that it began with still count.
    assert place.on_again(run_id, LAUNCH).status_code == 200
    wait_until(lambda: place.client.get("/approvals/pending").json()["approvals"])
    assert len(place.client.get("/instances").json()["instances"]) == 1


def test_what_may_have_happened_is_not_called_undone(place):
    run_id = place.start(say("launch_gpu", instance_type="gpu_1x_a10", region="us-east-1",
                             filesystem="manifold-data"))
    wait_run(place.client, run_id)
    place.db._execute(
        "UPDATE agent_runs SET status = 'running', doing = ? WHERE id = ?",
        (json.dumps({"seq": 9, "at": "2026-01-01T00:00:00+00:00", "thought": "",
                     "action": "terminate_instance", "args": {"instance_id": "i"}}), run_id))
    place.app.state.autopilot.close_left_running(utcnow())
    run = place.run(run_id)
    assert "it may have happened or not" in run["steps"][-1]["result"]["error"]
    assert run["finished_at"] == "2026-01-01T00:00:00+00:00"


def test_a_kill_between_the_step_and_its_mark(place):
    """The step was written, `doing` not yet emptied: the start must not fail on it."""
    run_id = place.start(say("list_instances"), DONE)
    wait_run(place.client, run_id)
    place.db._execute(
        "UPDATE agent_runs SET status = 'running', doing = ? WHERE id = ?",
        (json.dumps({"seq": 1, "at": utcnow(), "thought": "", "action": "list_instances",
                     "args": {}}), run_id))
    assert place.app.state.autopilot.close_left_running(utcnow()) == 1
    assert [s["seq"] for s in place.run(run_id)["steps"]] == [1, 2]


def test_a_run_goes_on_past_its_limits_only_when_told_how_far(place):
    run_id = place.start(say("list_instances"), max_steps=1, token_budget=1_000_000)
    assert wait_run(place.client, run_id)["status"] == "exhausted"
    refused = place.on_again(run_id)
    assert refused.status_code == 409 and "all of its 1 steps" in refused.json()["detail"]
    assert place.on_again(run_id, DONE, more_steps=2).status_code == 200
    run = wait_run(place.client, run_id)
    assert (run["status"], run["max_steps"], run["steps_taken"]) == ("succeeded", 3, 2)
    done = place.on_again(run_id)
    assert done.status_code == 409 and "is done" in done.json()["detail"]


def test_a_cancelled_run_goes_on_and_a_running_one_does_not(place):
    run_id = place.start(WAIT)
    place.doing(run_id, "wait")
    running = place.on_again(run_id)
    assert running.status_code == 409 and "has not ended" in running.json()["detail"]
    place.client.post(f"/autopilot/runs/{run_id}/cancel")
    assert wait_run(place.client, run_id)["status"] == "cancelled"
    assert place.bell() == []           # who cancels it is looking at it
    wait_until(lambda: run_id not in place.app.state.autopilot.tasks)
    assert place.on_again(run_id, DONE).status_code == 200
    assert wait_run(place.client, run_id)["status"] == "succeeded"


def test_the_limits_of_a_run_that_goes_on():
    run = {"max_steps": 20, "steps_taken": 5, "token_budget": 100, "tokens_used": 130}
    with pytest.raises(ValueError, match="more_tokens"):
        limits_to_go_on(run, None, None)
    assert limits_to_go_on(run, None, 50) == (20, 180)
    assert limits_to_go_on(run, 10, 50) == (30, 180)
    free = {**run, "max_steps": 0, "token_budget": None}
    assert limits_to_go_on(free, None, None) == (0, None)
    for more in ((5, None), (None, 5)):
        with pytest.raises(ValueError, match="no (step|token) limit"):
            limits_to_go_on(free, *more)


def test_the_conversation_from_the_steps():
    step = {"seq": 1, "at": "", "thought": "t", "action": "wait", "args": {}, "result": {"a": 1}}
    said = as_said([step, {**step, "action": "__brain_error__"},
                    {**step, "action": "__invalid__", "thought": ""}])
    assert [m["content"] for m in said] == [
        '{"thought": "t", "action": "wait", "args": {}}', '{"a": 1}', "(no answer)", '{"a": 1}']


def test_only_who_started_it_or_an_admin(owner):
    """What it launches counts as theirs."""
    ana, ben = (principal(owner, name) for name in ("ana", "ben"))
    db = owner.app.state.orchestrator.db
    run_id = db.create_agent_run(goal="g", brain_instance_id="local:x/y", brain_model="y",
                                 max_steps=5, created_by="ana")
    db.update_agent_run(run_id, status="failed", error=CLOSED)
    said = {who: client.post(f"/autopilot/runs/{run_id}/resume", json={})
            for who, client in (("ana", ana), ("ben", ben), ("owner", owner))}
    assert said["ben"].status_code == 403 and "ana started this run" in said["ben"].text
    # Theirs gets as far as its model, which is not there.
    assert [said[who].status_code for who in ("ana", "owner")] == [409, 409]
    assert db.get_agent_run(run_id)["status"] == "failed"


def test_a_model_of_this_computer_that_is_gone_is_named(tmp_path):
    class NoneRunning:
        def running_endpoints(self):
            return []

    brains = BrainRegistry(make_settings(tmp_path), None, None, {},
                           local_runners=NoneRunning())
    name = f"local:llamacpp-{stable_id('llamacpp', 'org/m')}/org/m"
    for ref in (name, "local:llamacpp-lr_00000000/org/m"):
        with pytest.raises(ValueError, match="org/m is not running on this computer now"):
            brains.resolve(ref)
