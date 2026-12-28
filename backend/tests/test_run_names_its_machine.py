"""When an Autopilot run ends, it says which of its machines is still on (Phase 352)."""

import contextlib

import pytest
from fastapi.testclient import TestClient

from app.config import Guardrails
from tests.conftest import wait_for_launch_status
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run
from tests.test_uploads import until

LAUNCH = ('{"action": "launch_gpu", "args": {"instance_type": "gpu_1x_a10", '
          '"region": "us-east-1", "filesystem": "manifold-data"}}')
DONE = '{"action": "done", "args": {"summary": "All done."}}'


@pytest.fixture
def ran(tmp_path, mock_client, mock_storage, mock_sidecar):
    """Runs these replies, and gives the client, the run and its notification."""
    with contextlib.ExitStack() as opened:
        def run(*replies, brain=None):
            app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                            brain or ScriptedBrain(replies),
                            guardrails=Guardrails(max_concurrent_instances=3,
                                                  max_hourly_spend_usd=9.00))
            client = opened.enter_context(TestClient(app))
            on = make_brain_instance(client)
            run_id = client.post("/autopilot/runs", json={
                "goal": "Start a machine.", "brain_instance_id": on,
                "approve_actions": []}).json()["run"]["id"]
            ended = wait_run(client, run_id)
            bell = next(n for n in client.get("/notifications").json()["notifications"]
                        if n["kind"] == "run_finished")
            return client, ended, bell

        yield run


def test_the_bell_and_the_list_name_it_until_it_ends(ran):
    client, run, bell = ran(LAUNCH, DONE)
    assert bell["title"] == "Autopilot run succeeded, its machine is still on"
    assert bell["body"].startswith("gpu_1x_a10, $") and bell["body"].endswith("All done.")
    (machine,) = run["still_on"]
    assert machine["instance_type"] == "gpu_1x_a10" and machine["hourly_rate_usd"] > 0

    # Somebody else ends it: the run did not, and it is off all the same.
    wait_for_launch_status(client, machine["launch_id"], ("active",))
    db = client.app.state.orchestrator.db
    db.update_launch(machine["launch_id"], status="terminated")
    (listed,) = client.get("/autopilot/runs").json()["runs"]
    assert listed["still_on"] == [] and listed["launched"] and not listed["terminated"]


def test_two_were_started(ran):
    _, run, bell = ran(LAUNCH, LAUNCH, DONE)
    assert bell["title"] == "Autopilot run succeeded, 2 of its machines are still on"
    assert len(run["still_on"]) == 2


def test_a_run_without_a_machine_says_nothing_about_one(ran):
    _, run, bell = ran(DONE)
    assert (bell["title"], bell["body"]) == ("Autopilot run succeeded", "All done.")
    assert run["still_on"] == []


def test_a_launch_that_failed_is_not_on(ran):
    client, run, _ = ran(LAUNCH, DONE)
    launch_id = run["still_on"][0]["launch_id"]
    wait_for_launch_status(client, launch_id, ("active",))
    client.app.state.orchestrator.db.update_launch(launch_id, status="failed")
    assert client.get(f"/autopilot/runs/{run['id']}").json()["still_on"] == []


def test_a_fault_of_ours_rings_the_bell(ran):
    class Broken(ScriptedBrain):
        async def chat_stream(self, port, payload):
            if self.calls:
                raise RuntimeError("a bug")
            async for event in super().chat_stream(port, payload):
                yield event

    _, run, bell = ran(brain=Broken([LAUNCH]))
    assert (run["status"], run["steps_taken"]) == ("failed", 1)
    assert bell["title"] == "Autopilot run failed, its machine is still on"
    assert "internal error: a bug" in bell["body"]


def test_closing_manifold_is_not_a_cancellation(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    brain = ScriptedBrain(['{"action": "wait", "args": {"seconds": 60}}'])
    settled = {}
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        on = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Wait a while.", "brain_instance_id": on}).json()["run"]["id"]
        client.portal.call(until, lambda: brain.calls)
        db = app.state.orchestrator.db
        write = db.update_agent_run
        db.update_agent_run = lambda run, **new: (settled.update(new), write(run, **new))
    assert run_id and (settled["status"], settled["error"]) == (
        "failed", "Manifold was closed while it ran")
