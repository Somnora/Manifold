"""Phase 516: the limits of a machine that runs, changed afterwards."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from tests.test_policy import launch_body, restricted  # noqa: F401 - a fixture
from tests.test_safety_hook import launch_and_wait, wait_connected

HOUR = 3600


@pytest.fixture
def machine(client):
    instance_id = launch_and_wait(client)
    wait_connected(client, instance_id)
    db = client.app.state.orchestrator.db

    class Machine:
        id = instance_id

        def row(self):
            return db.find_launch_by_instance(instance_id)

        def ago(self, field, hours):
            at = datetime.now(timezone.utc) - timedelta(hours=hours)
            db.update_launch(self.row()["id"], **{field: at.isoformat()})

        def change(self, limit, seconds):
            return client.post(f"/instances/{instance_id}/{limit.replace('_', '-')}",
                               json={f"{limit}_seconds": seconds})

        def card(self):
            return next(i for i in client.get("/instances").json()["instances"]
                        if i["id"] == instance_id)

    return Machine()


def test_the_limit_from_when_it_was_ready_can_be_changed_and_removed(client, machine):
    assert machine.change("max_active", 2 * HOUR).json() == {"max_active_seconds": 2 * HOUR}
    assert machine.card()["max_active_seconds"] == 2 * HOUR
    assert machine.change("max_active", None).json() == {"max_active_seconds": None}
    assert machine.card()["max_active_seconds"] is None
    told = [e["detail"] for e in client.get("/audit").json()["entries"]
            if e["action"] == "max_active_update"]
    assert len(told) == 2 and any("7200s" in t for t in told) and any("removed" in t for t in told)


def test_one_that_is_too_short_or_no_number_is_refused(machine):
    machine.change("max_active", 2 * HOUR)
    assert machine.change("max_active", 1).status_code == 400
    assert machine.change("max_active", "soon").status_code == 422
    assert machine.row()["max_active_seconds"] == 2 * HOUR


@pytest.mark.parametrize("limit, began, since", [
    ("max_lifetime", "launched_at", "from its launch"),
    ("max_active", "active_at", "from when it was ready"),
])
def test_a_limit_that_is_over_already_is_refused(machine, limit, began, since):
    """"2 hours" for a machine that has run for five ended it within the minute."""
    machine.ago("launched_at", 5)
    machine.ago(began, 5)
    refused = machine.change(limit, 2 * HOUR)
    assert refused.status_code == 409
    assert refused.json()["detail"] == (
        f"Not changed: this machine has run for 300 min, so a limit of 120 min {since} "
        "would end it at once. Terminate it if that is what you want.")
    assert machine.row()[f"{limit}_seconds"] is None
    assert machine.change(limit, 8 * HOUR).status_code == 200


def test_nobody_guesses_when_the_start_is_not_known(client, machine):
    client.app.state.orchestrator.db.update_launch(machine.row()["id"], launched_at=None)
    assert machine.change("max_lifetime", 2 * HOUR).status_code == 200


def test_a_machine_that_manifold_did_not_launch(client):
    assert client.post("/instances/i-nope/max-active",
                       json={"max_active_seconds": 2 * HOUR}).status_code == 404


def test_what_the_policy_asks_for_cannot_be_taken_away_afterwards(restricted):  # noqa: F811
    """Its rule was held against launches alone: a second call undid it."""
    token = restricted.post("/principals", json={"name": "worker", "role": "operator"}).json()["token"]
    worker = TestClient(restricted.app, headers={"Authorization": f"Bearer {token}"})
    launch = worker.post("/instances", json=launch_body(max_lifetime_seconds=2 * HOUR)).json()
    db = restricted.app.state.orchestrator.db
    launch_id = launch.get("launch_id") or launch["launch"]["id"]
    db.update_launch(launch_id, lambda_instance_id="i-worker")
    url = "/instances/i-worker/max-lifetime"

    denied = worker.post(url, json={"max_lifetime_seconds": None})
    assert denied.status_code == 403
    assert "policy for role 'operator' requires a max lifetime" in denied.json()["detail"]
    assert db.find_launch_by_instance("i-worker")["max_lifetime_seconds"] == 2 * HOUR
    assert any(r["action"] == "policy_denied" and r["actor"] == "worker" for r in db.list_audit())
    assert worker.post(url, json={"max_lifetime_seconds": 4 * HOUR}).status_code == 200
    # The owner is an admin, for whom this policy has no such rule.
    assert restricted.post(url, json={"max_lifetime_seconds": None}).status_code == 200
