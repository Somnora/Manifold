"""Each launch says what it cost, and together they are the totals (Phase 660)."""
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_settings, wait_for_launch_status
from tests.test_safety_hook import launch_and_wait


@pytest.fixture
def demo(tmp_path):
    app = create_app(make_settings(tmp_path), mock=True, mock_seed_days=30,
                     env_path=tmp_path / ".env")
    with TestClient(app) as client:
        yield client


def launches(client):
    return client.get("/launches").json()["launches"]


def test_they_add_up_to_the_totals(demo):
    demo.get("/instances")                   # what the clouds say is running
    costs = [launch["cost"] for launch in launches(demo)]
    summary = demo.get("/spend/summary").json()

    assert {c["state"] for c in costs} >= {
        "never_started", "billed", "billing", "unresolved", "rate_unknown"}
    assert sum(c["usd"] or 0 for c in costs) == pytest.approx(summary["all_time_usd"], abs=0.1)

    [unknown] = [c for c in costs if c["state"] == "unresolved"]
    assert unknown["usd"] is None
    assert unknown["usd_low"] == pytest.approx(summary["unresolved"]["usd_low"], abs=0.01)
    assert unknown["usd_high"] == pytest.approx(summary["unresolved"]["usd_high"], abs=0.01)

    [unpriced] = [c for c in costs if c["state"] == "rate_unknown"]
    assert unpriced == {"state": "rate_unknown", "usd": None, "usd_low": None, "usd_high": None}


def test_so_far_and_in_the_end(client, mock_client):
    iid = launch_and_wait(client)
    client.get("/instances")
    [launch] = launches(client)
    hour_ago = datetime.now(timezone.utc) - timedelta(minutes=59.5)
    client.app.state.orchestrator.db.update_launch(launch["id"], launched_at=hour_ago.isoformat())
    [launch] = launches(client)
    assert launch["cost"]["state"] == "billing"
    assert launch["cost"]["usd"] == pytest.approx(launch["hourly_rate_cents"] / 100)
    assert client.get(f"/launches/{launch['id']}").json()["cost"]["state"] == "billing"

    assert client.delete(f"/instances/{iid}?force=true").status_code == 200
    wait_for_launch_status(client, launch["id"], "terminated")
    [launch] = launches(client)
    assert launch["cost"]["state"] == "billed"
    assert launch["cost"]["usd"] == launch["cost"]["usd_low"] == launch["cost"]["usd_high"] > 1


@pytest.mark.parametrize("listed, state", [(set(), "billing"), ({"lambda"}, "unresolved")])
def test_a_silent_cloud_has_ended_nothing(client, monkeypatch, listed, state):
    launch_and_wait(client)
    orchestrator = client.app.state.orchestrator
    monkeypatch.setattr(orchestrator, "last_cloud_snapshot", lambda: (set(), listed))
    [launch] = launches(client)
    assert launch["cost"]["state"] == state


def test_what_failed_in_the_demo_failed_days_ago(demo):
    """The first page shows what failed within a quarter of an hour."""
    failed = [launch for launch in launches(demo) if launch["status"] == "failed"]
    assert len(failed) == 2
    for launch in failed:
        at = datetime.fromisoformat(launch["failed_at"])
        assert datetime.fromisoformat(launch["created_at"]) < at
        assert at < datetime.now(timezone.utc) - timedelta(days=1)


def test_a_launch_that_fails_has_failed_now(client):
    db = client.app.state.orchestrator.db
    launch = db.create_launch(requested_type="gpu_1x_a10", region="us-east-1", filesystem=None,
                              connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch(launch, status="failed", error="no")
    at = datetime.fromisoformat(db.get_launch(launch)["failed_at"])
    assert abs(datetime.now(timezone.utc) - at) < timedelta(seconds=5)


def test_the_demo_knows_its_machines_by_name_from_the_start(demo):
    words = demo.get("/machine-types").json()["machine_types"]["lambda"]
    used = {launch["requested_type"] for launch in launches(demo)}
    assert used <= words.keys()


def test_the_failed_job_of_the_demo_says_why(demo):
    [failed] = [job for job in demo.get("/tasks").json()["tasks"] if job["status"] == "failed"]
    assert failed["error"].startswith("container exited 1. Its log says: OutOfMemoryError: CUDA out")
    assert "What helps: a GPU with more memory, or" in failed["error"]
