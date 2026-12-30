"""Phase 565: a launch that failed is shown from when it failed, and until the same
was launched after all. Manifold's own machine is not "launched outside Manifold"."""

import pytest
from fastapi.testclient import TestClient

from app.db import Database
from app.lambda_api import MockLambdaClient, capacity_error
from tests.test_adoption_sweep import external_instance, sweep_settings
from tests.test_watches import make_watch_app, wait_until

A10 = "gpu_1x_a10"
LAUNCH = dict(region="us-east-1", filesystem="", connection_mode="direct-ssh")


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "own.db")


def asked(db, launch_id, at, **more):
    db.create_launch(**{**LAUNCH, "launch_id": launch_id, "requested_type": A10,
                        "hourly_rate_cents": 129, "created_by": "owner", **more})
    db._execute("UPDATE launches SET created_at = ? WHERE id = ?", (at, launch_id))


def test_when_it_failed_is_kept(db, monkeypatch):
    times = iter(["t1", "t2", "t3"])
    asked(db, "l1", "t0")
    monkeypatch.setattr("app.db.utcnow", lambda: next(times))
    db.update_launch("l1", status="retrying", attempts=2)
    assert db.get_launch("l1")["failed_at"] is None
    db.update_launch("l1", status="failed", error="It never came up.")
    assert db.get_launch("l1")["failed_at"] == "t1"
    db.update_launch("l1", status="failed", error="It never came up, and has ended.")
    assert db.get_launch("l1")["failed_at"] == "t1"      # only its words are new


def test_a_later_launch_of_the_same_counts_when_it_got_a_machine(db):
    def since(at="t1", who="owner", **more):
        return db.launched_since(at, **{"provider": "lambda", "instance_type": A10,
                                        "created_by": who, **more})

    asked(db, "l1", "t0")
    assert since() is None
    asked(db, "l2", "t2")
    assert since() is None                              # it has no machine yet
    db.update_launch("l2", lambda_instance_id="i-2", launched_type=A10)
    assert since() == "l2" and since(region="us-east-1") == "l2"
    assert since(at="t3") is None and since(at=None) is None
    assert since(who="ana") is None and since(who=None) is None
    assert since(provider="gcp") is None and since(region="us-west-1") is None
    assert since(instance_type="gpu_1x_a100") is None


def test_the_page_is_told(tmp_path, mock_client, mock_storage, mock_sidecar):
    """Somebody waits for a GPU, is told, and launches it: the launch that failed and
    the watch have nothing left to offer."""
    mock_client.scripted_launch_errors = [capacity_error() for _ in range(50)]
    a10 = mock_client.instance_types[A10]
    a10.regions_with_capacity = []
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar)
    db = app.state.orchestrator.db
    with TestClient(app) as client:
        body = {"instance_type": A10, "region": "us-east-1", "filesystem": "manifold-data",
                "ssh_key_name": client.get("/ssh-keys").json()["ssh_keys"][0]}
        db.create_launch(**{**LAUNCH, "launch_id": "lost", "requested_type": A10,
                                      "hourly_rate_cents": 129, "created_by": "api"})
        db.update_launch("lost", status="failed", error="No capacity after 1 attempt: no")
        client.post("/watches", json={"instance_type": A10, "region": "us-east-1"})

        def now():
            lost = next(x for x in client.get("/launches").json()["launches"] if x["id"] == "lost")
            return lost, client.get("/watches").json()["watches"][0]

        wait_until(lambda: now()[1]["last_checked"], message="the first look")
        a10.regions_with_capacity = ["us-east-1"]
        wait_until(lambda: now()[1]["status"] == "available", message="capacity to be seen")
        assert not any("launched_since" in one for one in now())
        mock_client.scripted_launch_errors = []
        answer = client.post("/instances", json=body)
        assert answer.status_code == 202, answer.text
        wait_until(lambda: "launched_since" in now()[0], message="the machine")
        lost, watch = now()
        assert lost["launched_since"] == watch["launched_since"]

        # What may have left a machine is not over by another one.
        db.update_launch("lost", create_unconfirmed_at="2026-12-30T00:00:00+00:00")
        assert "launched_since" not in now()[0]


async def test_the_audit_log_calls_only_a_strange_machine_strange(
        tmp_path, mock_storage, mock_sidecar):
    from app.main import create_app
    from tests.conftest import mock_connect_fn

    cloud = MockLambdaClient()
    app = create_app(sweep_settings(tmp_path, adopt_poll_seconds=3600), lambda_client=cloud,
                     storage_factory=lambda fs: mock_storage, connect_fn=mock_connect_fn,
                     sidecar_factory=lambda conn: mock_sidecar)
    orchestrator = app.state.orchestrator
    db = orchestrator.db
    db.create_launch(**{**LAUNCH, "launch_id": "ours", "requested_type": A10,
                        "hourly_rate_cents": 129, "created_by": "api"})
    db.update_launch("ours", status="booting", lambda_instance_id="i-ours", launched_type=A10)

    def said():
        return [e["detail"] for e in db.list_audit() if e["action"] == "instance_adopted"]

    cloud.instances["i-ours"] = external_instance("i-ours")
    assert await orchestrator.adopt_running_instances(startup=False) == 1
    assert said() == []
    for one in ("i-a", "i-b"):
        cloud.instances[one] = external_instance(one)
    assert await orchestrator.adopt_running_instances(startup=False) == 2
    assert said() == ["connected to i-a, i-b, launched outside Manifold"]
    await orchestrator.shutdown()
