"""A key of another account, or another Google project (Phase 446).

The machines of the account before were not in the new one's list. So Manifold
took them for ended, rang "Manifold did not end it", and they went on billing."""

import pytest
from fastapi.testclient import TestClient

from app import orchestrator as orchestrator_module
from app.lambda_api import LambdaAPIError, MockLambdaClient
from app.providers.shadeform_provider import MockShadeformProvider
from tests.test_google_library import google_says, listed   # noqa: F401 - a fixture
from tests.test_power_user import launch_scratch_only
from tests.test_settings import make_unconfigured_app
from tests.test_the_first_cloud import ASKED, L4, newcomer   # noqa: F401 - a fixture

LEAVE = {"leave_running": True}


@pytest.fixture
def accounts(tmp_path):
    """A Lambda account for each letter that a key begins with."""
    clients = {}

    def of(key):
        clients.setdefault(key[0], MockLambdaClient())
        return clients[key[0]]
    with TestClient(make_unconfigured_app(tmp_path, lambda_client_factory=of)) as client:
        client.accounts = clients
        yield client


def use(client, key, **more):
    return client.post("/settings/lambda-key", json={"api_key": key, **more})


def bell(client):
    return [(n["title"], n["body"]) for n in client.get("/notifications").json()["notifications"]
            if n["kind"] == "instance_gone"]


def test_a_key_that_hides_a_machine_is_not_saved_without_a_yes(accounts, tmp_path):
    assert use(accounts, "a-key-of-one").status_code == 200
    machine = launch_scratch_only(accounts)
    refused = use(accounts, "b-key-of-another")
    said = refused.json()
    assert refused.status_code == 409 and said["left_running"] is True
    assert "gpu_1x_a10" in said["detail"] and "an hour" in said["detail"]
    assert "Nothing was saved yet" in said["detail"]
    assert "b-key" not in (tmp_path / ".env").read_text(encoding="utf-8")
    assert [i["id"] for i in accounts.get("/instances").json()["instances"]] == [machine]
    # A new key of the same account is nothing to ask about.
    assert use(accounts, "a-new-key-of-one").status_code == 200
    assert [i["id"] for i in accounts.get("/instances").json()["instances"]] == [machine]


def test_what_is_left_running_is_not_called_ended(accounts, monkeypatch):
    monkeypatch.setattr(orchestrator_module, "SAY_IT_ENDED_SECONDS", 0)
    use(accounts, "a-key-of-one")
    machine = launch_scratch_only(accounts)
    assert use(accounts, "b-key-of-another", **LEAVE).status_code == 200
    for _ in range(3):
        assert accounts.get("/instances").json()["instances"] == []
    [launch] = accounts.get("/launches").json()["launches"]
    assert launch["status"] == "terminated" and launch["terminated_at"] is None
    assert launch["resolved_at"] and "left running in the Lambda account" in launch["error"]
    [(title, body)] = bell(accounts)
    assert title.endswith("runs on without Manifold") and "costs money until" in body
    [row] = [e for e in accounts.get("/audit").json()["entries"]
             if e["action"] == "machine_left_running"]
    assert machine in row["detail"]
    assert machine in {i.id for i in accounts.accounts["a"].instances.values()}   # untouched


def test_an_account_that_does_not_say_what_runs_in_it(accounts, tmp_path):
    use(accounts, "a-key-of-one")
    launch_scratch_only(accounts)

    async def silent():
        raise LambdaAPIError(code="internal", message="no", status=500)
    accounts.accounts["b"] = MockLambdaClient()
    accounts.accounts["b"].list_instances = silent
    answer = use(accounts, "b-key-of-another")
    assert answer.status_code == 502 and "nothing was saved" in answer.json()["detail"]
    assert "b-key" not in (tmp_path / ".env").read_text(encoding="utf-8")


def ours(client, provider, instance_id):
    db = client.app.state.orchestrator.db
    launch = db.create_launch(requested_type="g2-standard-4", region="us-central1-a",
                              filesystem="", connection_mode="direct-ssh",
                              hourly_rate_cents=71, provider=provider)
    if instance_id:
        db.update_launch(launch, lambda_instance_id=instance_id, status="active")
    return db, launch


def test_another_google_project(newcomer, google_says):   # noqa: F811
    google_says(ASKED, listed("acceleratorTypes", L4))

    def project(name, **more):
        return newcomer.post("/settings/gcp-config", json={"project_id": name, **more})
    project("crop-models")
    db, launch = ours(newcomer, "gcp", "manifold-1")
    db.create_volume(name="crops", zone="us-central1-a", size_gb=200)
    assert project("crop-models", default_zone="us-central1-b").status_code == 200
    refused = project("rice-models")
    assert refused.status_code == 409 and refused.json()["left_running"] is True
    assert "g2-standard-4 ($0.71 an hour): running in the project crop-models" \
        in refused.json()["detail"]
    said = project("rice-models", **LEAVE).json()
    assert said["applied_live"] is True and said["note"].endswith("deleted: crops.")
    assert db.get_launch(launch)["terminated_at"] is None
    assert db.get_launch(launch)["status"] == "terminated"


def test_a_launch_that_is_under_way_is_waited_for(newcomer, google_says):   # noqa: F811
    """Its machine would be made in one project and looked for in the other."""
    google_says(ASKED, listed("acceleratorTypes", L4))
    newcomer.post("/settings/gcp-config", json={"project_id": "crop-models"})
    ours(newcomer, "gcp", None)
    refused = newcomer.post("/settings/gcp-config",
                            json={"project_id": "rice-models", **LEAVE})
    assert refused.status_code == 409 and "a launch is under way" in refused.json()["detail"]
    assert "left_running" not in refused.json()


def test_another_shadeform_account(tmp_path, monkeypatch):
    boxes = MockShadeformProvider()
    app = make_unconfigured_app(tmp_path)
    monkeypatch.setattr("app.main.RealShadeformProvider", lambda key: boxes)
    cloud = app.state.orchestrator.providers.get_provider("shadeform")
    monkeypatch.setattr(cloud, "list_instances", boxes.list_instances)
    with TestClient(app) as client:
        def use_key(**more):
            return client.post("/settings/shadeform-key",
                               json={"api_key": "sf-12345678", **more})
        assert use_key().status_code == 200
        ours(client, "shadeform", "sf-elsewhere")
        refused = use_key()
        assert refused.status_code == 409 and "Shadeform account" in refused.json()["detail"]
        assert use_key(**LEAVE).status_code == 200 and len(bell(client)) == 1
