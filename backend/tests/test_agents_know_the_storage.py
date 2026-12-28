"""What Autopilot and an agent session can name as a launch's filesystem (Phase
320). They had to name one, and nothing told them which there are."""

import json

import pytest
from fastapi.testclient import TestClient

from app.config import Guardrails
from app.lambda_api import LambdaAPIError
from tests.harness_support import tool_call
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run
from tests.test_cross_cloud_placement import three_clouds
from tests.test_harness_tools import FULL, op, ops  # noqa: F401 - ops is a fixture


@pytest.fixture
def client(tmp_path, mock_client, mock_storage, mock_sidecar):
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, ScriptedBrain([]),
                    guardrails=Guardrails(max_concurrent_instances=4, max_hourly_spend_usd=20))
    with TestClient(app) as client:
        yield client


def storage(client, provider):
    return client.portal.call(client.app.state.orchestrator.storage_for_launch, provider)


def test_each_cloud_names_what_a_launch_there_can_have(client, mock_client, monkeypatch):
    gcp, _ = three_clouds(client)
    lambdas = client.get("/filesystems").json()["filesystems"]
    assert storage(client, "lambda") == {"filesystems": [
        {"name": fs["name"], "region": fs["region"]} for fs in lambdas]}
    assert storage(client, "gcp") == {"filesystems": []}
    made = client.post("/volumes", json={"name": "corpus", "zone": "us-central1-a",
                                         "size_gb": 100})
    assert made.status_code == 201, made.text
    here = {"name": "corpus", "region": "us-central1-a", "size_gb": 100}
    assert storage(client, "gcp") == {"filesystems": [here]}
    held = next(v for v in client.get("/volumes").json()["volumes"] if v["name"] == "corpus")
    orchestrator = client.app.state.orchestrator

    async def volumes():
        return {"volumes": [{**held, "attached_to": ["box"]},
                            {**held, "name": "foreign", "known_to_manifold": False}]}
    monkeypatch.setattr(orchestrator, "list_volumes", volumes)
    assert storage(client, "gcp") == {"filesystems": [{**here, "in_use_by": "box"}]}
    assert storage(client, "shadeform") == {}

    async def silent():
        raise LambdaAPIError(503, "Lambda does not answer")
    monkeypatch.setattr(mock_client, "list_filesystems", silent)
    assert storage(client, "lambda") == {"filesystems_unknown": "503: Lambda does not answer"}


def test_autopilot_launches_with_one_that_it_was_told(tmp_path, mock_client, mock_storage,
                                                      mock_sidecar):
    name, region = "manifold-data", "us-east-1"
    launch = {"instance_type": "gpu_1x_a10", "region": region}
    brain = ScriptedBrain([json.dumps({"action": action, "args": args}) for action, args in (
        ("list_instance_types", {}), ("launch_gpu", {**launch, "filesystem": name}),
        ("launch_gpu", launch), ("done", {"summary": "ok"}))])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain,
                    guardrails=Guardrails(max_concurrent_instances=4, max_hourly_spend_usd=20))
    with TestClient(app) as client:
        run_id = client.post("/autopilot/runs", json={
            "goal": "a GPU", "brain_instance_id": make_brain_instance(client),
            "approve_actions": []}).json()["run"]["id"]
        assert wait_run(client, run_id)["status"] == "succeeded"
        steps = client.get(f"/autopilot/runs/{run_id}").json()["steps"]
        assert {"name": name, "region": region} in steps[0]["result"]["filesystems"]
        rows = [client.app.state.orchestrator.db.get_launch(s["result"]["launch"]["id"])
                for s in steps if s["action"] == "launch_gpu"]
        assert [row["filesystem"] or "" for row in rows] == [name, ""]


async def test_a_session_launches_without_one_and_the_card_says_so(ops):  # noqa: F811
    _, told = await op(ops, "list_instance_types")
    assert {"name": "manifold-data", "region": "us-east-1"} in json.loads(
        told.text)["filesystems"]
    prepared = await FULL.prepare(tool_call("manifold_ops", {"op": "launch_gpu", "args": {
        "instance_type": "gpu_1x_a10", "region": "us-east-1"}}), ops.ctx)
    assert prepared.error is None
    assert prepared.preview["filesystem"] == "none, nothing outlives it"
