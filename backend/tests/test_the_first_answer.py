"""Phase 594: whoever launches for somebody hears at once that nothing was free.

On the owner's Mac Lambda refused two launches within a second, and the agent
that had asked heard it 52 seconds and two minutes later: it had only got an id.
"""

import asyncio
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app import mcp_server, orchestrator as orch
from app.config import Guardrails
from app.lambda_api import LambdaAPIError, MockLambdaClient
from app.main import create_app
from tests.conftest import make_settings
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run

A10 = {"instance_type": "gpu_1x_a10", "region": "us-east-1"}


def nothing_free(cloud: MockLambdaClient) -> None:
    """Lambda refuses the launch, and its list says that none is free."""
    cloud.scripted_launch_errors = [LambdaAPIError(
        code="instance-operations/launch/insufficient-capacity",
        message="Not enough capacity to fulfill launch request.", status=400)] * 9
    for one in cloud.instance_types.values():
        one.regions_with_capacity = []


async def launched_by_an_agent(tmp_path, monkeypatch, cloud) -> tuple[dict, list[str], float]:
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env",
                     lambda_client=cloud)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            monkeypatch.setattr(mcp_server, "_client", client)
            began = time.monotonic()
            answer = await mcp_server.launch_gpu(
                **A10, filesystem="manifold-data", purpose="a test")
            took = time.monotonic() - began
            rows = [row["action"] for row in app.state.orchestrator.db.list_audit(limit=50)
                    if row["actor"] == "mcp"]
    return answer, rows, took


async def test_an_agent_hears_it_in_the_same_call(tmp_path, monkeypatch):
    cloud = MockLambdaClient()
    nothing_free(cloud)
    answer, rows, took = await launched_by_an_agent(tmp_path, monkeypatch, cloud)
    assert answer["launch"]["status"] == "failed"
    assert answer["launch"]["error"].startswith("No capacity after 1 attempt")
    assert rows == ["launch_gpu"], "one call of the agent is one row"
    assert took < 5


async def test_an_agent_hears_that_there_is_a_machine(tmp_path, monkeypatch):
    answer, _rows, _took = await launched_by_an_agent(
        tmp_path, monkeypatch, MockLambdaClient(polls_until_active=10**9))
    assert answer["launch"]["status"] == "booting" and answer["launch"]["lambda_instance_id"]


async def test_a_cloud_that_does_not_answer_is_not_waited_for(tmp_path, monkeypatch):
    cloud = MockLambdaClient()

    async def silent(**_kwargs):
        await asyncio.sleep(60)
    cloud.launch_instance = silent
    monkeypatch.setattr(mcp_server, "FIRST_ANSWER_SECONDS", 1.0)
    answer, _rows, took = await launched_by_an_agent(tmp_path, monkeypatch, cloud)
    assert answer["launch"]["status"] == "launching" and answer["launch"]["error"] is None
    assert 1.0 <= took < 5


async def test_the_launch_counts_when_the_second_question_fails(monkeypatch):
    """An app from before this phase does not know `until`. Its machine starts."""
    async def answers(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/instances":
            return httpx.Response(202, json={"launch": {"id": "l1", "status": "launching"}})
        if request.url.path.endswith("/wait"):
            return httpx.Response(422, json={"detail": "unknown query parameter until"})
        return httpx.Response(200, json={})
    async with httpx.AsyncClient(transport=httpx.MockTransport(answers),
                                 base_url="http://test") as client:
        monkeypatch.setattr(mcp_server, "_client", client)
        answer = await mcp_server.launch_gpu(**A10, filesystem="", purpose="a test")
    assert answer == {"launch": {"id": "l1", "status": "launching"}}


@pytest.mark.parametrize("until, status", [("answered", 200), ("whenever", 422)])
def test_the_route_knows_two_ends(client, until, status):
    launch = client.post("/instances", json={**A10, "filesystem": "manifold-data"}).json()["launch"]
    said = client.get(f"/launches/{launch['id']}/wait", params={"timeout": 5, "until": until})
    assert said.status_code == status
    if status == 200:
        assert said.json()["status"] not in orch.UNANSWERED_LAUNCH_STATUSES


def test_autopilot_hears_it_too(tmp_path, mock_client, mock_storage, mock_sidecar):
    brain = ScriptedBrain([
        json.dumps({"thought": "a machine", "action": "launch_gpu", "args": {
            **A10, "filesystem": "manifold-data"}}),
        json.dumps({"thought": "none is free", "action": "done", "args": {"summary": "none"}}),
    ])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain,
                    guardrails=Guardrails(max_concurrent_instances=2, max_hourly_spend_usd=4.00))
    with TestClient(app) as client:
        instance = make_brain_instance(client)
        nothing_free(mock_client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "launch something", "brain_instance_id": instance,
            "approve_actions": []}).json()["run"]["id"]
        run = wait_run(client, run_id)
    launch = run["steps"][0]["result"]["launch"]
    assert launch["status"] == "failed" and launch["error"].startswith("No capacity")
