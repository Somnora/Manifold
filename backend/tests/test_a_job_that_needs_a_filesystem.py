"""A job that keeps its files on a filesystem goes to a machine that has one (Phase 432)."""

from dataclasses import replace

import pytest

from app.config import Guardrails
from tests.conftest import wait_for_launch_status
from tests.test_parallel_dispatch import wait_task
from tests.test_power_user import launch_scratch_only, wait_connected

KEEPS_FILES = {"template": "gpu-smoke", "parameters": {}}
SERVES = {"template": "vllm-serve", "parameters": {"model_id": "Qwen/Qwen2.5-0.5B-Instruct"}}


@pytest.fixture
def settings(settings):
    return replace(settings, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=50))


def with_filesystem(client) -> str:
    answer = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"})
    launch = wait_for_launch_status(client, answer.json()["launch"]["id"])
    wait_connected(client, launch["lambda_instance_id"])
    return launch["lambda_instance_id"]


def test_it_goes_to_the_machine_that_has_one(client):
    bare = launch_scratch_only(client)          # the first one that is asked
    wait_connected(client, bare)
    good = with_filesystem(client)
    task = client.post("/tasks", json=KEEPS_FILES).json()["task"]
    assert wait_task(client, task["id"], ("succeeded",))["instance_id"] == good


def test_it_waits_while_that_one_is_starting(client, mock_client, monkeypatch):
    bare = launch_scratch_only(client)
    wait_connected(client, bare)
    dispatcher = client.app.state.dispatcher
    started = client.app.state.orchestrator.db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        connection_mode="direct-ssh", hourly_rate_cents=129)
    task = client.post("/tasks", json=KEEPS_FILES).json()["task"]
    dispatcher._pick_dispatchable()
    now = client.get(f"/tasks/{task['id']}").json()
    assert now["status"] == "queued"
    assert "gpu_1x_a10 has no filesystem" in now["waiting_reason"]
    # That one never came up: said at once, and not after a wait without an end.
    client.app.state.orchestrator.db.update_launch(started, status="failed")
    assert "launched without a filesystem" in wait_task(client, task["id"], ("failed",))["error"]


def test_one_that_names_the_machine_is_refused_before_it_is_queued(client):
    bare = launch_scratch_only(client)
    answer = client.post("/tasks", json={**KEEPS_FILES, "target_instance_id": bare})
    assert answer.status_code == 409
    assert "launched without a filesystem" in answer.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []


def test_a_model_is_served_there(client):
    bare = launch_scratch_only(client)
    wait_connected(client, bare)
    answer = client.post("/tasks", json={**SERVES, "target_instance_id": bare})
    assert answer.status_code < 300, answer.text
