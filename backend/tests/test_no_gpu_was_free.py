"""Phase 459: a launch that ended because no such machine was free says so in a
field, so that the page can offer to wait for one."""

import pytest

from app.lambda_api import capacity_error
from app.orchestrator import launch_progress, nothing_came_of
from tests.conftest import wait_for_launch_status

LAUNCH = {"status": "failed", "lambda_instance_id": None, "error": "No capacity for gpu_1x_a10"}
NOW = "2026-12-29T17:00:00+00:00"


def test_it_is_said():
    assert launch_progress(LAUNCH, 600, NOW)["found_no_gpu"] is True
    assert nothing_came_of(LAUNCH) == "somebody else was faster"


@pytest.mark.parametrize("other", [
    {"error": "Your key was refused."},
    {"error": None},
    {"status": "retrying"},
    {"lambda_instance_id": "i-1"},
    {"create_unconfirmed_at": NOW},     # there may be a machine
])
def test_and_only_then(other):
    assert "found_no_gpu" not in launch_progress({**LAUNCH, **other}, 600, NOW)


def test_as_the_launch_route_gives_it(client, mock_client):
    mock_client.scripted_launch_errors = [capacity_error() for _ in range(50)]
    made = client.post("/instances", json={"instance_type": "gpu_1x_a10", "region": "us-east-1",
                                           "filesystem": "manifold-data"})
    assert made.status_code == 202, made.text
    launch = wait_for_launch_status(client, made.json()["launch"]["id"], ("failed",))
    assert launch["found_no_gpu"] is True, launch["error"]
