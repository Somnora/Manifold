"""A machine that stands in for a full one suits what it is rented for (Phase 605).

`launch.fallback_instance_types` in config.yaml were compared with the budget and the
policy, and with nothing else. A picture job got a B200, which its image has no code
for: the job waited for ever beside a machine that cost $6.99 an hour. A 61 GB model
that was planned for an H100 was sent to an A10 with 24 GB.
"""

import dataclasses
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Guardrails, LaunchPolicy
from app.lambda_api import capacity_error
from app.sidecar_client import MockSidecarClient
from tests.test_auto_manage import _app, _fast
from tests.test_model_deploy import deploy_client

PICTURE = {"template": "sdxl-generate", "parameters": {"prompt": "a cat"},
           "auto_manage": True, "gpu_type": "gpu_1x_a10", "region": "us-east-1",
           "filesystem": "manifold-data"}
CODER = "Qwen/Qwen3-Coder-30B-A3B-Instruct"


def falls_back_to(*types):
    return LaunchPolicy(max_attempts=2, backoff_base_seconds=0, backoff_max_seconds=0,
                        boot_timeout_seconds=5, boot_poll_seconds=0,
                        fallback_instance_types=types)


def until(test, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = test()
        if found:
            return found
        time.sleep(0.02)
    raise AssertionError("it did not happen in time")


@pytest.mark.parametrize("stand_ins, asked_for", [
    # The first has the wrong GPU, the second none at all.
    (("gpu_1x_b200_sxm6", "cpu_4x_general", "gpu_1x_a100_sxm4"),
     ["gpu_1x_a10", "gpu_1x_a100_sxm4"]),
    (("gpu_1x_b200_sxm6",), ["gpu_1x_a10", "gpu_1x_a10"]),
])
def test_a_job_gets_no_machine_that_it_cannot_run_on(tmp_path, stand_ins, asked_for):
    settings = dataclasses.replace(
        _fast(tmp_path), launch=falls_back_to(*stand_ins),
        guardrails=Guardrails(max_concurrent_instances=3, max_hourly_spend_usd=9.0))
    app, mock = _app(settings, sidecar=MockSidecarClient(unpersisted=[]))
    mock.scripted_launch_errors = [capacity_error()]
    with TestClient(app) as client:
        job = client.post("/tasks", json=PICTURE).json()["task"]["id"]
        until(lambda: client.get(f"/tasks/{job}").json()["lifecycle"] == "done")
        assert [call["instance_type"] for call in mock.launch_calls] == asked_for


def test_a_model_gets_the_machine_it_was_planned_for_or_none(tmp_path):
    with deploy_client(tmp_path, launch=falls_back_to("gpu_1x_a10")) as client:
        orchestrator = client.app.state.orchestrator
        mock = orchestrator.providers.get_provider("lambda").client
        mock.scripted_launch_errors = [capacity_error()] * 2
        answer = client.post("/models/deploy", json={
            "model_id": CODER, "provider": "lambda", "auto_launch": True, "purpose": "a test"})
        assert answer.status_code == 202, answer.text
        launch_id = answer.json()["launch"]["id"]
        launch = until(lambda: (row := orchestrator.db.get_launch(launch_id))["status"]
                       == "failed" and row)
        assert {call["instance_type"] for call in mock.launch_calls} == {"gpu_1x_h100_pcie"}
        # config.yaml has fallback types, and more of them would change nothing here.
        assert "No capacity" in launch["error"] and "config.yaml" not in launch["error"]
