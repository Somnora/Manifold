"""What is said about a model between its deployment and its first answer (Phase 437)."""
from types import SimpleNamespace

import pytest

from app import dispatcher as dispatcher_module
from tests.test_cross_cloud_placement import deploy_client, plan_all, three_clouds


@pytest.mark.parametrize("launch, words", [
    ({"status": "retrying"}, "None is free at the moment; Manifold asks again"),
    ({"status": "booting", "launched_at": "2026-12-29T12:00:00+00:00"},
     "The machine starts: 60 s of at most 40 min"),
    ({"status": "booting", "launched_at": "2026-12-29T12:00:00+00:00",
      "connected_at": "2026-12-29T12:00:30+00:00", "lambda_instance_id": "i-1"},
     "Its setup runs (the GPU driver and Docker): 30 s of at most 15 min"),
])
def test_a_waiting_server_says_how_far_its_machine_is(monkeypatch, launch, words):
    """It said "its launch 66bc8c80c0d3 is not active yet", for up to 40 minutes."""
    monkeypatch.setattr(dispatcher_module, "utcnow", lambda: "2026-12-29T12:01:00+00:00")
    me = SimpleNamespace(
        db=SimpleNamespace(get_launch=lambda launch_id: launch),
        settings=SimpleNamespace(launch=SimpleNamespace(
            boot_timeout_seconds=2400, provisioning_timeout_seconds=900)))
    said = dispatcher_module.Dispatcher._machine_to_come(me, {"target_launch_id": "l-1"})
    assert said.startswith("its machine is not ready yet. ") and words in said


def test_only_a_server_serves(tmp_path):
    with deploy_client(tmp_path) as client:
        queue = client.app.state.dispatcher.queue
        queue.enqueue(template="vllm-serve", target_instance_id="i-none",
                      parameters={"model_id": "org/a", "served_model_name": "a"})
        queue.enqueue(template="gpu-smoke", target_instance_id="i-none", parameters={})
        tasks = {t["template"]: t["serves"] for t in client.get("/tasks").json()["tasks"]}
        assert tasks == {"vllm-serve": "a", "gpu-smoke": None}


def test_a_cloud_that_nobody_set_up_is_no_outage(tmp_path, monkeypatch):
    """With Lambda alone every plan warned that gcp and shadeform could not be read."""
    with deploy_client(tmp_path) as client:
        gcp, shadeform = three_clouds(client)
        shadeform.unavailable = "Shadeform is not configured yet."
        monkeypatch.setattr(type(shadeform), "unconfigured_reason",
                            lambda self: "Shadeform is not configured yet.")
        plan = plan_all(client)
        assert plan["unavailable_providers"] == {"shadeform": "Shadeform is not configured yet."}
        assert not [w for w in plan["warnings"] if "could be read" in w]
