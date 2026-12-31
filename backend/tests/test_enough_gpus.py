"""A model server is not sent to a machine with fewer GPUs than it is to use
(Phase 312). vLLM and SGLang end there at their start, after minutes in which
the image was downloaded."""

import pytest
from fastapi.testclient import TestClient

from app.engine_options import gpus
from app.lambda_api import MockLambdaClient
from app.main import create_app
from tests.conftest import make_settings, mock_connect_fn
from tests.test_arm_machines import on
from tests.test_safety_hook import launch_and_wait
from tests.test_premerge_dispatcher import rig, templates  # noqa: F401 - fixtures

MODEL = {"model_id": "org/m"}


@pytest.mark.parametrize("template, values, needed", [
    ("vllm-serve", {}, 1),
    ("vllm-serve", {"tensor_parallel": 8}, 8),
    ("vllm-serve", {"tensor_parallel": "2", "data_parallel": 4}, 8),
    ("vllm-serve", {"extra_args": "--max-num-seqs 8 --data-parallel-size 2"}, 2),
    ("vllm-serve", {"tensor_parallel": "many"}, 1),        # refused elsewhere
    ("sglang-serve", {"tensor_parallel": 2, "extra_args": "--dp-size=2"}, 4),
    ("sglang-serve", {"tensor_parallel": 2, "extra_args": "--attn-dp-size 2"}, 2),
    # Across a cluster each machine has its share (Phase 609).
    ("vllm-cluster", {"tensor_parallel": 8, "pipeline_parallel": 2, "nnodes": 2}, 8),
    ("sglang-cluster", {"tensor_parallel": 8, "pipeline_parallel": 1, "nnodes": 2}, 4),
    ("vllm-cluster", {"tensor_parallel": 2, "pipeline_parallel": 2, "nnodes": 1}, 4),
    ("deepspeed-cluster", {"nproc_per_node": 8, "nnodes": 4}, 8),
    ("ray-cluster", {"nnodes": 2}, 1),
    # It may mean something else in a template of one's own.
    ("mine", {"tensor_parallel": 8}, 1),
])
def test_how_many_gpus_a_server_takes(template, values, needed):
    assert gpus(template, values) == needed


def test_who_knows_how_many_a_machine_has(rig):                         # noqa: F811
    on(rig, "i-lambda", "gpu_8x_h100_sxm5")
    on(rig, "i-other", "a2-highgpu-2g")
    of = rig.dispatcher.orchestrator.gpus_of
    assert (of("i-lambda"), of("i-other"), of("i-unknown")) == (8, None, None)
    rig.db.record_telemetry_sample("i-other", gpu_name="A100", vram_used_mib=1,
                                   vram_total_mib=40960, util_pct=0, gpu_count=2)
    assert of("i-other") == 2


def test_the_server_waits_for_a_machine_with_enough(rig):               # noqa: F811
    on(rig, "i-one", "gpu_1x_a10")
    small = rig.queue.enqueue(template="vllm-serve", parameters=MODEL)
    large = rig.queue.enqueue(template="vllm-serve", parameters={
        **MODEL, "tensor_parallel": 8, "port": 8081})

    def picked():
        return {(task["id"], iid) for task, iid, _ in rig.dispatcher._pick_dispatchable()}

    assert picked() == {(small, "i-one")}
    assert rig.dispatcher.waiting_reason(rig.queue.get(large)) == (
        "no machine is free for it: gpu_1x_a10 has 1 GPU, and vllm-serve is to use 8 "
        "(tensor_parallel says how many the model is shared out over)")
    on(rig, "i-unknown", "some-type")       # nobody has said how many it has
    assert (large, "i-unknown") in picked()


def test_it_is_refused_where_the_machine_is_named(tmp_path):
    app = create_app(make_settings(tmp_path), lambda_client=MockLambdaClient(),
                     storage_factory=lambda fs: None, connect_fn=mock_connect_fn,
                     sidecar_factory=lambda conn: None, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        iid = launch_and_wait(client)
        job = {"template": "vllm-serve", "target_instance_id": iid}
        said = client.post("/tasks", json={
            **job, "parameters": {**MODEL, "tensor_parallel": 2}})
        assert said.status_code == 409 and "has 1 GPU, and" in said.json()["detail"]
        assert client.get("/tasks").json()["tasks"] == []
        said = client.post("/tasks", json={**job, "parameters": MODEL})
        assert said.status_code < 300, said.text
        # Eight processes are its default.
        said = client.post("/tasks", json={
            "template": "deepspeed-cluster", "target_instance_id": iid, "parameters": {}})
        assert said.status_code == 409 and said.json()["detail"].endswith(
            "has 1 GPU, and deepspeed-cluster is to use 8 (nproc_per_node says how many)")
