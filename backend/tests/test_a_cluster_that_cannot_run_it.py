"""Phase 609: a job across a cluster is held against its machines before it is queued,
as a job for one machine is. The dispatcher passed such a group over at every look, so
it stayed queued for ever while all machines of the cluster cost money."""
import pytest

from app.orchestrator import LaunchRejected
from tests.test_cluster_groups import H100, Harness, ready_cluster

TWO_STAGES = {"model_id": "org/m", "tensor_parallel": 1, "pipeline_parallel": 2}


async def cluster_of(h, machine_type, **launch):
    cluster = await ready_cluster(h.orch, **launch)
    for node in cluster["nodes"]:
        h.db.update_launch(node["instance_id"], launched_type=machine_type)
    return cluster["id"]


@pytest.mark.parametrize("machine, template, shared, why", [
    ("gpu_8x_v100", "vllm-cluster", {**TWO_STAGES, "tensor_parallel": 8},
     "has a GPU of the Volta generation, and the image of vllm-cluster has no code for it"),
    ("gpu_1x_a10", "sglang-cluster", {**TWO_STAGES, "tensor_parallel": 8},
     "has 1 GPU, and sglang-cluster is to use 8 (tensor_parallel times pipeline_parallel, "
     "shared out over all machines)"),
    ("gpu_2x_a6000", "deepspeed-cluster", {},
     "has 2 GPUs, and deepspeed-cluster is to use 8 (nproc_per_node says how many)"),
])
async def test_nothing_is_queued(tmp_path, machine, template, shared, why):
    h = Harness(tmp_path)
    cid = await cluster_of(h, machine)
    with pytest.raises(LaunchRejected) as refused:
        await h.submit(cid, template=template, shared=shared)
    assert refused.value.status_code == 409 and str(refused.value).endswith(why)
    assert h.db.queued_tasks() == []


async def test_a_cluster_without_a_filesystem_keeps_no_training(tmp_path):
    h = Harness(tmp_path)
    cid = await cluster_of(h, H100["instance_type"], launch=H100)
    with pytest.raises(LaunchRejected, match="was launched without a filesystem"):
        await h.submit(cid, template="deepspeed-cluster", shared={})
    # A server only reads there, and needs none.
    assert len((await h.submit(cid, shared={**TWO_STAGES, "tensor_parallel": 8}))["tasks"]) == 2


async def test_what_fits_is_queued_and_started(tmp_path):
    h = Harness(tmp_path)
    cid = await cluster_of(h, "gpu_1x_a10")
    await h.submit(cid, shared=TWO_STAGES)
    assert len(h.dispatcher._pick_dispatchable()) == 2


async def test_a_group_ends_when_its_machines_say_that_they_have_too_few(tmp_path):
    """Google's names do not say how many GPUs there are, only the machine does."""
    h = Harness(tmp_path)
    cid = await cluster_of(h, "a2-highgpu-1g")
    tasks = (await h.submit(cid, shared={**TWO_STAGES, "tensor_parallel": 4}))["tasks"]
    h.dispatcher._settle_unstartable_groups()
    assert len(h.db.queued_tasks()) == 2                    # nobody knows yet
    h.db.record_telemetry_sample(tasks[1]["target_instance_id"], gpu_name="A100",
                                 vram_used_mib=1, vram_total_mib=40960, util_pct=0,
                                 gpu_count=1)
    h.dispatcher._settle_unstartable_groups()
    ended = [h.queue.get(task["id"]) for task in tasks]
    assert [task["status"] for task in ended] == ["failed", "failed"]
    assert all("has 1 GPU, and vllm-cluster is to use 4" in task["error"] for task in ended)
