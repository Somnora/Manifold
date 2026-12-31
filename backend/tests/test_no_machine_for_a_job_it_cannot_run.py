"""Phase 610: no machine is rented, and none is kept, for a job that it can never run.

A machine that is launched for one job has no idle timeout: it is there until the job
ends. `deepspeed-cluster` starts eight processes unless it is told another number, and
such a job on a machine with one GPU was queued, got its machine, and waited beside it.
"""

from types import SimpleNamespace

import pytest

from app import own_machine
from app.orchestrator import LaunchRejected
from app.templates import load_templates
from tests.harness_support import REPO_TEMPLATES_DIR
from tests.test_arm_machines import on
from tests.test_premerge_dispatcher import Rig

TEMPLATES, _ = load_templates(REPO_TEMPLATES_DIR)
TRAINING = TEMPLATES["deepspeed-cluster"]
WHERE = {"region": "us-east-1", "filesystem": "manifold-data"}


@pytest.fixture
def rig(tmp_path, db):
    return Rig(tmp_path, db, TEMPLATES)


def says_how_many(rig, iid, gpus):
    rig.db.record_telemetry_sample(iid, gpu_name="A100", vram_used_mib=1,
                                   vram_total_mib=40960, util_pct=0, gpu_count=gpus)


async def test_it_is_refused_before_a_machine_is_launched(rig):
    def check(**parameters):
        return own_machine.check(
            rig.orch, TRAINING, parameters, provider="lambda", gpu_type="gpu_1x_a10",
            created_by=None, **WHERE)

    with pytest.raises(LaunchRejected) as refused:
        await check()
    assert refused.value.status_code == 422 and refused.value.detail == (
        "Nothing was queued: gpu_1x_a10 has 1 GPU, and deepspeed-cluster is to use 8 "
        "(nproc_per_node says how many).")
    assert await check(nproc_per_node=1) > 0        # what it costs per hour


def test_no_smaller_machine_stands_in_for_the_one_it_was_queued_with(rig):
    def suits(name, gpus, **parameters):
        spec = SimpleNamespace(name=name, gpus=gpus, gpu_ram_gb=80, gpu_type="A100",
                               description=f"{gpus}x A100 (80 GB)")
        return own_machine.suits(rig.orch, TRAINING, parameters, spec, "lambda")

    assert suits("gpu_8x_a100", 8) and not suits("gpu_1x_a100", 1)
    assert suits("gpu_1x_a100", 1, nproc_per_node=1)


def test_a_job_for_one_machine_ends_when_it_is_too_small(rig):
    """Google's names do not say how many GPUs there are, only the machine does."""
    on(rig, "i-one", "a2-highgpu-1g")
    model = {"model_id": "org/m", "port": 8081}
    large = rig.queue.enqueue(template="vllm-serve", target_instance_id="i-one",
                              parameters={**model, "tensor_parallel": 4})
    fits = rig.queue.enqueue(template="vllm-serve", target_instance_id="i-one",
                             parameters=model)
    anywhere = rig.queue.enqueue(template="vllm-serve",
                                 parameters={**model, "tensor_parallel": 4})

    def look():
        rig.dispatcher._settle_without_machine()
        return [rig.queue.get(job)["status"] for job in (large, fits, anywhere)]

    assert look() == ["queued"] * 3                 # nobody knows yet
    says_how_many(rig, "i-one", 1)
    assert look() == ["failed", "queued", "queued"]
    assert rig.queue.get(large)["error"].startswith(
        "not started: a2-highgpu-1g has 1 GPU, and vllm-serve is to use 4")


@pytest.mark.parametrize("lifecycle, status, then", [
    ("launching", "queued", "launching"), ("ready", "failed", "syncing")])
def test_the_machine_that_was_rented_for_it_is_given_back(rig, lifecycle, status, then):
    on(rig, "i-own", "a2-highgpu-1g")
    launch = rig.db.find_launch_by_instance("i-own")
    job = rig.queue.enqueue(template="deepspeed-cluster", parameters={}, auto_manage=True,
                            gpu_type="a2-highgpu-1g", **WHERE)
    rig.db.set_task_lifecycle(job, lifecycle, launch_id=launch["id"])
    says_how_many(rig, "i-own", 1)
    rig.dispatcher._settle_without_machine()
    assert rig.queue.get(job)["status"] == status
    if lifecycle == "ready":
        rig.dispatcher._auto_check_run_done(rig.db.get_task(job))
    assert rig.queue.get(job)["lifecycle"] == then
