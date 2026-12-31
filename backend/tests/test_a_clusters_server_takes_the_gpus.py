"""Phase 614: the cluster templates of vLLM and SGLang take all GPU memory as the plain
ones do, on one machine and on each machine of a cluster. A training sent beside one
started and ran out of memory."""
import pytest

from app import engine_options
from app.templates import gpu_memory_needed
from tests.test_a_cluster_that_cannot_run_it import TWO_STAGES, cluster_of
from tests.test_cluster_groups import Harness, Node
from tests.test_model_refused import BUNDLED
from tests.test_premerge_dispatcher import templates  # noqa: F401 - a fixture
from tests.test_room_on_the_gpu import FREE, MODEL, queued, rig, running, why  # noqa: F401

ONE_GPU = {**MODEL, "tensor_parallel": 1}


@pytest.mark.parametrize("template, values, takes", [
    ("vllm-cluster", {}, True), ("sglang-cluster", {"mem_fraction_static": 0.88}, True),
    ("sglang-cluster", {"mem_fraction_static": 0.4}, False), ("ray-cluster", {}, False),
    ("deepspeed-cluster", {}, False)])
def test_which_take_all(template, values, takes):
    assert engine_options.takes_all_memory(template, values) is takes


def test_a_training_over_several_gpus_needs_memory():
    assert gpu_memory_needed(BUNDLED["deepspeed-cluster"], {}) == 24


@pytest.mark.parametrize("server, values", [("vllm-cluster", ONE_GPU),
                                            ("sglang-cluster", ONE_GPU),
                                            ("vllm-serve", MODEL)])
def test_on_one_machine(rig, server, values):  # noqa: F811
    running(rig, server, values)
    for job, its in (("axolotl-finetune", {}), ("deepspeed-cluster", {"nproc_per_node": 1})):
        assert "takes all GPU memory there" in why(rig, queued(rig, job, its))


class Machine(Node):
    """One that says how much of its GPU memory is free."""
    free = "300\n"

    async def run(self, command, **kwargs):
        if command == FREE:
            return 0, self.free, ""
        return await super().run(command, **kwargs)


@pytest.fixture
async def served(tmp_path, monkeypatch):
    """A cluster of two machines with one GPU each, and a model across both."""
    h = Harness(tmp_path)
    cid = await cluster_of(h, "gpu_1x_a10", conns={0: Machine("192.0.2.20"),
                                                   1: Machine("192.0.2.21")})
    h.head, h.worker = (await h.submit(cid, shared=TWO_STAGES))["tasks"]
    h.asked = []

    async def model_ready(iid, task_id, port, **_):
        h.asked.append((iid, task_id, port))
        return {"ready": True}
    monkeypatch.setattr(h.dispatcher, "model_ready", model_ready)

    def job(template, **what):
        return h.queue.enqueue(template=template, parameters=what.pop("parameters", {}),
                               target_instance_id=h.worker["target_instance_id"], **what)
    h.job, h.why = job, lambda task: h.dispatcher.waiting_reason(h.queue.get(task))
    yield h
    h.db.close()


def start(h):
    for task in (h.head, h.worker):
        h.queue.mark_running(task["id"], task["target_instance_id"])


async def test_a_training_waits_on_each_machine_of_a_cluster(served):
    h = served
    start(h)
    job = h.job("axolotl-finetune")
    await h.dispatcher._look_at_the_gpus()
    assert h.dispatcher._pick_dispatchable() == []
    assert f"runs job {h.worker['id']} (vllm-cluster), which takes all GPU memory" in h.why(job)
    # The second machine has no port: whether the model answers is asked of the first.
    assert set(h.asked) == {(h.head["target_instance_id"], h.head["id"], 8080)}
    assert list(h.dispatcher._waits_for_you) == [job]


async def test_the_server_is_stopped_for_it_when_nobody_asks_it(served):
    h = served
    start(h)
    job = h.job("axolotl-finetune", stop_server=True)
    asks = h.queue.enqueue(template="llm-synthesize", parameters={},
                           target_instance_id=h.head["target_instance_id"])
    await h.dispatcher._look_at_the_gpus()
    h.dispatcher._pick_dispatchable()
    assert f"is stopped for it after job {asks}" in h.why(job)
    assert h.dispatcher._in_the_way == {}
    h.queue.mark_finished(asks, exit_code=0, output_paths=[], error=None)
    h.dispatcher._pick_dispatchable()
    assert list(h.dispatcher._in_the_way) == [h.worker["id"]]


async def test_a_model_across_a_cluster_waits_for_a_training(served):
    h = served
    job = h.job("axolotl-finetune")
    h.queue.mark_running(job, h.worker["target_instance_id"])
    assert h.dispatcher._pick_dispatchable() == []
    assert "which needs GPU memory, and this server would take all of it" in h.why(h.head["id"])
