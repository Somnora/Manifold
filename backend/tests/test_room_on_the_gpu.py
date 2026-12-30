"""A job that needs GPU memory does not start beside a server that takes all of it, nor
such a server beside the job (Phase 406). vLLM keeps what is left on its GPUs: a training
sent to the same machine downloaded its image and its model and ran out of memory."""

import pytest

from app import engine_options
from app.templates import gpu_memory_needed
from tests.test_model_refused import BUNDLED
from tests.test_premerge_dispatcher import Rig, templates  # noqa: F401 - a fixture

FREE = "nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits"
MODEL = {"model_id": "org/m"}


@pytest.fixture
def rig(tmp_path, db, templates):  # noqa: F811
    rig = Rig(tmp_path, db, templates)
    machine(rig, "i-1")
    return rig


def machine(rig, name) -> None:
    rig.db.update_launch(rig.launch(name, filesystem="fs"), launched_type="gpu_1x_a10")
    rig.connect(name)


def queued(rig, template, parameters=None, **what) -> str:
    return rig.queue.enqueue(template=template, parameters=parameters or {}, **what)


def running(rig, template, parameters=None, on="i-1") -> str:
    task = queued(rig, template, parameters)
    rig.queue.mark_running(task, on)
    return task


def why(rig, task) -> str | None:
    """None: it was picked."""
    if task in [t["id"] for t, _, _ in rig.dispatcher._pick_dispatchable()]:
        return None
    return rig.dispatcher.waiting_reason(rig.queue.get(task))


def test_a_training_waits_for_the_server_to_be_stopped(rig):
    server, job = running(rig, "vllm-serve", MODEL), queued(rig, "axolotl-finetune")
    assert why(rig, job) == (
        f"no machine is free for it: gpu_1x_a10 runs job {server} (vllm-serve), which takes all "
        f"GPU memory there, and this job needs 24 GB. It starts when that server is stopped")
    rig.queue.mark_finished(server, exit_code=0, output_paths=[], error=None)
    assert why(rig, job) is None


def test_it_goes_to_another_machine(rig):
    running(rig, "vllm-serve", MODEL)
    job = queued(rig, "axolotl-finetune")
    machine(rig, "i-2")
    assert [(t["id"], iid) for t, iid, _ in rig.dispatcher._pick_dispatchable()] == [(job, "i-2")]


@pytest.mark.parametrize("server, values", [
    ("vllm-serve", {**MODEL, "extra_args": "--gpu-memory-utilization 0.5"}),
    ("sglang-serve", {**MODEL, "mem_fraction_static": 0.5}),
    ("llamacpp-serve", MODEL)])
def test_beside_a_server_with_a_share_it_starts(rig, server, values):
    running(rig, server, values)
    assert why(rig, queued(rig, "sdxl-generate", {"prompts_file": "p.txt"})) is None


@pytest.mark.parametrize("template, values, needed", [
    ("axolotl-finetune", {}, 24), ("whisper-batch", {}, 10),
    ("gpu-smoke", {}, 0), ("script-run", {}, 0), ("gguf-quantize", {}, 0),
    ("vllm-serve", {}, 0),                                  # it takes what is left
    ("llm-synthesize", {}, 0), ("llm-judge", {}, 0),        # they ask the server
    ("llm-eval", {}, 0),
    ("llm-eval", {"judge_base_url": "https://api.example.com/v1"}, 24),
    ("llm-eval", {"judge_base_url": "https://api.example.com/v1", "student_device": "cpu"}, 0)])
def test_which_jobs_need_memory(template, values, needed):
    assert gpu_memory_needed(BUNDLED[template], values) == needed


def test_a_server_waits_for_a_training(rig):
    job, server = running(rig, "axolotl-finetune"), queued(rig, "vllm-serve", MODEL)
    assert why(rig, server) == (
        f"no machine is free for it: gpu_1x_a10 runs job {job} (axolotl-finetune), which needs GPU "
        f"memory, and this server would take all of it")
    share = queued(rig, "vllm-serve", {**MODEL, "extra_args": "--gpu-memory-utilization 0.3"})
    assert why(rig, share) is None


def test_two_servers_may_still_share_a_machine(rig):
    """They have since Phase 114, each on its port; whoever serves two gives each a share."""
    running(rig, "vllm-serve", MODEL)
    assert why(rig, queued(rig, "sglang-serve", {**MODEL, "port": 8081})) is None


def test_on_a_machine_with_more_gpus_nobody_can_tell(rig, monkeypatch):
    monkeypatch.setattr(rig.orch, "gpus_of", lambda iid: 8)
    running(rig, "vllm-serve", MODEL)
    assert why(rig, queued(rig, "axolotl-finetune")) is None
    running(rig, "vllm-serve", {**MODEL, "port": 8081, "tensor_parallel": 8}, on="i-1")
    assert "takes all GPU memory" in why(rig, queued(rig, "lerobot-act"))


def test_a_server_and_a_training_picked_together(rig):
    job, server = queued(rig, "axolotl-finetune"), queued(rig, "vllm-serve", MODEL)
    assert [t["id"] for t, _, _ in rig.dispatcher._pick_dispatchable()] == [server]
    assert "takes all GPU memory there" in rig.dispatcher.waiting_reason(rig.queue.get(job))


@pytest.mark.parametrize("ready, answer, starts", [
    (True, (0, "14000\n", ""), False), (True, (0, "15800\n", ""), True),
    (True, (0, "15800\n300\n", ""), False),
    (True, (127, "", "not found"), False), (False, (0, "22000\n", ""), False)])
async def test_a_server_that_leaves_memory(rig, monkeypatch, ready, answer, starts):
    """One that gives embeddings keeps little. While it is loading, nobody can tell."""
    server, job = running(rig, "vllm-serve", MODEL), queued(
        rig, "sdxl-generate", {"prompts_file": "p.txt"})
    conn = rig.connect("i-1", [answer])

    async def model_ready(iid, task_id, port, **_):
        assert (iid, task_id, port) == ("i-1", server, 8080)
        return {"ready": ready}
    monkeypatch.setattr(rig.dispatcher, "model_ready", model_ready)
    await rig.dispatcher._look_at_the_gpus()
    await rig.dispatcher._look_at_the_gpus()                # asked once a minute
    assert conn.commands == ([FREE] if ready else [])
    assert (why(rig, job) is None) is starts


async def test_no_machine_is_asked_without_such_a_job(rig):
    running(rig, "vllm-serve", MODEL)
    queued(rig, "llm-synthesize")
    conn = rig.connect("i-1")
    await rig.dispatcher._look_at_the_gpus()
    assert conn.commands == []


@pytest.mark.parametrize("template, values, takes", [
    ("vllm-serve", {}, True), ("vllm-serve", {"extra_args": "--max-num-seqs 8"}, True),
    ("vllm-serve", {"extra_args": "--gpu-memory-utilization=0.95"}, True),
    ("vllm-serve", {"extra_args": "--gpu-memory-utilization 0.45"}, False),
    ("vllm-serve", {"extra_args": "--gpu-memory-utilization half"}, False),
    ("sglang-serve", {"mem_fraction_static": 0.88}, True),
    ("sglang-serve", {"mem_fraction_static": 0.4}, False), ("llamacpp-serve", {}, False)])
def test_which_servers_take_all(template, values, takes):
    assert engine_options.takes_all_memory(template, values) is takes
