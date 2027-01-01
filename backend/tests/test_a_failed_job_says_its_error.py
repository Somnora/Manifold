"""A failed job says what its log names as the reason (Phase 405). It said "container
exited 1", on its card, in the bell, in the worklog and to an agent."""

import pytest

from app.job_errors import LONGEST, SMALLER, what_the_log_says
from tests.harness_support import REPO_TEMPLATES_DIR
from tests.test_model_refused import machine  # noqa: F401

KV = ("ValueError: To serve at least one request with the model's max seq len (131072), "
      "(16.0 GiB KV cache is needed, which is larger than the available KV cache memory "
      "(6.1 GiB).")
# As vLLM 0.36 prints it: the engine's process first, then the one that started it.
VLLM = f"""\
(EngineCore pid=214) ERROR 12-29 03:12:11 [v1/engine/core.py:1180] EngineCore failed to start.\r
(EngineCore pid=214) ERROR 12-29 03:12:11 [v1/engine/core.py:1180] Traceback (most recent call last):\r
(EngineCore pid=214) ERROR 12-29 03:12:11 [v1/engine/core.py:1180]   File "/vllm/core.py", line 1167, in run\r
(EngineCore pid=214) ERROR 12-29 03:12:11 [v1/engine/core.py:1180]     raise ValueError(\r
(EngineCore pid=214) ERROR 12-29 03:12:11 [v1/engine/core.py:1180] {KV}
{"".join(f'(APIServer pid=1)   File "/vllm/api.py", line {n}, in main{chr(10)}' for n in range(90))}\
(APIServer pid=1) RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {{}}"""

PYDANTIC = """\
(APIServer pid=1) Traceback (most recent call last):
(APIServer pid=1) pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig
(APIServer pid=1)   Value error, User-specified max_model_len (32768) is greater than 8192. [type=value_error, input_value=ArgsKwargs(()), input_type=ArgsKwargs]
(APIServer pid=1)     For further information visit https://errors.pydantic.dev/2.11/v/value_error"""

TORCHRUN = """\
[rank1]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB.
[rank0]: torch.distributed.DistBackendError: NCCL communicator was aborted on rank 0.
Traceback (most recent call last):
  File "/usr/local/bin/torchrun", line 8, in <module>
torch.distributed.elastic.multiprocessing.errors.ChildFailedError:
subprocess.CalledProcessError: Command '['torchrun']' returned non-zero exit status 1."""

CHAINED = """\
requests.exceptions.HTTPError: 401 Client Error: Unauthorized for url: https://huggingface.co/x

The above exception was the direct cause of the following exception:

Traceback (most recent call last):
  File "/app/train.py", line 3, in <module>
OSError: You are trying to access a gated repo.
Make sure to have access to it at https://huggingface.co/x."""

LLAMA = """\
0.00.258.382 E llama_model_load: error loading model: failed to load model from /m.gguf
0.00.258.384 E srv    load_model: failed to load model, '/m.gguf'
0.00.258.388 I srv    operator(): operator(): cleaning up before exit...
0.00.259.319 E srv  server_run_i: exiting due to model loading error"""

DOCKER = """\
docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]

Run 'docker run --help' for more information"""


@pytest.mark.parametrize("log, says", [
    (VLLM, f"says: {KV}"),
    (PYDANTIC, "says: ValidationError: 1 validation error for ModelConfig: Value error, "
               "User-specified max_model_len (32768) is greater than 8192."),
    (TORCHRUN, "says: OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. "
               "What helps: a GPU with more memory"),
    (CHAINED, "says: OSError: You are trying to access a gated repo."),
    ("[2026-12-29 03:12:11] Scheduler hit an exception: Traceback (most recent call last):\n"
     "  File \"/sgl/scheduler.py\", line 9, in run\nRuntimeError: Not enough memory.\n\n"
     "[2026-12-29 03:12:12] Received sigquit from a child process.",
     "says: RuntimeError: Not enough memory."),
    ("ValueError: the cause\nConnectionResetError: [Errno 104] Connection reset by peer",
     "says: ValueError: the cause"),
    ("ConnectionResetError: [Errno 104] Connection reset by peer",
     "says: ConnectionResetError: [Errno 104] Connection reset by peer"),
    ("\x1b[31mAssertionError\x1b[0m", "says: AssertionError"),
    ("usage: vllm serve [-h]\nvllm serve: error: unrecognized arguments: --nonsense",
     "says: vllm serve: error: unrecognized arguments: --nonsense"),
    ("manifold: no adapter_config.json in /data", "says: manifold: no adapter_config.json in /data"),
    (LLAMA, "says: llama_model_load: error loading model: failed to load model from /m.gguf"),
    (DOCKER, "says: docker: Error response from daemon: could not select device driver \"\" "
             "with capabilities: [[gpu]]"),
    ("judged 0 rows\nno row scored >= 7: nothing to train on.\n[manifold] exited 1; log archived",
     "ends with: no row scored >= 7: nothing to train on."),
    ("bash: line 1: nvcc: command not found\n 80%|████  | 8/10 [00:01<00:00]",
     "says: bash: line 1: nvcc: command not found"),
    ("ERROR: pip's dependency resolver does not currently take into account all the packages\n"
     "Successfully installed a-1\ncp: cannot stat 'x': No such file or directory",
     "ends with: cp: cannot stat 'x': No such file or directory")])
def test_what_the_log_says(log, says):
    assert what_the_log_says(log.split("\n"), 1) == f". Its log {says}"


def test_when_it_says_nothing():
    assert what_the_log_says([], 1) == what_the_log_says(["[manifold] exited 1", " "], 1) == ""
    # Ended from outside: what it said last is about its work,
    assert what_the_log_says(["step 100, loss 0.7"], 137) == ""
    # but an error is named: SGLang kills its own processes after one.
    assert "RuntimeError: full" in what_the_log_says(["RuntimeError: full"], 137)


def test_an_error_from_long_ago_is_not_the_reason():
    log = ["ValueError: a row was left out", *(f"step {n}" for n in range(80))]
    assert what_the_log_says(log, 1) == ". Its log ends with: step 79"


def test_it_is_short_and_has_no_secrets():
    long = what_the_log_says(["ValueError: " + "x" * 900], 1)
    assert len(long) == len(". Its log says: ") + LONGEST and long.endswith("…")
    said = what_the_log_says(["OSError: cannot open https://a.example/f?token=abcdef123456"], 1)
    assert "abcdef" not in said and "token=[REDACTED]" in said


@pytest.mark.parametrize("code, error", [
    (1, f"container exited 1. Its log says: {KV}"), (0, "")])
def test_the_error_of_the_job(machine, code, error):  # noqa: F811
    job = machine.queue.enqueue(template="gpu-smoke", parameters={})
    for line in VLLM.split("\n"):
        machine.queue.append_log(job, line)
    assert machine.dispatcher._how_it_ended(job, code) == error


def test_what_docker_knows_comes_first(machine):  # noqa: F811
    from app.dispatcher import MEMORY_FULL
    job = machine.queue.enqueue(template="gpu-smoke", parameters={})
    for line in ("ValueError: x", f"[manifold] {MEMORY_FULL}"):
        machine.queue.append_log(job, line)
    assert machine.dispatcher._how_it_ended(job, 137) == f"container exited 137: {MEMORY_FULL}"


# As torch writes it, in one line.
FULL = ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total "
        "capacity of 23.69 GiB of which 3.69 MiB is free. Including non-PyTorch memory, this process "
        "has 23.67 GiB memory in use. Of the allocated memory 22.93 GiB is allocated by PyTorch, and "
        "264.31 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is "
        "large try setting PYTORCH_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See "
        "documentation for Memory Management")


def test_a_full_gpu_says_what_helps():
    """Nine of the first 22 jobs of somebody failed, and this is how a training does (661)."""
    assert what_the_log_says([FULL], 1, "axolotl-finetune") == (
        ". Its log says: OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has "
        "a total capacity of 23.69 GiB of which 3.69 MiB is free. Including non-PyTorch memory, this "
        "process has 23.67 GiB memory in use. What helps: a GPU with more memory, or a lower "
        "micro_batch_size or sequence_len in its config")
    # As its source writes them (ggml-cuda.cu, ggml-backend.cpp, llama-model.cpp; 2027-01-01).
    llama = ["0.05.1 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 17204.50 MiB on device 0: "
             "cudaMalloc failed: out of memory",
             "0.05.1 E ggml_backend_alloc_ctx_tensors_from_buft: failed to allocate CUDA0 buffer of size 18040225792",
             "0.05.1 E llama_model_load: error loading model: unable to allocate CUDA0 buffer"]
    for first in range(3):
        assert what_the_log_says(llama[first:], 1, "llamacpp-serve").endswith(
            "What helps: a GPU with more memory, or fewer n_gpu_layers")
    # Somebody's own job: nobody knows how to make it smaller. And no GPU at all.
    assert what_the_log_says([FULL], 1, "mine").endswith("What helps: a GPU with more memory")
    assert "What helps" not in what_the_log_says(["MemoryError: out of memory"], 1, "vllm-serve")


def test_what_makes_a_job_smaller_is_in_its_form():
    from app.templates import parse_template
    for job, smaller in SMALLER.items():
        fields = {p.name for p in parse_template(
            (REPO_TEMPLATES_DIR / f"{job}.yaml").read_text(encoding="utf-8")).parameters}
        file = {"config": "config_path", "spec": "spec_file"}
        named = [file[word] for word in file if f"its {word}" in smaller] or [
            word for word in smaller.split() if word in fields]
        assert named and set(named) <= fields, job


def test_a_copy_of_a_job_says_it_too(machine):  # noqa: F811
    templates = machine.dispatcher.templates
    from dataclasses import replace
    templates["my-training"] = replace(
        templates["axolotl-finetune"], name="my-training", based_on="axolotl-finetune")
    job = machine.queue.enqueue(template="my-training", parameters={})
    machine.queue.append_log(job, FULL)
    assert "micro_batch_size" in machine.dispatcher._how_it_ended(job, 1)
