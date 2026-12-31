"""From a link on Hugging Face to a model that runs here (Phase 184).

Tried with a real model on 2026-12-24. Whoever did not know the exact file name
got "HTTP 404", and a server that could not start said "failed" and no more. The
outputs below are what llama-server 1.1.1 printed.
"""

import asyncio
import sys

import pytest
from fastapi.testclient import TestClient

from app import localmodels as lm
from app.hf_lookup import FixtureInspector, _group_gguf, parse_model_metadata
from app.lambda_api import MockLambdaClient
from app.local_runners import LocalRunnerManager, why_it_failed
from app.main import create_app
from app.model_compiler import PlanRequest, _gguf_choice
from app.storage import MockStorage
from tests.conftest import mock_connect_fn

DAMAGED = """\
0.20.177.024 W srv  server_setup: security: no API key is set and CORS allows all origins
0.20.181.677 I srv    load_model: loading model '/data/models/half.gguf'
0.20.258.460 E gguf_init_from_reader: failed to read key-value pairs
0.20.260.232 E llama_model_load: error loading model: llama_model_loader: failed to load model from /data/models/half.gguf
0.20.278.885 E srv  server_run_i: exiting due to model loading error"""
NO_SUCH_REPO = """\
0.20.510.234 I srv  llama_server: initializing ...
0.20.773.519 E get_repo_commit: error: GET failed (401): Invalid username or password.
0.20.776.350 E srv  server_run_i: exiting due to model loading error"""
GPU_FULL = ("2026-12-28 15:44:51,860 - ERROR - mlx_lm.server generation thread died: "
            "[METAL] Command buffer execution failed: Insufficient Memory "
            "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).")
PYTHON = """\
Traceback (most recent call last):
  File "server.py", line 3, in <module>
ValueError: Model type nonsense not supported.
"""


@pytest.mark.parametrize("text, address", [
    ("Qwen/Some-GGUF", ("Qwen/Some-GGUF", None)),
    (" https://huggingface.co/Qwen/Some-GGUF ", ("Qwen/Some-GGUF", None)),
    ("huggingface.co/Qwen/Some-GGUF/", ("Qwen/Some-GGUF", None)),
    ("https://hf.co/Qwen/Some-GGUF?show_file_info=a.gguf", ("Qwen/Some-GGUF", None)),
    ("https://huggingface.co/Qwen/Some-GGUF/tree/main", ("Qwen/Some-GGUF", None)),
    ("https://huggingface.co/Qwen/Some-GGUF/blob/main/some-q4.gguf",
     ("Qwen/Some-GGUF", "some-q4.gguf")),
    ("https://huggingface.co/Qwen/Some-GGUF/resolve/main/Q4/some.gguf?download=true",
     ("Qwen/Some-GGUF", "Q4/some.gguf")),
])
def test_a_link_from_the_hub_is_an_address(text, address):
    assert lm.hub_address(text) == address


@pytest.mark.parametrize("text", [
    "", "Qwen", "https://huggingface.co/", "https://huggingface.co/Qwen",
    "https://example.com/Qwen/Some-GGUF",
    "https://huggingface.co.example.com/Qwen/Some-GGUF",
    "https://huggingface.co/Qwen/Some-GGUF/blob/dev/some.gguf",
    "https://huggingface.co/Qwen/Some-GGUF/blob/main/README.md",
    "https://huggingface.co/Qwen/Some-GGUF/blob/main/%2e%2e/some.gguf",
    "https://[/Qwen/Some-GGUF",
])
def test_what_is_no_address_is_refused(text):
    with pytest.raises(lm.LocalModelError):
        lm.hub_address(text)


def client(settings, tmp_path, inspect) -> TestClient:
    app = create_app(
        settings, lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(), connect_fn=mock_connect_fn,
        notification_sender=lambda title, body: None,
        env_path=tmp_path / ".env", hf_inspect_fn=inspect)
    app.state.model_library = tmp_path / "models"
    return TestClient(app)


@pytest.fixture
def http(settings, tmp_path):
    return client(settings, tmp_path, FixtureInspector().inspect)


def test_the_files_of_a_repository_are_listed(http, tmp_path):
    (tmp_path / "models").mkdir(exist_ok=True)
    (tmp_path / "models/Qwen_Qwen3-8B-Q4_K_M.gguf").write_bytes(b"x")
    link = "https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF"
    said = http.get("/models/hub-files", params={"repo": link}).json()
    assert said["repo"] == "bartowski/Qwen_Qwen3-8B-GGUF"
    assert (said["reachable"], said["error"], said["asked"]) == (True, None, None)
    first = said["files"][0]
    assert first["file"] == "Qwen_Qwen3-8B-Q4_K_M.gguf" and first["parts"] == 1
    assert first["size_gb"] > 1 and first["in_library"] is True
    assert [f["in_library"] for f in said["files"][1:]] == [False] * (len(said["files"]) - 1)
    assert said["memory_gb"] is None or said["memory_gb"] > 0


def test_the_parts_are_listed_where_there_is_no_single_file(settings, tmp_path):
    async def inspect(repo, token):
        return {"reachable": True, "error": None, "gguf_files": [
            {"quant": "Q4_0", "files": ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"],
             "size_gb": 5.0},
            {"quant": "Q4_0", "files": ["m.gguf"], "size_gb": 5.0},
            {"quant": "Q8_0", "files": ["n-1.gguf", "n-2.gguf"], "size_gb": 9.0}]}
    said = client(settings, tmp_path, inspect).get(
        "/models/hub-files", params={"repo": "org/m"}).json()
    assert [(f["quant"], f["file"], f["parts"]) for f in said["files"]] == [
        ("Q4_0", "m.gguf", 1), ("Q8_0", None, 2)]


@pytest.mark.parametrize("kind, why", [("flux", "no code for its kind"), ("qwen3", None)])
def test_a_model_that_llamacpp_cannot_load_says_so(settings, tmp_path, kind, why):
    async def inspect(repo, token):
        return parse_model_metadata(repo, {
            "pipeline_tag": "text-to-image", "gguf": {"total": 9, "architecture": kind},
            "siblings": [{"rfilename": "m-Q4_0.gguf", "size": 5}]}, None)
    said = client(settings, tmp_path, inspect).get(
        "/models/hub-files", params={"repo": "org/m"}).json()
    assert len(said["files"]) == 1
    assert (why in said["cannot_run"]) if why else said["cannot_run"] is None


def test_a_lookup_that_failed_is_no_empty_list(http):
    said = http.get("/models/hub-files", params={"repo": "org/unknown"}).json()
    assert said["reachable"] is False and said["error"]
    refused = http.get("/models/hub-files", params={"repo": "what?"})
    assert refused.status_code == 422 and "owner/repo" in refused.json()["detail"]


def test_one_file_and_the_same_in_parts_are_not_added_up():
    """Qwen2.5-Coder-7B-Instruct-GGUF has both. A plan for it reserved 9.4 GB
    for 4.7, and the list of files had no single one to offer."""
    names = ["m-q4_k_m-00001-of-00002.gguf", "m-q4_k_m-00002-of-00002.gguf"]
    siblings = [{"rfilename": "m-q4_k_m.gguf", "size": 5 * 10**9},
                {"rfilename": names[0], "size": 3 * 10**9},
                {"rfilename": names[1], "size": 2 * 10**9}]
    for order in (siblings, siblings[::-1]):
        groups = _group_gguf(order)
        assert sorted((g["quant"], g["size_gb"], g["files"]) for g in groups) == [
            ("Q4_K_M", 5.0, names), ("Q4_K_M", 5.0, ["m-q4_k_m.gguf"])]
        choice, _warnings = _gguf_choice(
            {"gguf_files": groups}, PlanRequest(model_id="org/m-GGUF"))
        assert choice["files"] == names          # the first by name is what loads
    [only] = _group_gguf([{"rfilename": f"fp16-0000{i}-of-00002.gguf", "size": 5}
                          for i in (1, 2)])
    assert only["quant"] == "fp16.gguf" and len(only["files"]) == 2


@pytest.mark.parametrize("output, why", [
    (DAMAGED, "gguf_init_from_reader: failed to read key-value pairs"),
    (NO_SUCH_REPO, "get_repo_commit: error: GET failed (401): Invalid username or "
                   "password. Hugging Face also answers this when there is no such "
                   "repository."),
    (PYTHON, "ValueError: Model type nonsense not supported."),
    (GPU_FULL, "The Mac's memory for the GPU was full. Take a smaller model, or send "
               "it fewer requests at once. ([METAL] Command buffer execution failed: "
               "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).)"),
    ("one\n\ntwo\n", "two"),
    ("", None),
])
def test_the_line_that_says_why(output, why):
    assert why_it_failed(output.splitlines()) == why


def manager(tmp_path, program: str) -> LocalRunnerManager:
    """Its llama-server is a real process that runs `program`."""
    async def spawn(argv):
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", program, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT)
    (tmp_path / "m.gguf").write_bytes(b"x")
    return LocalRunnerManager(library_dir_fn=lambda: tmp_path, apple_silicon=True,
                              which=lambda name: f"/bin/{name}", spawn_fn=spawn)


async def settled(runners: LocalRunnerManager, enough) -> dict:
    for _ in range(1000):
        [runner] = runners.list_runners()
        if enough(runner):
            return runner
        await asyncio.sleep(0.01)
    raise AssertionError(runner)


async def test_a_runner_that_failed_says_why_until_it_is_tried_again(tmp_path):
    runners = manager(tmp_path, f"print({DAMAGED!r}); raise SystemExit(1)")
    first = await runners.start_runner(engine="llamacpp", model="m.gguf")
    assert first["reason"] is None
    failed = await settled(runners, lambda r: r["status"] == "failed")
    assert failed["reason"] == "gguf_init_from_reader: failed to read key-value pairs"
    await runners.start_runner(engine="llamacpp", model="m.gguf")
    [again] = runners.list_runners()
    assert (again["id"], again["status"], again["reason"]) == (first["id"], "running", None)
    await runners.stop_all()


async def test_an_mlx_server_that_can_never_answer_again_is_ended(tmp_path):
    """The real one (0.32.2) went on running after the GPU's memory was full, and
    everybody saw a model that is ready (Phase 369)."""
    runners = manager(tmp_path, f"import time; print({GPU_FULL!r}, flush=True); "
                      "print('RuntimeError: generation thread died\\n' * 5000, flush=True); "
                      "time.sleep(60)")
    await runners.start_runner(engine="mlx", model="org/m")
    failed = await settled(runners, lambda r: r["status"] == "failed")
    assert failed["reason"].startswith("The Mac's memory for the GPU was full.")


async def test_an_older_mlx_server_starts_without_the_option_it_does_not_know(tmp_path):
    """--prompt-cache-bytes came with 0.31; argparse names what it does not know."""
    started = []

    async def spawn(argv):
        started.append(list(argv))
        known = "--prompt-cache-bytes" not in argv
        return await asyncio.create_subprocess_exec(
            sys.executable, "-c", "import time; print('Starting httpd', flush=True); "
            "time.sleep(60)" if known else
            "print('mlx_lm.server: error: unrecognized arguments: "
            "--prompt-cache-bytes 2000'); raise SystemExit(2)",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    runners = LocalRunnerManager(library_dir_fn=lambda: tmp_path, apple_silicon=True,
                                 which=lambda name: f"/bin/{name}", spawn_fn=spawn)
    await runners.start_runner(engine="mlx", model="org/m")
    runner = await settled(runners, lambda r: "Starting httpd" in str(r["log_tail"])
                           or r["status"] != "running")     # not what the first one says
    if lm.memory_gb():         # not on Windows, and there is no MLX there
        [first, second] = started
        at = first.index("--prompt-cache-bytes")
        assert second == first[:at] + first[at + 2:] and "--temp" in second
    runner = await settled(runners, lambda r: "Starting httpd" in r["log_tail"])
    assert runner["status"] == "running" and runner["pid"]
    await runners.stop_all()
    assert runners.list_runners()[0]["status"] == "stopped"


async def test_a_very_long_line_does_not_end_the_watching(tmp_path):
    """A progress bar that never ends its line. The runner was "failed" while
    its server went on, and nobody read what it printed."""
    runners = manager(tmp_path, "import time; print('x' * 300_000); "
                                "print('ready', flush=True); time.sleep(60)")
    await runners.start_runner(engine="llamacpp", model="m.gguf")
    runner = await settled(runners, lambda r: "ready" in r["log_tail"]
                           or r["status"] != "running")
    assert runner["status"] == "running"
    await runners.stop_all()
