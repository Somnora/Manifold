"""A job stays away from a GPU that its image has no code for (Phase 604).

PyTorch for CUDA 13 knows nothing before Turing, and one for CUDA 12.6 or older
nothing after Hopper. The job ended with "no kernel image is available for
execution on the device", after the machine had been paid for and the image, some
gigabytes, had been downloaded.
"""

import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.model_compiler import gpu_arch
from app.templates import TemplateError, parse_template
from tests.conftest import make_settings, mock_connect_fn
from tests.test_arm_machines import on, rig  # noqa: F401 - a fixture
from tests.test_premerge_dispatcher import templates  # noqa: F401 - a fixture
from tests.test_safety_hook import launch_and_wait

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"
RAW = {"name": "a", "description": "b", "image": "c:1", "command": "d"}
BUNDLED = {path.stem: parse_template(path.read_text(encoding="utf-8"))
           for path in TEMPLATES.glob("*.yaml")}


@pytest.mark.parametrize("generation, names", [
    ("volta", ["V100", "8x Tesla V100 (16 GB)", "gpu_8x_v100"]),
    ("turing", ["1x RTX 6000 (24 GB)", "RTX6000", "gpu_1x_rtx6000", "n1-standard-4-t4"]),
    ("ampere", ["A100_80G", "gpu_1x_a100_sxm4", "A4000", "gpu_1x_a10", "RTX3090"]),
    ("ada", ["RTX4000Ada", "RTX6000Ada", "RTX 6000 Ada", "RTX4090", "L40S"]),
    ("hopper", ["H100_nvl", "H200_nvl", "gpu_1x_gh200", "gpu_8x_h100_sxm5"]),
    ("blackwell", ["RTXPro6000", "RTX PRO 6000", "RTX5090", "B300", "gpu_1x_b200_sxm6"]),
    (None, ["GAUDI2", "CPU", "gpu_1x_something_new", ""]),
])
def test_every_cloud_s_name_for_a_gpu_is_known(generation, names):
    """Nine of the names that Shadeform uses were not."""
    assert [gpu_arch(name) for name in names] == [generation] * len(names)


def test_an_image_of_pytorch_says_what_its_cuda_does_not_know():
    """PyTorch's own table, RELEASE.md of 2.10 to 2.14."""
    seen = set()
    for name, job in BUNDLED.items():
        cuda = re.fullmatch(r"pytorch/pytorch:.*-cuda(\d+)\.(\d+)-.*", job.image)
        if cuda:
            seen.add(name)
            version = (int(cuda[1]), int(cuda[2]))
            assert job.gpu["not_for"] == (["blackwell"] if version < (12, 8) else
                                          ["volta"] if version >= (13, 0) else []), name
    assert seen == {"whisper-batch", "nanogpt-pretrain", "sdxl-generate", "image-generate"}


def test_what_is_built_with_cuda_13_stays_off_a_v100():
    assert {name for name, job in BUNDLED.items() if job.gpu.get("not_for") == ["volta"]} == {
        "vllm-serve", "sglang-serve", "axolotl-finetune", "lora-merge", "llm-eval",
        "lerobot-act", "smolvla-finetune", "vllm-cluster", "sglang-cluster"}
    # The two for a cluster were forgotten at first (Phase 609).
    engines = {name for name, job in BUNDLED.items()
               if job.image.startswith(("vllm/vllm-openai:", "lmsysorg/sglang:"))}
    assert len(engines) >= 4
    assert all(BUNDLED[name].gpu["not_for"] == ["volta"] for name in engines)
    assert "not_for" not in BUNDLED["llamacpp-serve"].gpu     # CUDA 12: it runs on all


@pytest.mark.parametrize("wrong", ["volta", ["V100"], [70], {"volta": True}])
def test_it_names_generations(wrong):
    fine = parse_template(yaml.safe_dump({**RAW, "gpu": {"not_for": ["volta", "blackwell"]}}))
    assert fine.gpu["not_for"] == ["volta", "blackwell"] and not fine.warnings
    text = yaml.safe_dump({**RAW, "gpu": {"not_for": wrong}})
    with pytest.raises(TemplateError, match="gpu.not_for must be a list of GPU generations"):
        parse_template(text, author_role="owner")
    assert "gpu.not_for" in parse_template(text).warnings[0]


def test_the_job_waits_for_another_machine(rig):  # noqa: F811
    on(rig, "i-new", "gpu_1x_b200_sxm6")
    job = rig.queue.enqueue(template="sdxl-generate", parameters={"prompt": "a cat"})
    assert not rig.dispatcher._pick_dispatchable()
    assert rig.dispatcher.waiting_reason(rig.queue.get(job)) == (
        "no machine is free for it: gpu_1x_b200_sxm6 has a GPU of the Blackwell generation, "
        "and the image of sdxl-generate has no code for it")
    on(rig, "i-a10", "gpu_1x_a10")
    assert [iid for _, iid, _ in rig.dispatcher._pick_dispatchable()] == ["i-a10"]


def test_a_file_that_is_wrong_refuses_nothing_and_breaks_nothing(rig):  # noqa: F811
    on(rig, "i-new", "gpu_1x_b200_sxm6")
    for wrong in ("blackwell", 7, None, {"blackwell": 1}):
        job = parse_template(yaml.safe_dump({**RAW, "gpu": {"not_for": wrong}}))
        assert rig.dispatcher.orchestrator.wrong_processor(job, instance_id="i-new") is None


def test_it_is_refused_before_a_machine_is_paid_for(tmp_path):
    app = create_app(make_settings(tmp_path), lambda_client=MockLambdaClient(),
                     storage_factory=lambda fs: None, connect_fn=mock_connect_fn,
                     sidecar_factory=lambda conn: None, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        iid = launch_and_wait(client)
        db = app.state.orchestrator.db
        db.update_launch(db.find_launch_by_instance(iid)["id"],
                         launched_type="gpu_1x_b200_sxm6")
        job = {"template": "sdxl-generate", "parameters": {"prompt": "a cat"}}
        said = client.post("/tasks", json={**job, "target_instance_id": iid})
        assert said.status_code == 409 and "Blackwell generation" in said.json()["detail"]
        said = client.post("/tasks", json={
            **job, "auto_manage": True, "gpu_type": "gpu_1x_b200_sxm6",
            "region": "us-east-3", "filesystem": "manifold-data"})
        assert said.status_code == 422 and "Blackwell generation" in said.json()["detail"]
        assert client.get("/tasks").json()["tasks"] == []
        # The form says it beside the machine, before anybody chooses it.
        listed = client.get("/instance-types?template=sdxl-generate").json()
        assert {name for name, machine in listed.items()
                if "has no code for it" in machine.get("unsuitable", "")} == {
            "gpu_1x_b200_sxm6", "gpu_2x_b200_sxm6", "gpu_8x_b200_sxm6"}
        listed = client.get("/instance-types?template=vllm-serve").json()
        assert "Volta generation" in listed["gpu_8x_v100"]["unsuitable"]
        assert "unsuitable" not in listed["gpu_8x_b200_sxm6"]
