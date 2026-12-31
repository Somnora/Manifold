"""A model server is not planned on a machine whose GPU driver its image refuses (Phase 606).

Shadeform's system images are named for a CUDA (ubuntu22.04_cuda12.4_shade_os) and come
with the driver of that one. The images of vLLM and SGLang are for CUDA 13 and name the
older drivers that they start with as well: 550 and 560 are not among them, and none is on
a GeForce card. Docker refused, after the machine was paid for and the image downloaded.
"""

import pytest
from fastapi.testclient import TestClient

from app.hf_lookup import FixtureInspector
from app.job_errors import what_the_log_says
from app.main import create_app
from app.model_compiler import (ENGINE_IMAGE, HardwareOption, PlanRequest, compile_serving_plan,
                                driver_refuses)
from app.providers.shadeform_provider import choose_os
from tests.conftest import make_settings

REFUSED = """\
docker: Error response from daemon: failed to create task for container: failed to create \
shim task: OCI runtime create failed: runc create failed: unable to start container process: \
error during container init: error running prestart hook #0: exit status 1, stdout: , \
stderr: Auto-detected mode as 'legacy'
nvidia-container-cli: requirement error: unsatisfied condition: cuda>=13.2, please update \
your driver to a newer version, or use an earlier cuda container: unknown

Run 'docker run --help' for more information"""


@pytest.mark.parametrize("cuda, card, runs", [
    (12.2, "A100_80G", True),           # driver 535, which the images name
    (12.4, "A100_80G", False),
    (12.6, "RTXPro6000", False),
    (12.8, "H100", True),
    (12.8, "1x NVIDIA RTX4090 24GB VRAM on somewhere (via Shadeform)", False),
    (13.0, "L40", True),
    (13.0, "RTX5090", False),
    (13.4, "RTX5090", True),
    (None, "RTX4090", True),            # nobody knows: nothing is refused
    (11.8, "A100_80G", True),           # a CUDA that is not in the table
])
def test_what_the_images_for_cuda_13_start_with(cuda, card, runs):
    for engine in ("vllm", "sglang"):
        assert bool(driver_refuses(ENGINE_IMAGE[engine], cuda, None, card)) is not runs
    # The one of llama.cpp is for CUDA 12, and nobody has looked at the other.
    for image in (ENGINE_IMAGE["llamacpp"], "somebody/image:1"):
        assert driver_refuses(image, cuda, card) == ""


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
async def test_the_plan_says_why_and_takes_the_next_machine(engine):
    def machine(name, price, cuda):
        return HardwareOption(
            kind="launch", provider="shadeform", instance_type=name, gpus=1,
            vram_per_gpu_gb=48.0, gpu_arch="ampere", price_usd_per_hour=price,
            capacity="available", description="1x NVIDIA A40 48GB VRAM", driver_cuda=cuda)

    plan = compile_serving_plan(
        await FixtureInspector().inspect("Qwen/Qwen3-8B"), PlanRequest(
            model_id="Qwen/Qwen3-8B", engine_preference=engine),
        [machine("old", 0.5, 12.4), machine("new", 0.9, 13.0)])
    assert plan["hardware"]["instance_type"] == "new"
    [old] = [c for c in plan["candidates"] if c["instance_type"] == "old"]
    assert old["blocked"] == (
        f"its system image is one for CUDA 12.4, so its GPU driver should be 550, and "
        f"the image {ENGINE_IMAGE[engine]} does not start with that one")


def test_the_newest_cuda_comes_before_the_newest_ubuntu():
    assert choose_os(["ubuntu24.04_cuda12.4_shade_os", "ubuntu22.04_cuda12.8_shade_os",
                      "ubuntu20.04_cuda12.8_shade_os"]) == "ubuntu22.04_cuda12.8_shade_os"


def test_the_list_of_machines_says_it_beside_the_machine(tmp_path):
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        def refused(template):
            listed = client.get("/instance-types", params={
                "provider": "shadeform", "template": template}).json()
            return {machine["driver_cuda"] for machine in listed.values()
                    if "does not start with" in machine.get("unsuitable", "")}
        assert refused("vllm-serve") == refused("sglang-serve") == {12.4}
        assert refused("llamacpp-serve") == refused("whisper-batch") == set()
        assert refused("axolotl-finetune") == set()     # driver 550 is one that it names
        # Lambda does not say it, and then there is no such field.
        assert not any("driver_cuda" in machine
                       for machine in client.get("/instance-types").json().values())


def test_a_job_that_was_refused_says_what_to_do():
    assert what_the_log_says(REFUSED.splitlines(), 125) == (
        ". The GPU driver of this machine is too old for the image, which asks for "
        "cuda>=13.2. Run the job on another machine")
