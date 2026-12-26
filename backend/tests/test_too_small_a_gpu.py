"""A machine launched for one job has the GPU memory that its template asks for
(Phase 250). The number stood on the Jobs page, and nothing compared it: the job
ran out of memory after the machine had been paid for.
"""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.estimates import too_small
from app.lambda_api import MockLambdaClient
from app.main import create_app
from tests.conftest import make_settings, mock_connect_fn


def machine(gpus, each, said=""):
    return SimpleNamespace(name="box", gpus=gpus, gpu_ram_gb=each, gpu_type=None,
                           description=said)


@pytest.mark.parametrize("spec, needs, why", [
    (machine(1, 16), 24, "box has 16 GB, and job needs at least 24 GB of GPU memory"),
    (machine(0, 0, "4x CPU General (16 GiB)"), 1,
     "box has no GPU, and job needs at least 1 GB of GPU memory"),
    (machine(1, 24), 24, None),
    (machine(2, 16), 24, None),                     # together it is enough
    (machine(1, 0, "1x A10 (24 GB PCIe)"), 24, None),
    (machine(1, 0, "1x Something"), 24, None),      # nobody knows
    (machine(0, 0), 0, None),
    (machine(1, 16), None, None),
    (machine(1, 16), "24GB", None),                 # not a number: not compared
])
def test_what_is_too_small(spec, needs, why):
    template = SimpleNamespace(name="job", gpu={} if needs is None else {"min_vram_gib": needs})
    assert too_small(template, spec) == why


def test_no_machine_is_launched_for_it(tmp_path):
    app = create_app(make_settings(tmp_path), lambda_client=MockLambdaClient(),
                     storage_factory=lambda fs: None, connect_fn=mock_connect_fn,
                     sidecar_factory=lambda conn: None, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        job = {"template": "sdxl-generate", "parameters": {"prompt": "a cat"},
               "auto_manage": True, "gpu_type": "cpu_4x_general",
               "region": "us-east-1", "filesystem": "manifold-data"}
        said = client.post("/tasks", json=job)
        assert said.status_code == 422, said.text
        assert said.json()["detail"].startswith(
            "Nothing was queued: cpu_4x_general has no GPU, and sdxl-generate needs "
            "at least 16 GB of GPU memory. Choose a larger machine.")
        assert client.get("/tasks").json()["tasks"] == []
        said = client.post("/tasks", json={**job, "gpu_type": "gpu_1x_a10"})
        assert said.status_code == 202, said.text
