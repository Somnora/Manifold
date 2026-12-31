"""An image that is only for x86 stays away from a machine with an ARM
processor (Phase 226). The job ended there with "exec format error", after the
machine had been paid for and the image had been downloaded.
"""

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.estimates import is_arm
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.templates import TemplateError, parse_template
from tests.conftest import make_settings, mock_connect_fn
from tests.test_premerge_dispatcher import Rig, templates  # noqa: F401 - a fixture
from tests.test_safety_hook import launch_and_wait

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"
ONLY_X86 = {"lerobot-act", "smolvla-finetune", "nanogpt-pretrain",
            "image-generate", "sdxl-generate", "whisper-batch"}


@pytest.fixture
def rig(tmp_path, db, templates):  # noqa: F811
    return Rig(tmp_path, db, templates)


@pytest.mark.parametrize("said, arm", [
    ("gpu_1x_gh200", True), ("1x GH200 (96 GB)", True), ("GB200 NVL72", True),
    ("gpu_1x_a10", False), ("gpu_8x_h100_sxm5", False), ("", False), (None, False),
])
def test_a_grace_processor_is_known_by_its_name(said, arm):
    assert is_arm(said) is arm


def test_the_templates_say_it():
    said = {path.stem for path in TEMPLATES.glob("*.yaml")
            if parse_template(path.read_text(encoding="utf-8")).x86_only}
    assert said == ONLY_X86


def test_it_is_yes_or_no():
    raw = {"name": "a", "description": "b", "image": "c:1", "command": "d"}
    assert parse_template(yaml.safe_dump(raw)).x86_only is False
    with pytest.raises(TemplateError, match="x86_only must be true or false"):
        parse_template(yaml.safe_dump({**raw, "x86_only": "arm"}))


def on(rig, name, kind):
    rig.db.update_launch(rig.launch(name, filesystem="fs"), launched_type=kind)
    rig.connect(name)


def test_the_job_waits_for_another_machine(rig):
    on(rig, "i-arm", "gpu_1x_gh200")
    rig.queue.enqueue(template="gpu-smoke", parameters={})
    job = rig.queue.enqueue(template="sdxl-generate", parameters={"prompt": "a cat"})
    picked = [(task["template"], iid) for task, iid, _ in rig.dispatcher._pick_dispatchable()]
    assert picked == [("gpu-smoke", "i-arm")]       # its image is for both
    assert rig.dispatcher.waiting_reason(rig.queue.get(job)) == (
        "no machine is free for it: gpu_1x_gh200 has an ARM processor, and the image "
        "of sdxl-generate is only for x86")
    on(rig, "i-x86", "gpu_1x_a10")
    assert ("sdxl-generate", "i-x86") in [
        (task["template"], iid) for task, iid, _ in rig.dispatcher._pick_dispatchable()]


def test_it_is_refused_where_the_machine_is_named(tmp_path):
    app = create_app(make_settings(tmp_path), lambda_client=MockLambdaClient(),
                     storage_factory=lambda fs: None, connect_fn=mock_connect_fn,
                     sidecar_factory=lambda conn: None, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        iid = launch_and_wait(client)
        db = app.state.orchestrator.db
        db.update_launch(db.find_launch_by_instance(iid)["id"],
                         launched_type="gpu_1x_gh200")
        job = {"template": "sdxl-generate", "parameters": {"prompt": "a cat"}}
        said = client.post("/tasks", json={**job, "target_instance_id": iid})
        assert said.status_code == 409 and "ARM processor" in said.json()["detail"]
        said = client.post("/tasks", json={
            **job, "auto_manage": True, "gpu_type": "gpu_1x_gh200",
            "region": "us-east-3", "filesystem": "manifold-data"})
        assert said.status_code == 422, said.text
        assert "gpu_1x_gh200 has an ARM processor" in said.json()["detail"]
        assert client.get("/tasks").json()["tasks"] == []
