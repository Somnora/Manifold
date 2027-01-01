"""No machine is rented only for a job whose file is not there (Phase 654).

The machine booted for a quarter of an hour, was asked for the file, and the job
ended. Now whoever queues it hears that at once, when it is certain."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import needs_files, stored_files
from app.connections import ConnectionState
from app.lambda_api import FilesystemInfo
from app.own_models import NoKeys
from app.storage import MockStorage, StorageError
from app.stored_files import StoredFiles
from app.templates import load_templates
from tests.harness_support import REPO_TEMPLATES_DIR

TEMPLATES, _ = load_templates(REPO_TEMPLATES_DIR)
FS = "manifold-data"
TRAIN = {"config_path": "support.yaml"}
CONFIG = b"base_model: Qwen/Qwen3-0.6B\ndatasets:\n  - path: /data/datasets/rows.jsonl\n"
NO_CONFIG = f"configs/support.yaml is not on {FS}. There is nothing in configs."


def stored(config=CONFIG, **files) -> MockStorage:
    """A filesystem with a training's config, and other files by their name."""
    storage = MockStorage({"outputs/old/a.txt": 3, **{k.replace("__", "/"): 9 for k in files}})
    if config is not None:
        storage.files["configs/support.yaml"] = len(config)
        storage.contents["configs/support.yaml"] = config
    return storage


def looks(orchestrator, storage, *, in_use=False, used=5_000, **more) -> StoredFiles:
    """`storage` may also be what is raised instead of handing one out."""
    async def names():
        return [FS]

    async def about(name):
        return FilesystemInfo(id="u", name=FS, mount_point=f"/lambda/nfs/{FS}",
                              region="us-east-1", is_in_use=in_use, bytes_used=used)

    async def storage_for(name):
        if isinstance(storage, Exception):
            raise storage
        return storage
    return StoredFiles(orchestrator, names, storage_for, about=about, **more)


async def why(files: StoredFiles, parameters=TRAIN, *, template="axolotl-finetune", brings=()):
    return await files.not_there(TEMPLATES[template], parameters, FS,
                                 [{"path": path} for path in brings])


async def test_what_the_storage_does_not_have(orchestrator):
    assert await why(looks(orchestrator, stored(config=None))) == NO_CONFIG
    assert await why(looks(orchestrator, stored())) == (
        f"datasets/rows.jsonl is not on {FS}. There is nothing in datasets. It is named in "
        f"configs/support.yaml.")
    said = await why(looks(orchestrator, stored(datasets__row="", datasets__raw__a="")))
    assert "What is in datasets: raw/, row. It is named in configs/support.yaml." in said
    assert await why(looks(orchestrator, stored(**{"datasets__rows.jsonl": ""}))) is None


async def test_a_folder_and_a_name_without_its_ending_are_found(orchestrator):
    whisper = {"input_dir": "inbox"}
    assert await why(looks(orchestrator, stored(inbox__a="")), whisper,
                     template="whisper-batch") is None
    assert "inbox is not on" in await why(
        looks(orchestrator, stored(inbox2__a="")), whisper, template="whisper-batch")
    script = {"script": "train", "env_file": ""}
    assert await why(looks(orchestrator, stored(**{"scripts__train.py": ""})), script,
                     template="script-run") is None


async def test_what_comes_with_the_job_is_not_missing(orchestrator):
    files = looks(orchestrator, stored(config=None))
    assert await why(files, brings=["configs/support.yaml"]) is None
    assert await why(files, brings=["configs/other.yaml"]) == NO_CONFIG
    script = {"script": "project/train.py", "env_file": ""}
    assert await why(files, script, template="script-run", brings=["scripts/project"]) is None
    assert await why(files, {"input_dir": "inbox"}, template="whisper-batch",
                     brings=["inbox/a.wav"]) is None


@pytest.mark.parametrize("files", [
    {"storage": NoKeys()}, {"storage": StorageError("silent", "no answer")},
    {"storage": stored(None), "in_use": True},          # a machine that is not ours writes
    {"storage": MockStorage({}), "used": 5_000},        # it does not show what is there
    {"storage": stored(None), "made_up": True},
])
async def test_nothing_is_refused_that_is_not_certain(orchestrator, files):
    assert await why(looks(orchestrator, **files)) is None


async def test_an_empty_filesystem_has_no_files(orchestrator):
    assert await why(looks(orchestrator, MockStorage({}), used=0)) == NO_CONFIG


async def test_a_storage_that_is_slow_holds_nobody_up(orchestrator, monkeypatch):
    import time

    class Slow(MockStorage):
        def look(self, key):
            time.sleep(0.5)
    monkeypatch.setattr(stored_files, "LOOK_SECONDS", 0.05)
    assert await why(looks(orchestrator, Slow())) is None


def had(db, *, status="terminated", ended=None, resolved=None, instance="i-1"):
    launch = db.create_launch(requested_type="gpu_1x_a10", region="us-east-1", filesystem=FS,
                              connection_mode="direct-ssh", hourly_rate_cents=129)
    db._execute("UPDATE launches SET status = ?, terminated_at = ?, resolved_at = ?, "
                "lambda_instance_id = ? WHERE id = ?",
                (status, ended, resolved, instance, launch))


def ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(timespec="seconds")


@pytest.mark.parametrize("machine, certain", [
    ({"ended": ago(0.2)}, False), ({"ended": ago(2)}, True), ({"resolved": ago(2)}, True),
    ({}, False),                                        # nobody saw when it ended
    ({"status": "booting"}, False), ({"status": "launching", "instance": None}, False),
    ({"status": "failed", "instance": None}, True),     # it never became a machine
])
async def test_what_a_machine_wrote_may_not_show_yet(orchestrator, db, machine, certain):
    had(db, **machine)
    assert await why(looks(orchestrator, stored(None))) == (NO_CONFIG if certain else None)


@pytest.mark.parametrize("job, certain", [
    ({"auto_manage": True, "filesystem": FS}, False),
    ({"auto_manage": True, "filesystem": "other"}, True),
    ({}, False),                                        # it goes to whatever machine is free
    ({"template": "vllm-serve"}, True),                 # a server writes nothing for others
])
async def test_another_job_may_write_it_first(orchestrator, db, job, certain):
    db.create_task(**{"template": "llm-synthesize", "parameters": {}, **job})
    files = looks(orchestrator, stored(None),
                  ends=lambda task: not TEMPLATES[task["template"]].is_server)
    assert await why(files) == (NO_CONFIG if certain else None)


@pytest.mark.parametrize("answers, said", [
    ([(66, "configs/support.yaml\nother.yaml")] * 2,
     f"configs/support.yaml is not on {FS}. What is in configs: other.yaml"),
    ([(66, "configs/support.yaml"), (0, ""), (0, CONFIG.decode()), (0, "")], None),
    ([(0, ""), (0, CONFIG.decode())] + [(66, "datasets/rows.jsonl")] * 2,
     f"datasets/rows.jsonl is not on {FS}. There is nothing in datasets. It is named in "
     f"configs/support.yaml."),
    ([ConnectionError("gone")], None),
])
async def test_a_connected_machine_says_it_itself(orchestrator, db, monkeypatch, answers, said):
    monkeypatch.setattr(needs_files, "LOOK_AGAIN", (0,))
    had(db, status="active")

    async def run(command, timeout=None):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        code, text = answer
        return code, f"/lambda/nfs/{FS}/{text}" if code else text, ""
    orchestrator.connections["i-1"] = SimpleNamespace(state=ConnectionState.CONNECTED, run=run)
    assert await why(looks(orchestrator, NoKeys())) == said
    assert answers == []


# -- where it is asked ---------------------------------------------------------------------

OWN = {"auto_manage": True, "gpu_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": FS}


def test_the_form_hears_it_and_nothing_is_rented(client, mock_client, mock_storage):
    job = {"template": "axolotl-finetune", "parameters": TRAIN, **OWN}
    refused = client.post("/tasks", json=job)
    assert refused.status_code == 422
    assert refused.json()["detail"] == f"Nothing was queued: {NO_CONFIG}"
    assert client.get("/tasks").json()["tasks"] == [] and mock_client.launch_calls == []
    mock_storage.put("configs/support.yaml", CONFIG)
    mock_storage.put("datasets/rows.jsonl", b"{}")
    assert client.post("/tasks", json=job).status_code == 202


def test_a_job_that_follows_another_is_not_asked(client, mock_storage):
    mock_storage.put("specs/spec.jsonl", b"{}")
    first = client.app.state.orchestrator.db.create_task(
        template="llm-synthesize", parameters={})
    client.app.state.dispatcher.queue.mark_finished(first, exit_code=0, output_paths=[])
    after = {"template": "axolotl-finetune", "parameters": TRAIN, **OWN}
    assert client.post("/tasks", json=after).status_code == 422
    assert client.post("/tasks", json={**after, "depends_on": [first]}).status_code == 202


def test_autopilot_hears_it_before_a_person_is_asked(tmp_path, mock_client, mock_storage,
                                                     mock_sidecar, monkeypatch):
    from tests.test_nothing_is_dropped import autopilot

    async def not_there(self, template, parameters, filesystem, brings):
        return NO_CONFIG
    monkeypatch.setattr(StoredFiles, "not_there", not_there)
    _, steps, tasks, audit = autopilot(
        tmp_path, mock_client, mock_storage, mock_sidecar,
        '{"action": "run_job", "args": {"template": "axolotl-finetune", "parameters": '
        '{"config_path": "support.yaml"}, "auto_manage": true, "instance_type": "gpu_1x_a10", '
        '"region": "us-east-1", "filesystem": "manifold-data"}}',
        '{"action": "done", "args": {"summary": "no"}}', gated=["run_job"])
    assert steps[0]["result"] == {"error": f"Nothing was queued: {NO_CONFIG}"}
    assert "approval_requested" not in audit
    assert [t for t in tasks if t["template"] == "axolotl-finetune"] == []


async def test_a_session_sends_the_file_with_the_job(tmp_path, orchestrator, db):
    from app import own_machine
    orchestrator.stored_files = looks(orchestrator, stored(None))

    async def check(**more):
        return await own_machine.check(
            orchestrator, TEMPLATES["axolotl-finetune"], TRAIN, provider=None,
            gpu_type="gpu_1x_a10", region="us-east-1", filesystem=FS, created_by="me", **more)
    from app.orchestrator import LaunchRejected
    with pytest.raises(LaunchRejected, match="Nothing was queued: configs/support.yaml"):
        await check()
    assert await check(brings=[{"path": "configs/support.yaml"}]) == 1.29
    assert await check(follows=True) == 1.29
