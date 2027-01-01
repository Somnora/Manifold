"""Autopilot and agent sessions see what is on a filesystem (Phase 653). Before, a
model that should train on somebody's data had to guess what the file is called."""

import json
from types import SimpleNamespace

import pytest

from app.connections import ConnectionState
from app.own_models import NoKeys
from app.sidecar_client import MockSidecarClient, SidecarError
from app.storage import MockStorage, StorageError
from app.stored_files import LISTED, CannotLook, StoredFiles, below
from tests.conftest import make_settings
from tests.test_harness_tools import op, ops          # noqa: F401 - a fixture
from tests.test_nothing_is_dropped import autopilot

ROWS = {"datasets/support/rows.jsonl": 1_000, "datasets/support/eval.jsonl": 50,
        "datasets/notes.md": 7, "models/m/model.safetensors": 9}


@pytest.mark.parametrize("folder, means", [
    ("", ""), ("/", ""), (".", ""), ("datasets", "datasets"), ("/datasets/", "datasets"),
    ("datasets/./support", "datasets/support"), ("/lambda/nfs/fs", ""),
    ("/lambda/nfs/fs/outputs/a", "outputs/a"), ("/data/outputs/a", "outputs/a"),
    ("/data", "data"), ("/data/mine", "data/mine"), ("data/outputs", "data/outputs"),
])
def test_a_folder_in_the_words_of_a_machine_or_a_job(folder, means):
    assert below("fs", folder) == means


@pytest.mark.parametrize("folder", ["../other", "/lambda/nfs/fs/../other", "a/../../b", "a\nb"])
def test_no_folder_leads_out_of_the_filesystem(folder):
    with pytest.raises(CannotLook):
        below("fs", folder)


def looks(orchestrator, *, storage=None, names=("manifold-data",)):
    """StoredFiles whose Lambda has these filesystems; no `storage`: no S3 keys."""
    async def filesystems():
        return list(names)

    async def storage_for(name):
        if storage is None:
            raise NoKeys
        return storage
    return StoredFiles(orchestrator, filesystems, storage_for)


def machine(orchestrator, db, *, filesystem="manifold-data", state=ConnectionState.CONNECTED,
            sidecar=None, mounted=True):
    """A machine with this filesystem, and what it says."""
    launch = db.create_launch(requested_type="gpu_1x_a10", region="us-east-1",
                              filesystem=filesystem, connection_mode="direct-ssh",
                              hourly_rate_cents=129)
    db.update_launch(launch, lambda_instance_id="i-1", status="active")
    db.set_instance_name("i-1", "trainer")

    async def run(command, timeout=None):
        return (0 if mounted else 78), "", ""
    orchestrator.connections["i-1"] = SimpleNamespace(state=state, run=run)
    orchestrator._sidecar_factory = lambda conn: sidecar or MockSidecarClient()


async def test_a_connected_machine_says_it_without_keys(orchestrator, db):
    machine(orchestrator, db)
    seen = await looks(orchestrator).list("manifold-data", "/data/models")
    assert seen == {"filesystem": "manifold-data", "folder": "models", "entries": [
        {"name": "llama-3-8b", "is_dir": True, "modified": seen["entries"][0]["modified"]}]}
    root = await looks(orchestrator).list("manifold-data")
    assert "datasets" in [e["name"] for e in root["entries"]]
    with pytest.raises(CannotLook, match="^on manifold-data: nowhere not found$"):
        await looks(orchestrator).list("manifold-data", "nowhere")


async def test_without_a_machine_the_storage_says_it(orchestrator):
    files = looks(orchestrator, storage=MockStorage(dict(ROWS)))
    seen = await files.list("manifold-data", "datasets")
    when = "2026-07-10T00:00:00+00:00"
    assert seen["entries"] == [
        {"name": "support", "is_dir": True, "files": 2, "size_bytes": 1_050, "modified": when},
        {"name": "notes.md", "is_dir": False, "size_bytes": 7, "modified": when}]
    with pytest.raises(CannotLook, match="no file's name begins with data_sets/"):
        await files.list("manifold-data", "data_sets")
    assert (await looks(orchestrator, storage=MockStorage({})).list(
        "manifold-data"))["entries"] == []


async def test_why_nobody_can_look(orchestrator, db):
    with pytest.raises(CannotLook, match="S3 keys.*Settings, S3 storage keys"):
        await looks(orchestrator).list("manifold-data")
    db.create_volume(name="gdisk", zone="us-central1-a", size_gb=50)
    with pytest.raises(CannotLook, match="gdisk is a volume at Google Cloud"):
        await looks(orchestrator).list("gdisk")
    with pytest.raises(CannotLook, match="no filesystem 'mine'. There are: gdisk, manifold-data"):
        await looks(orchestrator).list("mine")


@pytest.mark.parametrize("trouble", ["silent", "not mounted"])
async def test_a_machine_that_cannot_say_it_is_not_the_end(orchestrator, db, trouble):
    class Silent(MockSidecarClient):
        async def list_dir(self, root_name, path):
            raise SidecarError("no answer in 30 seconds")
    machine(orchestrator, db, sidecar=Silent(), mounted=trouble == "silent")
    seen = await looks(orchestrator, storage=MockStorage(dict(ROWS))).list(
        "manifold-data", "datasets/support")
    assert [e["name"] for e in seen["entries"]] == ["eval.jsonl", "rows.jsonl"]
    with pytest.raises(CannotLook, match=r"^trainer has it and gave no answer \(.+\)\. The files"):
        await looks(orchestrator).list("manifold-data")


async def test_a_machine_that_is_not_connected_is_not_asked(orchestrator, db):
    machine(orchestrator, db, state=ConnectionState.RECONNECTING)
    with pytest.raises(CannotLook, match="^The files on manifold-data can be seen"):
        await looks(orchestrator).list("manifold-data")


async def test_a_long_folder_says_how_many_are_missing(orchestrator):
    many = MockStorage({f"outputs/{n:04}.png": 1 for n in range(LISTED + 7)})
    seen = await looks(orchestrator, storage=many).list("manifold-data", "outputs")
    assert len(seen["entries"]) == LISTED and seen["left_out"] == 7


def test_autopilot_looks_before_it_starts_a_job(tmp_path, mock_client, mock_storage,
                                                mock_sidecar):
    _, steps, _, _ = autopilot(
        tmp_path, mock_client, mock_storage, mock_sidecar,
        '{"action": "list_files", "args": {"filesystem": "manifold-data", '
        '"folder": "datasets/interviews"}}',
        '{"action": "list_files", "args": {"filesystem": "manifold-data", "folder": "no"}}',
        '{"action": "list_files", "args": {"path": "datasets"}}',
        '{"action": "done", "args": {"summary": "looked"}}')
    assert steps[0]["result"]["entries"][0]["name"] == "day1.wav"
    assert steps[1]["result"] == {"error": "on manifold-data: no not found"}
    assert "no argument path" in steps[2]["result"]["error"]


async def test_a_session_looks_without_asking_anybody(ops):       # noqa: F811
    ops.orchestrator.stored_files = looks(ops.orchestrator, storage=MockStorage(dict(ROWS)))
    prepared, out = await op(ops, "list_files", {"filesystem": "manifold-data",
                                                 "folder": "datasets/support"})
    assert prepared.approval_class is None and out.ok is True
    assert [e["name"] for e in json.loads(out.text)["entries"]] == ["eval.jsonl", "rows.jsonl"]
    _, out = await op(ops, "list_files", {"filesystem": "other"})
    assert out.ok is False and "There are: manifold-data" in out.text


async def test_what_lambda_says_reaches_the_model(ops):           # noqa: F811
    class Refused(MockStorage):
        def list_files(self, prefix="", limit=None):
            raise StorageError("keys", "Lambda did not accept the S3 keys")
    ops.orchestrator.stored_files = looks(ops.orchestrator, storage=Refused())
    _, out = await op(ops, "list_files", {"filesystem": "manifold-data"})
    assert out.ok is False and "Lambda did not accept the S3 keys" in out.text


def test_the_app_hands_it_to_both(tmp_path):
    from fastapi.testclient import TestClient

    from app.main import create_app
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        files = app.state.orchestrator.stored_files
        names = [f["name"] for f in client.get("/filesystems").json()["filesystems"]]
        seen = client.portal.call(files.list, names[0], "")
        assert seen["filesystem"] == names[0] and seen["entries"]
