"""What a termination saves from the scratch disk (Phase 152).

Three ways to lose files, all found in the code: single instances shared one
backup folder, so the next rescue overwrote the last one's files of the same
name; a disk with only logs, scripts or JSON counted as empty; and a copy that
timed out ended the termination with an error, again and again.
"""

import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from app import data_safety
from app.connections import CommandTimeout
from tests.conftest import set_data_safety
from tests.test_always_looked import answer, copy, look
from tests.test_safety_hook import launch_and_wait, own_folder, wait_connected

LOGS = answer(others=(3, 5_000_000))


@pytest.fixture
def box(client, mock_client, monkeypatch):
    """A connected instance. `says` is what it answers when asked for its
    files; `copy` is what its rsync does."""
    return _box(client, mock_client, monkeypatch)


def _box(client, mock_client, monkeypatch, says=LOGS):
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    conn = client.app.state.orchestrator.connections[iid]
    run = conn.run
    this = SimpleNamespace(
        id=iid, says=says, copy=lambda: (0, "", ""), copies=[],
        end=lambda **params: client.delete(f"/instances/{iid}", params=params),
        status=lambda: mock_client.instances[iid].status,
        rows=lambda action: [r["detail"] for r in client.get("/audit").json()["entries"]
                             if r["action"] == action])

    async def run_there(command, **options):
        if command == data_safety.look_for_files_command():
            return 0, this.says, ""
        if "rsync" in command:
            this.copies.append(command)
            return this.copy()
        return await run(command, **options)

    monkeypatch.setattr(conn, "run", run_there)
    return this


def copies_to(place: str, command: str, *, everything: bool) -> bool:
    return command.endswith(f" && mkdir -p {place} && "
                            + data_safety.copy_command(place, everything=everything))


def without_a_disk(client, box):
    client.app.state.orchestrator.db._execute(
        "UPDATE launches SET filesystem = NULL WHERE lambda_instance_id = ?", (box.id,))


# -- a folder of its own ---------------------------------------------------------


def test_two_instances_do_not_overwrite_each_others_files(client, mock_client, monkeypatch):
    places = []
    for _ in range(2):
        box = _box(client, mock_client, monkeypatch, says=answer("outputs/model.pt"))
        places.append(box.end().json()["rescue"]["synced_to"])
        assert copies_to(places[-1], box.copies[0], everything=True)
    assert places[0] != places[1] and all(map(own_folder, places))


# -- logs and scripts ------------------------------------------------------------


def test_other_files_are_saved_too(box):
    rescue = box.end().json()["rescue"]
    assert rescue["files_found"] == 0
    assert rescue["other_files"] == {"count": 3, "size_bytes": 5_000_000,
                                     "newest": []}      # an older answer names none
    assert own_folder(rescue["synced_to"]) and box.status() == "terminated"
    assert copies_to(rescue["synced_to"], box.copies[0], everything=False)
    assert "left behind" not in box.rows("data_rescue")[0]


def test_results_are_copied_with_everything_around_them(box):
    box.says = answer("outputs/model.pt", others=(3, 5_000_000))
    place = box.end().json()["rescue"]["synced_to"]
    assert copies_to(place, box.copies[0], everything=True)


def test_a_model_cache_that_stays_behind_is_said(client, box):
    """Logs are copied, a declared cache beside them is not."""
    client.app.state.orchestrator.declared_cache_dirs = lambda iid: ["/workspace/ephemeral/cache/hf"]
    box.says = answer("cache/hf/model.safetensors", others=(1, 10))
    rescue = box.end().json()["rescue"]
    assert own_folder(rescue["synced_to"])
    assert copies_to(rescue["synced_to"], box.copies[0], everything=False)
    assert [f["path"] for f in rescue["cache_not_saved"]] == ["cache/hf/model.safetensors"]
    assert "1 model-cache file(s) left behind" in box.rows("data_rescue")[0]


def test_an_empty_disk_is_not_copied(box):
    box.says = answer()
    rescue = box.end().json()["rescue"]
    assert rescue["attempted"] is False and rescue["synced_to"] is None and box.copies == []


def test_other_files_stop_nothing_and_are_counted(client, box):
    """No filesystem: they go with the instance, and the record says so."""
    without_a_disk(client, box)
    rescue = box.end().json()["rescue"]
    assert rescue["unsaved"] == [] and rescue["synced_to"] is None
    assert box.status() == "terminated"
    assert ("3 other file(s) (logs, scripts and the like), 4.8 MB, left behind: "
            f"{box.id} has no filesystem") in box.rows("data_rescue")[0]


def test_other_files_are_not_downloaded_here(client, box):
    set_data_safety(client, to_filesystem=False, to_local=True)
    rescue = box.end().json()["rescue"]
    assert rescue["downloaded"] == [] and rescue["local_dir"] is None and box.copies == []
    assert "left behind" in box.rows("data_rescue")[0]


# -- a copy that does not finish ---------------------------------------------------


def broken(error):
    def copy():
        raise error
    return copy


@pytest.mark.parametrize("error", [CommandTimeout("command timed out after 600s"),
                                   ConnectionError("the connection went down")])
def test_a_copy_that_breaks_off_leaves_the_files_unsaved(box, error):
    """It was a 500 on every try, and the idle sweep never got further."""
    box.says, box.copy = answer("outputs/model.pt"), broken(error)
    refused = box.end()
    assert refused.status_code == 409 and box.status() == "active"
    assert [f["path"] for f in refused.json()["unpersisted_files"]] == ["outputs/model.pt"]
    assert str(error) in refused.json()["rescue"]["sync_error"]


def test_logs_alone_do_not_keep_it_running_when_the_copy_breaks_off(box):
    box.copy = broken(CommandTimeout("command timed out after 600s"))
    assert box.end().status_code == 200 and box.status() == "terminated"
    assert "left behind: the copy did not finish" in box.rows("data_rescue")[0]


def test_asked_for_by_hand_it_says_so(client, box):
    box.copy = broken(CommandTimeout("command timed out after 600s"))
    said = client.post(f"/instances/{box.id}/sync")
    assert said.status_code == 504 and "did not finish" in said.json()["detail"]


# -- the look and the copy, run for real -----------------------------------------------


@pytest.fixture
def disk(tmp_path):
    root = tmp_path / "scratch"
    for path in ("run/train.log", "run/config.json", "train.py", "out/model.pth",
                 "cache/hf/blobs/abc", ".cache/pip/x", ".git/HEAD", "run/.state",
                 "app/node_modules/x/index.js", "venv/pyvenv.cfg",
                 "venv/lib/python3/site-packages/numpy/data.npy", "venv/bin/python",
                 "venv/out/kept.npz", "conda/conda-meta/history", "conda/lib/x.pkl"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("12345")
    return root


def test_results_and_other_files_are_told_apart(disk):
    found, unread = look(disk)
    # A project that is a virtual environment itself keeps its results.
    assert sorted(f["path"] for f in found["files"]) == ["out/model.pth", "venv/out/kept.npz"]
    # train.log, config.json, train.py and pyvenv.cfg
    assert found["others"].pop("newest")[0] in ("train.py", "run/train.log",
                                                "run/config.json", "venv/pyvenv.cfg")
    assert found["others"] == {"count": 4, "size_bytes": 20} and unread == []


@pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")
def test_the_copy_leaves_out_packages_and_caches(disk, tmp_path):
    there = tmp_path / "there"
    copy(disk, there, tmp_path / "tools", everything=False)
    copied = {str(p.relative_to(there)) for p in there.rglob("*") if p.is_file()}
    assert {"run/train.log", "run/config.json", "train.py", "venv/out/kept.npz",
            ".git/HEAD"} <= copied
    assert not [p for p in copied if "site-packages" in p or "node_modules" in p
                or p.startswith("cache/")]


def test_the_answer_is_checked():
    whole = json.loads(LOGS)
    for key in whole:
        with pytest.raises(ValueError):
            data_safety.what_was_found(json.dumps({k: v for k, v in whole.items() if k != key}))
