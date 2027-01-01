"""An export of run records into a training file says what it left out and why, writes no
empty file, and keeps the one that had the name before (Phase 659)."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.agent_capsules import compute_agent_capsule_sha256
from app.harness.distill_export import build_dataset_rows, nothing_exported
from tests.conftest import make_settings
from tests.test_agent_export_trains import answered, capsule, turn, wrote
from tests.test_safety_hook import wait_connected

NAME = "mine.jsonl"


def after_a_pass_before(**more) -> dict:
    record = {**capsule(turn("assistant", "Right."), **more), "metrics": {"baseline_passed": True}}
    del record["capsule_sha256"]
    return {**record, "capsule_sha256": compute_agent_capsule_sha256(record)}


def left_out(*capsules, fmt="openai_messages", **more) -> dict:
    _, _, stats = build_dataset_rows(list(capsules), fmt=fmt, **more)
    assert stats["skipped_capsules"] == sum(one["runs"] for one in stats["left_out"])
    return {one["why"]: one["runs"] for one in stats["left_out"]}


def test_why_a_run_is_not_in_it():
    good, bad = capsule(turn("assistant", "Right.")), capsule(turn("assistant", "No."), passed=False)
    unchecked = capsule(turn("assistant", "Right."), passed=None)
    assert left_out(good) == {}
    assert left_out(good, bad, unchecked, unchecked, after_a_pass_before()) == {
        "the check failed": 1, "no check ran": 2, "the check had passed before the work too": 1}
    assert left_out(bad, unchecked, only_verified_passing=False) == {}
    assert left_out(capsule()) == {"the model gave no answer": 1}


def test_a_run_without_its_counterpart_makes_no_pair():
    """It was not counted: no row, and nothing left out."""
    good, bad = capsule(turn("assistant", "Right.")), capsule(turn("assistant", "No."), passed=False)
    assert left_out(good, bad, fmt="dpo_pairs") == {}
    assert left_out(good, good, fmt="dpo_pairs") == {"no run with the same goal failed its check": 2}
    assert left_out(bad, fmt="dpo_pairs") == {"no run with the same goal passed its check": 1}
    assert left_out(good, capsule(wrote({"path": "a"}), answered(), passed=False), fmt="dpo_pairs") == {
        "it did not end with an answer": 1, "no run with the same goal failed its check": 1}


@pytest.mark.parametrize("fmt, only, more", [
    ("openai_messages", True, "only_verified_passing: false"),
    ("openai_messages", False, None), ("dpo_pairs", True, "A pair needs two runs")])
def test_the_refusal_says_what_would_give_rows(fmt, only, more):
    said = nothing_exported({"left_out": [{"why": "no check ran", "runs": 2},
                                          {"why": "the check failed", "runs": 1}]}, fmt, only)
    assert said.startswith("Nothing was exported, and no file was written. Left out: 2 because "
                           "no check ran, 1 because the check failed.")
    assert more in said if more else said.endswith("the check failed.")


@pytest.fixture
def app(tmp_path):
    app = main.create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env",
                          mock_seed_days=30)
    app.state.datasets_root = tmp_path / "data"
    with TestClient(app) as client:
        yield client


def record(client) -> str:
    """Of the demo's session. It ran no check."""
    made = client.post("/harness/sessions/seed-session/seal-capsule", json={})
    assert made.status_code == 201, made.text
    return made.json()["capsule"]["id"]


def export(client, run: str, **more):
    return client.post("/agent-capsules/export-dataset", json={
        "capsule_ids": [run], "dataset_name": NAME, **more})


def test_no_empty_file_takes_the_place_of_a_good_one(app, tmp_path):
    run, folder = record(app), tmp_path / "data" / "datasets"
    refused = export(app, run)
    assert refused.status_code == 422 and "1 because no check ran" in refused.json()["detail"]
    assert not folder.exists()

    first = export(app, run, only_verified_passing=False).json()
    assert first["stats"]["exported_rows"] == 1 and "earlier" not in first
    good = (folder / NAME).read_bytes()
    assert export(app, run).status_code == 422
    assert "earlier" not in export(app, run, only_verified_passing=False).json()    # the same rows
    assert [f.name for f in folder.iterdir()] == [NAME] and (folder / NAME).read_bytes() == good


def test_an_earlier_file_is_kept(app, tmp_path):
    run, folder = record(app), tmp_path / "data" / "datasets"
    folder.mkdir(parents=True)
    (folder / NAME).write_text("corrected by hand\n", encoding="utf-8")
    done = export(app, run, only_verified_passing=False).json()
    assert done["earlier"].startswith("mine-before-") and done["earlier"].endswith(".jsonl")
    assert (folder / done["earlier"]).read_text(encoding="utf-8") == "corrected by hand\n"
    assert "messages" in json.loads((folder / NAME).read_text(encoding="utf-8"))


def test_an_earlier_file_on_a_machine_is_kept(app):
    run = record(app)
    [machine] = app.get("/instances").json()["instances"]           # the demo's
    iid = machine["id"]
    wait_connected(app, iid)
    there = app.app.state.orchestrator.connections[iid]._conn.sftp_files
    where = dict(only_verified_passing=False, destination="remote", instance_id=iid)
    first = export(app, run, **where)
    assert first.status_code == 200 and "earlier" not in first.json(), first.text
    path = first.json()["path"]
    there[path] = b"corrected by hand\n"
    kept = export(app, run, **where).json()["earlier"]
    assert there[str(Path(path).with_name(kept))] == b"corrected by hand\n"
    assert there[path] != b"corrected by hand\n"


def test_its_folder_can_be_shown(app, tmp_path, monkeypatch):
    shown = []

    async def show(path):
        shown.append(path)

    monkeypatch.setattr("app.show_folder.show", show)
    monkeypatch.setattr(main, "from_this_machine", lambda scope: True)
    path = Path(export(app, record(app), only_verified_passing=False).json()["path"])
    assert app.post("/this-computer/show", json={"path": str(path.parent)}).status_code == 200
    assert shown == [path.parent]
    assert app.post("/this-computer/show", json={"path": str(tmp_path)}).status_code == 409
