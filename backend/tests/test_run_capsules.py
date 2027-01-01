"""P1: immutable, replayable evidence for every new job."""

import json

from app.task_queue import SQLiteTaskQueue
from tests.conftest import wait_for_launch_status


def _enqueue(client):
    response = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"},
        "code_revision": "git:abc123",
        "input_artifacts": [{"path": "inbox/sample.wav", "sha256": "a" * 64}],
    })
    assert response.status_code == 202, response.text
    return response.json()["task"]


def test_submission_is_atomic_hashed_and_normalized(client):
    task = _enqueue(client)
    assert task["capsule_id"].startswith("cap_")

    response = client.get(f"/run-capsules/{task['capsule_id']}")
    assert response.status_code == 200
    capsule = response.json()["capsule"]
    assert capsule["task_id"] == task["id"]
    assert capsule["integrity_verified"] is True
    assert capsule["result"] is None
    # Operational task parameters retain the submitted shape for backwards
    # compatibility; the evidence carries the normalized defaults.
    assert capsule["snapshot"]["parameters"]["language"] == "auto"
    assert capsule["snapshot"]["code_revision"] == "git:abc123"
    assert capsule["snapshot"]["input_artifacts"][0]["sha256"] == "a" * 64
    template = capsule["snapshot"]["template"]
    assert len(template["rendered_sha256"]) == 64
    assert len(template["spec_sha256"]) == 64


def test_terminal_result_is_insert_once_and_survives_history_clear(client):
    task = _enqueue(client)
    queue = client.app.state.queue
    db = client.app.state.orchestrator.db
    queue.mark_running(task["id"], "adopted-instance")
    queue.append_log(task["id"], "model loaded")
    queue.append_log(task["id"], "transcribed 1 file")
    queue.mark_finished(task["id"], exit_code=0,
                        output_paths=["/lambda/nfs/data/transcripts"])

    before = db.get_run_capsule(task["capsule_id"])
    assert before["result"]["status"] == "succeeded"
    assert before["result"]["log_line_count"] == 2
    assert before["result"]["output_artifacts"][0]["checksum_status"] == "not_captured"
    assert before["result_integrity_verified"] is True

    # Mutating the operational row and trying to finalize again cannot edit
    # the already-recorded result.
    db.update_task(task["id"], error="later mutable noise")
    assert db.finalize_run_capsule(task["id"]) is False
    assert db.get_run_capsule(task["capsule_id"])["result_sha256"] == before["result_sha256"]

    cleared = client.delete("/tasks/finished")
    assert cleared.status_code == 200
    assert client.get(f"/tasks/{task['id']}").status_code == 404
    retained = client.get(f"/run-capsules/{task['capsule_id']}")
    assert retained.status_code == 200
    assert retained.json()["capsule"]["result"]["logs"][1]["line"] == "transcribed 1 file"


def test_the_record_names_the_machine_that_was_chosen(client):
    """The page showed its id (Phase 572)."""
    launch = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data"}).json()["launch"]["id"]
    box = wait_for_launch_status(client, launch)["lambda_instance_id"]
    assert client.post(f"/instances/{box}/name", json={"name": "the blue one"}).status_code == 200
    for target, named in ((box, "the blue one"), (None, None)):
        task = client.post("/tasks", json={
            "template": "gpu-smoke", "parameters": {}, "target_instance_id": target}).json()["task"]
        record = client.get(f"/run-capsules/{task['capsule_id']}").json()["capsule"]
        assert record["chosen_machine"] == named and record["integrity_verified"]


def test_dispatch_uses_frozen_template_after_live_template_removed(client):
    task = _enqueue(client)
    dispatcher = client.app.state.dispatcher
    live = dispatcher.templates.pop("whisper-batch")
    try:
        frozen = dispatcher._template_for_task(task)
        assert frozen is not None
        assert frozen.image == live.image
        assert frozen.command == live.command
    finally:
        dispatcher.templates["whisper-batch"] = live


def test_replay_links_parent_and_exports_both_formats(client):
    task = _enqueue(client)
    capsule_id = task["capsule_id"]
    replay = client.post(f"/run-capsules/{capsule_id}/replay")
    assert replay.status_code == 202, replay.text
    child = replay.json()["capsule"]
    assert child["parent_capsule_id"] == capsule_id
    assert child["snapshot"]["parameters"] == client.get(
        f"/run-capsules/{capsule_id}").json()["capsule"]["snapshot"]["parameters"]
    assert child["snapshot"]["dependency_graph"] == []

    exported_json = client.get(
        f"/run-capsules/{capsule_id}/export?format=json")
    assert exported_json.status_code == 200
    assert json.loads(exported_json.text)["id"] == capsule_id
    exported_md = client.get(
        f"/run-capsules/{capsule_id}/export?format=markdown")
    assert exported_md.status_code == 200
    assert f"# Run record {capsule_id}" in exported_md.text
    assert "## Settings" in exported_md.text


def test_legacy_tasks_remain_legacy(db):
    queue = SQLiteTaskQueue(db)
    task_id = queue.enqueue(template="old-task", parameters={})
    assert db.get_task(task_id)["capsule_id"] is None
    queue.mark_finished(task_id, exit_code=0, output_paths=[])
    assert db.get_run_capsule_for_task(task_id) is None


def test_a_cut_list_says_how_many_there_are(client):
    """The Jobs page asked for 100 and wrote "Run records (100)", however many there were."""
    for script in ("a.py", "b.py", "c.py"):
        assert client.post("/tasks", json={
            "template": "script-run", "parameters": {"script": script}}).status_code == 202
    answer = client.get("/run-capsules", params={"limit": 2}).json()
    assert len(answer["capsules"]) == 2 and answer["total"] == 3
