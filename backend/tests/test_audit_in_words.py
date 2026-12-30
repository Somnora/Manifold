"""Phase 543: the audit trail can be searched, all of it, and says "job queued" by
"agent" for the task_enqueue by mcp in the log."""
import re
from pathlib import Path

import pytest

from app import audit_words
from tests.test_a_name_for_every_machine import launched


def found(client, text, **more):
    answer = client.get("/audit", params={"text": text, **more})
    assert answer.status_code == 200, answer.text
    return answer.json()


@pytest.fixture
def log(client):
    db = client.app.state.orchestrator.db
    machine = launched(client)
    db.record_audit("mcp", "run_command", f'{{"args": {{"instance_id": "{machine}"}}}}')
    db.record_audit("owner", "instance_command", f"{machine}: rm -r /tmp/100%_done")
    db.record_audit("owner", "task_enqueue", "0123456789ab (gpu-smoke)")
    return client, machine


def test_a_search_goes_through_everything_that_is_shown(log):
    client, machine = log
    actions = lambda text, **more: [e["action"] for e in found(client, text, **more)["entries"]]
    assert actions("rm -r") == actions("RM -R") == ["instance_command"]
    assert actions("job queued") == actions("task_enqueue") == ["task_enqueue"]
    assert actions("run command") == ["run_command"] == actions("agent")
    assert actions("agent", kind="system") == []
    # The log has the machine's id, and a person knows its name.
    assert {"run_command", "instance_command"} <= set(actions("a10-1"))
    client.post(f"/instances/{machine}/name", json={"name": "trainer"})
    assert "run_command" in actions("Trainer") and "run_command" not in actions("a10-1")
    # What LIKE takes for a placeholder is a character here.
    assert actions("100%_d") == ["instance_command"] and actions("r%m") == actions("r_n c") == []
    assert client.get("/audit", params={"text": "x" * 201}).status_code == 422


def test_an_entry_says_who_did_what_on_which_machine(log):
    client, _ = log
    told = {e["action"]: (e["who"], e["said"], e["machines"])
            for e in found(client, "")["entries"]}
    assert told["run_command"] == ("agent", "run command", ["a10-1"])
    assert told["instance_command"] == ("owner", "command on a machine", ["a10-1"])
    assert told["task_enqueue"] == ("owner", "job queued", [])


def test_a_machine_with_a_plain_word_for_an_id_is_not_seen_everywhere(client):
    db = client.app.state.orchestrator.db
    launch = db.create_launch(requested_type="t4", region="us-central1-a", filesystem="",
                              connection_mode="direct-ssh", hourly_rate_cents=54, name="training")
    db.update_launch(launch, lambda_instance_id="training")
    assert db.machines_in(["training done", "", "training"]) == [[], [], []]


def test_older_entries_are_offered_as_long_as_there_are_some(client):
    db = client.app.state.orchestrator.db
    for number in range(3):
        db.record_audit("owner", "file_upload", f"part {number}")
        db.record_audit("owner", "file_delete", f"part {number}")
    some = found(client, "file upload", limit=2)
    assert [e["detail"] for e in some["entries"]] == ["part 2", "part 1"] and some["older"]
    assert not found(client, "file upload", limit=3)["older"]
    assert found(client, "nobody did this") == {"entries": [], "older": False}


def test_the_words_are_for_actions_that_are_recorded():
    app = Path(audit_words.__file__).parent
    source = "".join(p.read_text(encoding="utf-8") for p in app.rglob("*.py")
                     if p.name != "audit_words.py")
    assert 'f"{kind}_termination"' in source
    assert [a for a in audit_words.ACTIONS if not re.search(rf'"{a}"', source)] == [
        "ceiling_termination", "idle_termination"]
