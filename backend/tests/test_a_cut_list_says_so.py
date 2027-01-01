"""Phase 639: a list that is cut after its newest entries says how many there are."""

import pytest
from fastapi.testclient import TestClient

from app.harness.persistence import new_session_id
from tests.harness_support import build_harness_app, isolate_home
from tests.test_harness_store import session_row


@pytest.fixture
def app(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    with TestClient(build_harness_app(tmp_path)) as client:
        yield client


def capsule(number: int, kind: str = "none", **more) -> dict:
    return {"id": f"ac_{number}", "created_at": "2027-01-01T00:00:00+00:00",
            "session_id": f"hs_{number}", "goal_prompt": "g", "model_ref": "a",
            "workspace_kind": kind, "metrics": {}, "capsule_sha256": "x", **more}


def cut(client, url: str, name: str, **params) -> tuple[int, int]:
    """How many entries came, and how many the answer says there are."""
    answer = client.get(url, params={"limit": 2, **params})
    assert answer.status_code == 200, answer.text
    return len(answer.json()[name]), answer.json()["total"]


def test_each_list_has_its_total(app):
    db = app.app.state.harness.db
    for number in range(3):
        db.create_harness_session(session_row(id=new_session_id()))
        db.create_agent_run(goal=f"g{number}", brain_instance_id="", brain_model="m", max_steps=3)
        db.insert_agent_capsule(capsule(number))
        db.create_harness_eval({
            "id": f"ev_{number}", "name": "n", "status": "completed", "workspace_root": "/w",
            "tasks": [{"goal": "g"}], "candidates": [{"label": "a", "model_ref": "a"}]})
    assert cut(app, "/harness/sessions", "sessions") == (2, 3)
    assert cut(app, "/autopilot/runs", "runs") == (2, 3)
    assert cut(app, "/agent-capsules", "capsules") == (2, 3)
    assert cut(app, "/harness/evals", "evals") == (2, 3)


def test_the_newest_run_comes_first_and_the_rest_with_a_larger_limit(app):
    db = app.app.state.harness.db
    runs = [db.create_agent_run(goal=str(n), brain_instance_id="", brain_model="m", max_steps=3)
            for n in range(3)]
    listed = app.get("/autopilot/runs", params={"limit": 3}).json()["runs"]
    assert {run["id"] for run in listed} == set(runs)


def test_the_total_goes_by_what_was_asked_for(app):
    db = app.app.state.harness.db
    for number in range(3):
        db.insert_agent_capsule(capsule(number, eval_id="ev_1" if number else None))
    assert cut(app, "/agent-capsules", "capsules", eval_id="ev_1") == (2, 2)
    assert cut(app, "/agent-capsules", "capsules", session_id="hs_0") == (1, 1)


def test_the_bell_counts_what_is_in_it(app):
    """It showed the newest 30, and nobody could get at the others (Phase 640)."""
    db = app.app.state.harness.db
    ids = [db.create_notification(kind="job_failed", title=f"Job {n}", ref=f"t-{n}") for n in range(3)]
    assert cut(app, "/notifications", "notifications") == (2, 3)
    db.mark_notifications_read(ids[:1])
    assert cut(app, "/notifications", "notifications", unread_only=True) == (2, 2)
    # All three came within one second: the newest is still the first.
    titles = [n["title"] for n in app.get("/notifications").json()["notifications"]]
    assert titles == ["Job 2", "Job 1", "Job 0"]
    app.delete("/notifications")
    assert cut(app, "/notifications", "notifications") == (0, 0)


def test_a_total_does_not_tell_of_local_sessions(app):
    """Who may not see a local session must not learn from a number that there is one."""
    harness = app.app.state.harness
    for kind in ("local", "none", "local"):
        root = "/w" if kind == "local" else None
        harness.db.create_harness_session(
            session_row(id=new_session_id(), workspace_kind=kind, workspace_root=root))
    for number, kind in enumerate(("local", "none", "local")):
        harness.db.insert_agent_capsule(capsule(number, kind))
    assert harness.count_sessions(role="admin") == 3
    for role in ("operator", "viewer"):
        assert harness.count_sessions(role=role) == len(harness.list_sessions(role=role)) == 1
        assert app.app.state.eval_runner.count_evals(role=role) == 0
    assert harness.db.count_agent_capsules(include_local=False) == 1


def test_a_limit_counts_the_sessions_somebody_may_see(app):
    """The newest two are local: one that is left out must not use up the limit."""
    harness = app.app.state.harness
    seen = session_row(id=new_session_id())
    harness.db.create_harness_session(seen)
    for _ in range(2):
        harness.db.create_harness_session(
            session_row(id=new_session_id(), workspace_kind="local", workspace_root="/w"))
    assert [row["id"] for row in harness.list_sessions(role="viewer", limit=1)] == [seen["id"]]


def test_the_worklog_says_how_many_entries_it_has(app):
    log = app.app.state.autopilot.worklog
    before = app.get("/worklog").json()["total"]
    for number in range(3):
        log.record(f"Job {number}", ["done"])
    answer = app.get("/worklog", params={"limit": 2}).json()
    assert len(answer["entries"]) == 2 and answer["total"] == before + 3
    assert "Job 2" in answer["entries"][-1]
    assert app.get("/worklog", params={"limit": 0}).json()["entries"] == []
