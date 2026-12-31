"""Phase 579: a rollback or a merge that Manifold's end cut in half is told.

The state before it was saved in git before the first file changed, but
written into the database only when all was over. Whoever quit the app in
between had a folder half as before, a session that knew nothing about it,
and no checkpoint to undo it with.
"""

import asyncio
import json

import pytest

from app.harness import checkpoints as ck
from app.harness import worktree as worktrees
from app.harness.runtime import HarnessError
from app.notifications import NotificationCenter
from app.preferences import PreferenceStore
from tests.harness_support import Reply, ScriptedModel, build_runtime, call, wait_run_end
from tests.test_swarm_private_copies import WHO, Place, _place

ADMIN = {"principal": "owner", "role": "admin"}


@pytest.fixture
async def cut(tmp_path, monkeypatch):
    """place(model) -> a folder with a session; its rollbacks and merges
    write one file and then hang, until the test is over."""
    over, places = asyncio.Event(), []
    reached = asyncio.Event()

    async def half(adapter, target, progress):
        (places[0].repo / "half.txt").write_text("written before the end\n")
        reached.set()
        await over.wait()
        return ck._result_of(progress, incomplete=False)
    monkeypatch.setattr(ck, "apply_tree", half)
    monkeypatch.setattr(worktrees, "apply_tree", half)

    async def make(model=None) -> tuple[Place, asyncio.Event]:
        places.append(await _place("local", tmp_path, monkeypatch, {"a.txt": "1\n"}, model=model))
        return places[0], reached
    yield make
    over.set()
    for place in places:
        await place.runtime.stop()
        place.runtime.db.close()


def started_again(place, tmp_path):
    """The next backend: it finds only what is in the database's file."""
    runtime = build_runtime(tmp_path, ScriptedModel([]))
    runtime._notifier = NotificationCenter(
        runtime.db, PreferenceStore(runtime.db), sender=lambda *_: None)
    assert runtime.db is not place.runtime.db
    runtime.recover_after_restart()
    return runtime


def notes(place, sid) -> list[str]:
    return [row["content"] for row in place.runtime.db._execute(
        "SELECT content FROM harness_inbox WHERE session_id = ? AND kind = 'note'", (sid,))]


def bell(place) -> list[dict]:
    return [n for n in place.runtime.db.list_notifications() if n["kind"] == "undo_cut_short"]


async def saved_state(place, sid) -> dict:
    rows = place.runtime.db.list_harness_checkpoints(sid)
    return next(row for row in rows if row["under_way"])


async def test_an_undo_from_the_page(cut, tmp_path, monkeypatch):
    place, reached = await cut(ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "b.txt", "content": "new\n"})]),
        Reply(content="done")]))
    await place.runtime.send_message(place.parent, "go", **ADMIN)
    await wait_run_end(place.runtime, place.parent)
    (first,) = place.runtime.db.list_harness_checkpoints(place.parent)
    task = asyncio.create_task(place.runtime.rollback(place.parent, first["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 60)
    saved = await saved_state(place, place.parent)
    # Its own backend goes on with it: nothing to tell.
    place.runtime.recover_after_restart()
    assert notes(place, place.parent) == []

    after = started_again(place, tmp_path)
    (note,) = notes(place, place.parent)
    assert "Manifold ended while the workspace was being rolled back" in note
    assert "by owner" in note
    assert f"go back to {first['id']} again" in note and saved["id"] in note
    event = place.runtime.db.harness_events_by_kind(place.parent, ("rollback",))[-1]["data"]
    assert event["incomplete"] and event["safety_checkpoint_id"] == saved["id"]
    audit = [json.loads(row["detail"]) for row in place.runtime.db.list_audit(limit=50)
             if row["action"] == "harness_rollback"]
    assert audit[0]["reason"] == "interrupted_by_restart" and not audit[0]["ok"]
    # The person hears it too, from the bell, which every role reads: no folder.
    (rung,) = bell(place)
    assert rung["ref"] == place.parent and first["id"] in rung["body"]
    assert str(tmp_path) not in rung["body"] and "b.txt" not in rung["body"]
    after.recover_after_restart()                       # said once
    assert len(notes(place, place.parent)) == 1 == len(bell(place))
    view = after.get(place.parent, role="admin")
    assert "under_way" not in view["checkpoints"][-1]
    # The next plain undo goes to the same place again.
    assert ck.one_step_back(place.runtime.db.list_harness_checkpoints(place.parent)
                            )["id"] == first["id"]
    monkeypatch.undo()
    result = await after.rollback(place.parent, saved["id"], **ADMIN)
    assert result["ok"] and (place.repo / "b.txt").read_text() == "new\n"
    assert not (place.repo / "half.txt").exists()
    await after.stop()
    after.db.close()
    task.cancel()


async def test_an_undo_by_the_agent_itself(cut, tmp_path):
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "b.txt", "content": "new\n"})]),
        Reply(content="done")])
    place, reached = await cut(model)
    await place.runtime.send_message(place.parent, "go", **ADMIN)
    await wait_run_end(place.runtime, place.parent)
    (first,) = place.runtime.db.list_harness_checkpoints(place.parent)
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": first["id"]})]))
    model.push(Reply(content="done"))
    await place.runtime.send_message(place.parent, "undo it", **ADMIN)
    await asyncio.wait_for(reached.wait(), 60)
    saved = await saved_state(place, place.parent)
    assert saved["under_way"] == {
        "to": first["id"], "by": f"the agent of session {place.parent}"}
    started_again(place, tmp_path).db.close()
    (note,) = notes(place, place.parent)
    assert f"by the agent of session {place.parent}" in note and saved["id"] in note


async def test_a_merge_of_a_helpers_work(cut, tmp_path):
    place, reached = await cut()
    sid, copy = await place.helper()
    (copy / "b.txt").write_text("new\n")
    task = asyncio.create_task(place.swarm.integrate_subagent_diff(sid, **WHO))
    await asyncio.wait_for(reached.wait(), 60)
    saved = await saved_state(place, place.parent)
    assert saved["kind"] == "pre_integrate"
    started_again(place, tmp_path).db.close()
    (note,) = notes(place, place.parent)
    assert f"the work of helper {sid} was being merged" in note and "merge it again" in note
    (rung,) = bell(place)
    assert sid in rung["body"] and "Merge it again" in rung["body"]
    task.cancel()


async def test_a_rollback_that_ends_leaves_one_checkpoint_and_no_trace(tmp_path, monkeypatch):
    place = await _place("local", tmp_path, monkeypatch, {"a.txt": "1\n"}, model=ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "b.txt", "content": "new\n"})]),
        Reply(content="done")]))
    db = place.runtime.db
    try:
        await place.runtime.send_message(place.parent, "go", **ADMIN)
        await wait_run_end(place.runtime, place.parent)
        (first,) = db.list_harness_checkpoints(place.parent)
        done = await place.runtime.rollback(place.parent, first["id"], **ADMIN)
        rows = db.list_harness_checkpoints(place.parent)
        assert [row["kind"] for row in rows] == ["auto", "pre_rollback"]
        assert rows[1]["id"] == done["safety_checkpoint_id"]
        assert rows[1]["under_way"] is None and rows[1]["rolled_back_to"] == first["id"]
        assert db.harness_checkpoints_under_way() == []

        # What cannot be recorded is not begun.
        (place.repo / "b.txt").write_text("again\n")

        def full(row):
            raise RuntimeError("database or disk is full")
        monkeypatch.setattr(db, "add_harness_checkpoint", full)
        with pytest.raises(HarnessError, match="no file was changed.*disk is full"):
            await place.runtime.rollback(place.parent, first["id"], **ADMIN)
        assert (place.repo / "b.txt").read_text() == "again\n"
    finally:
        await place.runtime.stop()
        db.close()
