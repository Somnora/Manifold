"""Phase 119, review round 2: regression tests for the runtime findings.

Each test pins one finding of the second review (its id is in the test's
name) so the bug cannot come back:

- conf1: a run deferred by a rollback is visible (status_reason
  waiting_for_rollback, `deferred: true`), can be interrupted, and is
  never left hidden by a shutdown or a crash.
- conf2 / conf13: a rollback's report says exactly how far it got: "not
  rolled back" when it stopped before changing a file, never "no file was
  changed" when a write may have destroyed one.
- conf3: an unreadable mcp_servers.json is reported as unreadable, not as
  a server that was removed.
- conf11: one oversized tool-call argument does not wedge the session.
- conf12: deeply nested JSON arguments are an argument error, not a failed
  run.
- conf15: an interrupt, a cancel or a shutdown during a rollback never cuts
  it in half: the safety checkpoint is recorded, the sharers are told and
  the report lists what changed.
- conf16: the tool_result event carries a 200-character summary; the full
  output stays in the session's tool turn (the contract the docs state).
- conf18: the "nothing to roll back to" reason does not call build or test
  commands untracked.
- cont1: a parallel group runs at most MAX_PARALLEL_TOOL_CALLS calls at once,
  and its results keep call order.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no SSH.
"""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat

import pytest

from app.harness import HarnessError
from app.harness import checkpoints as ck
from app.harness import runtime as runtime_module
from app.harness.mcp_client import load_mcp_config
from app.harness.workspace import LocalWorkspaceAdapter, WorkspaceUnavailable
from tests.harness_support import (
    EventLog,
    Reply,
    ScriptedModel,
    call,
    wait_run_end,
    wait_until,
)
# Fixtures and helpers shared with the round-1 tests (pytest registers the
# imported fixtures for this module too).
from tests.test_harness_r1_runtime import (  # noqa: F401 - fixtures
    ADMIN,
    APP_PY,
    audits,
    held_rollback,
    local,
    mcp_manager,
    repo,
    runtimes,
    start,
    tool_turns,
)

WAITING = "waiting_for_rollback"


def assistant_turns(runtime, sid: str) -> list[dict]:
    return [t for t in runtime.db.list_harness_turns(sid) if t["role"] == "assistant"]


async def _edited(runtime, repo) -> tuple[str, dict]:
    """A local session whose model edited app.py once (one checkpoint)."""
    sid = await start(runtime, "edit app.py", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(sid)
    return sid, checkpoint


def _edit_app() -> list[Reply]:
    return [Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                                 "new_text": "a - b"})]),
            Reply(content="edited")]


# == conf1: a run deferred by a rollback is visible ========================================


async def test_conf1_a_run_deferred_by_a_rollback_is_visible_and_starts_afterwards(
        tmp_path, repo, runtimes, held_rollback):
    reached, release = held_rollback
    model = ScriptedModel([*_edit_app(), Reply(content="answer one"),
                           Reply(content="answer two")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    editor, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]

    rolling = asyncio.create_task(runtime.rollback(editor, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 10)

    sent = await runtime.send_message(sharer, "hello", **ADMIN)
    assert sent["started"] is False and sent["deferred"] is True
    view = runtime.get(sharer, role="admin")
    assert (view["status"], view["status_reason"]) == ("idle", WAITING)
    assert {"status": "idle", "reason": WAITING} in log.of("session_status", sharer)
    listed = {row["id"]: row for row in runtime.list_sessions(role="admin")}
    assert listed[sharer]["status_reason"] == WAITING

    created = await runtime.create_session({"model": "m", "message": "hi", **local(repo)},
                                           **ADMIN)
    assert (created["status"], created["status_reason"]) == ("idle", WAITING)

    release.set()
    await asyncio.wait_for(rolling, 30)
    for sid in (sharer, created["id"]):
        await wait_until(lambda sid=sid: runtime.db.get_harness_session(sid)["status"]
                         == "completed")
        row = runtime.db.get_harness_session(sid)
        assert row["status_reason"] is None


async def test_conf1_an_interrupt_drops_a_deferred_run(tmp_path, repo, runtimes,
                                                       held_rollback):
    reached, release = held_rollback
    model = ScriptedModel([*_edit_app(), Reply(content="answered after resume")])
    runtime = runtimes(tmp_path, model)
    editor, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    rolling = asyncio.create_task(runtime.rollback(editor, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 10)
    assert (await runtime.send_message(sharer, "hello", **ADMIN))["deferred"] is True

    stopped = await runtime.interrupt(sharer, **ADMIN)
    assert (stopped["status"], stopped["reason"]) == ("paused", "interrupted_by_user")

    release.set()
    await asyncio.wait_for(rolling, 30)
    await asyncio.sleep(0.1)
    row = runtime.db.get_harness_session(sharer)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_user")
    assert not runtime.is_running(sharer)
    # The message is kept, next to the rollback's note to the sharers.
    assert runtime.db.pending_harness_inbox(sharer) == 2
    await runtime.resume(sharer, **ADMIN)
    assert (await wait_run_end(runtime, sharer))["status"] == "completed"


async def test_conf1_a_shutdown_during_the_rollback_leaves_the_message_visible(
        tmp_path, repo, runtimes, held_rollback):
    reached, release = held_rollback
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()))
    editor, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    rolling = asyncio.create_task(runtime.rollback(editor, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 10)
    assert (await runtime.send_message(sharer, "hello", **ADMIN))["deferred"] is True

    stopping = asyncio.create_task(runtime.stop())
    await asyncio.sleep(0.05)
    release.set()
    await asyncio.wait_for(stopping, 30)
    await asyncio.wait_for(rolling, 30)
    row = runtime.db.get_harness_session(sharer)
    # Not "idle, nothing asked": paused by the restart, its message waiting.
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_restart")
    kinds = [r["kind"] for r in runtime.db.take_harness_inbox(sharer)]
    assert sorted(kinds) == ["note", "user"]          # the message and the rollback note


async def test_conf1_restart_recovery_settles_a_stale_deferred_reason(tmp_path, runtimes):
    """A crash while a run waited for a rollback leaves the reason on the
    row, with nothing left to start the run: recovery says what happened."""
    runtime = runtimes(tmp_path, ScriptedModel())
    sid = (await runtime.create_session({"model": "m"}, **ADMIN))["id"]
    runtime.db.add_harness_inbox(sid, "hello", kind="user", created_by="root-admin")
    runtime.db.set_harness_status(sid, "completed", WAITING)
    assert runtime.recover_after_restart() == [sid]
    row = runtime.db.get_harness_session(sid)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_restart")


# == conf2: a rollback that stopped before changing anything ===============================


class DropAtLsTree(LocalWorkspaceAdapter):
    """The link drops on the rollback's first ls-tree: after the safety
    checkpoint, before any file is written."""

    armed = False

    async def git(self, args, **kw):
        if DropAtLsTree.armed and "--full-tree" in args:
            raise WorkspaceUnavailable("instance i-x is not connected")
        return await super().git(args, **kw)


@pytest.fixture
def drop_at_ls_tree():
    DropAtLsTree.armed = False
    yield DropAtLsTree
    DropAtLsTree.armed = False


def _drop_factory(session: dict):
    return DropAtLsTree(session["workspace_root"])


def _not_partly(note: str) -> None:
    assert "partly" not in note.lower()
    assert "NOT rolled back" in note
    assert "stopped before changing any file" in note


async def test_conf2_a_route_rollback_that_stopped_before_writing_says_so(
        tmp_path, repo, runtimes, drop_at_ls_tree):
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()), adapter_factory=_drop_factory)
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    drop_at_ls_tree.armed = True

    result = await runtime.rollback(sid, checkpoint["id"], **ADMIN)
    assert result["incomplete"] is True and result["ok"] is False
    assert result["performed"] is False
    assert result["restored_files"] == [] and result["removed_files"] == []
    assert (repo / "app.py").read_text() != APP_PY        # nothing was put back
    _not_partly(runtime.db.take_harness_inbox(sharer)[0]["content"])
    (row,) = audits(runtime, "harness_rollback")
    assert row["performed"] is False


async def test_conf2_a_fork_rollback_that_stopped_before_writing_is_not_performed(
        tmp_path, repo, runtimes, drop_at_ls_tree):
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()), adapter_factory=_drop_factory)
    sid, _checkpoint = await _edited(runtime, repo)
    drop_at_ls_tree.armed = True
    result = await runtime.fork(sid, 0, rollback=True, **ADMIN)
    assert result["rollback"]["performed"] is False
    assert result["rollback"]["incomplete"] is True
    (row,) = audits(runtime, "harness_session_fork")
    assert row["rollback_performed"] is False


async def test_conf2_the_tool_path_note_and_headline_say_nothing_changed(
        tmp_path, repo, runtimes, drop_at_ls_tree):
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model, adapter_factory=_drop_factory)
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    model.push(lambda payload: (setattr(drop_at_ls_tree, "armed", True) or Reply(
        tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})])),
        Reply(content="it did not work"))
    await runtime.send_message(sid, "undo", **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    text = tool_turns(runtime, sid)[-1]["content"]
    assert text.startswith(f"Did not roll back to checkpoint {checkpoint['id']}")
    assert "stopped before changing any file" in text
    _not_partly(runtime.db.take_harness_inbox(sharer)[0]["content"])


# == conf3: an unreadable mcp_servers.json ==================================================


async def test_conf3_an_unreadable_mcp_config_is_not_reported_as_a_removed_server(
        tmp_path, runtimes):
    manager, _ = mcp_manager({"fake": {"command": "fake-mcp", "auto_approve": ["read_thing"]}})
    runtime = runtimes(tmp_path, ScriptedModel([Reply(content="hi")]), mcp=manager)
    try:
        sid = await start(runtime, "hello", mcp_servers=["fake"])
        assert (await wait_run_end(runtime, sid))["status"] == "completed"
        # The admin saves the file with a trailing comma: "fake" is still in it.
        broken = '{"mcpServers": {"fake": {"command": "fake-mcp"}, }}'
        manager._loader = lambda: load_mcp_config(broken, {})

        with pytest.raises(HarnessError) as refused:
            await runtime.send_message(sid, "again", **ADMIN)
        assert refused.value.status == 409
        assert "no longer configured" not in refused.value.message
        assert "MCP servers config cannot be read" in refused.value.message
        assert "invalid JSON" in refused.value.message
        row = audits(runtime, "harness_access_refused")[-1]
        assert "cannot be read" in row["reason"]

        with pytest.raises(HarnessError) as at_create:
            await runtime.create_session({"model": "m", "mcp_servers": ["fake"]}, **ADMIN)
        assert at_create.value.status == 409
        assert "unknown MCP server" not in at_create.value.message
        assert "cannot be read" in at_create.value.message
    finally:
        await manager.close()


# == conf11: an oversized tool-call argument ================================================


async def test_conf11_an_oversized_argument_does_not_wedge_the_session(
        tmp_path, repo, runtimes):
    big = "".join(f"line {i} " + "z" * 60 + "\n" for i in range(4000))     # ~280 KB
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "big.txt", "content": big},
                               id="w1")]),
        Reply(content="wrote it"),
        Reply(content="still here"),
    ])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "write a big file", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("completed", None)
    # The tool got the whole value.
    assert (repo / "big.txt").read_text() == big
    (started,) = [e for e in log.of("tool_started", sid) if not e.get("process_started")]
    assert started["arguments"]["content"] == big
    # The stored turn replays a short copy that says so; the row keeps the original.
    first = assistant_turns(runtime, sid)[0]
    (stored,) = first["tool_calls"]
    assert len(stored["arguments"]) < runtime.hs.spill_threshold_bytes
    replayed = json.loads(stored["arguments"])
    assert replayed["path"] == "big.txt"
    assert "cut by Manifold" in replayed["content"]
    assert json.loads(first["meta"]["original_arguments"]["w1"])["content"] == big
    # Every later request renders that turn the same way (prefix cache).
    await runtime.send_message(sid, "anything else?", **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    second, third = model.payloads[1], model.payloads[2]
    sent = [m for m in second["messages"] if m["role"] == "assistant"][0]
    assert sent["tool_calls"][0]["function"]["arguments"] == stored["arguments"]
    assert [m for m in third["messages"] if m["role"] == "assistant"][0] == sent


async def test_conf11_an_oversized_invalid_argument_is_replayed_as_a_note(
        tmp_path, repo, runtimes):
    junk = "{" + "x" * 300_000
    model = ScriptedModel([Reply(tool_calls=[call("write_file", junk, id="w1")]),
                           Reply(content="sorry")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (stored,) = assistant_turns(runtime, sid)[0]["tool_calls"]
    note = json.loads(stored["arguments"])
    assert "300001 characters" in json.dumps(note)
    assert tool_turns(runtime, sid)[0]["content"].startswith("Error:")


# == conf12: deeply nested JSON arguments ===================================================


async def test_conf12_deeply_nested_arguments_are_an_argument_error_not_a_failed_run(
        tmp_path, repo, runtimes):
    nested = '{"path": ' + "[" * 5000 + "]" * 5000 + "}"
    model = ScriptedModel([
        Reply(tool_calls=[call("read_file", nested, id="deep"),
                          call("read_file", {"path": "a.txt"}, id="fine")]),
        Reply(content="after"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "read", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    deep, fine = tool_turns(runtime, sid)
    assert deep["content"].startswith("Error:") and deep["meta"]["ok"] is False
    assert fine["content"].endswith("alpha") or "alpha" in fine["content"]
    assert len(model.payloads) == 2


# == conf13: a write that fails after the replace-unlink ====================================


async def test_conf13_a_failed_replace_write_is_never_reported_as_no_change(
        tmp_path, repo, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()))
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    real_write = os.write

    def failing(fd, data):
        if stat.S_ISREG(os.fstat(fd).st_mode) and bytes(data) == APP_PY.encode():
            real_write(fd, bytes(data)[:5])
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(fd, data)

    os.write = failing
    try:
        result = await runtime.rollback(sid, checkpoint["id"], **ADMIN)
    finally:
        os.write = real_write
    assert (repo / "app.py").read_bytes() == b"def a"          # destroyed, not unchanged
    assert result["ok"] is False and result["performed"] is True
    assert result["uncertain_files"] == ["app.py"]
    note = runtime.db.take_harness_inbox(sharer)[0]["content"]
    assert "no file was changed" not in note
    assert "app.py" in note and "may have" in note


async def test_conf13_the_tool_headline_never_says_no_file_was_changed(
        tmp_path, repo, runtimes):
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, checkpoint = await _edited(runtime, repo)
    real_write = os.write

    def failing(fd, data):
        if stat.S_ISREG(os.fstat(fd).st_mode) and bytes(data) == APP_PY.encode():
            real_write(fd, bytes(data)[:5])
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(fd, data)

    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="hmm"))
    os.write = failing
    try:
        await runtime.send_message(sid, "undo", **ADMIN)
        assert (await wait_run_end(runtime, sid))["status"] == "completed"
    finally:
        os.write = real_write
    text = tool_turns(runtime, sid)[-1]["content"]
    assert "no file was changed" not in text
    assert "May have been changed (1): app.py" in text


async def test_conf13_checkpoint_level_uncertain_files(tmp_path, monkeypatch):
    from tests.harness_support import isolate_home, make_git_repo

    isolate_home(monkeypatch, tmp_path)
    repo_dir = make_git_repo(tmp_path / "r", {"app.py": APP_PY})
    adapter = LocalWorkspaceAdapter(repo_dir)
    saved = await ck.create_checkpoint(adapter, "hs_r2", 1, kind="auto")
    (repo_dir / "app.py").write_text("the agent's edit\n")
    real_write = os.write

    def failing(fd, data):
        if stat.S_ISREG(os.fstat(fd).st_mode) and bytes(data) == APP_PY.encode():
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", failing)
    result = await ck.rollback_to(adapter, saved["commit_sha"], "hs_r2", 2)
    monkeypatch.setattr(os, "write", real_write)
    assert result["uncertain_files"] == ["app.py"]
    assert ck.rollback_outcome(result) == "partial"
    assert result["writes_started"] is True
    (error,) = result["errors"]
    assert "safety checkpoint" in error["error"]


# == conf15: interruptions never cut a rollback in half ====================================


class GatedRemoval(LocalWorkspaceAdapter):
    """remove_entries waits for a gate: an interrupt can land mid-rollback,
    after a.txt was already restored."""

    entered: asyncio.Event | None = None
    gate: asyncio.Event | None = None

    async def remove_entries(self, rel_paths):
        if GatedRemoval.gate is not None:
            GatedRemoval.entered.set()
            await GatedRemoval.gate.wait()
        return await super().remove_entries(rel_paths)


@pytest.fixture
def gated_removal():
    GatedRemoval.entered, GatedRemoval.gate = asyncio.Event(), asyncio.Event()
    gate = GatedRemoval.gate
    yield GatedRemoval
    gate.set()                  # never leave a rollback waiting
    GatedRemoval.entered = GatedRemoval.gate = None


def _gated_factory(session: dict):
    return GatedRemoval(session["workspace_root"])


def _rollback_checks(runtime, repo, sid, sharer) -> None:
    """The rollback ran to its end and everything after it happened."""
    assert (repo / "app.py").read_text() == APP_PY
    assert not (repo / "new.txt").exists()
    kinds = [c["kind"] for c in runtime.db.list_harness_checkpoints(sid)]
    assert "pre_rollback" in kinds
    note = runtime.db.take_harness_inbox(sharer)[0]["content"]
    assert "rolled back" in note and "new.txt" in note


async def test_conf15_an_interrupt_during_git_rollback_lets_it_finish_and_reports_it(
        tmp_path, repo, runtimes, gated_removal):
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model, adapter_factory=_gated_factory)
    gate = gated_removal.gate
    gated_removal.gate = None              # not during the first edit
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    (repo / "new.txt").write_text("made after the checkpoint\n")
    gated_removal.gate = gate
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="never asked"))
    await runtime.send_message(sid, "undo", **ADMIN)
    await asyncio.wait_for(gated_removal.entered.wait(), 10)

    interrupting = asyncio.create_task(runtime.interrupt(sid, **ADMIN))
    await asyncio.sleep(0.05)
    gate.set()
    stopped = await asyncio.wait_for(interrupting, 30)
    assert (stopped["status"], stopped["reason"]) == ("paused", "interrupted_by_user")
    _rollback_checks(runtime, repo, sid, sharer)
    tool = tool_turns(runtime, sid)[-1]
    text = tool["content"]
    assert "Restored (1): app.py" in text and "Removed (1): new.txt" in text
    assert "interrupted" in text and "left to finish" in text
    assert tool["meta"]["ok"] is True
    rows = [r for r in audits(runtime, "harness_rollback") if r.get("tool") == "git_rollback"]
    assert rows[-1]["ok"] is True


async def test_conf15_a_shutdown_during_git_rollback_waits_for_it(
        tmp_path, repo, runtimes, gated_removal):
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model, adapter_factory=_gated_factory)
    gate = gated_removal.gate
    gated_removal.gate = None
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    (repo / "new.txt").write_text("made after the checkpoint\n")
    gated_removal.gate = gate
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="never asked"))
    await runtime.send_message(sid, "undo", **ADMIN)
    await asyncio.wait_for(gated_removal.entered.wait(), 10)
    stopping = asyncio.create_task(runtime.stop())
    await asyncio.sleep(0.05)
    gate.set()
    await asyncio.wait_for(stopping, 30)
    row = runtime.db.get_harness_session(sid)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_restart")
    _rollback_checks(runtime, repo, sid, sharer)


async def test_conf15_a_cancelled_rollback_route_still_records_and_tells(
        tmp_path, repo, runtimes, gated_removal):
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()), adapter_factory=_gated_factory)
    gate = gated_removal.gate
    gated_removal.gate = None
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    (repo / "new.txt").write_text("made after the checkpoint\n")
    gated_removal.gate = gate
    rolling = asyncio.create_task(runtime.rollback(sid, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(gated_removal.entered.wait(), 10)
    rolling.cancel()                       # the request is cancelled mid-rollback
    await asyncio.sleep(0.05)
    # While the rollback still writes, the workspace stays claimed.
    assert runtime._rollback_holder(runtime.db.get_harness_session(sid)) == sid
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await rolling
    await wait_until(lambda: runtime._rollback_holder(
        runtime.db.get_harness_session(sid)) is None)
    _rollback_checks(runtime, repo, sid, sharer)
    (row,) = audits(runtime, "harness_rollback")
    assert row["ok"] is True


async def test_conf15_a_tool_rollback_cut_by_the_event_loop_records_what_it_knows(
        tmp_path, repo, runtimes, monkeypatch):
    """The last resort: the rollback task itself is cancelled (only an event
    loop tearing down does that). The safety checkpoint is still recorded
    and the sharers told, from the progress made so far."""
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    original = ck._apply_rollback

    async def cut(adapter, target, safety, progress):
        progress.writes_started = True
        progress.restored.append("app.py")
        raise asyncio.CancelledError()

    monkeypatch.setattr(ck, "_apply_rollback", cut)
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="never asked"))
    await runtime.send_message(sid, "undo", **ADMIN)
    await wait_run_end(runtime, sid)
    monkeypatch.setattr(ck, "_apply_rollback", original)
    assert "pre_rollback" in [c["kind"] for c in runtime.db.list_harness_checkpoints(sid)]
    note = runtime.db.take_harness_inbox(sharer)[0]["content"]
    assert "app.py" in note and "no file was changed" not in note
    tool = tool_turns(runtime, sid)[-1]
    assert tool["meta"]["ok"] is None                   # unknown, never "failed"
    assert "Restored (1): app.py" in tool["content"]


# == conf16: the tool_result event's summary =================================================


async def test_conf16_full_tool_output_stays_in_the_turns_after_the_deltas_are_pruned(
        tmp_path, repo, runtimes):
    """The contract the corrected docs state: tool_result carries `summary`
    (the first 200 characters); the full output is the tool turn's content."""
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "ls -la"}, id="sh")]),
        Reply(content="listed"),
    ])
    for i in range(60):
        (repo / f"file-{i:03d}.txt").write_text("x\n")
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "list", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    feed = runtime.db.harness_events_after(sid, 0, limit=1000)
    assert not [e for e in feed if e["kind"] == "tool_output_delta"]
    (result,) = [e["data"] for e in feed if e["kind"] == "tool_result"]
    (tool,) = tool_turns(runtime, sid)
    assert len(tool["content"]) > 200
    assert result["summary"] == tool["content"][:200]
    assert "file-059.txt" in runtime.get(sid, role="admin")["turns"][-2]["content"]


# == conf18: the "nothing to roll back to" reason ===========================================


async def test_conf18_the_no_later_checkpoint_reason_does_not_call_build_commands_untracked(
        tmp_path, repo, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel([Reply(content="just talking")]))
    sid = await start(runtime, "hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    reason = (await runtime.fork(sid, 0, rollback=True, **ADMIN))["rollback"]["reason"]
    assert "build or test" not in reason
    assert "shell commands" in reason and "MCP tools" in reason


# == cont1: bounded concurrency in a parallel group =========================================


class CountingReads(LocalWorkspaceAdapter):
    """read_bytes that takes a moment and counts how many run at once."""

    now = 0
    peak = 0

    async def read_bytes(self, path, **kw):
        CountingReads.now += 1
        CountingReads.peak = max(CountingReads.peak, CountingReads.now)
        try:
            await asyncio.sleep(0.05)
            return await super().read_bytes(path, **kw)
        finally:
            CountingReads.now -= 1


async def test_cont1_a_parallel_group_is_bounded_and_keeps_call_order(
        tmp_path, repo, runtimes):
    CountingReads.now = CountingReads.peak = 0
    for i in range(20):
        (repo / f"f{i:02d}.txt").write_text(f"content {i}\n")
    calls = [call("read_file", {"path": f"f{i:02d}.txt"}, id=f"r{i:02d}") for i in range(20)]
    model = ScriptedModel([Reply(tool_calls=calls), Reply(content="read them")])
    runtime = runtimes(tmp_path, model,
                       adapter_factory=lambda s: CountingReads(s["workspace_root"]))
    sid = await start(runtime, "read all", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    limit = getattr(runtime_module, "MAX_PARALLEL_TOOL_CALLS", 8)
    assert 1 < CountingReads.peak <= limit
    tools = tool_turns(runtime, sid)
    assert [t["tool_call_id"] for t in tools] == [f"r{i:02d}" for i in range(20)]
    assert all(f"content {i}" in t["content"] for i, t in enumerate(tools))


# == same class, beyond the assigned findings ===============================================


def test_conf12_same_class_a_deeply_nested_sse_chunk_is_not_a_crash():
    """_raw_content parses every SSE chunk the model server sends; a deeply
    nested one used to raise RecursionError out of the stream loop. This
    pins _raw_content only: the same chunk then went to the middleware's
    feed_sse, which still failed the run until review round 3 (conf9; the
    run-level test is in test_harness_r3_runtime.py)."""
    chunk = "data: " + "[" * 5000 + "]" * 5000 + "\n\n"
    assert runtime_module._raw_content(chunk) == ""


async def test_conf15_same_class_a_cancelled_fork_rollback_is_audited_and_finishes(
        tmp_path, repo, runtimes, gated_removal):
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()), adapter_factory=_gated_factory)
    gate = gated_removal.gate
    gated_removal.gate = None
    sid, _checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    (repo / "new.txt").write_text("made after the checkpoint\n")
    gated_removal.gate = gate
    forking = asyncio.create_task(runtime.fork(sid, 0, rollback=True, **ADMIN))
    await asyncio.wait_for(gated_removal.entered.wait(), 10)
    forking.cancel()
    await asyncio.sleep(0.05)
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await forking
    (fork_row,) = audits(runtime, "harness_session_fork")
    assert fork_row["rollback"] is True and fork_row["rollback_performed"] is None
    (rollback_row,) = audits(runtime, "harness_rollback")
    assert rollback_row["ok"] is True and rollback_row["performed"] is True
    assert (repo / "app.py").read_text() == APP_PY and not (repo / "new.txt").exists()
    note = runtime.db.take_harness_inbox(sharer)[0]["content"]
    assert "new.txt" in note


async def test_conf15_same_class_a_route_rollback_cut_by_the_event_loop_records_it(
        tmp_path, repo, runtimes, monkeypatch):
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()))
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]

    async def cut(adapter, target, safety, progress):
        progress.writes_started = True
        progress.restored.append("app.py")
        raise asyncio.CancelledError()

    monkeypatch.setattr(ck, "_apply_rollback", cut)
    with pytest.raises(asyncio.CancelledError):
        await runtime.rollback(sid, checkpoint["id"], **ADMIN)
    assert "pre_rollback" in [c["kind"] for c in runtime.db.list_harness_checkpoints(sid)]
    (row,) = audits(runtime, "harness_rollback")
    assert row["incomplete"] is True and row["performed"] is True
    note = runtime.db.take_harness_inbox(sharer)[0]["content"]
    assert "partly rolled back" in note and "app.py" in note
    assert runtime._rollback_holder(runtime.db.get_harness_session(sid)) is None
