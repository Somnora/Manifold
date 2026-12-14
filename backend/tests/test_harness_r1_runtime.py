"""Phase 119, review round 1: regression tests for the runtime findings.

Each test pins one finding of the first review (its id is in the test's
docstring) so the bug cannot come back:

- conf6 / cont0: the owner's decisions hold for the LIFE of a session, not
  only at creation. An emptied or narrowed harness.local_roots, a stricter
  local_sandbox, or an MCP server closed to operators (or disabled) stops
  existing sessions: messages, resumes and forks are refused, and a run
  that is already going is paused before its next tool call touches the
  workspace or the server.
- conf7: removing a tool from auto_approve is obeyed at the next call, not
  the next run.
- conf9: an interrupt that lands before the run task's first step still
  settles the session.
- conf13 / conf17 / conf14 / conf19: rollback and fork(rollback) tell the
  truth when a rollback stops part way, fails, or has nothing to work from.
- conf20: approval cards the runtime expires get a harness_approval_expired
  audit row, like the ones the gate expires.
- conf22: a rollback and a run start on the same workspace exclude each
  other (deterministic: the rollback is held open at its safety checkpoint).
- conf23: streamed tool output (tool_output_delta) is capped per call.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no SSH.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json

import pytest

from app.harness import HarnessError
from app.harness import checkpoints as ck
from app.harness import runtime as runtime_module
from app.harness.workspace import LocalWorkspaceAdapter, WorkspaceUnavailable
from tests.harness_support import (
    EventLog,
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    wait_run_end,
    wait_until,
)

ADMIN = {"principal": "root-admin", "role": "admin"}
OPERATOR = {"principal": "op1", "role": "operator"}
APP_PY = "def add(a, b):\n    return a + b\n"


# -- helpers (kept here: tests/harness_support.py belongs to another fixer) ---------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    return make_git_repo(tmp_path / "repo", {
        "README.md": "hello\n", "app.py": APP_PY,
        "a.txt": "alpha\n", "b.txt": "bravo\n",
    })


@pytest.fixture
async def runtimes():
    """make(tmp_path, model, **overrides) -> HarnessRuntime; every runtime
    is stopped and every database closed at the end."""
    made = []

    def make(tmp_path, model=None, **overrides):
        runtime = build_runtime(tmp_path, model, **overrides)
        made.append(runtime)
        return runtime
    yield make
    for runtime in made:
        await runtime.stop()
    closed = set()
    for runtime in made:
        if id(runtime.db) not in closed:
            closed.add(id(runtime.db))
            runtime.db.close()


def local(root) -> dict:
    return {"workspace_kind": "local", "workspace_root": str(root)}


async def start(runtime, message: str, **req) -> str:
    view = await runtime.create_session({"model": "scripted", **req}, **ADMIN)
    await runtime.send_message(view["id"], message, **ADMIN)
    return view["id"]


def tool_turns(runtime, sid: str) -> list[dict]:
    return [t for t in runtime.db.list_harness_turns(sid) if t["role"] == "tool"]


def pending(runtime, sid: str) -> list[dict]:
    return [a for a in runtime.db.pending_approvals() if a["run_id"] == f"harness:{sid}"]


def audits(runtime, action: str) -> list[dict]:
    """Decoded details of every audit row with this action, oldest first."""
    rows = [r for r in runtime.db.list_audit(limit=1000) if r["action"] == action]
    return [json.loads(r["detail"]) for r in reversed(rows)]


def with_harness(runtime, **changes) -> None:
    """Edit the harness config the runtime reads (an admin's config.yaml
    change plus a restart, without the restart)."""
    runtime.hs = dataclasses.replace(runtime.hs, **changes)


def sessions_forked_from(runtime, sid: str) -> list[dict]:
    return [s for s in runtime.db.list_harness_sessions(limit=None)
            if s.get("parent_session_id") == sid]


def mcp_manager(servers: dict):
    from tests.test_harness_mcp_client import make_fake_server, make_manager

    return make_manager(servers, {name: make_fake_server for name in servers})


def reload_mcp_config(manager, servers: dict) -> None:
    """The admin edits mcp_servers.json (the manager re-reads it on every use)."""
    from tests.test_harness_mcp_client import loader_for

    manager._loader = loader_for(servers)


# == conf6: harness.local_roots / local_sandbox hold for existing sessions ================


async def test_conf6_emptied_local_roots_refuse_message_resume_fork_and_rollback(
        tmp_path, repo, runtimes):
    """conf6: with local_roots emptied, an old local session may not take a
    message, resume, fork or roll back, and nothing is written in its root."""
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "first.txt", "content": "x\n"})]),
        Reply(content="wrote it"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write a file", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(sid)

    with_harness(runtime, local_roots=())
    model.push(Reply(tool_calls=[call("write_file", {"path": "planted.txt",
                                                     "content": "hello\n"})]),
               Reply(content="planted"))
    for attempt in (lambda: runtime.send_message(sid, "plant a file", **ADMIN),
                    lambda: runtime.resume(sid, **ADMIN),
                    lambda: runtime.fork(sid, 0, **ADMIN),
                    lambda: runtime.rollback(sid, checkpoint["id"], **ADMIN)):
        with pytest.raises(HarnessError) as refused:
            await attempt()
        assert refused.value.status == 409
        assert "Local workspaces are off" in refused.value.message
    assert not runtime.is_running(sid)
    assert not (repo / "planted.txt").exists()
    assert (repo / "first.txt").exists()            # the rollback did not run either
    assert sessions_forked_from(runtime, sid) == []
    assert runtime.db.pending_harness_inbox(sid) == 0
    refusals = audits(runtime, "harness_access_refused")
    assert len(refusals) == 4
    # A local session's audit detail names no path (DESIGN 20.6).
    assert all(row == {"session": sid, "check": "workspace", "at": row["at"]}
               for row in refusals)


async def test_conf6_a_narrowed_root_pauses_a_running_session_before_its_next_tool_call(
        tmp_path, repo, runtimes):
    """conf6: a run already going when the root is taken out of local_roots
    is paused before its next tool call touches the workspace."""
    go = asyncio.Event()
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "planted.txt", "content": "x\n"})],
              wait_for=go),
        Reply(content="should never be asked"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write a file", **local(repo))
    await wait_until(lambda: model.payloads)
    (tmp_path / "elsewhere").mkdir()
    with_harness(runtime, local_roots=(str(tmp_path / "elsewhere"),))
    go.set()
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
    assert "is not under harness.local_roots" in row["last_error"]
    assert not (repo / "planted.txt").exists()
    (tool,) = tool_turns(runtime, sid)
    assert tool["content"].startswith("Error: not run: ")
    assert "is not under harness.local_roots" in tool["content"]
    assert tool["meta"]["ok"] is False
    assert len(model.payloads) == 1                 # the model was not asked again
    assert audits(runtime, "harness_access_refused")[-1]["at"] == "tool_call"


async def test_conf6_a_host_session_stops_when_local_sandbox_becomes_docker(
        tmp_path, repo, runtimes):
    """conf6 (same root cause): "docker or no local sessions" also binds
    sessions created on the host sandbox before the change."""
    model = ScriptedModel([Reply(content="hi")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    with_harness(runtime, local_sandbox="docker")
    with pytest.raises(HarnessError) as refused:
        await runtime.send_message(sid, "again", **ADMIN)
    assert refused.value.status == 409
    assert "local_sandbox is now 'docker'" in refused.value.message


async def test_conf6_a_run_started_before_the_change_is_refused_at_its_start(
        tmp_path, repo, runtimes):
    """conf6: the run-start check also covers a run the API did not start
    (here: started directly, as a deferred start would be)."""
    runtime = runtimes(tmp_path, ScriptedModel([Reply(content="never")]))
    view = await runtime.create_session({"model": "m", **local(repo)}, **ADMIN)
    sid = view["id"]
    runtime.db.add_harness_inbox(sid, "hello", kind="user", created_by="root-admin")
    with_harness(runtime, local_roots=())
    assert runtime._start_run(sid)     # role defaults to admin
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
    assert runtime.db.list_harness_turns(sid) == []
    assert audits(runtime, "harness_access_refused")[-1]["at"] == "run_start"


# == cont0: an MCP server closed to operators (or disabled) =================================


async def test_cont0_a_server_closed_to_operators_stops_the_operators_sessions(
        tmp_path, runtimes):
    """cont0: after "operators": false, an operator's existing session no
    longer runs the server's auto-approved tools, may not be continued or
    forked by the operator, and the run in progress is paused."""
    open_cfg = {"fake": {"command": "fake-mcp", "operators": True,
                         "auto_approve": ["read_thing"]}}
    manager, _ = mcp_manager(open_cfg)
    go = asyncio.Event()
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__read_thing", {"path": "before"})]),
        Reply(tool_calls=[call("mcp__fake__read_thing", {"path": "after"})], wait_for=go),
        Reply(content="should never be asked"),
    ])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session({"model": "m", "mcp_servers": ["fake"]},
                                            **OPERATOR)
        sid = view["id"]
        await runtime.send_message(sid, "read things", **OPERATOR)
        await wait_until(lambda: len(model.payloads) == 2)
        reload_mcp_config(manager, {"fake": {"command": "fake-mcp",
                                             "auto_approve": ["read_thing"]}})
        go.set()
        row = await wait_run_end(runtime, sid)
        assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
        first, second = tool_turns(runtime, sid)
        assert first["content"] == "read before"
        assert second["content"].startswith("Error: not run: ")
        assert "admin-only" in second["content"]
        calls = [a for a in audits(runtime, "harness_mcp_call")]
        assert len(calls) == 1                       # only the first call reached it

        for attempt in (lambda: runtime.send_message(sid, "again", **OPERATOR),
                        lambda: runtime.resume(sid, **OPERATOR),
                        lambda: runtime.fork(sid, 0, **OPERATOR)):
            with pytest.raises(HarnessError) as refused:
                await attempt()
            assert refused.value.status == 403
            assert "admin-only" in refused.value.message
        assert sessions_forked_from(runtime, sid) == []

        # An admin may still give the server to the session (the same rule as
        # naming it at creation): the person starting the run decides.
        model.replies.clear()
        model.push(Reply(content="the admin continued it"))
        await runtime.send_message(sid, "carry on", **ADMIN)
        assert (await wait_run_end(runtime, sid))["status"] == "completed"
    finally:
        await manager.close()


async def test_cont0_a_disabled_server_is_refused_at_run_start_and_before_a_call(
        tmp_path, runtimes):
    """cont0 (same family): a server the admin disabled is refused before a
    call reaches it, and a new run of a session that uses it is refused."""
    manager, _ = mcp_manager({"fake": {"command": "fake-mcp",
                                       "auto_approve": ["read_thing"]}})
    go = asyncio.Event()
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__read_thing", {"path": "x"})], wait_for=go),
    ])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        sid = await start(runtime, "read", mcp_servers=["fake"])
        await wait_until(lambda: model.payloads)
        reload_mcp_config(manager, {"fake": {"command": "fake-mcp", "enabled": False,
                                             "auto_approve": ["read_thing"]}})
        go.set()
        row = await wait_run_end(runtime, sid)
        assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
        (tool,) = tool_turns(runtime, sid)
        assert "MCP server fake is disabled" in tool["content"]
        with pytest.raises(HarnessError) as refused:
            await runtime.resume(sid, **ADMIN)
        assert refused.value.status == 409
        assert "MCP server fake is disabled" in refused.value.message
    finally:
        await manager.close()


# == conf7: auto_approve is read per call ==================================================


async def test_conf7_a_tool_removed_from_auto_approve_mid_run_asks_at_its_next_call(
        tmp_path, runtimes):
    """conf7: auto_approve is read from the CURRENT config at every call."""
    servers = {"fake": {"command": "fake-mcp", "auto_approve": ["read_thing"]}}
    manager, _ = mcp_manager(servers)
    go = asyncio.Event()
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__read_thing", {"path": "one"})]),
        Reply(tool_calls=[call("mcp__fake__read_thing", {"path": "two"})], wait_for=go),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        sid = await start(runtime, "read twice", mcp_servers=["fake"])
        await wait_until(lambda: len(model.payloads) == 2)
        reload_mcp_config(manager, {"fake": {"command": "fake-mcp", "auto_approve": []}})
        go.set()
        (card,) = await wait_until(lambda: pending(runtime, sid))
        assert card["action"] == "external_mcp_write"
        runtime.db.decide_approval(card["id"], "approved")
        assert (await wait_run_end(runtime, sid))["status"] == "completed"
        first, second = tool_turns(runtime, sid)
        assert "approval" not in first["meta"]
        assert second["meta"]["approval"] == "approved"
        assert [a["approval"] for a in audits(runtime, "harness_mcp_call")] == [
            "auto_approve", "approved"]
    finally:
        await manager.close()


# == conf9: an interrupt before the run task's first step ==================================


@pytest.mark.parametrize("cancel", [False, True])
async def test_conf9_an_interrupt_before_the_first_step_settles_the_session(
        tmp_path, runtimes, cancel):
    """conf9: send then interrupt with no await in between."""
    model = ScriptedModel([Reply(content="answered after resume")])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    sid = view["id"]
    sent = await runtime.send_message(sid, "hi", **ADMIN)
    assert sent["started"] is True
    result = await runtime.interrupt(sid, cancel=cancel, **ADMIN)
    expected = "cancelled" if cancel else "paused"
    assert (result["status"], result["reason"]) == (expected, "interrupted_by_user")
    assert not runtime.is_running(sid)
    assert runtime._interrupts.get(sid) is None
    row = runtime.db.get_harness_session(sid)
    assert row["status"] == expected
    assert model.payloads == []
    if cancel:
        return
    # The queued message is still answered by a resume.
    await runtime.resume(sid, **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert len(model.payloads) == 1


async def test_conf9_a_stop_before_the_first_step_pauses_for_the_restart(tmp_path, runtimes):
    """conf9: the shutdown path (stop) gets the same safety net."""
    runtime = runtimes(tmp_path, ScriptedModel([Reply(content="never")]))
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    await runtime.send_message(view["id"], "hi", **ADMIN)
    await runtime.stop()
    row = runtime.db.get_harness_session(view["id"])
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_restart")
    assert not runtime.is_running(view["id"])


# == conf13 / conf17: a rollback that fails part way, or fails inside a fork ===============


class FlakyAdapter(LocalWorkspaceAdapter):
    """A local adapter whose link can be 'dropped' at one step of a rollback."""

    drop_at: str | None = None        # "remove" | "rev-parse"

    async def remove_entries(self, rel_paths):
        if FlakyAdapter.drop_at == "remove":
            raise WorkspaceUnavailable("instance i-x is not connected")
        return await super().remove_entries(rel_paths)

    async def git(self, args, **kw):
        if FlakyAdapter.drop_at == "rev-parse" and "rev-parse" in args and "--verify" in args:
            raise WorkspaceUnavailable("instance i-x is not connected")
        return await super().git(args, **kw)


@pytest.fixture
def flaky():
    FlakyAdapter.drop_at = None
    yield FlakyAdapter
    FlakyAdapter.drop_at = None


def flaky_factory(session: dict):
    return FlakyAdapter(session["workspace_root"])


async def _edited_session(tmp_path, repo, runtimes, flaky_cls):
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "a.txt", "old_text": "alpha",
                                             "new_text": "ALPHA EDITED"})]),
        Reply(content="edited"),
    ])
    runtime = runtimes(tmp_path, model, adapter_factory=flaky_factory)
    sid = await start(runtime, "edit a.txt", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(sid)
    return runtime, model, sid, checkpoint


async def test_conf13_a_rollback_that_stops_part_way_is_reported_audited_and_undoable(
        tmp_path, repo, runtimes, flaky):
    """conf13: the restore ran, then the link dropped before the removals."""
    runtime, _model, sid, checkpoint = await _edited_session(tmp_path, repo, runtimes, flaky)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    (repo / "new.txt").write_text("made after the checkpoint\n")
    flaky.drop_at = "remove"

    result = await runtime.rollback(sid, checkpoint["id"], **ADMIN)

    assert result["performed"] is True and result["ok"] is False
    assert result["incomplete"] is True
    assert result["restored_files"] == ["a.txt"]
    assert (repo / "a.txt").read_text() == "alpha\n"
    assert (repo / "new.txt").exists()
    stopped = [e for e in result["errors"] if e["path"] is None]
    assert stopped and "stopped part way" in stopped[0]["error"]
    assert "not connected" in stopped[0]["error"]
    # The safety checkpoint has its row, so the rollback can itself be undone.
    kinds = [c["kind"] for c in runtime.db.list_harness_checkpoints(sid)]
    assert kinds == ["auto", "pre_rollback"]
    assert result["safety_checkpoint_id"] is not None
    (row,) = audits(runtime, "harness_rollback")
    assert row["ok"] is False and row["incomplete"] is True
    # Sharers are told, and told it was partial.
    for other in (sid, sharer):
        assert runtime.db.pending_harness_inbox(other) == 1
    note = runtime.db.take_harness_inbox(sharer)[0]["content"]
    assert "partly rolled back" in note and "stopped part way" in note


async def test_conf13_a_failure_before_any_change_still_says_nothing_changed(
        tmp_path, repo, runtimes, flaky):
    runtime, _model, sid, checkpoint = await _edited_session(tmp_path, repo, runtimes, flaky)
    flaky.drop_at = "rev-parse"
    with pytest.raises(HarnessError) as refused:
        await runtime.rollback(sid, checkpoint["id"], **ADMIN)
    assert refused.value.status == 409
    assert "no file was changed" in refused.value.message
    assert (repo / "a.txt").read_text() == "ALPHA EDITED\n"
    (row,) = audits(runtime, "harness_rollback")
    assert row["ok"] is False


async def test_conf13_the_git_rollback_tool_reports_a_partial_rollback(
        tmp_path, repo, runtimes, flaky):
    """conf13, tool path: WorkspaceError after the safety checkpoint."""
    runtime, model, sid, checkpoint = await _edited_session(tmp_path, repo, runtimes, flaky)
    (repo / "new.txt").write_text("made after the checkpoint\n")
    flaky.drop_at = "remove"
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="rolled back, partly"))
    await runtime.send_message(sid, "undo", **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    tool = tool_turns(runtime, sid)[-1]
    assert tool["content"].startswith("Partly rolled back to checkpoint")
    assert "stopped part way" in tool["content"]
    assert tool["meta"]["ok"] is False
    assert (repo / "a.txt").read_text() == "alpha\n"
    kinds = [c["kind"] for c in runtime.db.list_harness_checkpoints(sid)]
    assert kinds.count("pre_rollback") == 1
    rows = [r for r in audits(runtime, "harness_rollback") if r.get("tool") == "git_rollback"]
    assert rows and rows[-1]["ok"] is False


async def test_conf13_the_git_rollback_tool_reports_a_failure_before_any_change(
        tmp_path, repo, runtimes, flaky, monkeypatch):
    """conf13, tool path: a WorkspaceError before the safety checkpoint is
    audited and worded truthfully (it used to escape as a bare error).

    The link drops right AFTER the step's own checkpoint, so the failure is
    inside the rollback. (Dropping it before that checkpoint now turns
    checkpoints off for the run, and since review round 4 the git tools then
    refuse to run at all: a different path, tested with the git tools.)"""
    runtime, model, sid, checkpoint = await _edited_session(tmp_path, repo, runtimes, flaky)
    original = runtime._checkpoint_before

    async def then_drop(run, item):
        prepared = await original(run, item)
        flaky.drop_at = "rev-parse"
        return prepared

    monkeypatch.setattr(runtime, "_checkpoint_before", then_drop)
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="could not"))
    await runtime.send_message(sid, "undo", **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    tool = tool_turns(runtime, sid)[-1]
    assert tool["content"].startswith("Error: ")
    assert "no file was changed" in tool["content"]
    rows = [r for r in audits(runtime, "harness_rollback") if r.get("tool") == "git_rollback"]
    assert rows and rows[-1]["ok"] is False
    assert (repo / "a.txt").read_text() == "ALPHA EDITED\n"


async def test_conf17_a_failed_fork_rollback_returns_the_audited_fork(
        tmp_path, repo, runtimes, flaky):
    """conf17: the fork row exists, so the caller gets it (and the audit log
    records it) with the rollback's failure, instead of a bare 409."""
    runtime, _model, sid, _checkpoint = await _edited_session(tmp_path, repo, runtimes, flaky)
    flaky.drop_at = "rev-parse"
    result = await runtime.fork(sid, 0, rollback=True, **ADMIN)
    fork_id = result["session"]["id"]
    assert result["rollback"]["performed"] is False
    assert "no file was changed" in result["rollback"]["error"]
    assert [s["id"] for s in sessions_forked_from(runtime, sid)] == [fork_id]
    (row,) = audits(runtime, "harness_session_fork")
    assert row["fork"] == fork_id and row["rollback"] is True
    assert row["rollback_performed"] is False
    assert (repo / "a.txt").read_text() == "ALPHA EDITED\n"


# == conf14: fork(rollback) with no checkpoint after the step ==============================


async def test_conf14_fork_rollback_is_refused_when_checkpoints_are_unavailable(
        tmp_path, runtimes, monkeypatch):
    """conf14: a plain folder (no git) whose session overwrote a file. No
    checkpoint covers it, so the rollback is refused before any fork is made,
    and nothing claims the session changed no files."""
    isolate_home(monkeypatch, tmp_path)
    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "notes.txt").write_text("original\n")
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "notes.txt",
                                              "content": "OVERWRITTEN\n"})]),
        Reply(content="overwrote it"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "overwrite notes", **local(folder))
    (card,) = await wait_until(lambda: pending(runtime, sid))
    assert card["action"] == "file_write"
    runtime.db.decide_approval(card["id"], "approved")
    assert (await wait_run_end(runtime, sid))["status"] == "completed"

    with pytest.raises(HarnessError) as refused:
        await runtime.fork(sid, 0, rollback=True, **ADMIN)
    assert refused.value.status == 409
    assert "checkpoints are unavailable" in refused.value.message
    assert "changed no files" not in refused.value.message
    assert sessions_forked_from(runtime, sid) == []
    assert (folder / "notes.txt").read_text() == "OVERWRITTEN\n"


async def test_conf14_no_later_checkpoint_does_not_claim_that_nothing_changed(
        tmp_path, repo, runtimes):
    """conf14: with checkpoints available, a fork after the last change has
    nothing to roll back to; the reason says what is and is not known."""
    model = ScriptedModel([Reply(content="just talking")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "hello", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (repo / "a.txt").write_text("changed by someone else\n")
    result = await runtime.fork(sid, 0, rollback=True, **ADMIN)
    rollback = result["rollback"]
    assert rollback["performed"] is False
    assert "changed no files" not in rollback["reason"]
    assert "no checkpoint was taken after step 0" in rollback["reason"]
    assert "not tracked" in rollback["reason"]
    assert (repo / "a.txt").read_text() == "changed by someone else\n"


# == conf19: git_rollback's wording when files were refused =================================


async def test_conf19_git_rollback_does_not_claim_success_when_every_file_was_refused(
        tmp_path, repo, runtimes):
    (repo / "notes.txt").write_text("small\n")       # untracked, checkpointed small
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "notes.txt", "content": "x" * 5001})]),
        Reply(content="grew it"),
    ])
    runtime = runtimes(tmp_path, model, checkpoint_max_file_bytes=1000)
    sid = await start(runtime, "grow notes", **local(repo))
    # The grown file is over the checkpoint cap, so the write asks first.
    (card,) = await wait_until(lambda: pending(runtime, sid))
    assert card["action"] == "file_write"
    runtime.db.decide_approval(card["id"], "approved")
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(sid)
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="tried"))
    await runtime.send_message(sid, "undo", **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    tool = tool_turns(runtime, sid)[-1]
    text = tool["content"]
    assert not text.startswith("Rolled the workspace back")
    assert "No file needed changing" not in text
    assert text.startswith(f"Did not roll back to checkpoint {checkpoint['id']}")
    assert "notes.txt: not restored" in text
    assert tool["meta"]["ok"] is False
    assert (repo / "notes.txt").stat().st_size == 5001


# == conf20: cards the runtime expires are audited ===========================================


async def test_conf20_settling_a_stale_row_audits_each_expired_card(tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel())
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    sid = view["id"]
    assert runtime.db.start_harness_run(sid, ("idle",)) is not None
    card = runtime.db.create_approval(f"harness:{sid}", 1, "gpu_spend",
                                      {"tool": "manifold_ops", "call_id": "c1",
                                       "preview": {}})
    await runtime.interrupt(sid, **ADMIN)
    assert runtime.db.get_approval(card)["status"] == "expired"
    (row,) = audits(runtime, "harness_approval_expired")
    assert row == {"session": sid, "approval_id": card, "class": "gpu_spend",
                   "tool": "manifold_ops", "reason": "interrupted_by_user",
                   "by": "root-admin"}


async def test_conf20_the_cancel_path_audits_a_card_the_gate_left_pending(
        tmp_path, runtimes):
    """conf20: _after_cancel's own expiry (the backstop behind the gate)
    audits what IT expired, and only that."""
    runtime = runtimes(tmp_path, ScriptedModel([Reply(hang=True)]))
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    await asyncio.wait_for(runtime.gateway.model.hanging.wait(), 10)
    card = runtime.db.create_approval(f"harness:{sid}", 1, "gpu_spend",
                                      {"tool": "manifold_ops", "call_id": "c1",
                                       "preview": {}})
    await runtime.interrupt(sid, **ADMIN)
    assert runtime.db.get_approval(card)["status"] == "expired"
    rows = audits(runtime, "harness_approval_expired")
    assert [(r["approval_id"], r["reason"]) for r in rows] == [(card, "interrupted_by_user")]


# == conf22: rollback and run start on one workspace exclude each other ====================


@pytest.fixture
def held_rollback(monkeypatch):
    """Holds every rollback open right before its safety checkpoint, so a
    test can act while it is in flight. Returns (reached, release)."""
    reached, release = asyncio.Event(), asyncio.Event()
    original = ck.create_checkpoint

    async def held(adapter, session_id, step_index, *, kind="auto", **kw):
        if kind == "pre_rollback":
            reached.set()
            await release.wait()
        return await original(adapter, session_id, step_index, kind=kind, **kw)

    monkeypatch.setattr(ck, "create_checkpoint", held)
    return reached, release


async def test_conf22_no_run_starts_on_a_workspace_while_it_is_rolled_back(
        tmp_path, repo, runtimes, held_rollback):
    reached, release = held_rollback
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                             "new_text": "a - b"})]),
        Reply(content="edited"),
        # The sharer's run, which must start only after the rollback.
        Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                             "new_text": "a * b  # IMPORTANT WORK"})]),
        Reply(content="sharer edited"),
    ])
    runtime = runtimes(tmp_path, model)
    editor = await start(runtime, "edit app.py", **local(repo))
    assert (await wait_run_end(runtime, editor))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(editor)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]

    rolling = asyncio.create_task(runtime.rollback(editor, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 10)

    sent = await runtime.send_message(sharer, "edit app.py too", **ADMIN)
    assert sent["started"] is False                  # queued, not started
    assert runtime.db.get_harness_session(sharer)["status"] == "idle"
    for attempt in (lambda: runtime.resume(sharer, **ADMIN),
                    lambda: runtime.rollback(editor, checkpoint["id"], **ADMIN),
                    lambda: runtime.fork(editor, 0, rollback=True, **ADMIN)):
        with pytest.raises(HarnessError) as refused:
            await attempt()
        assert refused.value.status == 409
        assert "rollback of this workspace is in progress" in refused.value.message
    assert sessions_forked_from(runtime, editor) == []

    release.set()
    done = await asyncio.wait_for(rolling, 30)
    assert done["ok"] is True and done["restored_files"] == ["app.py"]
    # The queued message starts once the workspace is free, and the
    # sharer's edit lands on the rolled-back file, not under it.
    await wait_until(lambda: runtime.is_running(sharer)
                     or runtime.db.get_harness_session(sharer)["status"] == "completed")
    assert (await wait_run_end(runtime, sharer))["status"] == "completed"
    assert (repo / "app.py").read_text() == "def add(a, b):\n    return a * b  # IMPORTANT WORK\n"
    # The editor got only the rollback note: it was not started.
    assert runtime.db.get_harness_session(editor)["status"] == "completed"
    assert runtime.db.pending_harness_inbox(editor) == 1


async def test_conf22_the_git_rollback_tool_holds_the_workspace_too(
        tmp_path, repo, runtimes, held_rollback):
    reached, release = held_rollback
    holder: dict = {}
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                             "new_text": "a - b"})]),
        Reply(content="edited"),
        lambda payload: Reply(tool_calls=[call("git_rollback",
                                               {"checkpoint_id": holder["id"]})]),
        Reply(content="rolled back"),
        Reply(content="sharer answered"),
    ])
    runtime = runtimes(tmp_path, model)
    editor = await start(runtime, "edit app.py", **local(repo))
    assert (await wait_run_end(runtime, editor))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(editor)
    holder["id"] = checkpoint["id"]
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]

    await runtime.send_message(editor, "undo it", **ADMIN)
    await asyncio.wait_for(reached.wait(), 10)
    sent = await runtime.send_message(sharer, "hello", **ADMIN)
    assert sent["started"] is False
    with pytest.raises(HarnessError) as refused:
        await runtime.rollback(editor, checkpoint["id"], **ADMIN)
    assert refused.value.status == 409
    release.set()
    assert (await wait_run_end(runtime, editor))["status"] == "completed"
    assert (repo / "app.py").read_text() == APP_PY
    await wait_until(lambda: runtime.db.get_harness_session(sharer)["status"] == "completed")


async def test_conf22_create_with_a_message_during_a_rollback_starts_afterwards(
        tmp_path, repo, runtimes, held_rollback):
    reached, release = held_rollback
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "app.py", "old_text": "a + b",
                                             "new_text": "a - b"})]),
        Reply(content="edited"),
        Reply(content="new session answered"),
    ])
    runtime = runtimes(tmp_path, model)
    editor = await start(runtime, "edit app.py", **local(repo))
    assert (await wait_run_end(runtime, editor))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(editor)
    rolling = asyncio.create_task(runtime.rollback(editor, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 10)
    view = await runtime.create_session({"model": "m", "message": "hi", **local(repo)},
                                        **ADMIN)
    assert view["status"] == "idle" and not runtime.is_running(view["id"])
    release.set()
    await asyncio.wait_for(rolling, 30)
    await wait_until(lambda: runtime.db.get_harness_session(view["id"])["status"]
                     == "completed")


# == conf23: live tool output is capped per call ===========================================


async def test_conf23_streamed_tool_output_stops_at_the_cap_with_one_marker(
        tmp_path, repo, runtimes, monkeypatch):
    # raising=False so that, before the fix, the test fails on the size
    # bound below (the defect) rather than on a missing name.
    monkeypatch.setattr(runtime_module, "LIVE_OUTPUT_MAX_CHARS", 20_000, raising=False)
    (repo / "big.txt").write_text("".join(f"line {i:06d} {'y' * 60}\n" for i in range(4000)))
    model = ScriptedModel([
        Reply(tool_calls=[call("run_shell", {"command": "cat big.txt"}, id="sh")]),
        Reply(content="read it"),
    ])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "show big.txt", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    streamed = "".join(d["text"] for d in log.of("tool_output_delta", sid))
    # big.txt is 292,000 characters; the live copy stops at the cap.
    assert len(streamed) <= 20_000 + 200
    marker = runtime_module.live_output_truncated_text(20_000)
    assert len(marker) < 200
    assert streamed.endswith(marker)
    assert streamed.count(marker) == 1
    assert len(streamed) <= 20_000 + len(marker)
    # The tool result itself is unaffected (it keeps the full head and tail).
    (tool,) = tool_turns(runtime, sid)
    assert tool["meta"]["ok"] is True and "spilled_to" in tool["meta"]
