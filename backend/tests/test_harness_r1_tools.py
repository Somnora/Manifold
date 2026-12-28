"""Phase 119, review round 1: regression tests for the tool-side findings.

Each test pins one finding from the first review (ids in the names of the
sections below), so a later change that brings the bug back fails here:

- conf8: the MCP bridge must not put a LOCAL session's folder, or a
  refusal text naming local paths, into the viewer-readable audit log.
- conf11: the JSON long-poll must say when a page was full, so a client
  that stops at "status at rest" does not stop with events unread.
- conf15: a tool that fails after it may already have acted reports
  ok=None (unknown), never False, and still writes an audit row.
- conf21: a launch a human approved for one machine and price never lands
  on a configured fallback type the card did not show.
- cont2: an interrupt never cuts a termination (or any other spending or
  destructive manifold op) in half; the op finishes and its real outcome
  is audited.
- the same classes nearby: a manifold op that breaks unexpectedly after it
  may have acted, an MCP tool that ran but whose answer was rejected, and
  a mistyped "local" kind on the bridge.

Everything runs against mocks: MockLambdaClient, local bash playing the
GPU box, a scripted model. No network, no Docker, no spend.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import app.mcp_server as mcp_server
from app.config import LaunchPolicy
from app.harness.tools import ToolRegistry, manifold_ops
from app.harness.workspace import (
    LocalWorkspaceAdapter,
    NullWorkspace,
    ProcessInfo,
    WorkspaceUnavailable,
)
from app.lambda_api import MockLambdaClient, capacity_error
from app.orchestrator import Orchestrator
from tests.conftest import make_settings, mock_connect_fn
from tests.harness_support import (
    ScriptedModel,
    build_harness_app,
    isolate_home,
    make_git_repo,
    make_manifold_services,
    make_tool_context,
    remote_test_adapter,
    tool_call,
    tool_session,
)

SID = "hs_tooltest001"
OWNER = "owner-token-for-r1-tests"
FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=True, mcp_specs=[],
                                checkpoints_available=True)
A10 = {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def build_repo(tmp_path: Path) -> Path:
    root = make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})
    return Path(os.path.realpath(root))


async def run_tool(ctx, name, args):
    prepared = await FULL.prepare(tool_call(name, args), ctx)
    assert prepared.error is None, prepared.error
    return prepared, await FULL.execute(prepared, ctx)


async def ops_env(tmp_path, orchestrator, db):
    """A no-workspace session with manifold_ops over the real Orchestrator."""
    services = make_manifold_services(orchestrator=orchestrator, db=db)
    ctx, rec = await make_tool_context(
        NullWorkspace(), scratch_root=tmp_path / "s",
        session=tool_session(sandbox="none", workspace_kind="none"), services=services)
    return SimpleNamespace(ctx=ctx, rec=rec, services=services)


async def wait_until(predicate, timeout: float = 10.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            return False
        await asyncio.sleep(0.02)
    return True


# == conf15: an outcome nobody saw is unknown, and it is audited =============================


def drop_after_command(conn, marker: str) -> None:
    """Make `conn` behave like an SSH link that dies right after a command
    containing `marker` finished on the box: the command ran to the end,
    then the stream broke before its exit status arrived. Other commands
    (path resolution, the mount guard) are untouched."""
    original = conn.create_process

    async def create_process(command, **kwargs):
        process = await original(command, **kwargs)
        if marker not in command:
            return process
        read = process.stdout.read

        async def read_then_drop(n=-1):
            data = await read(n)
            if not data:                      # EOF: the command has finished
                await process.wait()
                raise ConnectionResetError("SSH connection lost")
            return data

        process.stdout.read = read_then_drop
        return process

    conn.create_process = create_process


async def test_remote_shell_that_loses_its_link_mid_command_is_unknown_and_audited(tmp_path):
    root = build_repo(tmp_path)
    adapter, conn = remote_test_adapter(root, tmp_path)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch")
    drop_after_command(conn, "made-by-agent")
    prepared, out = await run_tool(ctx, "run_shell", {"command": "touch made-by-agent.txt"})
    assert prepared.approval_class == "shell_mutating"
    # The command DID run on the box ...
    assert (root / "made-by-agent.txt").exists()
    # ... so "failed" would be a lie: nobody saw how it ended.
    assert out.ok is None, out
    assert out.text.startswith("Error: ")
    assert "may already have taken effect" in out.text
    assert out.data.get("outcome_unknown") is True
    rows = rec.audit_rows("harness_shell")
    assert len(rows) == 1, rec.audits
    assert rows[0]["ok"] is None and rows[0]["outcome_unknown"] is True
    assert rows[0]["command"] == "touch made-by-agent.txt"   # remote: details allowed


async def test_a_command_that_never_started_still_fails_plainly(tmp_path):
    root = build_repo(tmp_path)
    adapter, conn = remote_test_adapter(root, tmp_path)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch")
    prepared = await FULL.prepare(tool_call("run_shell", {"command": "touch x.txt"}), ctx)
    conn.connected = False            # gone before anything was sent
    out = await FULL.execute(prepared, ctx)
    assert out.ok is False and "not connected" in out.text
    assert not (root / "x.txt").exists()
    assert rec.audit_rows("harness_shell") == []


class _MaybeWritten(WorkspaceUnavailable):
    """What the workspace raises when a request was sent and then the link
    died: it may have been carried out (DESIGN 20.11 wording)."""
    outcome_unknown = True


@pytest.mark.parametrize("tool,args", [
    ("write_file", {"path": "new.txt", "content": "hi\n"}),
    ("edit_file", {"path": "README.md", "old_text": "hello", "new_text": "bye"}),
])
async def test_a_file_write_whose_outcome_is_unknown_is_ok_none_and_audited(
        tmp_path, monkeypatch, tool, args):
    root = build_repo(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    ctx, rec = await make_tool_context(
        adapter, scratch_root=tmp_path / "scratch",
        session=tool_session(sandbox="remote", workspace_kind="remote_gpu"))
    real_write = adapter.write_text

    async def write_then_lose_the_link(path, text):
        await real_write(path, text)
        raise _MaybeWritten("lost the connection to i-1 while a command was running; "
                            "whether it finished is unknown (SSH connection lost)")

    monkeypatch.setattr(adapter, "write_text", write_then_lose_the_link)
    _, out = await run_tool(ctx, tool, args)
    assert out.ok is None, out
    rows = rec.audit_rows("harness_file_edit")
    assert len(rows) == 1, rec.audits
    assert rows[0]["ok"] is None and rows[0]["path"] == args["path"]


async def test_a_local_sessions_unknown_outcome_row_carries_no_command(tmp_path, monkeypatch):
    root = build_repo(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch")
    assert ctx.local_detail is False

    async def start_then_break(command, *, on_start=None, **kwargs):
        on_start(ProcessInfo(kind="local", pid=4242, pgid=4242))
        raise OSError("the output pipe broke")

    monkeypatch.setattr(adapter, "shell", start_then_break)
    prepared = await FULL.prepare(tool_call("run_shell", {"command": "ls"}), ctx)
    out = await FULL.execute(prepared, ctx)
    assert out.ok is None
    assert rec.audit_rows("harness_shell") == [
        {"session": SID, "tool": "run_shell", "ok": None, "outcome_unknown": True}]


async def test_a_state_changing_op_that_dies_unexpectedly_is_unknown_not_failed(
        tmp_path, orchestrator, db, monkeypatch):
    env = await ops_env(tmp_path, orchestrator, db)

    async def timed_out(instance_id, **kwargs):
        raise httpx.ReadTimeout("the cloud did not answer")

    monkeypatch.setattr(orchestrator, "terminate", timed_out)
    _, out = await run_tool(env.ctx, "manifold_ops",
                            {"op": "terminate_instance", "args": {"instance_id": "i-1"}})
    assert out.ok is None, out
    assert "may have taken effect" in out.text
    assert env.rec.audit_rows("harness_op")[-1]["ok"] is None

    async def broken_read(*args, **kwargs):
        raise RuntimeError("bug")

    # A READ op that breaks changed nothing: that is a plain failure.
    monkeypatch.setattr(orchestrator, "fleet", broken_read)
    _, listed = await run_tool(env.ctx, "manifold_ops", {"op": "list_instances"})
    assert listed.ok is False
    assert env.rec.audit_rows("harness_op")[-1]["ok"] is False


# == conf21: the approved machine is the machine that launches =================================


async def test_an_approved_launch_never_lands_on_an_unapproved_fallback_type(tmp_path, db):
    settings = make_settings(tmp_path, launch=LaunchPolicy(
        max_attempts=5, backoff_base_seconds=0, backoff_max_seconds=0,
        boot_timeout_seconds=5, boot_poll_seconds=0,
        fallback_instance_types=("gpu_1x_a100_sxm4",)))
    # The A10 has no capacity once; config.yaml offers a pricier fallback.
    mock = MockLambdaClient(scripted_launch_errors=[capacity_error()])
    orchestrator = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    env = await ops_env(tmp_path, orchestrator, db)
    try:
        prepared = await FULL.prepare(
            tool_call("manifold_ops", {"op": "launch_gpu", "args": A10}), env.ctx)
        card = prepared.preview
        assert prepared.approval_class == "gpu_spend"
        assert (card["instance_type"], card["hourly_rate_usd"]) == ("gpu_1x_a10", 1.29)
        out = await FULL.execute(prepared, env.ctx)     # the human approved the card
        assert out.ok is True, out.text
        launch = json.loads(out.text)["launch"]
        assert launch["requested_type"] == "gpu_1x_a10"
        final = await orchestrator.wait_for_launch(launch["id"])
        assert final["launched_type"] == card["instance_type"], final
        assert final["hourly_rate_cents"] == 129
        assert {c["instance_type"] for c in mock.launch_calls} == {"gpu_1x_a10"}
    finally:
        await orchestrator.shutdown()


def test_the_launch_description_says_the_type_is_never_swapped():
    assert ("Exactly that type: with no capacity the launch fails"
            in manifold_ops.DESCRIPTION)


# == cont2: an interrupt never cuts a spending or destructive op in half =======================


async def test_an_interrupt_does_not_cut_a_termination_in_half(
        tmp_path, orchestrator, db, mock_client, monkeypatch):
    env = await ops_env(tmp_path, orchestrator, db)
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        created_by="tester")
    active = await orchestrator.wait_for_launch(launch["id"])
    instance_id = active["lambda_instance_id"]
    provider = orchestrator.providers.get_provider("lambda")
    real_terminate = provider.terminate_instance
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_terminate(iid):
        entered.set()
        await release.wait()
        return await real_terminate(iid)

    monkeypatch.setattr(provider, "terminate_instance", slow_terminate)
    try:
        prepared = await FULL.prepare(tool_call("manifold_ops", {
            "op": "terminate_instance", "args": {"instance_id": instance_id}}), env.ctx)
        task = asyncio.create_task(FULL.execute(prepared, env.ctx))
        await asyncio.wait_for(entered.wait(), 10)
        task.cancel()                       # the user clicks Interrupt now
        with pytest.raises(asyncio.CancelledError):
            await task                      # the interrupt still reaches the runtime
        release.set()
        finished = await wait_until(
            lambda: db.get_launch(launch["id"])["status"] == "terminated", timeout=5)
        assert finished, ("the termination was cut in half: "
                          f"{db.get_launch(launch['id'])['status']}")
        assert mock_client.instances[instance_id].status == "terminated"
        await manifold_ops.finish_in_flight(timeout=5)
        rows = env.rec.audit_rows("harness_op")
        assert rows == [{"session": SID, "tool": "manifold_ops", "ok": True,
                         "op": "terminate_instance", "finished_after_interrupt": True}]
        # The runtime words the interrupted call from what is known.
        assert "left to finish" in FULL.interrupted_text(prepared)
    finally:
        release.set()
        await orchestrator.shutdown()


async def test_a_read_op_is_still_cancelled_at_once(tmp_path, orchestrator, db, monkeypatch):
    env = await ops_env(tmp_path, orchestrator, db)
    entered = asyncio.Event()
    finished = []

    async def slow_list():
        entered.set()
        await asyncio.sleep(30)
        finished.append(True)
        return []

    monkeypatch.setattr(orchestrator, "fleet", slow_list)
    prepared = await FULL.prepare(tool_call("manifold_ops", {"op": "list_instances"}),
                                  env.ctx)
    task = asyncio.create_task(FULL.execute(prepared, env.ctx))
    await asyncio.wait_for(entered.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert manifold_ops.in_flight_count() == 0
    assert finished == []
    assert FULL.interrupted_text(prepared) is None


async def test_finish_in_flight_waits_for_an_op_and_is_bounded(
        tmp_path, orchestrator, db, monkeypatch):
    env = await ops_env(tmp_path, orchestrator, db)
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_sync(instance_id):
        entered.set()
        await release.wait()
        return {"synced": instance_id}

    monkeypatch.setattr(orchestrator, "sync_ephemeral", slow_sync)
    prepared = await FULL.prepare(tool_call("manifold_ops", {
        "op": "sync_outputs", "args": {"instance_id": "i-9"}}), env.ctx)
    task = asyncio.create_task(FULL.execute(prepared, env.ctx))
    await asyncio.wait_for(entered.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert manifold_ops.in_flight_count() == 1
    asyncio.get_running_loop().call_later(0.05, release.set)
    assert await manifold_ops.finish_in_flight(timeout=5) == 0
    assert env.rec.audit_rows("harness_op")[-1]["ok"] is True

    # Bounded: a stuck op does not hold shutdown forever. It is stopped, and
    # what it had done by then is recorded as unknown.
    entered.clear(), release.clear()
    prepared = await FULL.prepare(tool_call("manifold_ops", {
        "op": "sync_outputs", "args": {"instance_id": "i-9"}}), env.ctx)
    task = asyncio.create_task(FULL.execute(prepared, env.ctx))
    await asyncio.wait_for(entered.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await manifold_ops.finish_in_flight(timeout=0.05) == 1
    assert manifold_ops.in_flight_count() == 0
    row = env.rec.audit_rows("harness_op")[-1]
    assert (row["ok"], row["finished_after_interrupt"]) == (None, False)


def test_the_backend_waits_for_in_flight_ops_before_closing_connections(
        tmp_path, monkeypatch):
    order = []

    async def finish(timeout):
        order.append(("finish_in_flight", timeout))
        return 0

    monkeypatch.setattr(manifold_ops, "finish_in_flight", finish)
    application = build_harness_app(tmp_path)
    real_shutdown = application.state.orchestrator.shutdown

    async def shutdown():
        order.append(("orchestrator.shutdown", None))
        await real_shutdown()

    monkeypatch.setattr(application.state.orchestrator, "shutdown", shutdown)
    with TestClient(application):
        pass
    assert [name for name, _ in order] == ["finish_in_flight", "orchestrator.shutdown"]
    assert order[0][1] > 0


# == conf11: a full long-poll page says more events follow =====================================


def _finished_session_with_many_events(client: TestClient, count: int = 620) -> str:
    """A completed session whose feed holds more than one page (500) of
    events, the last ones being its final reply and status."""
    sid = client.post("/harness/sessions", json={"model": "m"}).json()["id"]
    db = client.app.state.harness.db
    for i in range(count):
        db.add_harness_event(sid, "tool_result", {"call_id": f"c{i}", "ok": True})
    db.add_harness_event(sid, "assistant_turn", {"content": "FINAL-ANSWER-42"})
    db.add_harness_event(sid, "session_status", {"status": "completed", "reason": None})
    assert db.set_harness_status(sid, "completed", None)
    return sid


def test_a_full_long_poll_page_says_more_and_the_loop_reaches_the_answer(
        tmp_path, monkeypatch):
    with TestClient(build_harness_app(tmp_path)) as client:
        sid = _finished_session_with_many_events(client)
        first = client.get(f"/harness/sessions/{sid}/events",
                           params={"stream": "false"}).json()
        assert first["status"] == "completed" and len(first["events"]) == 500
        assert first.get("more") is True, "a full page must say more events follow"

        # The documented rule: stop when the status is at rest AND more is false.
        after, seen = 0, []
        for _ in range(10):
            page = client.get(f"/harness/sessions/{sid}/events",
                              params={"stream": "false", "after": after}).json()
            seen += page["events"]
            after = page["next_after"]
            if page["status"] not in ("running", "waiting_approval") and not page["more"]:
                break
        assert [e["kind"] for e in seen[-2:]] == ["assistant_turn", "session_status"]
        assert seen[-2]["data"]["content"] == "FINAL-ANSWER-42"
        everything = client.app.state.harness.db.harness_events_after(sid, 0, limit=10_000)
        assert [e["id"] for e in seen] == [e["id"] for e in everything]
        # A page with nothing after it says so.
        assert page["more"] is False


async def test_the_bridge_loop_documented_in_its_docstring_reaches_the_answer(
        tmp_path, monkeypatch):
    from asgi_lifespan import LifespanManager

    doc = inspect.getdoc(mcp_server.harness_wait_events)
    assert "after=next_after until `done` is true" in doc
    application = build_harness_app(tmp_path, ScriptedModel())
    async with LifespanManager(application) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://manifold.test")
        try:
            started = await mcp_server.harness_start_session(model="m")
            sid = started["id"]
            db = application.state.harness.db
            for i in range(560):
                db.add_harness_event(sid, "tool_result", {"call_id": f"c{i}", "ok": True})
            db.add_harness_event(sid, "assistant_turn", {"content": "FINAL-ANSWER-42"})
            db.set_harness_status(sid, "completed", None)
            after, contents = 0, []
            for _ in range(20):
                got = await mcp_server.harness_wait_events(sid, after=after, wait_seconds=1)
                contents += [e["data"].get("content") for e in got["events"]]
                after = got["next_after"]
                if got["done"]:
                    break
            # Every event exactly once, and the answer among them.
            assert len(contents) >= 561 and contents.count("FINAL-ANSWER-42") == 1
        finally:
            await mcp_server._client.aclose()
            mcp_server._client = old


# == conf8: a local session's folder never reaches the viewer-readable audit log ==============


@pytest.fixture
async def authed_bridge(tmp_path, monkeypatch):
    """The real app with auth on; the MCP bridge talks to it as the owner."""
    from asgi_lifespan import LifespanManager

    application = build_harness_app(tmp_path, ScriptedModel(), api_token=OWNER)
    async with LifespanManager(application) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://manifold.test",
            headers={"Authorization": f"Bearer {OWNER}"})
        try:
            yield application
        finally:
            await mcp_server._client.aclose()
            mcp_server._client = old


async def _viewer_audit(application) -> str:
    """Everything a freshly minted viewer reads from GET /audit, as text."""
    client = mcp_server._http()
    minted = await client.post("/principals", json={"name": "watcher", "role": "viewer"})
    assert minted.status_code == 201, minted.text
    viewer = {"Authorization": f"Bearer {minted.json()['token']}"}
    resp = await client.get("/audit", params={"limit": 500}, headers=viewer)
    assert resp.status_code == 200
    return json.dumps(resp.json()["entries"])


async def test_the_bridge_never_audits_a_local_sessions_folder(authed_bridge, tmp_path):
    folder = tmp_path / "work" / "acme-secret-merger-2027"
    folder.mkdir(parents=True)
    started = await mcp_server.harness_start_session(
        model="m", workspace_kind="local", workspace_root=str(folder), note="r1")
    assert "error" not in started, started
    refused = await mcp_server.harness_start_session(
        model="m", workspace_kind="local",
        workspace_root=str(tmp_path / "elsewhere-secret-dir"), note="r1")
    # The agent still gets the backend's whole sentence ...
    assert "elsewhere-secret-dir" in refused["error"]
    seen = await _viewer_audit(authed_bridge)
    # ... but a viewer reading the audit log learns neither folder, nor the
    # configured local_roots the refusal named.
    assert "acme-secret-merger-2027" not in seen
    assert "elsewhere-secret-dir" not in seen
    assert str(tmp_path / "work") not in seen
    rows = [json.loads(e["detail"]) for e in json.loads(seen)
            if e["actor"] == "mcp" and e["action"] == "harness_start_session"]
    assert len(rows) == 2
    assert all(r["args"] == {"workspace_kind": "local"} for r in rows), rows
    assert sorted(r["result"] for r in rows) == ["ok", "rejected (HTTP 409)"]


async def test_a_non_local_start_is_still_audited_in_full(authed_bridge):
    refused = await mcp_server.harness_start_session(
        model="m", workspace_kind="remote_gpu", instance_id="i-nope", note="r1")
    assert "error" in refused
    resp = await mcp_server._http().get("/audit", params={"actor": "mcp"})
    row = json.loads(next(e["detail"] for e in resp.json()["entries"]
                          if e["action"] == "harness_start_session"))
    assert row["args"]["instance_id"] == "i-nope" and row["args"]["model"] == "m"
    assert row["result"].startswith("rejected: ")


async def test_the_backend_redacts_local_session_rows_from_any_bridge(
        authed_bridge, tmp_path):
    client = mcp_server._http()
    # An older bridge still sends the root and the backend's refusal text.
    old_style = {"tool": "harness_start_session", "note": "old bridge",
                 "args": {"model": "m", "workspace_kind": "local",
                          "workspace_root": "/Users/x/acme-secret-merger-2027",
                          "message_chars": 3},
                 "result": "rejected: /Users/x/acme-secret-merger-2027 is not under "
                           "harness.local_roots (/Users/x/work)"}
    assert (await client.post("/audit/agent", json=old_style)).status_code == 201
    # A refusal on a local session's own route can name files too.
    folder = tmp_path / "work" / "proj"
    folder.mkdir(parents=True)
    sid = (await client.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local", "workspace_root": str(folder)})).json()["id"]
    rollback_refusal = {"tool": "harness_rollback", "note": "",
                        "args": {"session_id": sid, "checkpoint_id": "ckpt_1"},
                        "result": "rejected: rollback failed, nothing was changed: "
                                  "/Users/x/acme-secret-merger-2027/plan.md"}
    assert (await client.post("/audit/agent", json=rollback_refusal)).status_code == 201
    seen = await _viewer_audit(authed_bridge)
    assert "acme-secret-merger-2027" not in seen
    assert "/Users/x/work" not in seen
    rows = {e["action"]: json.loads(e["detail"]) for e in json.loads(seen)
            if e["actor"] == "mcp"}
    assert rows["harness_start_session"]["args"] == {"workspace_kind": "local"}
    assert rows["harness_start_session"]["result"] == "rejected (detail withheld: local session)"
    assert rows["harness_rollback"]["args"] == {"session_id": sid}
    assert rows["harness_rollback"]["result"] == "rejected (detail withheld: local session)"


# == same class as conf15: an MCP tool that ran but whose answer was unreadable ===============


class _AnswersWith:
    """A stand-in McpClientManager whose call returns one fixed result,
    after marking the request as handed to the server."""

    def __init__(self, result):
        self.result = result

    async def call(self, server, tool, arguments, *, on_dispatch=None):
        if on_dispatch is not None:
            on_dispatch()
        return self.result


async def test_an_mcp_tool_that_ran_but_whose_result_was_rejected_is_unknown(tmp_path):
    from app.harness.mcp_client import McpCallResult, McpToolSpec

    spec = McpToolSpec(server="fake", name="write_thing", namespaced="mcp__fake__write_thing",
                       description="Writes a thing.", input_schema={"type": "object"},
                       hints={}, auto_approved=True)
    registry = ToolRegistry.for_session(workspace_kind="none", manifold_ops=False,
                                        mcp_specs=[spec], checkpoints_available=False)
    # What mcp_client returns when the SDK rejects a result that fails the
    # tool's output schema: the tool DID run, what it did is unreadable.
    ran = McpCallResult(False, "Error: fake ran write_thing, but its result was rejected: "
                               "bad output", [], "invalid_result")
    ctx, rec = await make_tool_context(
        NullWorkspace(), scratch_root=tmp_path / "s",
        session=tool_session(sandbox="none", workspace_kind="none"),
        mcp=_AnswersWith(ran), mcp_specs={spec.namespaced: spec})
    prepared = await registry.prepare(tool_call(spec.namespaced, {}), ctx)
    out = await registry.execute(prepared, ctx)
    assert out.ok is None, out
    assert rec.audit_rows("harness_mcp_call")[-1]["ok"] is None
    # A plain tool error is still a failure the server reported.
    failed = McpCallResult(False, "Error: no such thing", [], "tool_error")
    ctx.mcp = _AnswersWith(failed)
    out = await registry.execute(await registry.prepare(tool_call(spec.namespaced, {}), ctx), ctx)
    assert out.ok is False


async def test_a_mistyped_local_kind_is_treated_as_local_in_the_audit(authed_bridge, tmp_path):
    refused = await mcp_server.harness_start_session(
        model="m", workspace_kind="Local",
        workspace_root=str(tmp_path / "work" / "typo-secret-dir"), note="r1")
    assert "error" in refused
    client = mcp_server._http()
    # An older bridge sends the same thing with the root and the text.
    await client.post("/audit/agent", json={
        "tool": "harness_start_session", "note": "",
        "args": {"workspace_kind": "LOCAL", "workspace_root": "/x/typo-secret-dir"},
        "result": "rejected: workspace_kind must be one of ..."})
    seen = await _viewer_audit(authed_bridge)
    assert "typo-secret-dir" not in seen
