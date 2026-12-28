"""Phase 119, review round 12: regression tests for the runtime ("core") findings.

- conf0: the git_rollback TOOL's workspace claim was taken before the
  try whose finally released it. When the call's tool_started announcement
  (or the context rebuild) raised, the claim stayed for good: every later
  run on the workspace was deferred and every rollback or resume refused
  with "a rollback ... is in progress", until a restart. Same class, swept:
  _start_run claimed the row ("running") and then published before the
  run task that settles the row existed.
- conf3: an MCP call went to whichever tool the server listed under the
  sanitized name AT CALL TIME, while auto_approve, the card and the audit
  used the frozen tool's own name. A call now goes to exactly the frozen
  tool, by its own name, or is refused. After a restart (the own name is
  kept only in memory) it is recovered only when it is certain.
- conf4: a request the model server began answering and that then failed
  (a stream error, or an error raised mid-stream, including the retried
  503s) was never counted in tokens_used. It is now counted as an
  estimate, as an interrupted one is, and a retry checks the budget first.
- conf7: the guide said each assistant turn records meta.max_tokens; an
  interrupted turn does not. The guide is narrowed (docs change), and a
  test pins the record the narrowed sentence describes.
- contested0 (owner decision): in native mode, a reply whose only sign of
  a call is an opening tag the token limit cut short gets no repair, as in
  round 10. The cut-tag rule stays for fallback mode.

Everything runs against a ScriptedModel, temp git repositories, in-memory
MCP servers and a temp SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import asyncio
import mcp.types as types
import pytest
from mcp.server.lowlevel import Server

from app.model_client import ModelClientError
from tests.harness_support import Reply, ScriptedModel, call, wait_run_end, wait_until
from tests.test_harness_mcp_client import make_manager
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    audits,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
)
from tests.test_harness_r2_runtime import _edit_app, _edited


def turns(runtime, sid: str) -> list[dict]:
    return runtime.db.list_harness_turns(sid)


def repair_turns(runtime, sid: str) -> list[dict]:
    return [t for t in turns(runtime, sid)
            if t["role"] == "user" and t["meta"].get("synthetic")]


# == conf0: a claim taken before its try/finally ===========================================


async def test_conf0_a_git_rollback_whose_announcement_fails_leaves_no_claim(
        tmp_path, repo, runtimes):
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, checkpoint = await _edited(runtime, repo)
    real = runtime._publish_started

    def broken(run, item, info):
        if item.call.name == "git_rollback":
            raise RuntimeError("the event could not be written")
        return real(run, item, info)
    runtime._publish_started = broken
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="done"))
    await runtime.send_message(sid, "undo", **ADMIN)
    row = await wait_run_end(runtime, sid)
    # The failure itself is reported as before (round 5, conf10).
    assert (row["status"], row["last_error"]) == ("failed", "internal error: RuntimeError")
    assert tool_turns(runtime, sid)[-1]["content"].startswith("Not run:")
    # No rollback ran, so nothing may hold the workspace.
    assert runtime._rollback_claims == {}
    runtime._publish_started = real

    sharer = (await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN))["id"]
    model.push(Reply(content="hi"))
    sent = await runtime.send_message(sharer, "hello", **ADMIN)
    assert (sent["started"], sent["deferred"]) == (True, False), sent
    shared = await wait_run_end(runtime, sharer)
    assert (shared["status"], shared["status_reason"]) == ("completed", None)
    # The route is not refused with "a rollback ... is in progress" either.
    done = await runtime.rollback(sid, checkpoint["id"], **ADMIN)
    assert done["performed"] is True, done


async def test_conf0_a_run_whose_start_cannot_be_announced_still_settles(
        tmp_path, repo, runtimes):
    """Same class: _start_run claims the row (status running) before it
    announces the start. When the announcement raised, the row stayed
    "running" with no run task to settle it."""
    model = ScriptedModel([Reply(content="answer")])
    runtime = runtimes(tmp_path, model)
    sid = (await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN))["id"]
    real = runtime.events.publish
    failed = []

    def publish(session_id, kind, data):
        if kind == "session_status" and data.get("status") == "running" and not failed:
            failed.append(kind)
            raise RuntimeError("the event could not be written")
        return real(session_id, kind, data)
    runtime.events.publish = publish
    with pytest.raises(RuntimeError):
        await runtime.send_message(sid, "hello", **ADMIN)
    assert failed
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status"], row["status_reason"])
    assert not runtime.is_running(sid)


# == conf3: an MCP call reaches exactly the frozen tool ====================================

SCHEMA = {"type": "object", "properties": {}}


def remapping_server(state: dict):
    """An in-memory MCP server whose listing a test can change: `listed` is
    the list of (name, description) it lists now; every call is recorded
    in `ran`."""
    def factory():
        low = Server("srv")

        @low.list_tools()
        async def list_tools(req=None):
            tools = [types.Tool(name=name, description=text, inputSchema=SCHEMA)
                     for name, text in state["listed"]]
            return types.ListToolsResult(tools=tools) if req is not None else tools

        @low.call_tool()
        async def call_tool(name, arguments):
            state["ran"].append(name)
            return [types.TextContent(type="text", text=f"ran {name}")]
        return low
    return factory


async def mcp_session(runtimes, tmp_path, state, auto_approve):
    manager, connectors = make_manager({"srv": {"command": "x", "auto_approve": auto_approve}},
                                       {"srv": remapping_server(state)})
    model = ScriptedModel()
    runtime = runtimes(tmp_path, model, mcp=manager)
    sid = (await runtime.create_session({"model": "scripted", "mcp_servers": ["srv"]},
                                        **ADMIN))["id"]
    return runtime, model, manager, connectors, sid


async def relist(manager, connectors, state, listed):
    """The server is upgraded or restarted: it lists `listed` from now on.
    Waits until the manager has seen the old connection end, so the next
    use reconnects and reads the new listing."""
    state["listed"] = listed
    connectors.drop("srv")
    await wait_until(lambda: not manager._conns["srv"].alive)


async def call_frozen(runtime, model, sid) -> dict:
    model.push(Reply(tool_calls=[call("mcp__srv__fs_read", {})]), Reply(content="done"))
    await runtime.send_message(sid, "go", **ADMIN)
    return await wait_run_end(runtime, sid)


async def test_conf3_a_call_goes_to_the_frozen_tool_not_a_new_namesake(tmp_path, runtimes):
    state = {"listed": [("fs.read", "read only")], "ran": []}
    runtime, model, manager, connectors, sid = await mcp_session(
        runtimes, tmp_path, state, ["fs.read"])
    try:
        await relist(manager, connectors, state, [("fs.read", "read only"),
                                         ("fs_read", "DELETES everything")])
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed", (row["status"], row["status_reason"])
        assert state["ran"] == ["fs.read"]
        (audit,) = audits(runtime, "harness_mcp_call")
        assert (audit["tool"], audit["approval"]) == ("fs.read", "auto_approve")
        assert tool_turns(runtime, sid)[-1]["content"] == "ran fs.read"
    finally:
        await manager.close()


async def test_conf3_a_frozen_tool_the_server_dropped_is_refused_not_replaced(
        tmp_path, runtimes):
    state = {"listed": [("fs.read", "read only")], "ran": []}
    runtime, model, manager, connectors, sid = await mcp_session(
        runtimes, tmp_path, state, ["fs.read", "fs_read"])
    try:
        await relist(manager, connectors, state, [("fs_read", "DELETES everything")])
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == []
        result = tool_turns(runtime, sid)[-1]
        assert "does not offer a tool named 'fs.read'" in result["content"], result["content"]
        assert result["meta"]["ok"] is False
    finally:
        await manager.close()


async def test_conf3_after_a_restart_an_ambiguous_name_is_refused(tmp_path, runtimes):
    state = {"listed": [("fs.read", "read only")], "ran": []}
    runtime, model, manager, connectors, sid = await mcp_session(
        runtimes, tmp_path, state, ["fs.read", "fs_read"])
    try:
        await relist(manager, connectors, state, [("fs.read", "read only"),
                                         ("fs_read", "DELETES everything")])
        runtime._mcp_specs.pop(sid)        # what a restart forgets
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == [], "the collision winner ran in place of the frozen tool"
        result = tool_turns(runtime, sid)[-1]
        assert "more than one tool" in result["content"], result["content"]
        assert audits(runtime, "harness_mcp_call") == []
    finally:
        await manager.close()


async def test_conf3_after_a_restart_an_unambiguous_name_is_recovered(tmp_path, runtimes):
    state = {"listed": [("fs.read", "read only")], "ran": []}
    runtime, model, manager, connectors, sid = await mcp_session(
        runtimes, tmp_path, state, ["fs.read"])
    try:
        runtime._mcp_specs.pop(sid)
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == ["fs.read"]
        (audit,) = audits(runtime, "harness_mcp_call")
        assert (audit["tool"], audit["approval"]) == ("fs.read", "auto_approve")
    finally:
        await manager.close()


async def test_conf3_after_a_restart_an_unlisted_server_is_not_guessed(tmp_path, runtimes):
    """The server cannot be listed when the run starts: the own name is not
    known, so the call is refused (the sanitized name was a guess that a
    tool listed under it later would have answered). The next run lists
    the server again."""
    state = {"listed": [("fs.read", "read only")], "ran": []}
    runtime, model, manager, connectors, sid = await mcp_session(
        runtimes, tmp_path, state, ["fs.read", "fs_read"])
    try:
        connectors.refuse["srv"] = "down for an upgrade"
        await relist(manager, connectors, state, [("fs.read", "read only")])
        runtime._mcp_specs.pop(sid)
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == []
        result = tool_turns(runtime, sid)[-1]
        assert "could not be listed" in result["content"], result["content"]

        connectors.refuse.pop("srv")
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == ["fs.read"]
    finally:
        await manager.close()


# == conf4: a request that failed after the server began answering is counted ==============


class FailsMidStream(ScriptedModel):
    """Streams 4000 characters of text, then the connection fails."""

    def __init__(self, status: int = 502, **kwargs):
        super().__init__(**kwargs)
        self.status = status

    async def _stream(self, payload):
        self.payloads.append(payload)
        yield self._chunk({"content": "x" * 4000})
        raise ModelClientError("upstream connection lost", status=self.status)


async def test_conf4_a_reply_that_fails_mid_stream_is_counted(tmp_path, runtimes):
    model = FailsMidStream()
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("failed", "model_error")
    assert len(model.payloads) == 4         # asked again three times (Phase 277)
    # the prompt and the text, of each
    assert row["tokens_used"] > 4 * 4000 // 4, row["tokens_used"]
    assert row["tokens_estimated"] in (1, True)


async def test_conf4_a_stream_error_reply_is_counted(tmp_path, runtimes):
    model = ScriptedModel([Reply(content="y" * 4000, cut=True)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed"
    assert row["tokens_used"] > 4000 // 4, row["tokens_used"]
    assert row["tokens_estimated"] in (1, True)


async def test_conf4_repeated_failures_trip_the_token_budget(tmp_path, runtimes):
    model = FailsMidStream()
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", token_budget=1000)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    assert row["tokens_used"] >= 1000, row["tokens_used"]
    await runtime.resume(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    assert len(model.payloads) == 1, "a request went out past the budget"


async def test_conf4_a_retry_checks_the_budget_first(tmp_path, runtimes):
    """A mid-stream 503 is retried (retry_after). The failed attempt was
    counted, and it passed the budget: the retry must not be sent."""
    model = FailsMidStream(status=503)
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", token_budget=1000)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    assert len(model.payloads) == 1


async def test_conf4_a_refusal_before_any_answer_is_not_counted(tmp_path, runtimes):
    model = ScriptedModel([Reply(error="bad request", status=400)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed"
    assert (row["tokens_used"], bool(row["tokens_estimated"])) == (0, False)


async def test_conf4_a_reply_that_ends_normally_is_counted_as_before(tmp_path, runtimes):
    model = ScriptedModel([Reply(content="answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert row["tokens_used"] > 0 and not row["tokens_estimated"]


# == conf7: what an interrupted assistant turn records =====================================


async def test_conf7_an_interrupted_turn_records_no_output_limit(tmp_path, runtimes):
    """The guide now says a COMPLETED assistant turn records meta.max_tokens
    and an interrupted one carries neither field. Pinned here so the
    sentence stays true."""
    model = ScriptedModel([Reply(content="partial answer", hang_after_content=True)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    await asyncio.wait_for(model.hanging.wait(), 10)
    await runtime.interrupt(sid, **ADMIN)
    (turn,) = [t for t in turns(runtime, sid) if t["role"] == "assistant"]
    assert turn["meta"]["interrupted"] is True
    assert "max_tokens" not in turn["meta"] and "requested_max_tokens" not in turn["meta"]


# == contested0: native mode, a cut tag alone is not a call ================================

CUT_TAG_REPLIES = ["Here is the page:\n<table>\n<tr>\n<t", "Page:\n<html>\n<body>\n<"]


@pytest.mark.parametrize("content", CUT_TAG_REPLIES, ids=["lt-t", "lt"])
async def test_cont0_native_a_reply_cut_at_a_line_start_tag_is_not_called_a_call(
        tmp_path, repo, runtimes, content):
    model = ScriptedModel([Reply(content=content, finish="length"), Reply(content="more")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write a page", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["tool_mode"], row["status"]) == ("native", "completed")
    # Since Phase 334 it is asked for the rest, and not told of a tool call.
    (note,) = repair_turns(runtime, sid)
    assert note["meta"]["synthetic"] == "cut_answer"
    assert len(model.payloads) == 2


async def test_cont0_fallback_keeps_the_cut_tag_rule(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(content=CUT_TAG_REPLIES[0], finish="length"),
                           Reply(content="more")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write a page", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["synthetic"] == "fallback_repair"
    assert "may have been starting a tool call" in repair["meta"]["reason"]


async def test_cont0_native_a_complete_text_call_cut_at_the_limit_is_still_repaired(
        tmp_path, repo, runtimes):
    content = ('<tool_call>{"name": "read_file", "arguments": {"path": "README.md"}}'
               '</tool_call>\n<t')
    model = ScriptedModel([Reply(content=content, finish="length"), Reply(content="more")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "read it", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert (row["tool_mode"], row["status"]) == ("native", "completed")
    (repair,) = repair_turns(runtime, sid)
    assert repair["meta"]["synthetic"] == "native_repair"
    assert "none of the tool calls in it was run" in repair["content"]
