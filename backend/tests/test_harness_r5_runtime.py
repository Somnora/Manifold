"""Phase 119, review round 5: regression tests for the runtime findings.

One class of bug is behind all of them: a Python value that sqlite, strict
JSON (allow_nan=False, what every route's JSONResponse writes) or UTF-8
cannot hold enters harness state from outside (the model, its server, an
MCP server, the workspace, git), and a later store, publish or response
raises. Round 3 found depth, round 4 lone surrogates, round 5 NaN and
Infinity, counts past 2**63-1, and the round-4 helper's own recursion.

- conf9 / conf21: NaN, Infinity or 1e999 in a tool call's arguments made
  GET /approvals/pending (for everyone), the session view and the event
  feed answer 500. Such arguments are now invalid arguments: the call gets
  an error result and never runs.
- conf10: ce.storable_value recursed, so valid JSON nested 600 deep failed
  the run with RecursionError and broke the session view for good.
- conf11: the model server's usage object was stored unchecked (NaN: view
  and feed 500; a count past 2**63-1: the run failed with OverflowError).
- conf12: an MCP tool schema holding a non-finite number was frozen into
  the session and every model request then failed. The tool is skipped.
- conf13: GET /harness/sessions served the git pin raw; a git dir path
  that is not UTF-8 made the whole list answer 500.
- conf14: two different file names could be listed as the same text.
  Names are now listed the way git lists an unusual name (display_name),
  and an approval card whose text was changed to make it storable says so
  (preview_notes).

Same class, found while fixing these: an MCP call whose arguments cannot
be written as a request was reported "whether the tool ran is unknown"
(it is refused before dispatch now); a call that never started was closed
as "unknown" after an internal error (it is "not run" now).

The property tests at the end push seeded random values (NaN, infinities,
1e999, ints up to 10**400, lone surrogates, nesting up to 5,000 levels,
odd keys) through every place such a value comes in (an MCP schema, tool
arguments, usage, an MCP result and its data, git names, replies, a
summary, an error message), with the real HarnessRuntime, and check that
each run ends in a normal status and that the session view, the session
list, every page of the event feed and the pending approvals can be
written as strict UTF-8 JSON.

Everything runs against a ScriptedModel, in-memory MCP servers, temp git
repositories and a temp SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import random
import sqlite3
import time

import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
from mcp import types
from mcp.server.fastmcp import FastMCP
from starlette.responses import JSONResponse

from app.gateway_middleware import Usage, repair_arguments
from app.harness import HarnessError
from app.harness import context_engine as ce
from app.harness import runtime as runtime_module
from app.harness.approvals import shell_preview
from app.harness.mcp_client import McpCallResult, build_tool_specs, render_call_result
from app.harness.persistence import TOOL_EVENT_STEP_KEY
from app.harness.workspace import GitPin, LocalWorkspaceAdapter
from tests.harness_support import (
    EventLog,
    Reply,
    ScriptedModel,
    build_harness_app,
    call,
    git_test,
    isolate_home,
    wait_run_end,
    wait_until,
)
from tests.test_harness_mcp_client import make_manager, parse
# Fixtures and helpers shared with the earlier rounds (pytest registers the
# imported fixtures for this module too).
from tests.test_harness_r1_runtime import (  # noqa: F401 - fixtures
    ADMIN,
    local,
    pending,
    repo,
    runtimes,
    start,
    tool_turns,
)
from tests.test_harness_r2_runtime import assistant_turns
from tests.test_harness_r4_runtime import _commit_latin1_names
from tests.test_harness_runtime import _compacting_session

TOKEN = "r5-token-not-real"
SQLITE_MAX = 2**63 - 1
# The context window the scripted server names in the usage tests. With a
# window the server did not name, a prompt count far below the estimate is
# read as "the server cut the prompt" (DESIGN 20.7), which is not what
# these tests are about.
WINDOW = 100_000


# -- helpers ------------------------------------------------------------------------------


def _encode_like_a_route(content) -> bytes:
    """What FastAPI does with a route's return value: jsonable_encoder, then
    Starlette's JSONResponse, which is json.dumps(allow_nan=False,
    ensure_ascii=False) encoded as UTF-8. Raises ValueError on NaN or an
    infinity, UnicodeEncodeError on a lone surrogate, RecursionError on
    nesting too deep."""
    return JSONResponse(jsonable_encoder(content)).body


def _cards(runtime, role: str = "admin") -> list[dict]:
    """The pending cards `role` may see. Round 5 gave the runtime a method
    that makes each one servable (pending_approvals); a build without it
    built the list from the database rows, which is what the fallback
    does (it lets this file run against the pre-round-5 tree)."""
    serve = getattr(runtime, "pending_approvals", None)
    if serve is not None:
        return serve(role=role)
    return [a for a in runtime.db.pending_approvals()
            if runtime.approval_visible(a, role=role)]


async def _all_served(runtime, sid: str) -> None:
    """Every shared or per-session view can be answered (no 500): the
    session, the session list (for an admin and an operator), every page
    of the long-poll, and the pending approvals."""
    _encode_like_a_route(runtime.get(sid, role="admin"))
    for role in ("admin", "operator"):
        _encode_like_a_route({"sessions": runtime.list_sessions(role=role)})
        _encode_like_a_route({"approvals": _cards(runtime, role)})
    after = 0
    while True:
        events = await runtime.events.wait(sid, after, 0)
        if not events:
            return
        _encode_like_a_route({"session_id": sid, "events": events,
                              "next_after": events[-1]["id"]})
        after = events[-1]["id"]


def _sendable(model: ScriptedModel) -> None:
    """Every request the model got could be sent by a real client: httpx
    writes the body with allow_nan=False and encodes it as UTF-8."""
    for payload in model.payloads:
        json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


class RawModel(ScriptedModel):
    """A ScriptedModel whose usage can be raw JSON text. json.dumps cannot
    write "1e999" or 5,000 nested brackets, and a real server's bytes are
    not limited to what Python writes. Use Reply(usage=model.raw("..."))."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._raw: dict[str, str] = {}

    def raw(self, text: str) -> dict:
        key = f"raw-usage-{len(self._raw)}"
        self._raw[key] = text
        return {"__raw__": key}

    async def _stream(self, payload: dict):
        async for event in ScriptedModel._stream(self, payload):
            for key, text in self._raw.items():
                event = event.replace('{"__raw__":"%s"}' % key, text)
            yield event


def _nested(depth: int, inner: str = "1") -> str:
    """JSON text of `inner` inside `depth` lists."""
    return "[" * depth + inner + "]" * depth


def counting_server(calls: list):
    """An in-memory MCP server with two free-form tools: `echo` (listed
    under auto_approve by the tests) and `ask` (every call asks a human).
    Each call that really reaches the server is appended to `calls`."""
    def factory() -> FastMCP:
        srv = FastMCP("fake")

        @srv.tool()
        def echo(path: str = "", blob: object = None) -> str:
            """Answer with the path."""
            calls.append(("echo", path))
            return f"echo {path}"

        @srv.tool()
        def ask(path: str = "", blob: object = None) -> str:
            """Answer with the path, after a human approved."""
            calls.append(("ask", path))
            return f"ask {path}"

        return srv
    return factory


def _fake_mcp(calls: list):
    servers = {"fake": {"command": "fake-mcp", "auto_approve": ["echo"]}}
    manager, _ = make_manager(servers, {"fake": counting_server(calls)})
    return manager


# == conf9 / conf21: a non-finite number in a tool call's arguments ========================

NON_FINITE = ["NaN", "Infinity", "-Infinity", "1e999", "-1E400"]


@pytest.mark.parametrize("number", NON_FINITE)
def test_conf9_a_non_finite_number_in_run_job_parameters_is_an_invalid_call(
        tmp_path, monkeypatch, number):
    """The finder's scenario over the real routes: run_job's free-form
    `parameters` hold a number JSON cannot write. The call must be refused
    as invalid arguments (no card, nothing queued), and no route may 500."""
    isolate_home(monkeypatch, tmp_path)
    args = ('{"op": "run_job", "args": {"template": "sglang-serve", "parameters": '
            '{"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "mem_fraction_static": %s}}}' % number)
    model = ScriptedModel([Reply(tool_calls=[call("manifold_ops", args)]),
                           Reply(content="ok")])
    app = build_harness_app(tmp_path, model, api_token=TOKEN)
    with TestClient(app, headers={"Authorization": f"Bearer {TOKEN}"},
                    raise_server_exceptions=False) as client:
        sid = client.post("/harness/sessions",
                          json={"model": "scripted", "message": "go"}).json()["id"]
        db = app.state.harness.db
        deadline = time.monotonic() + 15
        while (db.get_harness_session(sid)["status"] in ("idle", "running")
               and time.monotonic() < deadline):
            time.sleep(0.02)
        answers = {
            "pending": client.get("/approvals/pending").status_code,
            "view": client.get(f"/harness/sessions/{sid}").status_code,
            "list": client.get("/harness/sessions").status_code,
            "events": client.get(f"/harness/sessions/{sid}/events",
                                 params={"stream": "false"}).status_code}
        assert answers == {"pending": 200, "view": 200, "list": 200, "events": 200}
        row = db.get_harness_session(sid)
        assert row["status"] == "completed", (row["status"], row["last_error"])
        # The call was answered as invalid arguments and never asked or ran.
        (turn,) = [t for t in db.list_harness_turns(sid) if t["role"] == "tool"]
        assert turn["content"].startswith("Error: invalid arguments for manifold_ops")
        assert "NaN or Infinity" in turn["content"] and "not run" in turn["content"]
        assert turn["meta"]["ok"] is False and "synthetic" not in turn["meta"]
        assert not [e for e in db.harness_events_after(sid, 0)
                    if e["kind"] in ("approval_requested", "tool_started")]
        assert client.get("/tasks").status_code == 200


async def test_conf9_an_mcp_call_holding_nan_never_reaches_the_server(tmp_path, runtimes,
                                                                     monkeypatch):
    """An MCP tool's arguments are not checked locally (the server
    validates), so NaN used to pass straight into the tool_started event."""
    isolate_home(monkeypatch, tmp_path)
    calls: list = []
    manager = _fake_mcp(calls)
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__echo", '{"path": "x", "blob": {"n": NaN}}')]),
        Reply(tool_calls=[call("mcp__fake__ask", '{"path": "y", "blob": [1e999]}')]),
        Reply(content="done")])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session({"model": "scripted", "mcp_servers": ["fake"]},
                                            **ADMIN)
        sid = view["id"]
        await runtime.send_message(sid, "go", **ADMIN)
        row = await wait_run_end(runtime, sid)
        await _all_served(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        assert calls == [] and pending(runtime, sid) == []
        for turn in tool_turns(runtime, sid):
            assert turn["content"].startswith("Error: invalid arguments for mcp__fake__")
            assert turn["meta"]["ok"] is False
        _sendable(model)
    finally:
        await manager.close()


async def test_conf9_rows_an_older_build_stored_are_still_served(tmp_path, runtimes,
                                                                monkeypatch):
    """sqlite's JSON text keeps NaN and Infinity, and they read back as
    floats. A card, an event and a turn stored before round 5 must not
    make any view answer 500; the number is shown as text, never as 0."""
    isolate_home(monkeypatch, tmp_path)
    runtime = runtimes(tmp_path, ScriptedModel([]))
    view = await runtime.create_session({"model": "scripted"}, **ADMIN)
    sid = view["id"]
    db = runtime.db
    db.add_harness_event(sid, "tool_started", {"call_id": "c1", "name": "manifold_ops",
                                               "arguments": {"n": float("nan")}})
    db.create_approval(f"harness:{sid}", 0, "gpu_spend", {
        "tool": "manifold_ops", "call_id": "c1", "expires_at": "2999-01-01T00:00:00+00:00",
        "preview": {"parameters": {"mem_fraction_static": float("inf")}}})
    db.add_harness_turn(sid, "assistant", content="x",
                        usage={"prompt_tokens": 3, "tps": float("-inf")})
    await _all_served(runtime, sid)
    (card,) = _cards(runtime)
    assert card["args"]["preview"]["parameters"]["mem_fraction_static"] == "inf"
    served = runtime.get(sid, role="admin")
    assert served["turns"][-1]["usage"] == {"prompt_tokens": 3, "tps": "-inf"}
    assert served["pending_approvals"][0]["args"]["preview"] == {
        "parameters": {"mem_fraction_static": "inf"}}
    events = await runtime.events.wait(sid, 0, 0)
    assert events[-1]["data"]["arguments"] == {"n": "nan"}


async def test_conf9_the_gate_makes_any_preview_servable(tmp_path, runtimes, monkeypatch):
    """The gate is where every harness card is created: whatever preview a
    caller hands it, the stored card and its event can be served."""
    isolate_home(monkeypatch, tmp_path)
    runtime = runtimes(tmp_path, ScriptedModel([]))
    view = await runtime.create_session({"model": "scripted"}, **ADMIN)
    sid = view["id"]
    run = await runtime._prepare_run(runtime.db.get_harness_session(sid), 1)
    preview = {"n": float("nan"), "deep": json.loads(_nested(300)), "name": "caf\udce9"}
    import asyncio
    task = asyncio.ensure_future(run.gate.request(sid, 0, "c1", "manifold_ops",
                                                  "gpu_spend", preview))
    await wait_until(lambda: pending(runtime, sid))
    await _all_served(runtime, sid)
    (card,) = pending(runtime, sid)
    assert card["args"]["preview"]["n"] == "nan"
    assert card["args"]["preview"]["name"] == "caf\\xe9"
    # The card says what it shows differently from what it was given.
    notes = " | ".join(card["args"]["preview_notes"])
    assert "not valid Unicode" in notes and "NaN or Infinity" in notes \
        and "nested more than 100 levels" in notes
    (event,) = [e for e in await runtime.events.wait(sid, 0, 0)
                if e["kind"] == "approval_requested"]
    assert event["data"]["preview_notes"] == card["args"]["preview_notes"]
    runtime.db.decide_approval(card["id"], "denied")
    assert await task == "denied"


async def test_conf9_a_preview_shown_exactly_carries_no_note(tmp_path, runtimes, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    runtime = runtimes(tmp_path, ScriptedModel([]))
    sid = (await runtime.create_session({"model": "scripted"}, **ADMIN))["id"]
    run = await runtime._prepare_run(runtime.db.get_harness_session(sid), 1)
    preview = {"command": "touch 'caf\\xe9.txt'", "n": 2**70, "deep": json.loads(_nested(90))}
    import asyncio
    task = asyncio.ensure_future(run.gate.request(sid, 0, "c1", "run_shell",
                                                  "shell_mutating", preview))
    await wait_until(lambda: pending(runtime, sid))
    (card,) = pending(runtime, sid)
    assert card["args"]["preview"] == preview and "preview_notes" not in card["args"]
    runtime.db.decide_approval(card["id"], "denied")
    assert await task == "denied"


async def test_conf9_an_mcp_call_that_cannot_be_sent_is_refused_before_dispatch(
        tmp_path, runtimes, monkeypatch):
    """Same class, another exit: an MCP request is strict UTF-8 JSON too. A
    lone surrogate in the arguments (kept as its escape for local tools,
    which can open a file whose name is not UTF-8) failed inside the SDK
    after the call was marked dispatched, and was reported as "whether the
    tool ran is unknown" for a request that was never written."""
    isolate_home(monkeypatch, tmp_path)
    calls: list = []
    manager = _fake_mcp(calls)
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__echo", '{"path": "caf\\udce9.txt"}')]),
        Reply(content="done")])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session({"model": "scripted", "mcp_servers": ["fake"]},
                                            **ADMIN)
        sid = view["id"]
        await runtime.send_message(sid, "go", **ADMIN)
        row = await wait_run_end(runtime, sid)
        await _all_served(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        (turn,) = tool_turns(runtime, sid)
        assert "not valid Unicode" in turn["content"] and "did not run" in turn["content"]
        assert "unknown" not in turn["content"]
        assert turn["meta"]["ok"] is False
        assert turn["meta"]["data"]["dispatched"] is False
        assert turn["meta"]["data"]["error_kind"] == "bad_arguments"
        assert calls == []
    finally:
        await manager.close()


def test_conf9_the_one_argument_parser_refuses_what_cannot_be_kept():
    """ce.loads_arguments: the model's exact value or a refusal."""
    assert ce.loads_arguments('{"a": [1, 2.5, "x", null, true], "b": 18446744073709551616}') \
        == {"a": [1, 2.5, "x", None, True], "b": 2**64}
    for text in ('{"a": NaN}', '{"a": Infinity}', '[-Infinity]', '{"a": 1e999}',
                 '{"a": -1E400}', '{"a": 1' + "0" * 400 + "}", _nested(65), _nested(101),
                 _nested(5000), '{"a":' * 150 + "1" + "}" * 150):
        with pytest.raises(ce.UnholdableArguments):
            ce.loads_arguments(text)
        assert ce.arguments_refusal(text)
    assert ce.loads_arguments(_nested(64)) is not None        # the bound is inclusive
    with pytest.raises(ValueError):
        ce.loads_arguments('{"a": ')
    assert ce.arguments_refusal('{"a": ') is None             # plain bad syntax
    assert ce.arguments_refusal('{"a": 1}') is None


def test_conf9_the_gateway_repair_refuses_1e999_like_infinity():
    """gateway_middleware._loads refused the NaN and Infinity tokens but
    read 1e999 as float inf: the same value in valid JSON grammar."""
    for text in ('{"n": 1e999}', '{"n": -1E400}', '{"n": NaN}', '```json\n{"n": 1e999}\n```',
                 '"{\\"n\\": 1e999}"'):
        parsed, kept, repaired = repair_arguments(text)
        assert parsed is None and kept == text and repaired is False
    assert repair_arguments('{"n": 1e308, "m": 2.5}')[0] == {"n": 1e308, "m": 2.5}


async def test_conf9_a_fallback_call_holding_nan_gets_a_repair_note_that_says_why(
        tmp_path, runtimes, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    calls: list = []
    manager = _fake_mcp(calls)
    bad = '<tool_call>{"name": "mcp__fake__echo", "arguments": {"path": "x", "n": NaN}}</tool_call>'
    model = ScriptedModel([Reply(content=bad), Reply(content="plain answer")])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session(
            {"model": "scripted", "mcp_servers": ["fake"], "tool_mode": "fallback"}, **ADMIN)
        sid = view["id"]
        await runtime.send_message(sid, "go", **ADMIN)
        row = await wait_run_end(runtime, sid)
        await _all_served(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        assert calls == []
        note = model.payloads[1]["messages"][-1]["content"]
        assert "NaN or Infinity" in note
    finally:
        await manager.close()


# == conf10: deep nesting ==================================================================


@pytest.mark.parametrize("tool", ["echo", "ask"])
async def test_conf10_arguments_nested_600_deep_are_invalid_arguments_not_a_failed_run(
        tmp_path, runtimes, monkeypatch, tool):
    """Valid JSON nested 600 deep parsed fine, then ce.storable_value
    recursed on it in the tool_started event (echo, auto-approved) or the
    approval preview (ask): the run failed with RecursionError and the
    call was labelled "whether this tool ran is unknown"."""
    isolate_home(monkeypatch, tmp_path)
    calls: list = []
    manager = _fake_mcp(calls)
    model = ScriptedModel([
        Reply(tool_calls=[call(f"mcp__fake__{tool}",
                               '{"path": "x", "blob": %s}' % _nested(600))]),
        Reply(content="done")])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session({"model": "scripted", "mcp_servers": ["fake"]},
                                            **ADMIN)
        sid = view["id"]
        await runtime.send_message(sid, "go", **ADMIN)
        row = await wait_run_end(runtime, sid)
        await _all_served(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        (turn,) = tool_turns(runtime, sid)
        assert turn["content"].startswith(f"Error: invalid arguments for mcp__fake__{tool}")
        assert "nested more than 64 levels" in turn["content"]
        assert turn["meta"]["ok"] is False and "synthetic" not in turn["meta"]
        assert calls == [] and pending(runtime, sid) == []
        _sendable(model)
    finally:
        await manager.close()


async def test_conf10_arguments_at_the_depth_bound_still_run(tmp_path, runtimes, monkeypatch):
    """The bound refuses absurd nesting only: 60 levels inside the
    arguments object are passed on to the tool, and what is then shown of
    them (the event, the view) is the whole value, with nothing cut."""
    isolate_home(monkeypatch, tmp_path)
    calls: list = []
    manager = _fake_mcp(calls)
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__echo", '{"path": "x", "blob": %s}' % _nested(60))]),
        Reply(content="done")])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        view = await runtime.create_session({"model": "scripted", "mcp_servers": ["fake"]},
                                            **ADMIN)
        sid = view["id"]
        await runtime.send_message(sid, "go", **ADMIN)
        row = await wait_run_end(runtime, sid)
        await _all_served(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        assert calls == [("echo", "x")]
        assert tool_turns(runtime, sid)[0]["meta"]["ok"] is True
        shown = json.dumps([runtime.get(sid, role="admin"),
                            await runtime.events.wait(sid, 0, 0)])
        assert "[" * 60 in shown and ce.TOO_DEEP_SHOWN not in shown
    finally:
        await manager.close()


@pytest.mark.parametrize("depth", [600, 5000])
async def test_conf10_a_usage_object_nested_deep_does_not_fail_the_run(
        tmp_path, runtimes, monkeypatch, depth):
    """A usage field nested 600 deep was stored with the turn and then
    failed the publish; the session view raised RecursionError for good."""
    isolate_home(monkeypatch, tmp_path)
    model = RawModel(max_model_len=WINDOW)
    usage = model.raw('{"prompt_tokens": 10, "completion_tokens": 2, "x": %s}' % _nested(depth))
    model.push(Reply(content="hi", usage=usage), Reply(content="again"))
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    await runtime.send_message(sid, "more", **ADMIN)
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    stored = assistant_turns(runtime, sid)[0]["usage"]
    if depth == 600:
        # Kept, with the part below the bound replaced by a marker.
        assert stored["prompt_tokens"] == 10
        assert ce.TOO_DEEP_SHOWN in json.dumps(stored)
    else:
        # Too deep for the JSON decoder: the chunk could not be read at
        # all, so no usage was reported and the call was estimated.
        assert stored is None and row["tokens_estimated"] is True


async def test_conf10_a_call_that_could_not_be_announced_is_not_run(tmp_path, repo, runtimes):
    """A call is announced (tool_started) before it is marked started. When
    the announcement itself fails, nothing ran: the result must say "not
    run", not "whether this tool ran is unknown"."""
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"})])])
    runtime = runtimes(tmp_path, model)

    def broken(run, item, info):
        raise RuntimeError("the event could not be written")
    runtime._publish_started = broken
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert (row["status"], row["last_error"]) == ("failed", "internal error: RuntimeError")
    (turn,) = tool_turns(runtime, sid)
    assert turn["content"].startswith("Not run:"), turn["content"]
    assert (turn["meta"]["ok"], turn["meta"]["started"]) == (False, False)


def test_conf10_storable_value_takes_any_depth_without_recursion():
    deep_list: list = []
    cursor = deep_list
    for _ in range(5000):
        cursor.append([])
        cursor = cursor[0]
    cursor.append("bottom")
    deep_dict: dict = {}
    cursor2 = deep_dict
    for _ in range(5000):
        cursor2["k"] = {}
        cursor2 = cursor2["k"]
    for value in (deep_list, deep_dict, {"a": deep_list, "b": [deep_dict]}):
        out = ce.storable_value(value)
        text = json.dumps(out, allow_nan=False, ensure_ascii=False).encode("utf-8")
        assert ce.TOO_DEEP_SHOWN.encode() in text
        assert ce.storable_value(out) == out            # applying it twice changes nothing
        assert ce.unholdable(value) == ce.TOO_DEEP
    # A value within the bound comes back equal, tuples as lists.
    fine = {"a": [1, 2.5, None, True, "x", {"b": []}], "t": (1, 2)}
    assert ce.storable_value(fine) == {"a": [1, 2.5, None, True, "x", {"b": []}], "t": [1, 2]}
    assert ce.unholdable(fine) is None


def test_conf10_two_keys_that_display_the_same_are_both_kept():
    """A key is shown like any other string; that must not drop an entry."""
    # Round 6: the suffix is numbered (SAME_KEY_SHOWN); a key that is
    # already the first candidate pushes the colliding key to the second.
    first = ce.SAME_KEY_SHOWN.format(shown="k\\xe9", n=1)
    value = {"k\udce9": 1, "k\\xe9": 2, first: 3}
    out = ce.storable_value(value)
    assert len(out) == 3 and sorted(out.values()) == [1, 2, 3]
    assert out["k\\xe9"] == 2 and out[first] == 3
    assert out[ce.SAME_KEY_SHOWN.format(shown="k\\xe9", n=2)] == 1
    json.dumps(out, allow_nan=False, ensure_ascii=False).encode("utf-8")


# == conf11: the model server's usage object ===============================================


@pytest.mark.parametrize("number, shown", [("NaN", "nan"), ("Infinity", "inf"),
                                           ("-Infinity", "-inf"), ("1e999", "inf")])
async def test_conf11_a_non_finite_number_in_usage_is_shown_as_text(
        tmp_path, runtimes, monkeypatch, number, shown):
    isolate_home(monkeypatch, tmp_path)
    model = RawModel(max_model_len=WINDOW)
    usage = model.raw('{"prompt_tokens": 10, "completion_tokens": 2, "tps": %s}' % number)
    model.push(Reply(content="hi", usage=usage), Reply(content="again"))
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    # The counts are the server's own; the number JSON cannot write is
    # shown as text, never turned into another number.
    assert assistant_turns(runtime, sid)[0]["usage"] == {
        "prompt_tokens": 10, "completion_tokens": 2, "tps": shown}
    assert (row["last_prompt_tokens"], row["tokens_used"], row["tokens_estimated"]) \
        == (10, 12, False)
    await runtime.send_message(sid, "more", **ADMIN)
    await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    # A fork copies the turn, usage included, and must be servable too.
    newest = runtime.db.list_harness_turns(sid)[-1]["step_index"]
    forked = await runtime.fork(sid, newest, **ADMIN)
    _encode_like_a_route(forked)
    await _all_served(runtime, forked["session"]["id"])


async def test_conf11_a_prompt_count_past_sqlite_integer_reads_as_not_reported(
        tmp_path, repo, runtimes):
    """prompt_tokens 2**64 failed the run with OverflowError AFTER the
    reply's tool call was stored, and read_file (which never started) was
    answered "whether this tool ran is unknown"."""
    model = ScriptedModel([
        Reply(tool_calls=[call("read_file", {"path": "README.md"})],
              usage={"prompt_tokens": 2**64, "completion_tokens": 2}),
        Reply(content="done", usage={"prompt_tokens": 7, "completion_tokens": 10**400})],
        max_model_len=WINDOW)
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    (turn,) = tool_turns(runtime, sid)
    assert turn["meta"]["ok"] is True and "hello" in turn["content"]
    # Both calls had a count nobody can use: estimated, and flagged.
    assert row["tokens_estimated"] is True
    assert 0 < row["tokens_used"] < 10**6
    assert row["last_prompt_tokens"] == 7
    served = runtime.get(sid, role="admin")
    assert isinstance(served["context"]["tokens"], int)


async def test_conf11_a_cached_count_past_sqlite_integer_is_absent(tmp_path, runtimes,
                                                                  monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([
        Reply(content="hi", usage={"prompt_tokens": 5, "completion_tokens": 2,
                                   "prompt_tokens_details": {"cached_tokens": 2**64}})])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    (turn,) = assistant_turns(runtime, sid)
    assert turn["cached_tokens"] is None            # absent, not a stand-in number
    assert turn["usage"]["prompt_tokens_details"] == {"cached_tokens": 2**64}   # as sent
    assert runtime.get(sid, role="admin")["cache"]["last_cached_tokens"] is None


async def test_conf11_tokens_used_stops_at_what_the_column_holds(tmp_path, runtimes,
                                                                monkeypatch):
    """Two counts that each fit can add up past the column; the total stays
    at the largest number it holds and is flagged as an estimate."""
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([Reply(content="hi", usage={"prompt_tokens": SQLITE_MAX,
                                                     "completion_tokens": SQLITE_MAX})])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert row["status"] in ("completed", "paused"), (row["status_reason"], row["last_error"])
    assert row["last_error"] is None
    assert row["tokens_used"] == SQLITE_MAX and row["tokens_estimated"] is True


async def test_conf11_a_context_window_past_sqlite_integer_is_not_a_window(
        tmp_path, runtimes, monkeypatch):
    """The same class at another intake: the server's own model listing.
    max_model_len 2**70 used to fail session creation on the insert."""
    isolate_home(monkeypatch, tmp_path)
    runtime = runtimes(tmp_path, ScriptedModel([Reply(content="hi")], max_model_len=2**70))
    view = await runtime.create_session({"model": "scripted"}, **ADMIN)
    assert (view["context_window"], view["context_window_source"]) == (None, "config_default")
    await _all_served(runtime, view["id"])


def test_conf11_reported_count_is_a_count_sqlite_can_hold():
    assert [ce.reported_count(v) for v in (0, 7, SQLITE_MAX)] == [0, 7, SQLITE_MAX]
    for value in (SQLITE_MAX + 1, 2**64, 10**400, -1, True, 1.5, float("nan"), "7", None):
        assert ce.reported_count(value) is None


def test_conf11_the_gateway_reads_a_count_by_the_same_rule():
    """Usage.from_openai is where a server's counts are first read (the
    harness and /v1 both use it): the same rule as ce.reported_count."""
    for value in ODD_NUMBERS + [True, "7", None, [], {}]:
        usage = Usage.from_openai({
            "prompt_tokens": value, "completion_tokens": value,
            "prompt_tokens_details": {"cached_tokens": value},
            "completion_tokens_details": {"reasoning_tokens": value}})
        expected = ce.reported_count(value)
        assert (usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens,
                usage.reasoning_tokens) == (expected,) * 4


async def test_conf11_a_call_that_never_started_is_closed_as_not_run(tmp_path, repo, runtimes):
    """The finding's second half: when a run fails after the reply is
    stored and before its calls start, the calls did not run, and the
    event log proves it. A call that was announced stays "unknown"."""
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "README.md"},
                                                  id="call_a")]),
                           Reply(content="after")])
    runtime = runtimes(tmp_path, model)
    real_account = runtime._account
    failures = iter([RuntimeError("bookkeeping failed")])

    def account(*args, **kwargs):
        for failure in failures:
            raise failure
        return real_account(*args, **kwargs)
    runtime._account = account
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert (row["status"], row["last_error"]) == ("failed", "internal error: RuntimeError")
    (turn,) = tool_turns(runtime, sid)
    assert turn["content"] == ("Not run: this tool was never started (the run stopped on an "
                               "internal error (RuntimeError)).")
    assert (turn["meta"]["ok"], turn["meta"]["started"]) == (False, False)

    # A call that WAS announced and has no result is still "unknown".
    other = (await runtime.create_session({"model": "scripted"}, **ADMIN))["id"]
    owner = runtime.db.add_harness_turn(other, "assistant", tool_calls=[
        {"id": "call_b", "name": "read_file", "arguments": "{}"},
        {"id": "call_c", "name": "read_file", "arguments": "{}"}])
    runtime.db.add_harness_event(other, "tool_started", {
        "call_id": "call_b", "name": "read_file", TOOL_EVENT_STEP_KEY: owner["step_index"]})
    runtime._close_open_calls(other, "the run stopped", cause="internal_error")
    announced, never = tool_turns(runtime, other)
    assert "Whether this tool ran is unknown" in announced["content"]
    assert (announced["meta"]["ok"], announced["meta"]["started"]) == (None, True)
    assert never["content"].startswith("Not run: this tool was never started")
    assert (never["meta"]["ok"], never["meta"]["started"]) == (False, False)
    await _all_served(runtime, other)


# == conf12: an MCP tool schema JSON cannot write ==========================================


def _config():
    return parse({"nums": {"command": "fake-mcp"}}).servers[0]


@pytest.mark.parametrize("literal", ["1e999", "Infinity", "NaN", "-Infinity"])
def test_conf12_a_schema_with_a_non_finite_number_skips_the_tool(literal):
    """Through the SDK's own reader, as a tools/list line arrives: it turns
    1e999, Infinity and NaN into float inf or nan."""
    line = ('{"jsonrpc":"2.0","id":1,"result":{"tools":['
            '{"name":"pick","inputSchema":{"type":"object","properties":'
            '{"n":{"type":"number","maximum":%s}}}},'
            '{"name":"fine","inputSchema":{"type":"object","properties":'
            '{"n":{"type":"number","maximum":12}}}}]}}' % literal)
    message = types.JSONRPCMessage.model_validate_json(line)
    listed = types.ListToolsResult.model_validate(message.root.result)
    specs, skipped = build_tool_specs(_config(), listed.tools)
    assert [spec.name for spec in specs] == ["fine"]
    assert [row["name"] for row in skipped] == ["pick"]
    assert "NaN or Infinity" in skipped[0]["reason"]
    # What is offered can be frozen and sent.
    json.dumps([spec.input_schema for spec in specs], allow_nan=False)


@pytest.mark.parametrize("depth", [300, 5000])
def test_conf12_a_schema_nested_absurdly_deep_skips_the_tool(depth):
    schema: dict = {"type": "object", "properties": {}}
    cursor = schema["properties"]
    for _ in range(depth):
        cursor["p"] = {"type": "object", "properties": {}}
        cursor = cursor["p"]["properties"]
    tool = types.Tool.model_construct(name="deep", description="", inputSchema=schema,
                                      annotations=None)
    specs, skipped = build_tool_specs(_config(), [tool])
    assert specs == []
    assert "nested more than 64 levels" in skipped[0]["reason"]


@pytest.mark.parametrize("depth", [20, 31])
async def test_conf12_a_schema_the_client_offers_is_one_a_session_can_freeze(
        tmp_path, runtimes, monkeypatch, depth):
    """The two checks must agree: a schema build_tool_specs accepts (up to
    the bound for values kept exactly) is carried a few levels down in the
    list of all schemas, and create_session must neither refuse it nor cut
    part of it. depth 31 is the deepest that fits: each level here is two
    containers ({"properties": {"p": ...}}), 64 in all with the top."""
    isolate_home(monkeypatch, tmp_path)
    schema: dict = {"type": "object", "properties": {}}
    cursor = schema["properties"]
    for _ in range(depth):
        cursor["p"] = {"type": "object", "properties": {}}
        cursor = cursor["p"]["properties"]
    tool = types.Tool.model_construct(name="deep", description="", inputSchema=schema,
                                      annotations=None)
    config = parse({"fake": {"command": "fake-mcp"}}).servers[0]
    offered, skipped = build_tool_specs(config, [tool])
    assert [spec.name for spec in offered] == ["deep"] and skipped == []
    calls: list = []
    manager = _fake_mcp(calls)
    model = ScriptedModel([Reply(content="hi")])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        async def specs(names):
            return offered
        runtime._list_mcp_specs = specs
        view = await runtime.create_session({"model": "scripted", "mcp_servers": ["fake"]},
                                            **ADMIN)
        await runtime.send_message(view["id"], "go", **ADMIN)
        row = await wait_run_end(runtime, view["id"])
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        (sent,) = [t for t in model.payloads[0]["tools"]
                   if t["function"]["name"] == "mcp__fake__deep"]
        assert sent["function"]["parameters"] == offered[0].input_schema == schema
        _sendable(model)
    finally:
        await manager.close()


async def test_conf12_create_session_refuses_a_schema_it_could_not_send(
        tmp_path, runtimes, monkeypatch):
    """The backstop for any other source of schemas: never frozen."""
    isolate_home(monkeypatch, tmp_path)
    calls: list = []
    manager = _fake_mcp(calls)
    runtime = runtimes(tmp_path, ScriptedModel([]), mcp=manager)
    try:
        good = await manager.tools("fake")
        bad = dataclasses.replace(good[0], input_schema={
            "type": "object", "properties": {"n": {"type": "number", "maximum": math.inf}}})

        async def specs(names):
            return [bad]
        runtime._list_mcp_specs = specs
        with pytest.raises(HarnessError) as refused:
            await runtime.create_session({"model": "scripted", "mcp_servers": ["fake"]},
                                         **ADMIN)
        assert refused.value.status == 409 and "NaN or Infinity" in refused.value.message
        assert runtime.db.list_harness_sessions(limit=None) == []
    finally:
        await manager.close()


def test_conf12_a_structured_result_json_cannot_write_is_still_rendered():
    """After the tool ran, rendering its answer must not raise: the caller
    would report "whether the tool ran is unknown"."""
    deep: list = []
    cursor = deep
    for _ in range(3000):
        cursor.append([])
        cursor = cursor[0]
    result = types.CallToolResult.model_construct(
        content=[], isError=False,
        structuredContent={"n": math.nan, "deep": deep, "big": 10**5000})
    text, summary = render_call_result(result)
    assert '"n": "nan"' in text and ce.TOO_DEEP_SHOWN in text
    assert summary == [{"type": "structured", "chars": len(text)}]


# == conf13: the session list ==============================================================


async def test_conf13_the_session_list_serves_a_git_pin_that_is_not_utf8(
        tmp_path, repo, runtimes):
    """The pin a Linux GPU box gives for a .git that leads into a folder
    whose name is not UTF-8 (macOS cannot create one, so it is handed to
    the adapter)."""
    latin1 = b"/home/ubuntu/Donn\xe9es/repo/.git".decode("utf-8", "surrogateescape")
    pin = GitPin(latin1 + "/worktrees/wt", latin1, str(repo))

    def factory(session):
        return LocalWorkspaceAdapter(session["workspace_root"], git_pin=pin)

    runtime = runtimes(tmp_path, ScriptedModel([]), adapter_factory=factory)
    view = await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN)
    sid = view["id"]
    await _all_served(runtime, sid)
    (listed,) = runtime.list_sessions(role="admin")
    assert listed["git_pin"]["common_dir"] == "/home/ubuntu/Donn\\xe9es/repo/.git"
    # Only the served copy is changed: git needs the exact path.
    assert runtime.db.get_harness_session(sid)["git_pin"]["common_dir"] == latin1


# == conf14: two different names never look the same =======================================

# "\ud83d" + "\udce9" are the two halves of U+1F4E9: side by side they must
# not be listed like the real character, which is in the alphabet too.
_NAME_ALPHABET = ["a", "\\", "x", "e", "9", '"', "\n", " ", "\udce9", "\ud83d", "é",
                  "\U0001f4e9"]


def test_conf14_display_name_never_shows_two_names_the_same():
    """Exhaustive over every name of up to 4 characters from an alphabet
    that holds the characters the quoting itself uses."""
    shown: dict[str, str] = {}
    for length in range(0, 5):
        for letters in itertools.product(_NAME_ALPHABET, repeat=length):
            name = "".join(letters)
            text = ce.display_name(name)
            text.encode("utf-8")                                 # storable and sendable
            assert "\n" not in text                              # one name, one line
            assert shown.setdefault(text, name) == name, (shown[text], name, text)
            plain = not any(c in name for c in ('\\', '"', "\n", "\udce9", "\ud83d"))
            assert (text == name) if plain else (text[0] == text[-1] == '"')


def test_conf14_the_names_from_the_finding():
    latin1 = b"caf\xe9.txt".decode("utf-8", "surrogateescape")
    literal = "caf\\xe9.txt"
    assert ce.display_name(latin1) == '"caf\\xe9.txt"'
    assert ce.display_name(literal) == '"caf\\\\xe9.txt"'
    assert ce.display_name("plain name.txt") == "plain name.txt"
    assert ce.display_name("café.txt") == "café.txt"   # real UTF-8 is not quoted
    # The skeptic's wider pair: both hold a raw byte.
    one = b"a\\xe9\xe8".decode("utf-8", "surrogateescape")
    two = b"a\xe9\\xe8".decode("utf-8", "surrogateescape")
    assert ce.display_name(one) != ce.display_name(two)
    # Two halves side by side are not the character they would make.
    assert ce.display_name("\ud83d\udce9\\") != ce.display_name("\U0001f4e9\\")
    # display_text (for whole texts) leaves ordinary text alone, twice over.
    assert ce.display_text(literal) == literal
    assert ce.display_text(ce.display_text(latin1)) == ce.display_text(latin1)


async def test_conf14_two_commands_that_show_the_same_give_two_different_cards(
        tmp_path, runtimes, monkeypatch):
    """The finding's two commands. Text made storable cannot be told from
    text that was always like that, so the card whose command was changed
    for display says so (preview_notes); the other carries no note."""
    isolate_home(monkeypatch, tmp_path)
    runtime = runtimes(tmp_path, ScriptedModel([]))
    sid = (await runtime.create_session({"model": "scripted"}, **ADMIN))["id"]
    run = await runtime._prepare_run(runtime.db.get_harness_session(sid), 1)
    import asyncio
    cards = []
    for call_id, command in (("c1", "touch 'caf\udce9.txt'"), ("c2", "touch 'caf\\xe9.txt'")):
        preview = shell_preview(command=command, cwd="/w", sandbox="docker", risk="mutating")
        task = asyncio.ensure_future(run.gate.request(sid, 0, call_id, "run_shell",
                                                      "shell_mutating", preview))
        await wait_until(lambda: pending(runtime, sid))
        (card,) = pending(runtime, sid)
        cards.append(card["args"])
        runtime.db.decide_approval(card["id"], "denied")
        assert await task == "denied"
    byte_card, literal_card = cards
    assert byte_card["preview"]["command"] == literal_card["preview"]["command"] \
        == "touch 'caf\\xe9.txt'"
    assert any("not valid Unicode" in note for note in byte_card["preview_notes"])
    assert "preview_notes" not in literal_card
    await _all_served(runtime, sid)


async def test_conf14_the_reminder_lists_a_literal_and_a_latin1_name_apart(
        tmp_path, repo, runtimes):
    """The finding's repository: one file really named caf\\xe9.txt (a
    backslash in its name) and one named "caf" + byte E9 + ".txt"; both
    deleted, so git status lists two different names."""
    (repo / "caf\\xe9.txt").write_text("literal name\n")
    git_test(repo, "add", "caf\\xe9.txt")
    git_test(repo, "commit", "-q", "-m", "literal")
    _commit_latin1_names(repo, b"caf\xe9.txt")
    (repo / "caf\\xe9.txt").unlink()
    model = ScriptedModel([Reply(content="done"), Reply(content="again")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    await _all_served(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    reminder = model.payloads[0]["messages"][-1]["content"]
    lines = sorted(line.strip() for line in reminder.splitlines() if "caf" in line)
    assert lines == ['D "caf\\\\xe9.txt"', 'D "caf\\xe9.txt"']
    # The stored reminder renders the same bytes in the next request.
    await runtime.send_message(sid, "more", **ADMIN)
    await wait_run_end(runtime, sid)
    assert model.payloads[1]["messages"][:len(model.payloads[0]["messages"])] \
        == model.payloads[0]["messages"]
    _sendable(model)


def test_conf14_file_lists_are_listed_names():
    latin1 = b"caf\xe9.txt".decode("utf-8", "surrogateescape")
    literal = "caf\\xe9.txt"
    rows = runtime_module._listed_names([{"status": "M", "path": latin1},
                                         {"status": "M", "path": literal},
                                         {"path": None, "error": "stopped"}])
    assert rows == [{"status": "M", "path": '"caf\\xe9.txt"'},
                    {"status": "M", "path": '"caf\\\\xe9.txt"'},
                    {"path": None, "error": "stopped"}]
    assert runtime_module._listed_names([latin1, literal, "a b.txt"]) \
        == ['"caf\\xe9.txt"', '"caf\\\\xe9.txt"', "a b.txt"]
    assert runtime_module._listed_names(None) is None
    card = shell_preview(command="ls", cwd=".", sandbox="host", risk="read_only",
                         files_changed_by_session=[latin1, literal])
    assert card["files_changed_by_session"] == ['"caf\\xe9.txt"', '"caf\\\\xe9.txt"']
    block = ce.compaction_turn_content("## Goal\nx", [latin1, literal, "a\nb"], (0, 3))
    assert '- "caf\\xe9.txt"\n- "caf\\\\xe9.txt"\n- "a\\nb"\n' in block


# == the property test: any value, every intake ============================================

ODD_STRINGS = ["", "plain", "caf\udce9.txt", "half \ud83d emoji", "x\\xe9", "two\nlines",
               "sep arator", "café", "\U0001f600", "k" * 3000, '"quoted"', "nul\x00",
               "\udc80\udcff", "</tool_result>", "NaN", "Infinity"]
ODD_NUMBERS = [math.nan, math.inf, -math.inf, 0.5, -0.0, 1e308, 5e-324, 0, -1, 7,
               2**53, SQLITE_MAX, SQLITE_MAX + 1, -(2**63) - 1, 2**64, 10**400, -(10**400)]
BIG_FLOAT = "@@a float literal too large for a float@@"


def _random_value(rng: random.Random, *, tame: bool, depth: int = 0):
    """A random JSON value. tame=True leaves out what arguments are refused
    for (non-finite numbers, huge integers), so some calls really run."""
    roll = rng.random()
    if depth >= 5 or roll < 0.4:
        kind = rng.random()
        if kind < 0.4:
            return rng.choice(ODD_STRINGS)
        if kind < 0.8:
            number = rng.choice(ODD_NUMBERS)
            if tame and (isinstance(number, float) and not math.isfinite(number)
                         or abs(number) > 2**64):
                return 2**64
            return number
        if kind < 0.85 and not tame:
            return BIG_FLOAT
        return rng.choice([True, False, None])
    if roll < 0.7:
        return {rng.choice(ODD_STRINGS)[:40]: _random_value(rng, tame=tame, depth=depth + 1)
                for _ in range(rng.randint(0, 4))}
    return [_random_value(rng, tame=tame, depth=depth + 1) for _ in range(rng.randint(0, 4))]


def _json_text(value, rng: random.Random, *, deep: int = 0) -> str:
    """`value` as the JSON text a model or a server could send: Python's
    writer with NaN and Infinity as bare tokens, lone surrogates as
    escapes, 1e999 for the placeholder, and `deep` extra levels around it
    (written by hand: json.dumps cannot write 5,000 levels)."""
    text = json.dumps(value).replace(json.dumps(BIG_FLOAT), rng.choice(["1e999", "-1E400"]))
    if deep and rng.random() < 0.5:
        return "[" * deep + text + "]" * deep
    return '{"k":' * deep + text + "}" * deep


def _deep_python(value, depth: int):
    """`value` inside `depth` lists, built without recursion."""
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("seed", range(40))
def test_property_the_one_rule_holds_for_any_value(seed):
    """Pure and fast: whatever comes in, what comes out can be held."""
    rng = random.Random(seed)
    value = _random_value(rng, tame=False)
    value = _deep_python(value, rng.choice([0, 0, 3, 99, 100, 101, 700, 5000]))
    if rng.random() < 0.3:
        value = {"wide": [value] * 3, "huge": 10 ** rng.choice([400, 4299, 5000])}
    out = ce.storable_value(value)
    text = json.dumps(out, allow_nan=False, ensure_ascii=False)
    text.encode("utf-8")
    assert ce.storable_value(out) == out
    # sqlite takes it as the JSON text every harness column stores it as.
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE t (data TEXT, n INTEGER)")
        for number in ODD_NUMBERS + ["7", None, True]:
            conn.execute("INSERT INTO t VALUES (?, ?)", (text, ce.reported_count(number)))
        assert json.loads(conn.execute("SELECT data FROM t").fetchone()[0]) == out
    # Arguments: the exact value, or a refusal. Never an altered value.
    argument_text = _json_text(_random_value(rng, tame=rng.random() < 0.5), rng,
                               deep=rng.choice([0, 0, 2, 98, 150, 5000]))
    try:
        parsed = ce.loads_arguments(argument_text)
    except ValueError:
        parsed = None
    else:
        assert ce.unholdable(parsed) is None
        json.dumps(parsed, allow_nan=False)
        assert parsed == json.loads(argument_text)
    # A listed name is storable, on one line, and reversible enough to
    # tell any two apart (the exhaustive test above proves the last part).
    name = rng.choice(ODD_STRINGS) + rng.choice(ODD_STRINGS)
    shown = ce.display_name(name)
    shown.encode("utf-8")
    assert "\n" not in shown and " " not in shown


def _reaches_the_server(argument_text: str) -> bool:
    """The rule for an MCP call, said once more from the outside: it is
    sent exactly when its arguments can be kept exactly (ce.loads_arguments)
    and written as strict UTF-8 JSON (no lone surrogate)."""
    try:
        value = ce.loads_arguments(argument_text)
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ValueError:              # not JSON, refused, or a UnicodeEncodeError
        return False
    return isinstance(value, dict)


@pytest.mark.parametrize("seed", range(12))
async def test_property_any_value_through_every_intake_of_a_real_run(
        tmp_path, repo, runtimes, monkeypatch, seed):
    """One real session per seed. Random values come in as: an MCP tool's
    schema and description (the frozen tools), the arguments of an
    auto-approved and of an asked MCP call (so also the approval preview
    and the tool_started event), the server's usage object, an MCP
    result's text and its content summary (tool data), git's file names
    (the reminder), a model reply and a model server's error message.
    Whatever they hold, both runs end in a normal status, every call is
    answered truthfully (it ran, or it was refused; never "unknown"), and
    every view can be written as strict UTF-8 JSON."""
    rng = random.Random(1000 + seed)
    tame = seed % 2 == 0

    def args_text(path: str) -> str:
        blob = _json_text(_random_value(rng, tame=tame), rng,
                          deep=0 if tame else rng.choice([0, 0, 5, 70, 150, 600, 5000]))
        return '{"path": "%s", "blob": %s}' % (path, blob)

    def usage_text() -> str:
        prompt = rng.choice(["11", "18446744073709551616", "-1", "NaN", '"x"', "true",
                             "1e999", "2.5"])
        completion = rng.choice(["3", "1" + "0" * 400, "null", "-Infinity", "1e999", "[]"])
        extra = _json_text(_random_value(rng, tame=False), rng,
                           deep=rng.choice([0, 0, 5, 150, 600, 5000]))
        return ('{"prompt_tokens": %s, "completion_tokens": %s, "prompt_tokens_details": '
                '{"cached_tokens": %s}, "extra": %s}' % (prompt, completion, prompt, extra))

    # git's names, as workspace.git_status hands them over.
    names = [rng.choice(ODD_STRINGS) + rng.choice(["", "\\xe9", "\udce8"]) for _ in range(4)]

    async def fake_status(adapter):
        return {"entries": [{"xy": " M", "path": name} for name in names]}
    monkeypatch.setattr(runtime_module, "git_status", fake_status)

    calls: list = []
    manager = _fake_mcp(calls)
    real_call = manager.call

    async def call_by_name(server, tool, args, timeout=None, *, on_dispatch=None):
        # The MCP result intake: the server's own text and its summary.
        # (The harness calls a frozen tool by its own name, round 12.)
        result = await real_call(server, tool, args, timeout, on_dispatch=on_dispatch)
        return McpCallResult(result.ok, result.text + rng.choice(ODD_STRINGS),
                             [{"type": "text", "odd": _random_value(rng, tame=False)},
                              _deep_python(math.nan, rng.choice([1, 300]))],
                             result.error_kind)
    manager.call = call_by_name

    # The MCP schema intake: one more listed tool whose schema holds a
    # random value, through the real build_tool_specs. It is offered or
    # skipped with a reason; offered, it is frozen into the session.
    odd_schema = {"type": "object", "properties": {"blob": {
        "description": rng.choice(ODD_STRINGS),
        "default": _deep_python(_random_value(rng, tame=tame), rng.choice([0, 3, 60, 300]))}}}
    odd_tool = types.Tool.model_construct(name="odd", description=rng.choice(ODD_STRINGS),
                                          inputSchema=odd_schema, annotations=None)
    config = parse({"fake": {"command": "fake-mcp", "auto_approve": ["echo"]}}).servers[0]
    offered, skipped = build_tool_specs(config, [odd_tool])
    assert len(offered) + len(skipped) == 1 and all(row["reason"] for row in skipped)

    model = RawModel(max_model_len=WINDOW)
    one, two = args_text("one"), args_text("two")
    model.push(
        Reply(tool_calls=[call("mcp__fake__echo", one)], usage=model.raw(usage_text())),
        Reply(content=rng.choice(ODD_STRINGS),
              tool_calls=[call("mcp__fake__ask", two),
                          call("read_file", args_text("README.md"))],
              usage=model.raw(usage_text())),
        Reply(content="first run done " + rng.choice(ODD_STRINGS),
              reasoning=rng.choice(ODD_STRINGS), usage=model.raw(usage_text())),
        Reply(error="the server said " + rng.choice(ODD_STRINGS) + " NaN 1e999", status=400))
    runtime = runtimes(tmp_path, model, mcp=manager)
    listed = runtime._list_mcp_specs

    async def specs(names):
        return await listed(names) + offered
    runtime._list_mcp_specs = specs
    log = EventLog(runtime.db)
    try:
        view = await runtime.create_session(
            {"model": "scripted", "mcp_servers": ["fake"], **local(repo)}, **ADMIN)
        sid = view["id"]
        assert ("mcp__fake__odd" in view["tool_names"]) == bool(offered)
        await runtime.send_message(sid, "go", **ADMIN)
        # The asked call waits for a human, unless its arguments were refused.
        await wait_until(lambda: pending(runtime, sid) or not runtime.is_running(sid))
        await _all_served(runtime, sid)
        for card in pending(runtime, sid):
            assert runtime.db.decide_approval(card["id"], "approved")
        row = await wait_run_end(runtime, sid)
        await _all_served(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        # Every call got exactly one real answer: it ran, or it was refused
        # with the tool not run. None is "whether it ran is unknown".
        turns = tool_turns(runtime, sid)
        assert len(turns) == 3
        for turn in turns:
            assert "synthetic" not in turn["meta"], turn
            assert turn["meta"]["ok"] in (True, False), turn
        # A call reached the server exactly when the rule says it can be
        # kept and sent as the model wrote it.
        expected = [name for name, text in (("echo", one), ("ask", two))
                    if _reaches_the_server(text)]
        assert [name for name, _ in calls] == expected
        # The counts the runtime keeps are counts sqlite holds.
        assert 0 <= row["tokens_used"] <= SQLITE_MAX
        for turn in assistant_turns(runtime, sid):
            assert turn["cached_tokens"] is None or 0 <= turn["cached_tokens"] <= SQLITE_MAX

        # Second run: the model server answers with an error.
        await runtime.send_message(sid, "more", **ADMIN)
        row = await wait_run_end(runtime, sid)
        await _all_served(runtime, sid)
        assert (row["status"], row["status_reason"]) == ("failed", "model_error"), row
        assert "internal error" not in (row["last_error"] or "")
        _sendable(model)
        # Nothing written to the event table needs the read-side net.
        for _sid, _kind, data in log.rows:
            json.dumps(data, allow_nan=False, ensure_ascii=False).encode("utf-8")
    finally:
        await manager.close()


@pytest.mark.parametrize("seed", range(6))
async def test_property_any_value_in_a_summarizer_reply(tmp_path, repo, runtimes, seed):
    """The summary intake: the summarizer's text and its usage object (a
    plain chat completion, read apart from the streaming path)."""
    rng = random.Random(2000 + seed)
    summary = ("## Goal\nRead " + rng.choice(ODD_STRINGS) + "\n## Decisions and facts "
               "established\n" + rng.choice(ODD_STRINGS) + "\n## Work done\nRead it.\n"
               "## Current plan / next steps\nGo on.\n## Open problems\nNone")
    usage = {"prompt_tokens": rng.choice(ODD_NUMBERS), "completion_tokens": rng.choice(ODD_NUMBERS),
             "extra": _deep_python(_random_value(rng, tame=False), rng.choice([0, 300]))}
    runtime, model, sid, row = await _compacting_session(
        tmp_path, repo, runtimes, summaries=[Reply(content=summary, usage=usage)])
    await _all_served(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert 0 <= row["tokens_used"] <= SQLITE_MAX
    assert [t for t in runtime.db.list_harness_turns(sid) if t["role"] == "compaction"]
    _sendable(model)
