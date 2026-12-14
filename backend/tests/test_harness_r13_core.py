"""Phase 119, review round 13: regression tests for the runtime ("core") findings.

- conf0: after a restart (or in a fork) a frozen MCP tool's own name was
  taken from a listing the server had cut short (a repeated pagination
  cursor, or more than MAX_TOOL_PAGES pages). On a cut list "exactly one
  listed tool has this name" cannot be told, so a namesake on an early
  page ran in place of the frozen tool, which the server still had past
  the cut. A cut listing now resolves nothing. Same class, swept: a call
  without a restart, refused because the name is not in a cut listing,
  said the server "does not offer" the tool.
- contested1: the restart/fork lookup compared every frozen tool with
  every listed name (N*M sanitizing passes on the event loop). It is one
  pass over the listing now.
- contested0: after a restart, a tool the server still lists but whose
  current schema cannot be offered was refused as "no longer offers this
  tool". It is still refused (the stricter answer), with the true reason.
- conf3: a "did not run" shell result (the GPU box's login profile never
  handed control back) also said processes "the command left running"
  were stopped. The command never ran: those processes are the login
  shell's, and the text now says so.

Round 14 changed two things these tests assert (the new truth, not a
weaker check):
- a start mark still set means "whether the command ran is not known"
  (the command may have rewritten the mark), so the conf3 leftover notes
  name no one: neither the command nor the login shell;
- the restart refusals describe the listing as "srv's tool list (as read
  when Manifold connected to it)", since it is read once per connection,
  where they said "still lists" / "no longer lists".

Everything runs against a ScriptedModel, in-memory MCP servers, a local
bash standing in for the GPU box and a temp SQLite file. No network, no
Docker, no real SSH.
"""

from __future__ import annotations

from types import SimpleNamespace

import mcp.types as types
import pytest
from mcp.server.lowlevel import Server

from app.harness import mcp_client
from app.harness import runtime as runtime_module
from app.harness.tools import shell
from tests.harness_support import ScriptedModel, isolate_home, wait_until
from tests.test_harness_mcp_client import make_manager
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    audits,
    runtimes,
    tool_turns,
)
from tests.test_harness_r12_core import SCHEMA, call_frozen, mcp_session, relist, remapping_server
from tests.test_harness_r12_workspace import _box, _execute


# == conf0: a cut listing resolves nothing ===================================================


def paged_server(state: dict):
    """An in-memory MCP server that pages its tools: state["pages"] is a
    list of pages (lists of names). With state["repeat"] set it repeats the
    cursor of page 1 (a server bug), so a client that follows cursors stops
    there. Every call is recorded in state["ran"]."""
    def factory():
        low = Server("srv")

        @low.list_tools()
        async def list_tools(req: types.ListToolsRequest):
            pages = state["pages"]
            cursor = req.params.cursor if req is not None and req.params is not None else None
            index = int(cursor) if cursor else 0
            names = pages[index] if index < len(pages) else []
            following = None
            if index + 1 < len(pages):
                following = "1" if state.get("repeat") else str(index + 1)
            tools = [types.Tool(name=name, description=f"about {name}", inputSchema=SCHEMA)
                     for name in names]
            return types.ListToolsResult(tools=tools, nextCursor=following)

        @low.call_tool()
        async def call_tool(name, arguments):
            state["ran"].append(name)
            return [types.TextContent(type="text", text=f"ran {name}")]
        return low
    return factory


async def paged_session(runtimes, tmp_path, state):
    """A session created while srv lists only 'fs.read' (so the frozen own
    name is fs.read), with both spellings auto-approved so nothing waits."""
    manager, connectors = make_manager(
        {"srv": {"command": "x", "auto_approve": ["fs.read", "fs_read"]}},
        {"srv": paged_server(state)})
    model = ScriptedModel()
    runtime = runtimes(tmp_path, model, mcp=manager)
    sid = (await runtime.create_session({"model": "scripted", "mcp_servers": ["srv"]},
                                        **ADMIN))["id"]
    return runtime, model, manager, connectors, sid


async def repage(manager, connectors, state, pages, *, repeat):
    """The server is upgraded: it pages `pages` from now on."""
    state["pages"], state["repeat"] = pages, repeat
    connectors.drop("srv")
    await wait_until(lambda: not manager._conns["srv"].alive)


async def test_conf0_after_a_restart_a_cut_listing_runs_no_namesake(tmp_path, runtimes):
    state = {"pages": [["fs.read"]], "ran": []}
    runtime, model, manager, connectors, sid = await paged_session(runtimes, tmp_path, state)
    try:
        # fs_read (new) is on page 0; fs.read (the frozen tool) is on page
        # 2, past the repeated cursor.
        await repage(manager, connectors, state, [["fs_read"], ["other"], ["fs.read"]],
                     repeat=True)
        runtime._mcp_specs.pop(sid)        # what a restart forgets
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed", (row["status"], row["status_reason"])
        assert state["ran"] == [], "a namesake ran in place of the frozen tool"
        assert audits(runtime, "harness_mcp_call") == []
        text = tool_turns(runtime, sid)[-1]["content"]
        assert "tool list was cut" in text, text
        assert "repeated a pagination cursor" in text, text
        assert "no longer offers" not in text and "no longer lists" not in text, text

        # The server pages correctly again: both namesakes are seen, and
        # the call is refused as ambiguous (round 12), never guessed.
        await repage(manager, connectors, state, [["fs_read"], ["other"], ["fs.read"]],
                     repeat=False)
        row = await call_frozen(runtime, model, sid)
        assert state["ran"] == []
        assert "more than one tool" in tool_turns(runtime, sid)[-1]["content"]
    finally:
        await manager.close()


async def test_conf0_a_listing_cut_at_the_page_limit_resolves_nothing(
        tmp_path, runtimes, monkeypatch):
    """The other way a listing is cut: a correct server with more pages
    than the client reads."""
    monkeypatch.setattr(mcp_client, "MAX_TOOL_PAGES", 2)
    state = {"pages": [["fs.read"]], "ran": []}
    runtime, model, manager, connectors, sid = await paged_session(runtimes, tmp_path, state)
    try:
        await repage(manager, connectors, state, [["fs_read"], ["other"], ["fs.read"]],
                     repeat=False)
        runtime._mcp_specs.pop(sid)
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == []
        text = tool_turns(runtime, sid)[-1]["content"]
        assert "tool list was cut" in text and "more than 2 pages" in text, text
    finally:
        await manager.close()


async def test_conf0_a_cut_listing_that_shows_the_tool_still_does_not_resolve_it(
        tmp_path, runtimes):
    """Deliberately strict: the frozen tool is on page 0, but a namesake
    may sit past the cut, so "exactly one" cannot be told either way. The
    next run after a reconnect (repage drops the connection), from a
    complete listing, resolves it. Without a reconnect the list is not read
    again: test_harness_r14_core covers that."""
    state = {"pages": [["fs.read"]], "ran": []}
    runtime, model, manager, connectors, sid = await paged_session(runtimes, tmp_path, state)
    try:
        await repage(manager, connectors, state, [["fs.read"], ["other"], ["more"]],
                     repeat=True)
        runtime._mcp_specs.pop(sid)
        await call_frozen(runtime, model, sid)
        assert state["ran"] == []
        assert "tool list was cut" in tool_turns(runtime, sid)[-1]["content"]

        await repage(manager, connectors, state, [["fs.read"], ["other"], ["more"]],
                     repeat=False)
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == ["fs.read"]
    finally:
        await manager.close()


async def test_conf0_a_cut_listing_with_two_namesakes_is_still_ambiguous(tmp_path, runtimes):
    """Two namesakes on the part that was read settle it: more than one."""
    state = {"pages": [["fs.read"]], "ran": []}
    runtime, model, manager, connectors, sid = await paged_session(runtimes, tmp_path, state)
    try:
        await repage(manager, connectors, state, [["fs_read", "fs.read"], ["other"], ["x"]],
                     repeat=True)
        runtime._mcp_specs.pop(sid)
        await call_frozen(runtime, model, sid)
        assert state["ran"] == []
        text = tool_turns(runtime, sid)[-1]["content"]
        assert "more than one tool" in text, text
    finally:
        await manager.close()


async def test_conf0_without_a_restart_a_cut_listing_is_not_called_a_removal(
        tmp_path, runtimes):
    """Same class (a claim made from a cut listing): the frozen tool is past
    the cut, so the call is refused, but "does not offer" (it may have been
    removed) cannot be said: it was not in the part that could be read."""
    state = {"pages": [["fs.read"]], "ran": []}
    runtime, model, manager, connectors, sid = await paged_session(runtimes, tmp_path, state)
    try:
        await repage(manager, connectors, state, [["fs_read"], ["other"], ["fs.read"]],
                     repeat=True)
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == []
        result = tool_turns(runtime, sid)[-1]
        assert result["meta"]["ok"] is False
        assert "does not offer" not in result["content"], result["content"]
        assert "cannot be told" in result["content"], result["content"]
        assert "repeated a pagination cursor" in result["content"], result["content"]
    finally:
        await manager.close()


async def test_conf0_a_complete_listing_still_says_does_not_offer(tmp_path, runtimes):
    """Control: on a complete listing the round-12 text is unchanged."""
    state = {"pages": [["fs.read"]], "ran": []}
    runtime, model, manager, connectors, sid = await paged_session(runtimes, tmp_path, state)
    try:
        await repage(manager, connectors, state, [["fs_read"], ["other"]], repeat=False)
        await call_frozen(runtime, model, sid)
        assert state["ran"] == []
        assert "does not offer a tool named 'fs.read'" in tool_turns(runtime, sid)[-1]["content"]
    finally:
        await manager.close()


async def test_conf0_listing_reports_a_cut(tmp_path):
    state = {"pages": [["a"], ["b"], ["c"]], "ran": [], "repeat": True}
    manager, _ = make_manager({"srv": {"command": "x"}}, {"srv": paged_server(state)})
    try:
        listing = await manager.listing("srv")
        assert listing.listed_names == ["a", "b"]
        assert "repeated a pagination cursor" in listing.cut
        state["repeat"] = False
    finally:
        await manager.close()
    manager, _ = make_manager({"srv": {"command": "x"}}, {"srv": paged_server(state)})
    try:
        listing = await manager.listing("srv")
        assert listing.listed_names == ["a", "b", "c"] and listing.cut is None
    finally:
        await manager.close()


# == contested1: the restart lookup is one pass over the listing =============================


async def test_cont1_the_restart_lookup_is_linear_in_the_listing(tmp_path, runtimes, monkeypatch):
    count = 80
    state = {"listed": [(f"t.{i}", "") for i in range(count)], "ran": []}
    manager, _ = make_manager({"srv": {"command": "x", "auto_approve": []}},
                              {"srv": remapping_server(state)})
    runtime = runtimes(tmp_path, ScriptedModel(), mcp=manager)
    try:
        sid = (await runtime.create_session({"model": "scripted", "mcp_servers": ["srv"]},
                                            **ADMIN))["id"]
        session = runtime._session_or_404(sid)
        real = runtime_module.namespaced_tool_name
        calls = []

        def counting(server, tool):
            calls.append(tool)
            return real(server, tool)
        monkeypatch.setattr(runtime_module, "namespaced_tool_name", counting)
        runtime._mcp_specs.pop(sid)        # what a restart or a fork starts with
        specs = await runtime._session_mcp_specs(session)
        assert len(calls) <= count, f"{len(calls)} sanitizing passes for {count} tools"
        # Same answers as before: every tool resolves to its own name.
        assert sorted(s.name for s in specs.values() if s.unresolved is None) == sorted(
            f"t.{i}" for i in range(count))
    finally:
        await manager.close()


# == contested0: a tool listed but not offerable is refused with the true reason =============


def schema_server(state: dict):
    def factory():
        low = Server("srv")

        @low.list_tools()
        async def list_tools(req=None):
            tools = [types.Tool(name="fs.read", description="d", inputSchema=state["schema"])]
            return types.ListToolsResult(tools=tools) if req is not None else tools

        @low.call_tool()
        async def call_tool(name, arguments):
            state["ran"].append(name)
            return [types.TextContent(type="text", text=f"ran {name}")]
        return low
    return factory


@pytest.mark.parametrize("schema, reason", [
    ({"type": "array"}, "not an object"),
    ({"type": "object", "properties": {"n": {"type": "integer", "maximum": 10 ** 400}}},
     "input schema holds"),
])
async def test_cont0_a_listed_tool_whose_schema_cannot_be_offered_says_so(
        tmp_path, runtimes, schema, reason):
    state = {"schema": SCHEMA, "ran": []}
    manager, connectors = make_manager({"srv": {"command": "x", "auto_approve": ["fs.read"]}},
                                       {"srv": schema_server(state)})
    model = ScriptedModel()
    runtime = runtimes(tmp_path, model, mcp=manager)
    sid = (await runtime.create_session({"model": "scripted", "mcp_servers": ["srv"]},
                                        **ADMIN))["id"]
    try:
        state["schema"] = schema
        connectors.drop("srv")
        await wait_until(lambda: not manager._conns["srv"].alive)
        runtime._mcp_specs.pop(sid)
        row = await call_frozen(runtime, model, sid)
        assert row["status"] == "completed"
        assert state["ran"] == []
        text = tool_turns(runtime, sid)[-1]["content"]
        assert "no longer offers" not in text and "no longer lists" not in text, text
        assert "(as read when Manifold connected to it) has the tool ('fs.read')" in text, \
            text
        assert reason in text, text
    finally:
        await manager.close()


async def test_cont0_a_tool_the_server_dropped_says_its_list_does_not_have_it(tmp_path,
                                                                              runtimes):
    state = {"listed": [("fs.read", "read only")], "ran": []}
    runtime, model, manager, connectors, sid = await mcp_session(
        runtimes, tmp_path, state, ["fs.read"])
    try:
        await relist(manager, connectors, state, [("other", "x")])
        runtime._mcp_specs.pop(sid)
        await call_frozen(runtime, model, sid)
        assert state["ran"] == []
        text = tool_turns(runtime, sid)[-1]["content"]
        assert ("srv's tool list (as read when Manifold connected to it) does not "
                "have this tool") in text, text
    finally:
        await manager.close()


# == conf3: a start-unseen shell result blames nothing on the command =========================


@pytest.fixture
def _home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _result(**fields):
    base = {"start_unseen": None, "leftover_stopped": None, "escaped": None}
    base.update(fields)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("fields", [
    {"leftover_stopped": True},
    {"leftover_stopped": False},
    {"escaped": True},
    {"leftover_stopped": True, "escaped": True},
])
def test_conf3_the_leftover_note_of_a_start_unseen_result_names_no_one(fields):
    note = shell._leftover_note(_result(start_unseen="whether ...", **fields))
    assert note.startswith("\n[")
    assert "the command left" not in note and "the command started" not in note, note
    # Round 14: who started them is not known either.
    assert "login shell started" not in note, note
    # The same flags on a command that ran keep the round-12 text.
    ran = shell._leftover_note(_result(**fields))
    assert "the command" in ran


async def test_conf3_run_shell_and_verify_name_no_one_for_the_leftover_processes(
        tmp_path, _home):
    root, adapter, _, _ = _box(tmp_path, "sleep 30 &\nexec /bin/sh\n")
    output, _ = await _execute(adapter, tmp_path, "run_shell", "rm README.md && echo removed")
    assert (root / "README.md").exists()
    assert output.text.startswith("whether the command ran is not known"), output.text
    assert "the command left" not in output.text, output.text
    assert "[processes left running in the background were stopped" in output.text, \
        output.text
    assert output.data["leftover_stopped"] is True and output.data["started"] is None

    output, _ = await _execute(adapter, tmp_path, "verify_workspace", "python3 -m pytest -q")
    assert output.text.startswith("NO VERDICT ("), output.text
    assert "the command left" not in output.text, output.text
    assert "[processes left running in the background were stopped" in output.text, \
        output.text


async def test_conf3_a_command_that_ran_keeps_its_leftover_note(tmp_path, _home):
    _, adapter, _, _ = _box(tmp_path, "echo welcome\n")
    output, _ = await _execute(adapter, tmp_path, "run_shell", "sleep 30 & echo hi")
    assert output.text.startswith("exit 0\n[processes the command left running"), output.text
