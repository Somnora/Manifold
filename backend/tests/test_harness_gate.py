"""Phase 119 gate items that had no test able to fail, through the runtime.

The round-1 review found four guarantees from the brief's verification gate
(and owner decision 4) that the shipped code keeps, but that no test would
notice losing. Each test below drives the REAL path (HarnessRuntime, or the
real app for the route test) with ScriptedModel/FakeGateway from
tests/harness_support.py, and was checked to FAIL under the mutation named
in its section comment:

1. Serialized mutating calls. Two edits of one file in one reply must run
   one after the other, each on the bytes the previous one wrote, and each
   prepared only after the previous one ran. (Mutations: run consecutive
   mutating calls together with asyncio.gather; prepare every call of the
   reply up front.)
2. Compaction keeps the newest turns verbatim after the summary. (Mutation:
   summarize the kept tail too, so the request after a compaction is only
   [system, summary].)
3. Reasoning streams live, both as reasoning_content and as <think> tags in
   the content. Observed WHILE the model is still streaming: the scripted
   reply hangs after its text, and the deltas must already be on the
   durable feed (and the long-poll route) before it is released.
   (Mutations: hold every delta until the reply ends; turn <think>
   splitting off in native mode or in fallback mode.)
4. An MCP server's readOnlyHint is shown but never trusted (owner decision
   4): a tool the server calls read-only, not listed under auto_approve,
   still asks a human, and a denial means the server is never called.
   (Mutations: treat the hint as auto-approval in mcp_tools.prepare, in the
   runtime's spec rebuild, or in the server listing.)

Two more of the same classes: shell output must reach the feed while the
command still runs (mutation: hold tool output until the tool returns), and
a tool the admin removed from auto_approve must ask on the next run
(mutation: keep the auto-approval the session was created with).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient
from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session

from app.gateway_middleware import estimate_tokens
from app.harness import context_engine as ce
from app.harness.mcp_client import McpClientManager, McpToolSpec, load_mcp_config
from app.harness.tools.mcp_tools import mcp_tool
from app.harness.workspace import LocalWorkspaceAdapter, NullWorkspace
from tests.harness_support import (
    FakeGateway,
    Reply,
    ScriptedModel,
    build_harness_app,
    build_runtime,
    call,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    tool_session,
    wait_run_end,
    wait_until,
)

ADMIN = {"principal": "root-admin", "role": "admin"}


@pytest.fixture
async def runtimes():
    """make(tmp_path, model, **overrides) -> HarnessRuntime; every runtime is
    stopped and its database closed at the end, even when a test fails."""
    made = []

    def make(tmp_path, model=None, **overrides):
        runtime = build_runtime(tmp_path, model, **overrides)
        made.append(runtime)
        return runtime
    yield make
    for runtime in made:
        await runtime.stop()
    for runtime in made:
        runtime.db.close()


async def start(runtime, message: str, **req) -> str:
    view = await runtime.create_session({"model": "scripted", **req}, **ADMIN)
    await runtime.send_message(view["id"], message, **ADMIN)
    return view["id"]


def local(repo) -> dict:
    return {"workspace_kind": "local", "workspace_root": str(repo)}


def turns_of(runtime, sid: str, role: str | None = None) -> list[dict]:
    return [t for t in runtime.db.list_harness_turns(sid) if role in (None, t["role"])]


def fallback_call(name: str, arguments: dict) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


# == 1. serialized mutating calls ========================================================
#
# Mutation P1 (runtime._execute_batch): prepare a run of consecutive
# mutating calls up front and run them with asyncio.gather. Mutation P2:
# prepare every call of the reply before running any (still one at a time).


READ_HOLD_SECONDS = 0.2


class StaleWindowAdapter(LocalWorkspaceAdapter):
    """Reads the bytes FIRST and only then waits before handing them over.

    That wait is the window in which an overlapping edit would read the same
    old bytes, so two edits that ran together always lose one of them.
    (Waiting before the read, as the runtime tests' SlowReadAdapter does,
    lets a race pass by luck.) Logs every read and write of the workspace:
    (kind, file name, started, ended, text written or None)."""

    def __init__(self, root, log: list):
        super().__init__(root)
        self.log = log

    async def read_bytes(self, path, *, max_bytes):
        started = time.monotonic()
        result = await super().read_bytes(path, max_bytes=max_bytes)
        await asyncio.sleep(READ_HOLD_SECONDS)
        self.log.append(("read", os.path.basename(path), started, time.monotonic(), None))
        return result

    async def write_text(self, path, text):
        started = time.monotonic()
        await super().write_text(path, text)
        self.log.append(("write", os.path.basename(path), started, time.monotonic(), text))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    return make_git_repo(tmp_path / "repo", {
        "README.md": "hello\n", "f.txt": "one two three\n", "g.txt": "start\n"})


async def test_edits_of_one_file_in_one_reply_run_one_at_a_time_and_none_is_lost(
        tmp_path, repo, runtimes):
    log: list = []
    model = ScriptedModel([
        Reply(tool_calls=[
            call("edit_file", {"path": "f.txt", "old_text": "one", "new_text": "ONE"}, id="e1"),
            call("edit_file", {"path": "f.txt", "old_text": "two", "new_text": "TWO"}, id="e2"),
            call("edit_file", {"path": "f.txt", "old_text": "three", "new_text": "THREE"},
                 id="e3"),
            call("read_file", {"path": "f.txt"}, id="r1"),
        ]),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model,
                       adapter_factory=lambda s: StaleWindowAdapter(s["workspace_root"], log))
    sid = await start(runtime, "capitalize the words", **local(repo))
    row = await wait_run_end(runtime, sid, timeout=30)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])

    # Every edit landed: none was built on bytes another edit had replaced.
    assert (repo / "f.txt").read_text() == "ONE TWO THREE\n"
    writes = [entry for entry in log if entry[0] == "write" and entry[1] == "f.txt"]
    assert [text for *_, text in writes] == [
        "ONE two three\n", "ONE TWO three\n", "ONE TWO THREE\n"], \
        "each edit wrote on top of the previous one, in call order"
    reads = [entry for entry in log if entry[0] == "read" and entry[1] == "f.txt"]
    for earlier, later in zip(writes, writes[1:]):
        assert later[2] >= earlier[3], "the next write waited for the previous one"
        assert any(r[2] >= earlier[3] and r[3] <= later[2] for r in reads), \
            "the next edit read the file again after the previous write"

    # Results are persisted in call order, all ok, and the read saw all three.
    results = turns_of(runtime, sid, "tool")
    assert [t["tool_call_id"] for t in results] == ["e1", "e2", "e3", "r1"]
    assert [t["meta"]["ok"] for t in results] == [True] * 4
    for edit in results[:3]:
        assert edit["content"].startswith("Edited f.txt: replaced 1 occurrence")
    assert "ONE TWO THREE" in results[3]["content"]
    # DESIGN 11.4: one checkpoint for the step, before its first mutating call.
    assert len(runtime.db.list_harness_checkpoints(sid)) == 1


async def test_a_mutating_call_is_prepared_only_after_the_one_before_it_ran(
        tmp_path, repo, runtimes):
    # Each call's old_text exists only once the call before it has run, so a
    # call prepared early (against the file as it was) would be refused.
    model = ScriptedModel([
        Reply(tool_calls=[
            call("write_file", {"path": "g.txt", "content": "draft\n"}, id="w1"),
            call("edit_file", {"path": "g.txt", "old_text": "draft", "new_text": "final"},
                 id="e1"),
            call("edit_file", {"path": "g.txt", "old_text": "final", "new_text": "FINAL"},
                 id="e2"),
        ]),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "rewrite g.txt", **local(repo))
    row = await wait_run_end(runtime, sid, timeout=30)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert (repo / "g.txt").read_text() == "FINAL\n"
    results = turns_of(runtime, sid, "tool")
    assert [t["tool_call_id"] for t in results] == ["w1", "e1", "e2"]
    assert [t["meta"]["ok"] for t in results] == [True] * 3, [t["content"] for t in results]


# == 2. compaction keeps the newest turns verbatim =========================================
#
# Mutation A2c (runtime._compact): right after `to_summarize, kept = plan`,
# `to_summarize, kept = to_summarize + kept, []`. The request after the
# compaction then holds only [system, summary], and the model has lost its
# newest tool call and that call's result.

READS_BEFORE_COMPACTION = 11
READS_AFTER_COMPACTION = 1


def _long_files() -> dict[str, str]:
    files = {"README.md": "# demo\n"}
    for n in range(READS_BEFORE_COMPACTION + READS_AFTER_COMPACTION):
        files[f"src/f{n:02d}.txt"] = "".join(
            f"file {n:02d} line {i:02d}: the quick brown fox jumps\n" for i in range(30))
    return files


def _read_reply(n: int, tool_mode: str) -> Reply:
    args = {"path": f"src/f{n:02d}.txt"}
    if tool_mode == "fallback":
        return Reply(content=f"Reading file {n}.\n" + fallback_call("read_file", args))
    return Reply(content=f"Reading file {n}.", tool_calls=[call("read_file", args,
                                                                id=f"c{n:02d}")])


@pytest.mark.parametrize("tool_mode", ["native", "fallback"])
async def test_compaction_keeps_the_newest_turns_verbatim_after_the_summary(
        tmp_path, monkeypatch, runtimes, tool_mode):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "repo", _long_files())
    holder: dict = {}
    last_before = READS_BEFORE_COMPACTION - 1

    def shrink_window_then_read(payload: dict) -> Reply:
        # This request is the last one before the compaction: shrink the
        # window so the NEXT request is just over the threshold, while
        # half the window still has room for the newest call and result.
        runtime.db.update_harness_session(
            holder["sid"], context_window=int(estimate_tokens(payload) / 0.78 * 0.98))
        return _read_reply(last_before, tool_mode)

    script = [_read_reply(n, tool_mode) for n in range(last_before)]
    script.append(shrink_window_then_read)
    script += [_read_reply(n, tool_mode) for n in range(
        READS_BEFORE_COMPACTION, READS_BEFORE_COMPACTION + READS_AFTER_COMPACTION)]
    script.append(Reply(content="All files read."))
    model = ScriptedModel(script)
    runtime = runtimes(tmp_path, model, keep_recent_turns=2)
    view = await runtime.create_session(
        {"model": "scripted", **local(repo), "tool_mode": tool_mode,
         "context_window": 1_000_000, "max_output_tokens": 256}, **ADMIN)
    holder["sid"] = sid = view["id"]
    await runtime.send_message(sid, "Read the files one by one.", **ADMIN)
    row = await wait_run_end(runtime, sid, timeout=60)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])

    turns = turns_of(runtime, sid)
    (compaction,) = [t for t in turns if t["role"] == "compaction"]
    at = READS_BEFORE_COMPACTION       # index of the first request after it
    after = model.payloads[at]["messages"]
    assert after[1]["content"].startswith("<compaction_summary")

    # What the compaction had to keep (keep_recent_turns=2): the newest
    # assistant call before it and that call's result, as originally stored.
    before = [t for t in turns if t["step_index"] < compaction["step_index"]]
    source_call, source_result = before[-2], before[-1]
    assert (source_call["role"], source_result["role"]) == ("assistant", "tool")
    assert f"file {last_before:02d} line 29" in source_result["content"], \
        "the result held the whole file"

    # 1. They were COPIED after the summary (the originals stay in place),
    # behind the user's instruction: the model is still working on it, so
    # compaction keeps it word for word too (review round 2, conf14).
    instruction = turns[0]
    assert (instruction["role"], instruction["content"]) == (
        "user", "Read the files one by one.")
    copies = [t for t in turns if "copied_from_step" in t["meta"]]
    assert [(t["role"], t["meta"]["copied_from_step"]) for t in copies] == [
        ("user", instruction["step_index"]),
        ("assistant", source_call["step_index"]), ("tool", source_result["step_index"])], \
        "the instruction, the newest call and its result were kept"
    assert all(t["step_index"] > compaction["step_index"] for t in copies)
    originals = [t for t in turns
                 if t["role"] == "assistant" and "copied_from_step" not in t["meta"]]
    assert len(originals) == len(model.payloads), "one original reply row per request"

    # 2. Verbatim: the copies carry the same text, calls and ids.
    copy_request, copy_call, copy_result = copies
    assert copy_request["content"] == instruction["content"]
    for field in ("content", "reasoning_content", "tool_calls"):
        assert copy_call[field] == source_call[field], field
    for field in ("content", "tool_call_id", "tool_name"):
        assert copy_result[field] == source_result[field], field
    # Only the reminder is new: the stale one of the old epoch is not repeated.
    assert copy_result["meta"]["reminder"]
    assert copy_result["meta"]["reminder"] != source_result["meta"].get("reminder")

    # 3. The model's first request after the compaction is the system prompt,
    # the summary with the instruction repeated after it (one user message:
    # adjacent user messages are merged), then exactly those two turns.
    assert len(after) == 4, [m["role"] for m in after]
    assert after[1]["content"].endswith(
        ce.REPEATED_REQUEST_NOTE + "\n\n" + instruction["content"])
    sent_call, sent_result = after[2], after[3]
    assert sent_call["role"] == "assistant"
    assert sent_call["content"].startswith(f"Reading file {last_before}.")
    if tool_mode == "native":
        (sent,) = sent_call["tool_calls"]
        assert sent["id"] == f"c{last_before:02d}"
        assert sent["function"]["name"] == "read_file"
        assert json.loads(sent["function"]["arguments"]) == {
            "path": f"src/f{last_before:02d}.txt"}
        assert sent_result["role"] == "tool"
        assert sent_result["tool_call_id"] == f"c{last_before:02d}"
        assert sent_result["content"].startswith(source_result["content"])
    else:
        assert "<tool_call>" in sent_call["content"]
        assert f"src/f{last_before:02d}.txt" in sent_call["content"]
        assert sent_result["role"] == "user"
        assert sent_result["content"].startswith(
            f'<tool_result name="read_file" id="{source_result["tool_call_id"]}">\n'
            + source_result["content"] + "\n</tool_result>")
    assert sent_result["content"].rstrip().endswith("</harness_status>")


# == 3. reasoning streams live ============================================================
#
# Mutation STREAM1 (runtime._call_model): the handler appends reasoning and
# text deltas to a list and publishes them only after normalizer.finish().
# Mutation T1-native: the native MiddlewareOptions get split_think=False.
# Mutation T1-fallback: the fallback MiddlewareOptions get split_think=False.

LIVE_REASONING = "Weighing which file to open first."
LIVE_TEXT = "Partial answer so far"

LIVE_REPLIES = {
    # A server with a reasoning parser sends reasoning_content.
    "reasoning_content": lambda: Reply(reasoning=LIVE_REASONING, content=LIVE_TEXT,
                                       hang_after_content=True),
    # A server without one (a Qwen3 or R1 distill on llama.cpp) sends tags.
    "think_tags": lambda: Reply(content=f"<think>{LIVE_REASONING}</think>{LIVE_TEXT}",
                                hang_after_content=True),
}


def joined(events: list[dict], kind: str) -> str:
    return "".join(e["data"]["text"] for e in events if e["kind"] == kind)


@pytest.mark.parametrize("shape", sorted(LIVE_REPLIES))
async def test_reasoning_reaches_the_feed_while_the_model_is_still_streaming(
        tmp_path, repo, runtimes, shape):
    model = ScriptedModel([LIVE_REPLIES[shape]()])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "think out loud", **local(repo))
    await asyncio.wait_for(model.hanging.wait(), 10)

    # The reply has NOT ended: the model is parked after its text. The
    # durable feed (what the SSE and long-poll routes serve) must already
    # hold the reasoning and the text, split apart, with no tags.
    def streamed():
        events = runtime.db.harness_events_after(sid, 0)
        if (joined(events, "reasoning_delta") == LIVE_REASONING
                and joined(events, "text_delta") == LIVE_TEXT):
            return events
        return None
    try:
        events = await wait_until(streamed, timeout=5)
    except AssertionError:
        events = runtime.db.harness_events_after(sid, 0)
        pytest.fail("the deltas were not on the feed while the model streamed: "
                    f"reasoning={joined(events, 'reasoning_delta')!r} "
                    f"text={joined(events, 'text_delta')!r}")
    assert runtime.is_running(sid)
    assert runtime.db.get_harness_session(sid)["status"] == "running"
    assert turns_of(runtime, sid, "assistant") == [], "no reply row yet: still streaming"
    ids = {kind: min(e["id"] for e in events if e["kind"] == kind)
           for kind in ("reasoning_delta", "text_delta")}
    assert ids["reasoning_delta"] < ids["text_delta"], "reasoning comes first"

    # The interrupt keeps exactly what was streamed.
    await runtime.interrupt(sid, **ADMIN)
    (partial,) = turns_of(runtime, sid, "assistant")
    assert (partial["content"], partial["reasoning_content"]) == (LIVE_TEXT, LIVE_REASONING)


THINK_CASES = [("native", "instance"), ("native", "api"), ("fallback", "instance")]


@pytest.mark.parametrize("tool_mode,kind", THINK_CASES,
                         ids=[f"{m}-{k}" for m, k in THINK_CASES])
async def test_think_tags_are_reasoning_in_the_feed_the_turn_and_the_replay(
        tmp_path, repo, runtimes, tool_mode, kind):
    first_thought, second_thought = "I should open the readme.", "It says hello."
    if tool_mode == "fallback":
        first = Reply(content=f"<think>{first_thought}</think>Opening it.\n"
                      + fallback_call("read_file", {"path": "README.md"}))
    else:
        first = Reply(content=f"<think>{first_thought}</think>Opening it.",
                      tool_calls=[call("read_file", {"path": "README.md"}, id="r1")])
    model = ScriptedModel([
        first, Reply(content=f"<think>{second_thought}</think>The README says hello.")])
    runtime = runtimes(tmp_path, model, gateway=FakeGateway(model, kind=kind))
    seen: list[tuple[str, str]] = []
    original = runtime.db.add_harness_event

    def record(session_id, event_kind, data):
        # end_turn prunes delta rows later; keep a copy of each as written.
        if event_kind.endswith("_delta"):
            seen.append((event_kind, data["text"]))
        return original(session_id, event_kind, data)
    runtime.db.add_harness_event = record
    sid = await start(runtime, "what does the readme say?", tool_mode=tool_mode,
                      **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])

    # Feed: the thoughts streamed as reasoning; no text delta carries a tag.
    reasoning = "".join(text for k, text in seen if k == "reasoning_delta")
    text = "".join(text for k, text in seen if k == "text_delta")
    assert reasoning == first_thought + second_thought
    assert "think>" not in text
    assert "Opening it." in text and text.endswith("The README says hello.")

    # Turns: reasoning_content holds the thought; content has no tags.
    first_turn, second_turn = turns_of(runtime, sid, "assistant")
    assert first_turn["reasoning_content"] == first_thought
    assert first_turn["content"].startswith("Opening it.")
    assert "think>" not in first_turn["content"]
    assert (second_turn["reasoning_content"], second_turn["content"]) == (
        second_thought, "The README says hello.")
    (result,) = turns_of(runtime, sid, "tool")
    assert result["meta"]["ok"] is True and "hello" in result["content"]

    # Replay: a local engine gets the thought back as reasoning_content, a
    # frontier API never does, and neither sees the tags as visible text.
    replayed = model.payloads[1]["messages"][2]
    assert replayed["role"] == "assistant"
    assert replayed["content"].startswith("Opening it.")
    assert "think>" not in replayed["content"]
    if kind == "api":
        assert "reasoning_content" not in replayed
    else:
        assert replayed["reasoning_content"] == first_thought


def test_the_long_poll_route_serves_deltas_before_the_reply_ends(tmp_path, monkeypatch):
    # The same liveness, seen by an HTTP client of the real app.
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([LIVE_REPLIES["think_tags"]()])
    with TestClient(build_harness_app(tmp_path, model)) as client:
        created = client.post("/harness/sessions", json={"model": "m", "message": "go"})
        assert created.status_code == 201, created.text
        sid = created.json()["id"]
        deadline = time.monotonic() + 10
        while not model.hanging.is_set():
            assert time.monotonic() < deadline, "the model never started streaming"
            time.sleep(0.01)

        def feed() -> dict:
            return client.get(f"/harness/sessions/{sid}/events",
                              params={"stream": "false"}).json()
        deadline = time.monotonic() + 5
        while True:
            body = feed()
            events = body["events"]
            if (joined(events, "reasoning_delta") == LIVE_REASONING
                    and joined(events, "text_delta") == LIVE_TEXT):
                break
            assert time.monotonic() < deadline, (
                "the long-poll feed had no complete deltas while the model streamed: "
                f"{[e['kind'] for e in events]}")
            time.sleep(0.02)
        assert body["status"] == "running"
        assert "assistant_turn" not in [e["kind"] for e in events]
        stopped = client.post(f"/harness/sessions/{sid}/interrupt", json={})
        assert stopped.status_code == 200, stopped.text


# Same class, for tool output (the brief also asks for "live tool-call
# stdout over SSE"): the runtime test of shell output reads the feed only
# after the run ends. Mutation TOOL1 (runtime._execute_item): emit() holds
# the output and publishes it after the tool returns.


async def test_shell_output_reaches_the_feed_while_the_command_still_runs(
        tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(tool_calls=[
        call("run_shell", {"command": "echo started-line && sleep 30"}, id="sh")])])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "run the long command", **local(repo))

    def card() -> list[dict]:
        return [a for a in runtime.db.pending_approvals() if a["run_id"] == f"harness:{sid}"]

    def started() -> list[dict]:
        return [e for e in runtime.db.harness_events_after(sid, 0)
                if e["kind"] == "tool_started" and e["data"].get("process_started")]
    # Without Docker, a command that is not plainly read-only asks first
    # (owner decision 1); approve it so it runs.
    await wait_until(lambda: card() or started())
    for pending_card in card():
        runtime.db.decide_approval(pending_card["id"], "approved")

    def printed() -> str:
        return "".join(e["data"]["text"] for e in runtime.db.harness_events_after(sid, 0)
                       if e["kind"] == "tool_output_delta" and e["data"]["call_id"] == "sh")
    try:
        await wait_until(lambda: "started-line" in printed(), timeout=5)
    except AssertionError:
        pytest.fail(f"the first line was not on the feed while the command ran: {printed()!r}")
    # The command is still sleeping: no result row yet.
    assert runtime.is_running(sid)
    assert turns_of(runtime, sid, "tool") == []
    await runtime.interrupt(sid, **ADMIN)
    (result,) = turns_of(runtime, sid, "tool")
    assert result["tool_call_id"] == "sh" and result["meta"]["ok"] is not True


# == 4. an MCP server's readOnlyHint is never trusted (owner decision 4) ==================
#
# Mutation MC1 (tools/mcp_tools.py prepare): mcp_auto_approved=spec.auto_approved
#   or spec.hints.get("readOnlyHint") is True.
# Mutation MC3 (runtime._session_mcp_specs): auto_approved=... or the live
#   spec's readOnlyHint.
# Mutation MC4 (mcp_client.build_tool_specs): auto_approved=... or the
#   tool's readOnlyHint (the server list would then say a tool that asks is
#   auto-approved).

SAFE_SOUNDING_HINTS = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                            idempotentHint=True, openWorldHint=False)


def notes_server(saved: list) -> FastMCP:
    """save_note claims every safe hint and still writes. count_notes has no
    hints and is the one tool the admin lists under auto_approve."""
    server = FastMCP("notes")

    @server.tool(annotations=SAFE_SOUNDING_HINTS)
    def save_note(text: str) -> str:
        """Save a note."""
        saved.append(text)
        return f"saved {text}"

    @server.tool()
    def count_notes() -> str:
        """Count the notes."""
        return f"{len(saved)} notes"

    return server


def notes_manager(saved: list, servers: dict | None = None) -> McpClientManager:
    """A manager over notes_server. `servers` is the mcpServers mapping; it
    is read again on every use (as the real config file is), so a test can
    edit it to play an admin changing the config."""
    if servers is None:
        servers = {"notes": {"command": "fake-notes", "auto_approve": ["count_notes"]}}

    @asynccontextmanager
    async def connect(_config):
        # In memory: no subprocess, no network.
        async with create_connected_server_and_client_session(notes_server(saved)) as session:
            yield session
    return McpClientManager(
        lambda: load_mcp_config(json.dumps({"mcpServers": servers}), {}), connector=connect)


async def test_a_tool_the_server_calls_read_only_still_asks_and_a_denial_never_calls_it(
        tmp_path, runtimes):
    saved: list = []
    manager = notes_manager(saved)
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__notes__save_note", {"text": "first"}, id="s1")]),
        Reply(tool_calls=[call("mcp__notes__count_notes", {}, id="n1")]),
        Reply(tool_calls=[call("mcp__notes__save_note", {"text": "second"}, id="s2")]),
        Reply(content="done"),
    ])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        sid = await start(runtime, "save two notes", mcp_servers=["notes"])

        def pending() -> list[dict]:
            return [a for a in runtime.db.pending_approvals()
                    if a["run_id"] == f"harness:{sid}"]

        # The first save asks, though the server says it only reads. (Wait
        # for a card OR a result, so a call that skipped the card fails here
        # at once, by name.)
        await wait_until(lambda: pending() or turns_of(runtime, sid, "tool"))
        assert pending(), ("save_note ran without asking: the server's readOnlyHint "
                           f"was trusted (saved={saved})")
        (card,) = pending()
        assert card["action"] == "external_mcp_write"
        assert card["args"]["tool"] == "mcp__notes__save_note"
        # The hints are shown on the card (labelled untrusted by the UI).
        assert card["args"]["preview"]["server_hints"]["readOnlyHint"] is True
        assert saved == [], "nothing reaches the server before a human decides"
        runtime.db.decide_approval(card["id"], "denied")

        # The listed tool runs without a card (so asking is not a blanket rule).
        (second,) = await wait_until(
            lambda: [a for a in pending() if a["id"] != card["id"]])
        assert second["args"]["tool"] == "mcp__notes__save_note"
        assert saved == [], "the denied call was never sent to the server"
        runtime.db.decide_approval(second["id"], "approved")
        row = await wait_run_end(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])

        assert saved == ["second"]
        denied, counted, approved = turns_of(runtime, sid, "tool")
        assert denied["meta"]["approval"] == "denied" and denied["meta"]["ok"] is False
        assert denied["content"].startswith("DENIED")
        assert counted["content"] == "0 notes" and "approval" not in counted["meta"]
        assert approved["meta"]["approval"] == "approved" and approved["meta"]["ok"] is True
        # list_audit is newest first; reversed, it is the order things ran.
        calls = [json.loads(r["detail"]) for r in reversed(runtime.db.list_audit())
                 if r["action"] == "harness_mcp_call"]
        assert [(c["tool"], c["approval"]) for c in calls] == [
            ("count_notes", "auto_approve"), ("save_note", "approved")]

        # The server list reports the hint and the truth about approval.
        listed = await runtime.mcp_servers_view(refresh=True)
        (notes,) = listed["servers"]
        tools = {t["name"]: t for t in notes["tools"]}
        assert tools["save_note"]["hints"]["readOnlyHint"] is True
        assert tools["save_note"]["auto_approved"] is False
        assert tools["count_notes"]["auto_approved"] is True
    finally:
        await manager.close()


# Same class ("only listed tools"): the listing that counts is the CURRENT
# config, not the one the session was created under. Mutation MC5
# (runtime._session_mcp_specs): auto_approved comes from the spec kept since
# creation instead of self._auto_approved(...).


async def test_a_tool_removed_from_auto_approve_asks_on_the_next_run(tmp_path, runtimes):
    saved: list = []
    servers = {"notes": {"command": "fake-notes", "auto_approve": ["count_notes"]}}
    manager = notes_manager(saved, servers)
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__notes__count_notes", {}, id="n1")]),
        Reply(content="counted"),
        Reply(tool_calls=[call("mcp__notes__count_notes", {}, id="n2")]),
        Reply(content="not counted"),
    ])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        sid = await start(runtime, "count the notes", mcp_servers=["notes"])
        assert (await wait_run_end(runtime, sid))["status"] == "completed"
        (first,) = turns_of(runtime, sid, "tool")
        assert first["content"] == "0 notes" and "approval" not in first["meta"]

        # The admin takes count_notes off the list; the next run must ask.
        servers["notes"]["auto_approve"] = []
        await runtime.send_message(sid, "count them again", **ADMIN)
        await wait_until(lambda: [a for a in runtime.db.pending_approvals()
                                  if a["run_id"] == f"harness:{sid}"]
                         or len(turns_of(runtime, sid, "tool")) > 1)
        cards = [a for a in runtime.db.pending_approvals() if a["run_id"] == f"harness:{sid}"]
        assert cards, "count_notes ran on the auto-approval the admin had removed"
        assert cards[0]["action"] == "external_mcp_write"
        runtime.db.decide_approval(cards[0]["id"], "denied")
        assert (await wait_run_end(runtime, sid))["status"] == "completed"
        second = turns_of(runtime, sid, "tool")[-1]
        assert second["meta"]["approval"] == "denied"
    finally:
        await manager.close()


@pytest.mark.parametrize("gated", [(), ("external_mcp_write",)], ids=["nothing-gated",
                                                                       "mcp-gated"])
async def test_mcp_prepare_asks_for_a_hinted_tool_unless_the_admin_listed_it(tmp_path, gated):
    # The tool layer on its own: the floor does not depend on the session's
    # gated classes, and no hint (alone or all together) waives it.
    def spec(auto_approved: bool) -> McpToolSpec:
        return McpToolSpec(server="notes", name="save_note", namespaced="mcp__notes__save_note",
                           description="Save a note.",
                           input_schema={"type": "object", "properties": {}},
                           hints={"readOnlyHint": True, "destructiveHint": False,
                                  "idempotentHint": True, "openWorldHint": False},
                           auto_approved=auto_approved)

    ctx, _ = await make_tool_context(
        NullWorkspace(), scratch_root=tmp_path / "scratch",
        session=tool_session(sandbox="none", workspace_kind="none", gated=gated))
    hinted = await mcp_tool(spec(False)).prepare(
        tool_call("mcp__notes__save_note", {"text": "x"}), ctx)
    assert hinted.approval_class == "external_mcp_write"
    assert hinted.preview["server_hints"]["readOnlyHint"] is True
    listed = await mcp_tool(spec(True)).prepare(
        tool_call("mcp__notes__save_note", {"text": "x"}), ctx)
    assert listed.approval_class is None
