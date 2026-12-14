"""Phase 119, review round 3: regression tests for the runtime findings.

Each test pins one finding of the third review (its id is in the test's
name) so the bug cannot come back:

- conf7: the note the sharing sessions get after a git_rollback names the
  session whose agent rolled back, not "this session's agent".
- conf8 / conf16: when a run stops waiting for its git_rollback (a second
  interrupt), the result it keeps claims nothing it does not know, and the
  session is told the rollback's real result when it ends.
- conf9: a deeply nested SSE chunk is skipped like any other chunk that is
  not JSON; it does not fail the run.
- conf10: tool-call arguments (and replies) holding a lone surrogate never
  fail the run, and what is stored can be sent to a model server again.
- conf12: a parallel group of large outputs holds at most
  MAX_PARALLEL_TOOL_CALLS full outputs at once, spills them off the event
  loop, and writes its results one per loop step, in call order.
- conf13: a rollback batch that was never sent is not reported as "partly
  rolled back" or "may have been changed".
- conf14: a Manifold note in the inbox is not counted as the user's request
  in compaction.
- conf20: a backend shutdown waits for a rollback in progress, however long
  it takes, so the database never closes under it.
- cont1: a message sent while an interrupt waits for a rollback starts a run
  once the interrupted run has stopped; a session being cancelled refuses it.
- cont2: the note on a shortened replayed argument does not claim the call
  ran with it.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading

import pytest

from app.harness import HarnessError
from app.harness import checkpoints as ck
from app.harness import context_engine as ce
from app.harness import runtime as runtime_module
from app.harness.workspace import LocalWorkspaceAdapter, OutcomeUnknown, WorkspaceUnavailable
from tests.harness_support import (
    EventLog,
    FakeGateway,
    Reply,
    ScriptedModel,
    call,
    make_git_repo,
    remote_test_adapter,
    wait_run_end,
    wait_until,
)
# Fixtures and helpers shared with the earlier rounds (pytest registers the
# imported fixtures for this module too).
from tests.test_harness_r1_runtime import (  # noqa: F401 - fixtures
    ADMIN,
    APP_PY,
    audits,
    held_rollback,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
)
from tests.test_harness_r2_runtime import _edit_app, _edited, assistant_turns


@pytest.fixture
def quick_interrupt(monkeypatch):
    """interrupt() gives up waiting after 0.3 s instead of 30 s: stands in
    for a rollback that takes longer than INTERRUPT_WAIT_SECONDS."""
    monkeypatch.setattr(runtime_module, "INTERRUPT_WAIT_SECONDS", 0.3)


def _recording(seen: dict, key: str, reply: Reply):
    """A scripted reply that records the request it answered."""
    def answer(payload):
        seen[key] = copy.deepcopy(payload)
        return reply
    return answer


def _sendable(payload: dict) -> None:
    """Raises if a real model client could not send this request body
    (httpx encodes json.dumps(..., ensure_ascii=False) as UTF-8)."""
    json.dumps(payload, ensure_ascii=False).encode("utf-8")


# == conf7: the sharers' note names who rolled back ========================================


async def test_conf7_the_sharers_note_names_the_session_that_rolled_back(
        tmp_path, repo, runtimes):
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               Reply(content="rolled back"))
    await runtime.send_message(sid, "undo", **ADMIN)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (note,) = [r["content"] for r in runtime.db.take_harness_inbox(sharer)]
    assert "this session" not in note
    assert f"by the agent of session {sid}" in note
    # The checkpoint id is the other session's: the note says whose it is.
    assert f"{checkpoint['id']} (step {checkpoint['step_index']}) of session {sid}" in note


# == conf8 / conf16: a rollback left to finish ===========================================


async def _rollback_cut_twice(runtime, model, repo, reached, seen):
    """A session whose git_rollback is still running when it is
    interrupted twice (the second click cuts the run's wait). Returns
    (sid, sharer)."""
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               _recording(seen, "after", Reply(content="answered")))
    await runtime.send_message(sid, "undo", **ADMIN)
    await asyncio.wait_for(reached.wait(), 10)
    first = await runtime.interrupt(sid, **ADMIN)
    assert first["status"] == "running"          # still waiting for the rollback
    second = await runtime.interrupt(sid, **ADMIN)
    assert (second["status"], second["reason"]) == ("paused", "interrupted_by_user")
    return sid, sharer


async def test_conf8_a_rollback_left_to_finish_tells_its_own_session_what_it_changed(
        tmp_path, repo, runtimes, held_rollback, quick_interrupt):
    reached, release = held_rollback
    seen: dict = {}
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, sharer = await _rollback_cut_twice(runtime, model, repo, reached, seen)
    assert tool_turns(runtime, sid)[-1]["meta"]["ok"] is None
    sent = await runtime.send_message(sid, "what happened?", **ADMIN)
    assert sent["deferred"] is True

    release.set()
    await wait_until(lambda: "after" in seen, 20)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert (repo / "app.py").read_text() == APP_PY
    blob = json.dumps(seen["after"]["messages"])
    # The rollback's REAL result reached this session's model.
    assert "Restored (1): app.py" in blob
    assert "what happened?" in blob
    (shared,) = runtime.db.take_harness_inbox(sharer)
    assert "app.py" in shared["content"]


async def test_conf16_a_rollback_left_to_finish_claims_nothing_it_does_not_know(
        tmp_path, repo, runtimes, monkeypatch, quick_interrupt):
    """The safety checkpoint fails AFTER the run stopped waiting: no
    pre_rollback checkpoint exists and nobody was told anything, so the
    tool result must not say either happened."""
    reached, release = asyncio.Event(), asyncio.Event()
    original = ck.create_checkpoint

    async def held_then_fails(adapter, session_id, step_index, *, kind="auto", **kw):
        if kind == "pre_rollback":
            reached.set()
            await release.wait()
            raise ck.CheckpointError("disk full (simulated)")
        return await original(adapter, session_id, step_index, kind=kind, **kw)

    monkeypatch.setattr(ck, "create_checkpoint", held_then_fails)
    seen: dict = {}
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, sharer = await _rollback_cut_twice(runtime, model, repo, reached, seen)
    text = tool_turns(runtime, sid)[-1]["content"]
    assert "recorded a pre_rollback checkpoint" not in text
    assert "told the sessions sharing the workspace" not in text
    assert "not known" in text

    release.set()
    await wait_until(lambda: runtime.db.pending_harness_inbox(sid) > 0, 20)
    (note,) = runtime.db.take_harness_inbox(sid)
    assert note["kind"] == "note"
    assert "nothing was changed" in note["content"] and "disk full" in note["content"]
    assert [c["kind"] for c in runtime.db.list_harness_checkpoints(sid)] == ["auto", "auto"]
    assert runtime.db.take_harness_inbox(sharer) == []


# == conf9: a deeply nested SSE chunk ====================================================


class DeepChunkModel(ScriptedModel):
    """Sends one deeply nested chunk before every scripted reply."""

    depth = 5000

    async def _stream(self, payload):
        yield "data: " + "[" * self.depth + "]" * self.depth + "\n\n"
        async for event in super()._stream(payload):
            yield event


async def test_conf9_a_deeply_nested_sse_chunk_is_skipped_not_a_failed_run(
        tmp_path, runtimes):
    model = DeepChunkModel([Reply(content="hello")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "hi")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    assert assistant_turns(runtime, sid)[-1]["content"] == "hello"


class DeepFirstEventGateway(FakeGateway):
    """The real Gateway parses a stream's first event itself
    (gateway_router.error_in_event), with bare json.loads: a deeply nested
    first event raises RecursionError out of chat_stream."""

    async def chat_stream(self, plan, payload, log=None):
        raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")
        yield  # pragma: no cover - makes this an async generator


async def test_conf9_same_class_a_stream_that_raises_recursion_is_a_model_error(
        tmp_path, runtimes):
    model = ScriptedModel([Reply(content="never sent")])
    runtime = runtimes(tmp_path, model, gateway=DeepFirstEventGateway(model))
    sid = await start(runtime, "hi")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed"
    assert row["status_reason"] == "model_error"
    assert "nested too deeply" in row["last_error"]
    assert "internal error" not in row["last_error"]


# == conf10: lone surrogates =============================================================


async def test_conf10_an_oversized_argument_with_a_lone_surrogate_escape_does_not_fail_the_run(
        tmp_path, repo, runtimes):
    # Valid JSON, pure ASCII, over the 16 KB spill threshold.
    arguments = '{"path": "notes.txt", "content": "\\ud83d' + "x" * 20000 + '"}'
    model = ScriptedModel([Reply(tool_calls=[call("write_file", arguments, id="w1")]),
                           Reply(content="done")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "write it", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    (asked,) = [t for t in assistant_turns(runtime, sid) if t.get("tool_calls")]
    replayed = asked["tool_calls"][0]["arguments"]
    replayed.encode("utf-8")                  # storable, sendable
    assert json.loads(replayed)["path"] == "notes.txt"
    assert asked["meta"]["original_arguments"]["w1"] == arguments
    _sendable(model.payloads[-1])
    # The tool answered for itself; the run went on.
    assert tool_turns(runtime, sid)[-1]["content"].startswith("Error")
    # Every event (tool_started carries the arguments) can be served as
    # UTF-8 JSON, as the long-poll does.
    json.dumps(log.rows, ensure_ascii=False).encode("utf-8")


async def test_conf10_same_class_a_fallback_call_with_a_lone_surrogate_does_not_fail_the_run(
        tmp_path, repo, runtimes):
    content = ('<tool_call>{"name": "write_file", "arguments": {"path": "n.txt", '
               '"content": "\\ud83d hi"}}</tool_call>')
    model = ScriptedModel([Reply(content=content), Reply(content="done")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write it", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    assert len(model.payloads) == 2
    _sendable(model.payloads[-1])


async def test_conf10_same_class_a_reply_holding_a_lone_surrogate_is_stored(
        tmp_path, runtimes):
    """A server that writes a lone surrogate as a JSON escape: the decoded
    reply cannot be encoded as UTF-8, so sqlite could not store it."""
    model = ScriptedModel([Reply(content="half an emoji: \ud83d.", reasoning="r \udc80")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "hi")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    turn = assistant_turns(runtime, sid)[-1]
    assert turn["content"] == "half an emoji: \ufffd."
    assert turn["reasoning_content"] == "r \ufffd"
    json.dumps(log.rows, ensure_ascii=False).encode("utf-8")     # the deltas too


async def test_conf10_same_class_a_message_holding_a_lone_surrogate_is_refused(
        tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel([]))
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    with pytest.raises(HarnessError) as refused:
        await runtime.send_message(view["id"], "bad \ud83d text", **ADMIN)
    assert refused.value.status == 422
    with pytest.raises(HarnessError) as refused:
        await runtime.create_session({"model": "m", "message": "bad \udc80"}, **ADMIN)
    assert refused.value.status == 422


# == conf12: a parallel group of large outputs ===========================================


def _big_group(repo, n: int) -> list[dict]:
    (repo / "big.txt").write_text(("y" * 99 + "\n") * 3000)       # 300 KB
    return [call("run_shell", {"command": "cat big.txt"}, id=f"c{i:02d}") for i in range(n)]


def _group_runtime(tmp_path, runtimes, calls):
    model = ScriptedModel([Reply(tool_calls=calls), Reply(content="done")])
    # Small spilled forms, so twenty results fit the window.
    return runtimes(tmp_path, model, spill_head_lines=3, spill_tail_lines=3)


async def test_conf12_a_parallel_group_holds_at_most_the_slots_full_outputs(
        tmp_path, repo, runtimes, monkeypatch):
    n = 20
    runtime = _group_runtime(tmp_path, runtimes, _big_group(repo, n))
    groups: list = []
    original = runtime._run_group

    async def capture(run, group):
        groups.append(group)
        return await original(run, group)

    monkeypatch.setattr(runtime, "_run_group", capture)
    threshold = runtime.hs.spill_threshold_bytes
    peak = 0
    watching = True

    async def watch():
        nonlocal peak
        while watching:
            for group in groups:
                full = sum(1 for item in group
                           if item.output is not None and len(item.output.text) > threshold)
                peak = max(peak, full)
            await asyncio.sleep(0)

    watcher = asyncio.create_task(watch())
    try:
        sid = await start(runtime, "read", **local(repo))
        row = await wait_run_end(runtime, sid, timeout=60)
    finally:
        watching = False
        await watcher
    assert row["status"] == "completed", row["last_error"]
    assert [len(g) for g in groups] == [n]
    assert 0 < peak <= runtime_module.MAX_PARALLEL_TOOL_CALLS
    tools = tool_turns(runtime, sid)
    assert [t["tool_call_id"] for t in tools] == [f"c{i:02d}" for i in range(n)]
    assert all(t["meta"].get("spilled_to") for t in tools)


async def test_conf12_large_outputs_are_spilled_off_the_loop_and_written_one_per_step(
        tmp_path, repo, runtimes, monkeypatch):
    n = 12
    runtime = _group_runtime(tmp_path, runtimes, _big_group(repo, n))
    threshold = runtime.hs.spill_threshold_bytes
    loop_thread = threading.get_ident()
    spill_threads: list[int] = []
    original_spill = runtime._spill_text

    def spill_spy(text, write):
        if len(text) > threshold:
            spill_threads.append(threading.get_ident())
        return original_spill(text, write)

    monkeypatch.setattr(runtime, "_spill_text", spill_spy)
    ticks = 0
    ticking = True

    async def ticker():
        nonlocal ticks
        while ticking:
            ticks += 1
            await asyncio.sleep(0)

    writes: list[tuple[int, int]] = []
    original_persist = runtime._persist_items

    def persist_spy(run, items):
        writes.append((ticks, len(items)))
        return original_persist(run, items)

    monkeypatch.setattr(runtime, "_persist_items", persist_spy)
    clock = asyncio.create_task(ticker())
    try:
        sid = await start(runtime, "read", **local(repo))
        row = await wait_run_end(runtime, sid, timeout=60)
    finally:
        ticking = False
        await clock
    assert row["status"] == "completed", row["last_error"]
    assert len(spill_threads) == n
    assert loop_thread not in spill_threads           # the loop never spills 300 KB
    # One result per write, and the loop ran other tasks between writes.
    assert [count for _, count in writes] == [1] * n
    seen_at = [tick for tick, _ in writes]
    assert seen_at == sorted(set(seen_at))
    assert [t["tool_call_id"] for t in tool_turns(runtime, sid)] == \
        [f"c{i:02d}" for i in range(n)]


# == conf13: a batch that was never sent ===============================================


SID = "hs_tooltest001"


async def _never_sent_repo(tmp_path, fail_at: str):
    """A remote workspace whose link drops right before the first write (or
    removal) batch goes out. Returns (root, adapter, checkpoint)."""
    work = tmp_path / "work"
    root = make_git_repo(work / "repo", {"a.txt": "one\n", "b.txt": "one\n"})
    adapter, conn = remote_test_adapter(root, work)
    checkpoint = await ck.create_checkpoint(adapter, SID, 1, kind="auto")
    if fail_at == "write":
        (root / "a.txt").write_text("two\n")
        (root / "b.txt").write_text("two\n")
    else:
        (root / "new.txt").write_text("made after the checkpoint\n")
    method = "write_entries" if fail_at == "write" else "remove_entries"
    real = getattr(adapter, method)

    async def dropped(*args, **kwargs):
        conn.connected = False            # gone before the request goes out
        try:
            return await real(*args, **kwargs)
        finally:
            conn.connected = True

    setattr(adapter, method, dropped)
    return root, adapter, checkpoint


@pytest.mark.parametrize("fail_at", ["write", "remove"])
async def test_conf13_a_batch_that_was_never_sent_is_not_maybe_changed(
        tmp_path, monkeypatch, fail_at):
    root, adapter, checkpoint = await _never_sent_repo(tmp_path, fail_at)
    result = await ck.rollback_to(adapter, checkpoint["commit_sha"], SID, 2)
    assert result["uncertain_files"] == []
    assert result["writes_started"] is False
    assert ck.rollback_outcome(result) == "unchanged"
    (general,) = [e["error"] for e in result["errors"] if e["path"] is None]
    assert "stopped before changing any file" in general
    if fail_at == "write":
        assert (root / "a.txt").read_text() == "two\n"
    else:
        assert (root / "new.txt").exists()
    note = runtime_module.HarnessRuntime._rollback_note(
        {"id": "cp_x", "step_index": 1, "session_id": SID}, result, "alice")
    assert "NOT rolled back" in note and "may have been changed" not in note


async def test_conf13_a_later_batch_that_was_never_sent_lists_only_what_landed(
        tmp_path, monkeypatch):
    work = tmp_path / "work"
    root = make_git_repo(work / "repo", {"a.txt": "one\n", "b.txt": "one\n"})
    adapter, conn = remote_test_adapter(root, work)
    checkpoint = await ck.create_checkpoint(adapter, SID, 1, kind="auto")
    (root / "a.txt").write_text("two\n")
    (root / "b.txt").write_text("two\n")
    real = adapter.write_entries
    batches: list[int] = []

    async def second_never_sent(entries, *, replace):
        batches.append(len(entries))
        if len(batches) == 2:
            conn.connected = False
        try:
            return await real(entries, replace=replace)
        finally:
            conn.connected = True

    monkeypatch.setattr(ck, "RESTORE_BATCH_BYTES", 1)        # one file per batch
    adapter.write_entries = second_never_sent
    result = await ck.rollback_to(adapter, checkpoint["commit_sha"], SID, 2)
    assert result["restored_files"] == ["a.txt"]
    assert result["uncertain_files"] == []
    assert ck.rollback_outcome(result) == "partial"
    assert (root / "b.txt").read_text() == "two\n"


async def test_conf13_a_batch_cut_after_it_was_sent_is_still_maybe_changed(
        tmp_path, monkeypatch):
    """The other side of the line: OutcomeUnknown means the request went
    out, so its files may have changed."""
    work = tmp_path / "work"
    root = make_git_repo(work / "repo", {"a.txt": "one\n"})
    adapter, _conn = remote_test_adapter(root, work)
    checkpoint = await ck.create_checkpoint(adapter, SID, 1, kind="auto")
    (root / "a.txt").write_text("two\n")

    async def cut(entries, *, replace):
        raise OutcomeUnknown("lost the connection while a command was running")

    adapter.write_entries = cut
    result = await ck.rollback_to(adapter, checkpoint["commit_sha"], SID, 2)
    assert result["uncertain_files"] == ["a.txt"]
    assert ck.rollback_outcome(result) == "partial"


class NeverSentWrites(LocalWorkspaceAdapter):
    """A workspace that refuses every write before sending it."""

    async def write_entries(self, entries, *, replace):
        raise WorkspaceUnavailable("instance i-x is not connected")


async def test_conf13_a_route_rollback_that_never_sent_a_write_is_not_performed(
        tmp_path, repo, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()))
    sid, checkpoint = await _edited(runtime, repo)
    sharer = (await runtime.create_session({"model": "m", **local(repo)}, **ADMIN))["id"]
    runtime._adapters[sid] = NeverSentWrites(str(repo))
    result = await runtime.rollback(sid, checkpoint["id"], **ADMIN)
    assert result["performed"] is False and result["uncertain_files"] == []
    (row,) = audits(runtime, "harness_rollback")
    assert row["performed"] is False
    (note,) = runtime.db.take_harness_inbox(sharer)
    assert "NOT rolled back" in note["content"]
    assert "partly rolled back" not in note["content"]


# == conf14: a Manifold note is not the user's request ===================================


REQUEST = "Refactor the parser. CONSTRAINT: never touch tests/. " + "detail " * 300
NOTE = ("[note] [Workspace rolled back to checkpoint cp_1 (step 3) of session hs_b by "
        "alice. Restored: src/a.py, src/b.py, src/c.py; removed: src/d.py.]")


def _turn(step, role, content=None, calls=None, call_id=None, meta=None):
    out = {"step_index": step, "role": role, "content": content, "meta": meta or {}}
    if calls:
        out["tool_calls"] = calls
    if call_id:
        out["tool_call_id"] = call_id
    return out


def _history(note_meta: dict) -> list[dict]:
    """The user's instruction, tool steps, a note-only inbox turn (consumed
    on a resume), more tool steps."""
    turns = [_turn(0, "user", REQUEST, meta={"inbox_ids": [1]})]
    step = 1
    for i in range(8):
        turns.append(_turn(step, "assistant", None,
                           calls=[{"id": f"c{i}", "name": "read_file",
                                   "arguments": '{"path": "src/a.py"}'}]))
        turns.append(_turn(step + 1, "tool", "x" * 400, call_id=f"c{i}", meta={"ok": True}))
        step += 2
        if i == 2:
            turns.append(_turn(step, "user", NOTE, meta=note_meta))
            step += 1
    return turns


async def _note_only_meta(tmp_path, runtimes) -> dict:
    """The meta _consume_inbox writes on a turn made only of notes."""
    runtime = runtimes(tmp_path, ScriptedModel([Reply(content="ok")]))
    view = await runtime.create_session({"model": "m"}, **ADMIN)
    runtime.db.add_harness_inbox(view["id"], NOTE[len("[note] "):], kind="note",
                                 created_by="alice")
    runtime._consume_inbox(view["id"])
    (turn,) = runtime.db.list_harness_turns(view["id"])
    assert turn["content"] == NOTE
    return turn["meta"]


async def test_conf14_a_note_only_inbox_turn_is_not_the_users_request(tmp_path, runtimes):
    turns = _history(await _note_only_meta(tmp_path, runtimes))
    request = ce.current_request(ce.active_turns(turns))
    assert [turns[i]["content"] for i in request] == [REQUEST]


async def test_conf14_compaction_keeps_the_instruction_not_the_note(tmp_path, runtimes):
    turns = _history(await _note_only_meta(tmp_path, runtimes))
    pending = ce.turn_tokens(turns[-2]) + ce.turn_tokens(turns[-1])
    budget = (pending + ce.turn_tokens(turns[0])
              + ce.estimate_tokens_text(ce.REPEATED_REQUEST_NOTE) + 10)
    _summarized, kept = ce.plan_compaction(copy.deepcopy(turns), keep_recent=2,
                                           max_tail_tokens=budget)
    assert any(t["content"] == REQUEST for t in kept)
    assert not any(t["content"] == NOTE for t in kept)


async def test_conf14_the_fallback_digest_gives_the_long_line_to_the_users_message(
        tmp_path, runtimes):
    long_request = ("Do the thing. " * 70 + "CONSTRAINT: keep the API stable. "
                    + "More words. " * 70)
    turns = _history(await _note_only_meta(tmp_path, runtimes))
    turns[0] = {**turns[0], "content": long_request}
    digest = ce.fallback_summary(turns[:12])
    assert "CONSTRAINT: keep the API stable." in digest


# == conf20: a shutdown never closes the database under a rollback =======================


async def test_conf20_shutdown_waits_for_a_rollback_however_long_it_takes(
        tmp_path, repo, runtimes, held_rollback, monkeypatch):
    # The old bound, shortened: a shutdown used to give up after it.
    monkeypatch.setattr(runtime_module, "ROLLBACK_STOP_WAIT_SECONDS", 0.2, raising=False)
    monkeypatch.setattr(runtime_module, "ROLLBACK_STOP_LOG_SECONDS", 0.2, raising=False)
    reached, release = held_rollback
    runtime = runtimes(tmp_path, ScriptedModel(_edit_app()))
    sid, checkpoint = await _edited(runtime, repo)
    rolling = asyncio.create_task(runtime.rollback(sid, checkpoint["id"], **ADMIN))
    await asyncio.wait_for(reached.wait(), 10)
    stopping = asyncio.create_task(runtime.stop())
    await asyncio.sleep(0.8)
    assert not stopping.done()            # the backend may not close the database yet
    release.set()
    await asyncio.wait_for(stopping, 30)
    result = await rolling
    assert result["performed"] is True
    assert "pre_rollback" in [c["kind"] for c in runtime.db.list_harness_checkpoints(sid)]
    (row,) = audits(runtime, "harness_rollback")
    assert row["ok"] is True


# == cont1: a message sent while an interrupt waits ======================================


async def test_cont1_a_message_sent_while_an_interrupt_waits_runs_afterwards(
        tmp_path, repo, runtimes, held_rollback, quick_interrupt):
    reached, release = held_rollback
    seen: dict = {}
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, checkpoint = await _edited(runtime, repo)
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]),
               _recording(seen, "after", Reply(content="it is noon")))
    await runtime.send_message(sid, "undo", **ADMIN)
    await asyncio.wait_for(reached.wait(), 10)
    first = await runtime.interrupt(sid, **ADMIN)
    assert first["status"] == "running"

    sent = await runtime.send_message(sid, "Stop that. Tell me the time.", **ADMIN)
    assert sent["started"] is False and sent["deferred"] is True
    release.set()
    await wait_until(lambda: "after" in seen, 20)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert "Tell me the time." in json.dumps(seen["after"]["messages"])
    assert runtime.db.pending_harness_inbox(sid) == 0


async def test_cont1_a_message_to_a_session_being_cancelled_is_refused(
        tmp_path, repo, runtimes, held_rollback, quick_interrupt):
    reached, release = held_rollback
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, checkpoint = await _edited(runtime, repo)
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]))
    await runtime.send_message(sid, "undo", **ADMIN)
    await asyncio.wait_for(reached.wait(), 10)
    assert (await runtime.interrupt(sid, cancel=True, **ADMIN))["status"] == "running"
    with pytest.raises(HarnessError) as refused:
        await runtime.send_message(sid, "one more thing", **ADMIN)
    assert refused.value.status == 409
    release.set()
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "cancelled"


# == cont2: the replay note ============================================================


async def test_cont2_the_replay_note_does_not_claim_the_call_ran(tmp_path, repo, runtimes):
    command = "echo " + "a" * 17_000
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": command},
                                                  id="s1")]),
                           Reply(content="ok")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "run it", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (asked,) = [t for t in assistant_turns(runtime, sid) if t.get("tool_calls")]
    replayed = asked["tool_calls"][0]["arguments"]
    assert "cut by Manifold" in replayed
    assert "used it in full" not in replayed
    assert "its result says what happened" in replayed
    assert "at most 16384" in tool_turns(runtime, sid)[-1]["content"]


async def test_cont1_same_class_a_cancel_survives_a_shutdown_during_its_wait(
        tmp_path, repo, runtimes, held_rollback, quick_interrupt):
    """The user cancels while git_rollback runs; the backend stops before the
    cancel has settled. stop() used to overwrite the request with its own
    "restart" cause, leaving the session paused and resumable."""
    reached, release = held_rollback
    model = ScriptedModel(_edit_app())
    runtime = runtimes(tmp_path, model)
    sid, checkpoint = await _edited(runtime, repo)
    model.push(Reply(tool_calls=[call("git_rollback", {"checkpoint_id": checkpoint["id"]})]))
    await runtime.send_message(sid, "undo", **ADMIN)
    await asyncio.wait_for(reached.wait(), 10)
    assert (await runtime.interrupt(sid, cancel=True, **ADMIN))["status"] == "running"
    stopping = asyncio.create_task(runtime.stop())
    await asyncio.sleep(0.2)
    release.set()
    await asyncio.wait_for(stopping, 30)
    row = runtime.db.get_harness_session(sid)
    assert row["status"] == "cancelled"
    assert (repo / "app.py").read_text() == APP_PY       # the rollback still finished
