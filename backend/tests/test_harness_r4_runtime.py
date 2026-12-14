"""Phase 119, review round 4: regression tests for the runtime findings.

Each test pins one finding of the fourth review (its id is in the test's
name) so the bug cannot come back:

- conf9: a workspace file whose name is not UTF-8 (git prints its raw
  bytes; Python decodes them with surrogateescape) no longer stops every
  model request, and the session view can still be served. Names are shown
  in a lossless display form (the byte as \\xNN), so two names stay apart.
- conf10: a tool-call id holding a lone surrogate (or any id that is not
  plain printable text) is replaced by an id Manifold makes, so the
  session is never wedged.
- conf11: a tool-call NAME holding a lone surrogate is an unknown tool, in
  native mode and in fallback mode (where the repair note quotes it).
- conf12: a compaction summary holding a lone surrogate is stored.
- conf13: a spill write that fails never fails the run: the result keeps
  its in-context excerpt with a note that the full output was not saved.
  When a call of a parallel group does fail, its siblings are stopped and
  awaited before the run ends, and a finished call keeps its real result.

The class behind conf9-conf12 is "a string UTF-8 cannot encode reaches
sqlite, a model request, or a JSON response". The same-class tests at the
end cover the other places that text enters storage: model error messages,
the server's reason for refusing native tools, titles, approval previews,
the checkpoint and rollback file lists, and measuring itself.

Every test that drives a run also checks that the session view and the
event page can be encoded the way the routes encode them (FastAPI's
jsonable_encoder, then Starlette's JSONResponse: UTF-8 JSON written with
ensure_ascii=False), and that every request the model got could be sent.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import asyncio
import errno
import json
import time

from fastapi.testclient import TestClient

import pytest
from fastapi.encoders import jsonable_encoder
from mcp import types
from mcp.server.lowlevel import Server
from starlette.responses import JSONResponse

from app.gateway_middleware import estimate_tokens
from app.harness import HarnessError
from app.harness import context_engine as ce
from app.harness import runtime as runtime_module
from app.harness.events import EventHub
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import (
    EventLog,
    Reply,
    ScriptedModel,
    build_harness_app,
    call,
    git_test,
    isolate_home,
    make_git_repo,
    wait_run_end,
)
# Fixtures and helpers shared with the earlier rounds (pytest registers the
# imported fixtures for this module too).
from tests.test_harness_r1_runtime import (  # noqa: F401 - fixtures
    ADMIN,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
    with_harness,
)
from tests.test_harness_r2_runtime import assistant_turns
from tests.test_harness_runtime import _compacting_session


# -- helpers ------------------------------------------------------------------------------


def _encode_like_a_route(content) -> bytes:
    """What FastAPI does with a route's return value: jsonable_encoder, then
    Starlette's JSONResponse (json.dumps with ensure_ascii=False, then
    UTF-8). Raises UnicodeEncodeError on a lone surrogate."""
    return JSONResponse(jsonable_encoder(content)).body


async def _served(runtime, sid: str) -> None:
    """GET /harness/sessions/{id} and every page of the long-poll can be
    answered (no 500)."""
    _encode_like_a_route(runtime.get(sid, role="admin"))
    after = 0
    while True:
        events = await runtime.events.wait(sid, after, 0)
        if not events:
            return
        _encode_like_a_route({"session_id": sid, "events": events, "next_after": events[-1]["id"]})
        after = events[-1]["id"]


def _strings(value):
    """Every string inside a decoded JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _sendable(model: ScriptedModel) -> None:
    """Every request body the model got could be sent by a real client
    (httpx encodes json.dumps(..., ensure_ascii=False) as UTF-8)."""
    for payload in model.payloads + model.summary_payloads:
        json.dumps(payload, ensure_ascii=False).encode("utf-8")


class AsciiWireModel(ScriptedModel):
    """A ScriptedModel whose SSE events are pure ASCII, as a real server's
    bytes are: a lone surrogate travels only as its JSON escape (\\udc00),
    and json.loads turns it back into the lone surrogate."""

    def chat_stream(self, port: int, payload: dict):
        async def ascii_events():
            async for event in super(AsciiWireModel, self).chat_stream(port, payload):
                if event.startswith("data: {"):
                    event = "data: " + json.dumps(json.loads(event[len("data: "):])) + "\n\n"
                assert event.isascii()
                yield event
        return ascii_events()


def _commit_latin1_names(repo, *names: bytes) -> None:
    """Commit files whose names are not UTF-8 (Latin-1 bytes), with git
    plumbing only. macOS cannot create such a file on disk, so `git status`
    then lists each one as deleted, with its raw bytes; on a Linux GPU box
    the file itself can exist. Either way git prints bytes that are not
    UTF-8, and Manifold decodes them with surrogateescape."""
    blob = git_test(repo, "hash-object", "-w", "--stdin", input=b"latin1\n").stdout.strip()
    for name in names:
        git_test(repo, "update-index", "--add", "--cacheinfo",
                 f"100644,{blob.decode()},{name.decode('utf-8', 'surrogateescape')}")
    git_test(repo, "commit", "-q", "-m", "latin-1 names")


# == conf9: a file name that is not UTF-8 ==================================================


async def test_conf9_a_file_name_that_is_not_utf8_does_not_stop_the_run(
        tmp_path, repo, runtimes):
    _commit_latin1_names(repo, b"caf\xe9.txt", b"caf\xe8.txt")
    model = ScriptedModel([
        # A file change (checkpointed: its files_changed lists git names),
        # then git_status (its data lists them), then an answer.
        Reply(tool_calls=[call("write_file", {"path": "notes.txt", "content": "x\n"})]),
        Reply(tool_calls=[call("git_status", {})]),
        Reply(content="done"),
        Reply(content="done again")])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert len(model.payloads) == 3
    # The reminder names both files, apart, in the lossless display form.
    first = model.payloads[0]["messages"][-1]["content"]
    assert "caf\\xe9.txt" in first and "caf\\xe8.txt" in first
    # git_status's own data and the checkpoint's file list are servable.
    status_turn = tool_turns(runtime, sid)[-1]
    assert status_turn["meta"]["ok"] is True
    entries = status_turn["meta"]["data"]["entries"]
    # Listed names are in the quoted display form (display_name, round 5).
    assert {e["path"] for e in entries} >= {'"caf\\xe9.txt"', '"caf\\xe8.txt"'}
    await _served(runtime, sid)
    json.dumps([data for _, _, data in log.rows], ensure_ascii=False).encode("utf-8")
    # The next message works too, and earlier turns render byte for byte
    # the same (the KV prefix-cache rule).
    await runtime.send_message(sid, "again", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    before, after = model.payloads[-2]["messages"], model.payloads[-1]["messages"]
    assert after[:len(before)] == before
    _sendable(model)
    await _served(runtime, sid)


async def test_conf9_a_reminder_an_older_build_stored_still_renders_a_sendable_request(
        tmp_path, repo, runtimes):
    """A session poisoned by the round-3 build: its newest turn's reminder
    holds a lone surrogate. Every request repeats that turn, so the
    session must still be able to run and be viewed."""
    model = ScriptedModel([Reply(content="ok")])
    runtime = runtimes(tmp_path, model)
    sid = (await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN))["id"]
    runtime.db.add_harness_turn(sid, "user", content="hello",
                                meta={"reminder": "Workspace changes:\n D caf\udce9.txt"})
    await runtime.resume(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert "caf\\xe9.txt" in model.payloads[0]["messages"][-1]["content"]
    _sendable(model)
    await _served(runtime, sid)


# == conf10: a tool-call id that is not plain printable text ================================


@pytest.mark.parametrize("bad_id", ["call_\udc00x", "call\x00one", "c" * 300, "call_é"],
                         ids=["lone-surrogate", "control-char", "too-long", "not-ascii"])
async def test_conf10_a_call_id_that_is_not_plain_text_is_replaced(
        tmp_path, repo, runtimes, bad_id):
    model = AsciiWireModel([
        Reply(tool_calls=[call("read_file", {"path": "README.md"}, id=bad_id)]),
        Reply(content="read it"), Reply(content="again")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    (asked,) = [t for t in assistant_turns(runtime, sid) if t.get("tool_calls")]
    stored_id = asked["tool_calls"][0]["id"]
    assert stored_id != bad_id and stored_id.isascii() and stored_id.isprintable()
    assert asked["meta"]["synthesized_ids"] is True
    (result,) = tool_turns(runtime, sid)
    assert result["tool_call_id"] == stored_id and result["meta"]["ok"] is True
    await _served(runtime, sid)
    # Not wedged: the next message reaches the model.
    await runtime.send_message(sid, "more", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed" and len(model.payloads) == 3
    _sendable(model)


def _wedged_by_an_older_build(runtime, sid: str) -> None:
    """The state the round-3 build left behind: an assistant turn whose
    call id holds a lone surrogate (its JSON column stores the escape),
    the tool_started event that build wrote before running the call (its
    data is a JSON column too), and no result, because sqlite refused the
    id when the result was stored.

    The event is part of the state since review round 5: a call with no
    tool_started event is closed as "not run" (it never started), and
    this one did run."""
    runtime.db.add_harness_turn(sid, "user", content="go")
    owner = runtime.db.add_harness_turn(sid, "assistant", tool_calls=[
        {"id": "call_\udc00x", "name": "read_file", "arguments": '{"path": "README.md"}'}])
    runtime.db.add_harness_event(sid, "tool_started", {
        "call_id": "call_\udc00x", "name": "read_file",
        "arguments": {"path": "README.md"}, "assistant_step": owner["step_index"]})


async def test_conf10_a_session_an_older_build_wedged_runs_again(tmp_path, repo, runtimes):
    model = ScriptedModel([Reply(content="ok")])
    runtime = runtimes(tmp_path, model)
    sid = (await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN))["id"]
    _wedged_by_an_older_build(runtime, sid)
    await runtime.resume(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    (closed,) = tool_turns(runtime, sid)
    assert closed["tool_call_id"] == "call_\\udc00x" and closed["meta"]["ok"] is None
    # The request pairs the call with that result.
    sent = model.payloads[0]["messages"]
    assert sent[-2]["tool_calls"][0]["id"] == sent[-1]["tool_call_id"] == "call_\\udc00x"
    _sendable(model)
    await _served(runtime, sid)


async def test_conf10_restart_recovery_answers_such_a_call_once(tmp_path, repo, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel([]))
    sid = (await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN))["id"]
    _wedged_by_an_older_build(runtime, sid)
    runtime.db.add_harness_event(sid, "tool_started", {"call_id": "call_\udc00x",
                                                       "name": "read_file", "assistant_step": 1})
    assert runtime.store.repair_dangling_tool_calls(sid, "interrupted_by_restart") == 1
    assert runtime.store.repair_dangling_tool_calls(sid, "interrupted_by_restart") == 0
    (closed,) = tool_turns(runtime, sid)
    assert closed["tool_call_id"] == "call_\\udc00x"
    # It STARTED (the event says so): never "not run".
    assert closed["meta"]["started"] is True and closed["meta"]["ok"] is None
    await _served(runtime, sid)


def test_conf9_conf10_over_the_real_routes(tmp_path, monkeypatch):
    """The real app: a workspace with a name that is not UTF-8 and a model
    server whose call id holds a lone-surrogate escape. GET answers 200,
    the long-poll answers 200, and the next message reaches the model."""
    isolate_home(monkeypatch, tmp_path)
    model = AsciiWireModel([
        Reply(tool_calls=[call("read_file", {"path": "README.md"}, id="call_\udc00x")]),
        Reply(content="read it"), Reply(content="again")])
    token = "r4-owner-token-not-real"
    application = build_harness_app(tmp_path, model, api_token=token)
    folder = make_git_repo(tmp_path / "work" / "proj")
    _commit_latin1_names(folder, b"caf\xe9.txt")
    with TestClient(application, headers={"Authorization": f"Bearer {token}"}) as client:
        created = client.post("/harness/sessions", json={
            "model": "scripted", "workspace_kind": "local", "workspace_root": str(folder),
            "message": "go"})
        assert created.status_code == 201, created.text
        sid = created.json()["id"]

        def at_rest():
            view = client.get(f"/harness/sessions/{sid}")
            assert view.status_code == 200, view.text
            body = view.json()
            return body if not body["running"] and body["status"] != "running" else None

        deadline = time.monotonic() + 15
        while (body := at_rest()) is None:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert body["status"] == "completed", (body["status_reason"], body["last_error"])
        page = client.get(f"/harness/sessions/{sid}/events", params={"stream": "false"})
        assert page.status_code == 200, page.text
        sent = client.post(f"/harness/sessions/{sid}/messages", json={"content": "more"})
        assert sent.status_code == 202, sent.text
        deadline = time.monotonic() + 15
        while (body := at_rest()) is None or body["status"] != "completed":
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert len(model.payloads) == 3
        assert "caf\\xe9.txt" in model.payloads[0]["messages"][-1]["content"]


# == conf11: a tool-call name holding a lone surrogate =======================================


async def test_conf11_a_native_call_name_with_a_lone_surrogate_is_an_unknown_tool(
        tmp_path, repo, runtimes):
    model = AsciiWireModel([
        Reply(tool_calls=[call("read_file\ud800", {"path": "README.md"}, id="c1")]),
        Reply(content="ok")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    (asked,) = [t for t in assistant_turns(runtime, sid) if t.get("tool_calls")]
    assert asked["tool_calls"][0]["name"] == "read_file\\ud800"
    (result,) = tool_turns(runtime, sid)
    assert result["meta"]["ok"] is False and "unknown tool" in result["content"].lower()
    _sendable(model)
    await _served(runtime, sid)


async def test_conf11_a_fallback_call_name_with_a_lone_surrogate_gets_the_repair_note(
        tmp_path, repo, runtimes):
    content = '<tool_call>{"name": "read_file\\ud83d", "arguments": {"path": "README.md"}}</tool_call>'
    assert content.isascii()
    model = ScriptedModel([Reply(content=content), Reply(content="sorry, plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    repair = next(t for t in runtime.db.list_harness_turns(sid)
                  if t["meta"].get("synthetic") == "fallback_repair")
    assert 'unknown tool "read_file\\ud83d"' in repair["content"]
    assert len(model.payloads) == 2
    _sendable(model)
    await _served(runtime, sid)


# == conf12: a compaction summary holding a lone surrogate ===================================


async def test_conf12_a_summary_with_a_lone_surrogate_is_stored_and_the_run_goes_on(
        tmp_path, repo, runtimes):
    summary = ("## Goal\nRead the file \ud83d.\n## Decisions and facts established\nNone.\n"
               "## Work done\nRead it.\n## Current plan / next steps\nGo on.\n"
               "## Open problems\nNone")
    runtime, model, sid, row = await _compacting_session(
        tmp_path, repo, runtimes, summaries=[Reply(content=summary)])
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    compaction = next(t for t in runtime.db.list_harness_turns(sid) if t["role"] == "compaction")
    assert compaction["meta"]["summary_source"] == "model"
    assert "Read the file �." in compaction["content"]
    _sendable(model)
    await _served(runtime, sid)


async def test_conf12_same_class_an_unreported_summary_is_still_counted(tmp_path, runtimes):
    """With no completion count from the server, the summary's tokens are
    estimated from its text. A lone surrogate made that estimate raise, and
    the summary was silently never counted against the token budget."""
    runtime = runtimes(tmp_path, ScriptedModel([]))
    sid = (await runtime.create_session({"model": "scripted"}, **ADMIN))["id"]
    before = runtime.db.get_harness_session(sid)["tokens_used"]
    runtime._account_summary(sid, {"messages": [{"role": "user", "content": "x"}]},
                             {"choices": []}, "summary \ud83d " * 100)
    row = runtime.db.get_harness_session(sid)
    assert row["tokens_used"] > before + 300 and row["tokens_estimated"] is True


# == conf13: a spill write that fails ======================================================


class SlowCat(LocalWorkspaceAdapter):
    """`cat slow.txt` takes `delay` seconds; records when it starts, ends,
    or is cancelled."""

    delay = 0.5
    log: list

    async def shell(self, command, **kwargs):
        if "slow.txt" not in command:
            return await super().shell(command, **kwargs)
        self.log.append(("slow start", time.monotonic()))
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.log.append(("slow cancelled", time.monotonic()))
            raise
        result = await super().shell(command, **kwargs)
        self.log.append(("slow end", time.monotonic()))
        return result


def _slow_runtime(tmp_path, repo, runtimes, *, delay: float, order=("big", "slow")):
    (repo / "big.txt").write_text(("y" * 99 + "\n") * 3000)       # 300 KB: spilled
    (repo / "slow.txt").write_text("slow output\n")
    calls = {"big": call("run_shell", {"command": "cat big.txt"}, id="big"),
             "slow": call("run_shell", {"command": "cat slow.txt"}, id="slow")}
    model = ScriptedModel([Reply(tool_calls=[calls[name] for name in order]),
                           Reply(content="done")])
    log: list = []

    def factory(session):
        adapter = SlowCat(session["workspace_root"])
        adapter.log, adapter.delay = log, delay
        return adapter
    return runtimes(tmp_path, model, adapter_factory=factory), model, log


def _no_space(*_args, **_kwargs):
    raise OSError(errno.ENOSPC, "No space left on device")


async def test_conf13_a_failed_spill_write_keeps_the_excerpt_and_the_run_goes_on(
        tmp_path, repo, runtimes, monkeypatch):
    monkeypatch.setattr(runtime_module, "write_spill", _no_space)
    runtime, model, log = _slow_runtime(tmp_path, repo, runtimes, delay=0.3)
    sid = await start(runtime, "read both", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    big, slow = tool_turns(runtime, sid)
    # The finished call keeps its real outcome, with what could be shown.
    assert big["tool_call_id"] == "big" and big["meta"]["ok"] is True
    assert "spilled_to" not in big["meta"]
    assert "unknown" not in big["content"]
    assert "could not be saved" in big["content"] and "No space left on device" in big["content"]
    assert big["content"].startswith("exit 0\n" + "y" * 99)       # the head lines
    assert len(big["content"].encode()) <= runtime.hs.spill_threshold_bytes + 1024
    assert "@scratch/" not in big["content"]
    assert slow["tool_call_id"] == "slow" and slow["content"] == "exit 0\nslow output"
    assert [what for what, _ in log] == ["slow start", "slow end"]
    _sendable(model)
    await _served(runtime, sid)


async def test_conf13_a_failing_call_stops_its_siblings_before_the_run_ends(
        tmp_path, repo, runtimes, monkeypatch):
    """A bug in one call's bookkeeping (here, settling its output raises)
    fails the run, but its sibling is stopped and awaited first: no tool
    runs on, or writes an event, after the run has ended. The finished
    call is written with its real result even though the unfinished one
    comes first, and the spill write failing on the failure path does not
    raise a second time."""
    monkeypatch.setattr(runtime_module, "write_spill", _no_space)
    runtime, model, log = _slow_runtime(tmp_path, repo, runtimes, delay=5.0,
                                        order=("slow", "big"))
    original = runtime._settle_output

    async def settle(run, item):
        if item.call.call_id == "big":
            raise RuntimeError("bookkeeping bug")
        return await original(run, item)

    monkeypatch.setattr(runtime, "_settle_output", settle)
    events = EventLog(runtime.db)
    sid = await start(runtime, "read both", **local(repo))
    row = await wait_run_end(runtime, sid)
    ended = time.monotonic()
    assert row["status"] == "failed" and row["status_reason"] == "internal error: RuntimeError"
    assert [what for what, _ in log] == ["slow start", "slow cancelled"]
    assert log[-1][1] <= ended
    slow, big = tool_turns(runtime, sid)
    assert slow["tool_call_id"] == "slow" and slow["meta"]["ok"] is None
    assert big["tool_call_id"] == "big" and big["meta"]["ok"] is True
    assert "could not be saved" in big["content"] and "unknown" not in big["content"]
    # Nothing is written for the session after its terminal status.
    await asyncio.sleep(0.2)
    kinds = events.kinds(sid)
    last_status = max(i for i, kind in enumerate(kinds) if kind == "session_status")
    assert kinds[last_status + 1:] == []
    await _served(runtime, sid)


async def test_conf13_an_interrupt_while_the_spill_write_fails_still_pauses(
        tmp_path, repo, runtimes, monkeypatch):
    """The cancel path writes a finished call's result too; a spill write
    that fails there must not turn the user's interrupt into a failed run."""
    monkeypatch.setattr(runtime_module, "write_spill", _no_space)
    runtime, model, log = _slow_runtime(tmp_path, repo, runtimes, delay=5.0)
    original = runtime._settle_output

    async def settle_later(run, item):
        if item.call.call_id == "big":
            await asyncio.sleep(10)        # still unsettled when the interrupt lands
        return await original(run, item)

    monkeypatch.setattr(runtime, "_settle_output", settle_later)
    sid = await start(runtime, "read both", **local(repo))
    await asyncio.sleep(0.5)
    await runtime.interrupt(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "paused", (row["status_reason"], row["last_error"])
    big = next(t for t in tool_turns(runtime, sid) if t["tool_call_id"] == "big")
    assert big["meta"]["ok"] is True and "could not be saved" in big["content"]
    await _served(runtime, sid)


async def test_conf13_same_class_a_failed_respill_during_compaction_does_not_fail_the_run(
        tmp_path, repo, runtimes, monkeypatch):
    """Compaction re-spills a kept tool result that is over the threshold
    (here: stored in full under a larger threshold). A failed write keeps
    the excerpt in the copy instead of failing the run."""
    (repo / "big.txt").write_text(("z" * 99 + "\n") * 400)        # 40 KB
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "cat big.txt"})]),
                           Reply(content="read")])
    runtime = runtimes(tmp_path, model, spill_threshold_bytes=1_000_000,
                       spill_threshold_tokens=1_000_000, keep_recent_turns=4)
    sid = await start(runtime, "read it", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    assert len(tool_turns(runtime, sid)[0]["content"]) >= 40_000       # stored in full
    # The admin lowers the threshold; the scratch disk is full.
    with_harness(runtime, spill_threshold_bytes=16384, spill_threshold_tokens=4096)
    monkeypatch.setattr(runtime_module, "write_spill", _no_space)
    # A new message; compaction summarizes the first one and keeps the
    # tool group, which is now over the threshold and is re-spilled.
    runtime.db.add_harness_turn(sid, "user", content="next")
    session = runtime.db.get_harness_session(sid)
    run = runtime_module._Run(sid=sid, run_seq=session["run_seq"], adapter=None,
                              registry=None, ctx=None, checkpoints_available=False,
                              checkpoints_reason=None)
    turns = runtime.db.list_harness_turns(sid)
    done = await runtime._compact(run, session, turns, tokens=1, window=1_000_000,
                                  cause="threshold")
    assert done is True
    copies = [t for t in runtime.db.list_harness_turns(sid)
              if t["role"] == "tool" and t["meta"].get("copied_from_step") is not None]
    assert copies and "could not be saved" in copies[0]["content"]
    assert len(copies[0]["content"].encode()) < 40_000


# == same class: other text that enters storage, a request or a response ==================


async def test_same_class_a_model_error_message_with_a_lone_surrogate_fails_as_a_model_error(
        tmp_path, runtimes):
    model = ScriptedModel([Reply(error="bad request \ud83d here", status=400)])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed" and row["status_reason"] == "model_error"
    assert "bad request � here" in row["last_error"]
    await _served(runtime, sid)


async def test_same_class_a_tools_refusal_with_a_lone_surrogate_still_switches_to_fallback(
        tmp_path, runtimes):
    model = ScriptedModel([Reply(error="tool_choice auto is not supported \ud83d", status=400),
                           Reply(content="plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert row["tool_mode"] == "fallback" and "�" in row["tool_mode_reason"]
    await _served(runtime, sid)


async def test_same_class_a_title_with_a_lone_surrogate_is_refused(tmp_path, runtimes):
    runtime = runtimes(tmp_path, ScriptedModel([]))
    with pytest.raises(HarnessError) as refused:
        await runtime.create_session({"model": "m", "title": "bad \ud83d title"}, **ADMIN)
    assert refused.value.status == 422
    assert runtime.db.list_harness_sessions(limit=None) == []
    sid = (await runtime.create_session({"model": "m"}, **ADMIN))["id"]
    runtime.db.add_harness_turn(sid, "user", content="hi")
    with pytest.raises(HarnessError) as refused:
        await runtime.fork(sid, 0, title="fork \udc80", **ADMIN)
    assert refused.value.status == 422
    assert len(runtime.db.list_harness_sessions(limit=None)) == 1


async def test_same_class_an_approval_preview_with_a_lone_surrogate_can_be_served(
        tmp_path, repo, runtimes):
    model = AsciiWireModel([
        Reply(tool_calls=[call("run_shell", {"command": "rm -rf caf\udce9-dir"}, id="rm1")]),
        Reply(content="ok")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "remove it", **local(repo))
    for _ in range(500):
        cards = [a for a in runtime.db.pending_approvals() if a["run_id"] == f"harness:{sid}"]
        if cards:
            break
        await asyncio.sleep(0.01)
    (card,) = cards
    _encode_like_a_route({"approvals": runtime.db.pending_approvals()})
    assert any("caf\\xe9-dir" in text for text in _strings(card["args"]["preview"]))
    await _served(runtime, sid)
    runtime.db.decide_approval(card["id"], "denied")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])


async def test_same_class_a_rollback_result_naming_a_latin1_file_can_be_served(
        tmp_path, repo, runtimes):
    """The rollback route returns the restored and removed file lists, and
    the safety checkpoint stores them: both hold git's names."""
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "notes.txt", "content": "x\n"})]),
        Reply(content="done")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    (checkpoint,) = runtime.db.list_harness_checkpoints(sid)
    # A file the session did not have at the checkpoint, named in bytes
    # that are not UTF-8 (only in the index: macOS cannot create it).
    _commit_latin1_names(repo, b"caf\xe9.txt")
    result = await runtime.rollback(sid, checkpoint["id"], **ADMIN)
    _encode_like_a_route(result)
    for row in runtime.db.list_harness_checkpoints(sid):
        _encode_like_a_route(row)
    await _served(runtime, sid)


def _odd_mcp_server():
    """An MCP server whose descriptions and answers hold lone surrogates
    (a server's own JSON text, decoded)."""
    low = Server("odd")
    schema = {"type": "object", "properties": {"q": {"type": "string",
                                                     "description": "a query \ud83d"}}}

    @low.list_tools()
    async def list_tools(req: types.ListToolsRequest) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name="look", description="Looks \udce9 up", inputSchema=schema)])

    @low.call_tool()
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        return types.CallToolResult(content=[
            types.TextContent(type="text", text="found caf\udce9.txt and \ud83d")])

    return low


async def test_same_class_an_mcp_server_text_with_lone_surrogates_is_stored(
        tmp_path, runtimes):
    from tests.test_harness_mcp_client import make_manager

    manager, _ = make_manager({"odd": {"command": "odd-mcp", "auto_approve": ["look"]}},
                              {"odd": _odd_mcp_server})
    model = ScriptedModel([Reply(tool_calls=[call("mcp__odd__look", {"q": "x"})]),
                           Reply(content="ok")])
    runtime = runtimes(tmp_path, model, mcp=manager)
    try:
        sid = await start(runtime, "look it up", mcp_servers=["odd"])
        row = await wait_run_end(runtime, sid)
        assert row["status"] == "completed", (row["status_reason"], row["last_error"])
        described = [t["function"]["description"] for t in json.loads(row["tools_json"])]
        assert any(d.endswith("Looks \\xe9 up") for d in described)
        (result,) = tool_turns(runtime, sid)
        assert "found caf\\xe9.txt and \\ud83d" in result["content"]
        _sendable(model)
        await _served(runtime, sid)
        _encode_like_a_route(await runtime.mcp_servers_view(refresh=True))   # GET /harness/mcp-servers
    finally:
        await manager.close()


def test_same_class_measuring_never_raises_on_a_lone_surrogate():
    payload = {"messages": [{"role": "user", "content": "half \ud83d"}],
               "tools": [{"type": "function", "function": {"name": "t", "description": "\udc80"}}]}
    assert estimate_tokens(payload) > 0
    assert ce.estimate_tokens_text("half \ud83d") > 0
    assert ce.message_hash({"role": "user", "content": "\ud83d"})


def test_same_class_display_text_keeps_two_names_apart():
    one, two = b"caf\xe9.txt".decode("utf-8", "surrogateescape"), \
        b"caf\xe8.txt".decode("utf-8", "surrogateescape")
    assert ce.display_text(one) == "caf\\xe9.txt"
    assert ce.display_text(one) != ce.display_text(two)
    assert ce.display_text("read_file\ud800") == "read_file\\ud800"
    assert ce.display_text("plain café") == "plain café"
    assert ce.storable_value({"k\udc80": ["a\udce9", ("b",), 1, None]}) == \
        {"k\\x80": ["a\\xe9", ["b"], 1, None]}
    # Two halves of one character that arrived as two escapes (split across
    # two stream chunks) are joined, not replaced.
    assert ce.storable_text("a \ud83d" + "\ude00 b") == "a \U0001f600 b"
    assert ce.display_text("\ud83d" + "\ude00") == "\U0001f600"


async def test_same_class_every_event_published_can_be_served(tmp_path):
    from app.db import Database
    from app.harness.persistence import HarnessStore

    db = Database(str(tmp_path / "events.db"))
    try:
        hub = EventHub(HarnessStore(db))
        hub.publish("hs_x", "error", {"message": "bad \ud83d", "files": ["caf\udce9.txt"]})
        (event,) = await hub.wait("hs_x", 0, 0)
        _encode_like_a_route({"events": [event]})
        assert event["data"] == {"message": "bad \\ud83d", "files": ["caf\\xe9.txt"]}
        # A row an older build wrote straight to the table is served too.
        db.add_harness_event("hs_x", "error", {"message": "old \udce9"})
        events = await hub.wait("hs_x", event["id"], 0)
        _encode_like_a_route({"events": events})
    finally:
        db.close()
