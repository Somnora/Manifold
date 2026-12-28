"""Phase 119, review round 15: regression tests for the runtime findings.

- confirmed[3]: in mock mode every harness session set off the F12
  truncation check. MockModelClient counted prompt_tokens as the WORDS of
  the message texts (no tools, no framing), always under half of the
  harness's bytes/3.5 estimate, so the session got a made-up window
  (source "observed_truncation") and paused context_exhausted for good.
  The mock now counts its prompt the way the estimate does (see the
  report: the change is in app/model_client.py, which this fixer does not
  own; these tests fail until it is applied).
- confirmed[4]: an interrupt whose command had already ended by itself
  when the stop reached it, but whose exit code is not known (a start
  mark still set, a `.refused` mark), got `ok` false and "stopped while
  running". `ok` is now null and the sentence says only what is known. A
  command still running when a confirmed stop reached it keeps `ok` false
  (it did not finish): that is pinned at the runtime level too.
- contested[0] (decision): a model reply has a size bound. A stream that
  ignores max_tokens is read only up to a bound fixed before reading
  starts; what was read is kept as an assistant turn marked with the
  bound, counted (estimated), none of its tool calls run, and the run
  fails with a clear reason.
- contested[1] (decision): revoking a principal stops its sessions from
  acting under that name: no new run, no next model call, no tool call,
  no manifold op, even one a human approved.

No network, no Docker, no real cloud, no real model.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from app.gateway_middleware import estimate_tokens, sse_event
from app.harness import HarnessError
from app.harness import runtime as runtime_module
from app.harness.approvals import principal_problem
from app.harness.persistence import TEXT_INTERRUPTED_STOPPED
from app.harness.runtime import USER_INTERRUPT_CAUSE, _CallState
from app.harness.tools import ToolCall, ToolRegistry, manifold_ops
from app.harness.workspace import NullWorkspace, ProcessInfo
from app.model_client import MockModelClient, ModelClient
from tests.harness_support import (
    EventLog,
    FakeGateway,
    LocalBashConnection,
    Reply,
    ScriptedModel,
    call,
    isolate_home,
    make_git_repo,
    make_manifold_services,
    make_tool_context,
    new_text,
    tool_call,
    tool_session,
    wait_run_end,
    wait_until,
)
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    OPERATOR,
    runtimes,
    tool_turns,
)
from tests.test_harness_runtime import _shell_started, decide_next, pending


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


A10 = {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}


def assistant_turns(runtime, sid: str) -> list[dict]:
    return [t for t in runtime.db.list_harness_turns(sid) if t["role"] == "assistant"]


# == confirmed[3]: mock mode is not read as a server that cut the prompt =======================


def test_conf3_the_mock_counts_its_prompt_like_the_estimate_it_is_checked_against():
    """The cause: the mock's prompt count left out the tools and every
    message's framing, so it was always far under the estimate."""
    mock = MockModelClient()
    payload = {"messages": [{"role": "system", "content": "be brief and exact"},
                            {"role": "user", "content": "list the files"}],
               "tools": [{"type": "function", "function": {
                   "name": "read_file", "parameters": {"type": "object"}}}]}
    usage = mock._usage(payload, {"content": "ok", "reasoning": None, "tool_calls": []})
    assert usage["prompt_tokens"] == estimate_tokens(payload)
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    # A scripted usage is still sent verbatim.
    assert mock._usage(payload, {"usage": {"prompt_tokens": 7}}) == {"prompt_tokens": 7}


@pytest.mark.parametrize("kind", ["none", "local"])
async def test_conf3_a_mock_mode_session_keeps_its_window_and_does_not_pause(
        tmp_path, runtimes, kind):
    """The shipped mock wiring: MockModelClient() with no max_model_len, as
    main.py builds it, behind an instance attempt. The session's window
    stays unknown (config_default) and is never replaced by the mock's
    count; nothing claims a truncation."""
    repo = make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})
    runtime = runtimes(tmp_path, gateway=FakeGateway(MockModelClient()))
    log = EventLog(runtime.db)
    extra = {"workspace_root": str(repo)} if kind == "local" else {}
    view = await runtime.create_session(
        {"model": MockModelClient.DEFAULT_MODEL, "workspace_kind": kind, **extra}, **ADMIN)
    sid = view["id"]
    assert view["context_window_source"] == "config_default"
    await runtime.send_message(
        sid, "Please list the files in the repository and summarise the README.", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert log.of("context_truncation_suspected", sid) == []
    assert row["context_window"] is None
    assert row["context_window_source"] == "config_default"
    assert (row["status"], row["status_reason"]) == ("completed", None)


# == confirmed[4]: an interrupt's `ok` says only what is known ===================================


def _interrupted_item(info: ProcessInfo) -> _CallState:
    item = _CallState(call=ToolCall(call_id="c1", name="run_shell",
                                    arguments={"command": "make"}, raw_arguments="{}",
                                    step_index=1))
    item.started = True
    item.process = info
    return item


async def test_conf4_a_command_that_had_ended_with_no_known_code_is_not_ok_false(
        tmp_path, runtimes):
    """The stop found the command's own process already gone, and the tool
    could not say how it ended (no exit code kept: a start mark still
    set, a `.refused` mark). It is neither "stopped while running" nor a
    failure: `ok` is null."""
    runtime = runtimes(tmp_path, ScriptedModel())
    info = ProcessInfo(kind="remote", stop_confirmed=True, ended_before_stop=True)
    text, meta = runtime._synthetic_result(None, _interrupted_item(info), USER_INTERRUPT_CAUSE)
    assert meta["ok"] is None
    assert meta["stop_confirmed"] is True
    assert "while running" not in text
    assert "had already exited when the stop reached it" in text
    assert "what the command did is not known" in text


@pytest.mark.parametrize("kind", ["local", "docker", "remote"])
async def test_conf4_a_command_stopped_while_running_keeps_ok_false(tmp_path, runtimes, kind):
    """Unchanged: a confirmed stop of a command whose process was still
    running when the stop reached it means it did not finish."""
    runtime = runtimes(tmp_path, ScriptedModel())
    info = ProcessInfo(kind=kind, stop_confirmed=True)
    text, meta = runtime._synthetic_result(None, _interrupted_item(info), USER_INTERRUPT_CAUSE)
    assert meta["ok"] is False
    assert text == runtime_module._stopped_text(kind)
    if kind == "local":
        assert text == TEXT_INTERRUPTED_STOPPED


async def test_conf4_an_interrupt_during_the_login_profile_is_ok_false_at_the_runtime(
        tmp_path, runtimes):
    """The finder's case, end to end: ~/.bash_profile never returns, the
    start mark still holds its byte, the user interrupts. The command
    never finished (it never started, or it was killed while its shell
    still ran), the stop is confirmed: the tool turn's `ok` is false and
    the text says it may have partly run. Pinned so the turn, the guide
    and DECISIONS cannot drift apart again."""
    root = make_git_repo(tmp_path / "remote-root", {"README.md": "remote\n"})
    conn = LocalBashConnection(tmp_path / "remote-side")
    (conn.home / ".bash_profile").write_text("sleep 30\n")

    class Dispatcher:
        def touch_activity(self, instance_id):
            pass

    model = ScriptedModel([Reply(tool_calls=[call("run_shell",
                                                  {"command": "touch X; sleep 30"})])])
    runtime = runtimes(tmp_path, model, connection_for=lambda iid: conn,
                       remote_allowed_roots=(os.path.realpath(tmp_path),),
                       dispatcher=Dispatcher())
    log = EventLog(runtime.db)
    view = await runtime.create_session(
        {"model": "scripted", "workspace_kind": "remote_gpu", "instance_id": "i-remote",
         "workspace_root": os.path.realpath(root)}, **OPERATOR)
    sid = view["id"]
    await runtime.send_message(sid, "go", **OPERATOR)
    await decide_next(runtime, sid, "approved")
    started = await _shell_started(runtime, log, sid)
    pidfile = Path(started["pidfile"].replace("$HOME", str(conn.home)))
    start_mark = pidfile.with_name(pidfile.name + ".start")
    await wait_until(lambda: pidfile.exists() and start_mark.exists()
                     and start_mark.stat().st_size > 0)
    await runtime.interrupt(sid, **OPERATOR)
    (tool,) = tool_turns(runtime, sid)
    assert tool["meta"]["stop_confirmed"] is True
    assert tool["meta"]["ok"] is False
    assert tool["content"] == runtime_module._stopped_text("remote")
    assert not (Path(root) / "X").exists()


# == contested[0]: a model reply has a size bound ================================================


class FloodModel(ModelClient):
    """A model server that ignores max_tokens: an optional complete tool
    call, then `chunks` chunks of `size` characters of text, then a
    finish. Records how much it sent and whether its stream was closed."""

    model_id = "flood"

    def __init__(self, *, chunks: int, size: int, with_call: bool = False):
        self.chunks, self.size, self.with_call = chunks, size, with_call
        self.sent = 0
        self.closed = False
        self.payloads: list[dict] = []

    async def model_info(self, port):
        return {"object": "list", "data": [{"id": "flood", "object": "model"}]}

    def chat_stream(self, port, payload):
        self.payloads.append(payload)
        return self._gen()

    @staticmethod
    def _chunk(delta: dict, finish=None) -> str:
        return sse_event({"id": "c", "object": "chat.completion.chunk",
                          "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    async def _gen(self):
        try:
            if self.with_call:
                yield self._chunk({"tool_calls": [{
                    "index": 0, "id": "call_flood", "type": "function",
                    "function": {"name": "manifold_ops",
                                 "arguments": json.dumps({"op": "list_instances"})}}]})
            for number in range(self.chunks):
                self.sent += 1
                yield self._chunk({"content": new_text(self.size, number)})
                await asyncio.sleep(0)
            yield self._chunk({}, "tool_calls" if self.with_call else "stop")
            yield "data: [DONE]\n\n"
        finally:
            self.closed = True

    async def chat_completion(self, port, payload):
        raise AssertionError("no summary expected")


def _small_bound(monkeypatch):
    # A bound this test can pass quickly: 100 tokens x 64 characters.
    monkeypatch.setattr(runtime_module, "REPLY_STREAM_MIN_CHARS", 0)
    monkeypatch.setattr(runtime_module, "REPLY_STREAM_CHARS_PER_TOKEN", 64)
    return 100 * 64


async def test_cont0_a_reply_past_its_size_bound_is_cut_kept_marked_counted_and_fails(
        tmp_path, runtimes, monkeypatch):
    bound = _small_bound(monkeypatch)
    model = FloodModel(chunks=10_000, size=1000)
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    view = await runtime.create_session({"model": "flood", "workspace_kind": "none",
                                         "max_output_tokens": 100}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    row = await wait_run_end(runtime, sid)

    # Reading stopped at the bound and the stream was closed (the upstream
    # request ends), long before the server's 10 MB.
    assert model.closed is True
    assert model.sent <= bound // 1000 + 2
    # What was read is kept, marked with the bound, and never more.
    (turn,) = assistant_turns(runtime, sid)
    assert 0 < len(turn["content"]) <= bound
    sent = "".join(new_text(1000, number) for number in range(model.sent))
    assert sent.startswith(turn["content"])
    assert turn["meta"]["reply_size_limit"] == bound
    assert turn["tool_calls"] in (None, [])
    (event,) = log.of("assistant_turn", sid)
    assert event["reply_size_limit"] == bound and event["tool_calls"] == []
    # It is counted: the prompt was sent and the text was generated.
    assert row["tokens_used"] >= estimate_tokens(model.payloads[0]) + len(turn["content"]) // 4
    assert row["tokens_estimated"]
    # The run fails, saying why; nothing asks the broken server again.
    assert row["status"] == "failed"
    assert f"{bound} characters" in row["last_error"]
    assert "max_tokens 100" in row["last_error"]
    assert len(model.payloads) == 1


async def test_cont0_a_cut_reply_runs_none_of_its_tool_calls(tmp_path, runtimes, monkeypatch):
    _small_bound(monkeypatch)
    model = FloodModel(chunks=10_000, size=1000, with_call=True)
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    view = await runtime.create_session({"model": "flood", "workspace_kind": "none",
                                         "max_output_tokens": 100}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed"
    assert "none of its tool calls were run" in row["last_error"]
    assert tool_turns(runtime, sid) == []
    assert log.of("tool_started", sid) == []
    (turn,) = assistant_turns(runtime, sid)
    assert turn["tool_calls"] in (None, [])


async def test_cont0_a_reply_within_its_bound_is_untouched(tmp_path, runtimes, monkeypatch):
    bound = _small_bound(monkeypatch)
    # A whole reply a little under the bound, framing included.
    model = FloodModel(chunks=(bound // 1000) - 2, size=1000)
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "flood", "workspace_kind": "none",
                                         "max_output_tokens": 100}, **ADMIN)
    await runtime.send_message(view["id"], "hi", **ADMIN)
    row = await wait_run_end(runtime, view["id"])
    assert (row["status"], row["status_reason"]) == ("completed", None)
    (turn,) = assistant_turns(runtime, view["id"])
    assert len(turn["content"]) == model.sent * 1000
    assert "reply_size_limit" not in turn["meta"]


def test_cont0_the_bound_never_cuts_a_server_that_keeps_to_max_tokens():
    """One chunk per token, each with its full framing (a usage object in
    every chunk included), stays inside the bound up to max_tokens 32768.
    Above that the bound stops growing (REPLY_STREAM_MAX_CHARS, review
    round 16, contested1): an ordinary stream, whose chunks carry no usage
    (Manifold asks for it only at the end), still fits up to 65536."""
    chunk = sse_event({"id": "chatcmpl-" + "0" * 32, "object": "chat.completion.chunk",
                       "created": 1734100000, "model": "meta-llama/Llama-3.1-70B-Instruct",
                       "choices": [{"index": 0, "delta": {"content": " token"},
                                    "logprobs": None, "finish_reason": None}],
                       "usage": {"prompt_tokens": 123456, "completion_tokens": 65536,
                                 "total_tokens": 188992}})
    for max_tokens in (1, 256, 16384, 32768):
        assert len(chunk) * max_tokens < runtime_module.reply_stream_limit(max_tokens)
    ordinary = sse_event({"id": "chatcmpl-" + "0" * 32, "object": "chat.completion.chunk",
                          "created": 1734100000, "model": "meta-llama/Llama-3.1-70B-Instruct",
                          "choices": [{"index": 0, "delta": {"content": " token"},
                                       "logprobs": None, "finish_reason": None}]})
    for max_tokens in (32768, 65536):
        assert len(ordinary) * max_tokens < runtime_module.reply_stream_limit(max_tokens)


async def test_cont0_an_oversized_summary_is_a_failed_summary(tmp_path, runtimes, monkeypatch):
    """Same class, the summarizer: a summary longer than its call's bound
    is not stored as the compaction; the deterministic digest is."""
    _small_bound(monkeypatch)
    model = ScriptedModel([Reply(content="first answer")], summaries=[
        Reply(content="## Goal\n" + "y" * 100_000)])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", "workspace_kind": "none",
                                         "max_output_tokens": 100}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    await wait_run_end(runtime, sid)
    run = runtime_module._Run(sid=sid, run_seq=0, adapter=None, registry=None, ctx=None,
                              checkpoints_available=False, checkpoints_reason=None)
    session = runtime.db.get_harness_session(sid)
    turns = runtime.db.list_harness_turns(sid)
    text, source = await runtime._summarize(run, session, turns, 100, 32768)
    assert source == "fallback"
    assert "y" * 1000 not in text


# == contested[1]: a revoked principal's sessions act no more =====================================


def mint(db, name: str = "op1", role: str = "operator") -> None:
    db.create_principal(name=name, token_hash=f"hash-of-{name}", created_by="owner", role=role)


def test_cont1_principal_problem_reads_the_row_now():
    class Db:
        rows: dict = {}

        def principal_by_name(self, name):
            return self.rows.get(name)

    db = Db()
    # No row: the owner, or an open backend's "api". Nothing to revoke.
    assert principal_problem(db, "owner") is None
    assert principal_problem(db, None) is None
    db.rows["op1"] = {"name": "op1", "role": "operator", "revoked_at": None}
    assert principal_problem(db, "op1") is None
    db.rows["old"] = {"name": "old", "role": None, "revoked_at": None}   # pre-roles row
    assert principal_problem(db, "old") is None
    db.rows["op1"]["revoked_at"] = "2026-12-13T00:00:00+00:00"
    assert "('op1') has been revoked" in principal_problem(db, "op1")
    db.rows["v"] = {"name": "v", "role": "viewer", "revoked_at": None}
    assert "role 'viewer'" in principal_problem(db, "v")
    db.rows["odd"] = {"name": "odd", "role": "superuser", "revoked_at": None}
    assert principal_problem(db, "odd") is not None     # an unknown role fails closed


async def test_cont1_no_new_run_starts_under_a_revoked_creator(tmp_path, runtimes, db):
    mint(db)
    model = ScriptedModel([Reply(content="hello")])
    runtime = runtimes(tmp_path, model, db=db)
    view = await runtime.create_session({"model": "scripted", "workspace_kind": "none"},
                                        **OPERATOR)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **OPERATOR)
    assert (await wait_run_end(runtime, sid))["status"] == "completed"
    db.revoke_principal("op1")

    # An admin's message or resume would run under op1's name: refused.
    for attempt in (lambda: runtime.send_message(sid, "carry on", **ADMIN),
                    lambda: runtime.resume(sid, **ADMIN)):
        with pytest.raises(HarnessError) as refused:
            await attempt()
        assert refused.value.status == 409
        assert "('op1') has been revoked" in refused.value.message
        assert "fork" in refused.value.message
    assert len(model.payloads) == 1

    # A run that starts anyway (one queued before the revocation, a
    # restart) pauses before it calls anything.
    db.add_harness_inbox(sid, "queued earlier", kind="user", created_by="op1")
    runtime._start_run(sid, role="admin")
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
    assert "('op1') has been revoked" in row["last_error"]
    assert len(model.payloads) == 1

    # A fork is the admin's own session: it runs under the admin's name.
    model.push(Reply(content="forked and working"))
    forked = await runtime.fork(sid, 1, **ADMIN)
    new = forked["session"]["id"]
    assert runtime.db.get_harness_session(new)["created_by"] == ADMIN["principal"]
    await runtime.send_message(new, "go on", **ADMIN)
    assert (await wait_run_end(runtime, new))["status"] == "completed"


async def test_cont1_an_approved_launch_does_not_run_under_a_revoked_creator(
        tmp_path, runtimes, orchestrator, db):
    """The card waits, the creator is revoked, another operator approves:
    the call is refused after the approval, no launch row exists, and the
    session pauses."""
    mint(db)
    model = ScriptedModel([Reply(tool_calls=[call("manifold_ops",
                                                  {"op": "launch_gpu", "args": A10})]),
                           Reply(content="should not be asked")])
    runtime = runtimes(tmp_path, model, db=db, orchestrator=orchestrator)
    view = await runtime.create_session({"model": "scripted", "workspace_kind": "none"},
                                        **OPERATOR)
    sid = view["id"]
    await runtime.send_message(sid, "launch a gpu", **OPERATOR)
    await wait_until(lambda: pending(runtime, sid))
    db.revoke_principal("op1")
    await decide_next(runtime, sid, "approved")
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
    assert db.list_launches() == []
    (tool,) = tool_turns(runtime, sid)
    assert tool["content"].startswith("Error: not run: the key that created this session "
                                      "('op1') has been revoked")
    assert "until an admin restores access" not in tool["content"]
    assert tool["meta"]["ok"] is False
    assert len(model.payloads) == 1


async def test_cont1_a_live_run_stops_before_its_next_model_call(
        tmp_path, runtimes, orchestrator, db, monkeypatch):
    """Revoked while a tool runs: the run pauses before it asks the model
    again."""
    mint(db)

    async def list_and_revoke(ctx, args, principal):
        db.revoke_principal("op1")
        return {"instances": []}

    monkeypatch.setitem(manifold_ops.HANDLERS, "list_instances", list_and_revoke)
    model = ScriptedModel([Reply(tool_calls=[call("manifold_ops", {"op": "list_instances"})]),
                           Reply(content="should not be asked")])
    runtime = runtimes(tmp_path, model, db=db, orchestrator=orchestrator)
    view = await runtime.create_session({"model": "scripted", "workspace_kind": "none"},
                                        **OPERATOR)
    sid = view["id"]
    await runtime.send_message(sid, "list", **OPERATOR)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "access_revoked")
    assert len(model.payloads) == 1
    (tool,) = tool_turns(runtime, sid)
    assert tool["meta"]["ok"] is True       # it ran before the revocation


async def test_cont1_manifold_ops_asks_again_at_the_moment_of_the_op(
        tmp_path, orchestrator, db):
    """The op itself refuses in its own task, right before the guarded
    call, whatever checked earlier."""
    mint(db)
    db.revoke_principal("op1")
    services = make_manifold_services(orchestrator=orchestrator, db=db)
    ctx, rec = await make_tool_context(
        NullWorkspace(), scratch_root=tmp_path / "s",
        session=tool_session(sandbox="none", workspace_kind="none", created_by="op1",
                             gated=()),
        services=services)
    registry = ToolRegistry.for_session(workspace_kind="none", manifold_ops=True,
                                        mcp_specs=[], checkpoints_available=False)
    prepared = await registry.prepare(tool_call("manifold_ops", {"op": "launch_gpu",
                                                                 "args": A10}), ctx)
    assert prepared.error is None, prepared.error
    out = await registry.execute(prepared, ctx)
    assert out.ok is False
    assert out.text.startswith("Error: not run: the key that created this session ('op1') "
                               "has been revoked")
    assert db.list_launches() == []
    (row,) = rec.audit_rows("harness_op")
    assert row["ok"] is False
