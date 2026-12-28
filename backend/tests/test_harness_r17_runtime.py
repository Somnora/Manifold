"""Phase 119, review round 17: regression tests for the runtime fixer's findings.

- confirmed[0]: tokens the model streamed into a tool call that was not
  finished were never counted when the reply was interrupted, failed
  mid-stream or passed the reply bound. Only the text, the reasoning and
  the arguments of FINISHED calls were added, so a large write_file
  argument stream counted as 0 and token_budget did not trip. Class: the
  estimate of what a request generated read what the middleware had
  handed out, not what the server streamed. The three paths (and a reply
  with no completion count) now estimate from the raw stream: every
  content, reasoning and tool-call argument fragment read.
- confirmed[1]: one reply carrying thousands of calls that never wait
  (read_file on a missing path) ran them all in one step of the event
  loop, freezing the whole backend for seconds. A reply may now make at
  most MAX_TOOL_CALLS_PER_REPLY calls; every call past it is answered
  "not run" with the limit, in call order, exactly once.
- dupe of confirmed[1]: an error that quotes a value the model sent (a
  200,000-character path or tool name) was kept whole, because errors of
  read_file and calls refused before they run are never spilled. Error
  sentences are now cut at ERROR_TEXT_MAX_CHARS.

No network, no Docker, no real cloud, no real model.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from app.gateway_middleware import estimate_tokens, sse_event
from app.harness import context_engine as ce
from app.harness import runtime as runtime_module
from app.harness import tools as tools_module
from app.model_client import ModelClient, ModelClientError
from tests.harness_support import (
    EventLog,
    Reply,
    ScriptedModel,
    call,
    isolate_home,
    make_git_repo,
    new_text,
    wait_run_end,
)
from tests.speed import slowdown
from tests.test_harness_r1_runtime import ADMIN, local, runtimes  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _turns(runtime, sid, role):
    return [t for t in runtime.db.list_harness_turns(sid) if t["role"] == role]


# == confirmed[0]: what a request generated is counted from the raw stream =======================

ARG_PIECE = "word " * 20                    # 100 characters per chunk
ARG_CHUNKS = 400                            # 40,000 characters of arguments in all
ARG_CHARS = len('{"path": "b.txt", "content": "') + ARG_CHUNKS * len(ARG_PIECE)


class ArgumentStream(ScriptedModel):
    """First request: a write_file call whose arguments stream for 40,000
    characters and never finish. Then it hangs until interrupted ("hang"),
    or the connection fails with `status` ("fail"). Later requests answer
    a short text. `kind="text"` streams the same volume as plain text."""

    def __init__(self, mode: str, *, kind: str = "args", status: int = 502, **kw):
        super().__init__(**kw)
        self.mode, self.kind, self.status = mode, kind, status
        self.streamed = asyncio.Event()
        self.requests = 0

    async def _stream(self, payload):
        self.payloads.append(payload)
        self.requests += 1
        if self.requests > 1 and self.mode == "hang":
            yield self._chunk({"content": "done"}, finish="stop")
            yield "data: [DONE]\n\n"
            return
        if self.kind == "args":
            yield self._chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                               "function": {"name": "write_file",
                                                            "arguments": ""}}]})
            yield self._chunk({"tool_calls": [{"index": 0, "function": {
                "arguments": '{"path": "b.txt", "content": "'}}]})
            for _ in range(ARG_CHUNKS):
                yield self._chunk({"tool_calls": [{"index": 0,
                                                   "function": {"arguments": ARG_PIECE}}]})
        else:
            yield self._chunk({"content": '{"path": "b.txt", "content": "'})
            for number in range(ARG_CHUNKS):
                yield self._chunk({"content": new_text(len(ARG_PIECE), number)})
        self.streamed.set()
        if self.mode == "fail":
            raise ModelClientError("upstream reset", status=self.status)
        await asyncio.Future()


async def _argument_session(tmp_path, runtimes, model, **request):
    repo = make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})
    runtime = runtimes(tmp_path, model, gated_classes=())
    view = await runtime.create_session({"model": "scripted", **local(repo), **request},
                                        **ADMIN)
    return runtime, view["id"]


def _generated(chars: int) -> int:
    return ce.estimate_tokens_text("x" * chars)


async def test_conf0_an_interrupt_inside_a_call_counts_its_streamed_arguments(tmp_path, runtimes):
    model = ArgumentStream("hang")
    runtime, sid = await _argument_session(tmp_path, runtimes, model, token_budget=5000)
    await runtime.send_message(sid, "write a big file", **ADMIN)
    await asyncio.wait_for(model.streamed.wait(), 30)
    await asyncio.sleep(0.05)
    await runtime.interrupt(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_user")
    prompt = estimate_tokens(model.payloads[0])
    # The prompt and all 40,000 characters the server streamed.
    assert row["tokens_used"] == prompt + _generated(ARG_CHARS), (row["tokens_used"], prompt)
    assert row["tokens_estimated"]
    # Over the budget now, so resume asks the model nothing more.
    await runtime.resume(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    assert model.requests == 1
    # Nothing of the unfinished call was kept or run.
    assert not (tmp_path / "repo" / "b.txt").exists()
    assert all(not t.get("tool_calls") for t in _turns(runtime, sid, "assistant"))


async def test_conf0_a_mid_stream_failure_inside_a_call_counts_its_arguments(tmp_path, runtimes):
    model = ArgumentStream("fail", status=502)
    runtime, sid = await _argument_session(tmp_path, runtimes, model, token_budget=5000)
    await runtime.send_message(sid, "write a big file", **ADMIN)
    row = await wait_run_end(runtime, sid)
    # It would be asked again (Phase 277), but this one used up the budget.
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    prompt = estimate_tokens(model.payloads[0])
    assert row["tokens_used"] == prompt + _generated(ARG_CHARS), (row["tokens_used"], prompt)
    assert row["tokens_estimated"]


async def test_conf0_retried_mid_stream_failures_trip_the_budget(tmp_path, runtimes):
    # 503 with a retry hint: the run retries (the runtime's sleep is fast
    # here), and every attempt's arguments count, so the budget stops it.
    model = ArgumentStream("fail", status=503)
    runtime, sid = await _argument_session(tmp_path, runtimes, model, token_budget=20000)
    await runtime.send_message(sid, "write a big file", **ADMIN)
    row = await wait_run_end(runtime, sid)
    per_attempt = estimate_tokens(model.payloads[0]) + _generated(ARG_CHARS)
    assert model.requests * per_attempt >= row["tokens_used"] > 20000, (
        model.requests, row["tokens_used"])
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")


async def test_conf0_a_text_interrupt_counts_the_same_as_before(tmp_path, runtimes):
    # Unchanged behaviour: plain text streamed and interrupted counts the
    # prompt and that text, exactly as before.
    model = ArgumentStream("hang", kind="text")
    runtime, sid = await _argument_session(tmp_path, runtimes, model, token_budget=5000)
    await runtime.send_message(sid, "write a big file", **ADMIN)
    await asyncio.wait_for(model.streamed.wait(), 30)
    await asyncio.sleep(0.05)
    await runtime.interrupt(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    prompt = estimate_tokens(model.payloads[0])
    kept = _turns(runtime, sid, "assistant")[-1]["content"]
    assert len(kept) == ARG_CHARS
    assert row["tokens_used"] == prompt + ce.estimate_tokens_text(kept)


class FloodInsideCall(ScriptedModel):
    """A finished call, then a second call whose arguments flood past the
    reply bound. Later requests answer from the script."""

    async def _stream(self, payload):
        self.payloads.append(payload)
        if len(self.payloads) > 1:
            async for event in super()._stream(payload):
                yield event
            return
        yield self._chunk({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                           "function": {"name": "write_file", "arguments":
                                                        json.dumps({"path": "x.txt",
                                                                    "content": "x"})}}]})
        yield self._chunk({"tool_calls": [{"index": 1, "id": "c2", "type": "function",
                                           "function": {"name": "write_file",
                                                        "arguments": ""}}]})
        for _ in range(1000):
            yield self._chunk({"tool_calls": [{"index": 1,
                                               "function": {"arguments": "a" * 1000}}]})


async def test_conf0_a_reply_cut_at_its_bound_inside_a_call_counts_what_was_read(
        tmp_path, runtimes, monkeypatch):
    monkeypatch.setattr(runtime_module, "REPLY_STREAM_MIN_CHARS", 0)
    monkeypatch.setattr(runtime_module, "REPLY_STREAM_CHARS_PER_TOKEN", 500)
    model = FloodInsideCall([Reply(content="ok")])
    runtime, sid = await _argument_session(tmp_path, runtimes, model, max_output_tokens=100)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "failed"
    assert "bound of 50000 characters" in row["last_error"]
    assert not (tmp_path / "repo" / "x.txt").exists()
    prompt = estimate_tokens(model.payloads[0])
    # 50,000 characters of stream were read; more than 40,000 of them are
    # the second call's arguments (each chunk carries 1,000 of them and
    # about 120 of framing). The finished call alone is about 10 tokens.
    assert row["tokens_used"] - prompt > _generated(40_000), (row["tokens_used"], prompt)


def test_conf0_the_raw_reader_takes_content_reasoning_and_every_argument_fragment():
    def chunk(delta):
        return sse_event({"choices": [{"index": 0, "delta": delta}]})
    assert runtime_module._raw_parts(chunk({"content": "hi"})) == ("hi", "hi")
    assert runtime_module._raw_parts(chunk({"reasoning_content": "think"})) == ("", "think")
    assert runtime_module._raw_parts(chunk({"reasoning": "think"})) == ("", "think")
    assert runtime_module._raw_parts(chunk({"tool_calls": [
        {"index": 0, "function": {"arguments": "{\"a\""}},
        {"index": 1, "function": {"name": "x", "arguments": "1}"}},
        {"index": 2, "function": {"arguments": {"b": 2}}},
        "junk", {"function": None}]})) == ("", "{\"a\"1}{\"b\": 2}")
    assert runtime_module._raw_parts("data: [DONE]\n\n") == ("", "")
    assert runtime_module._raw_parts("data: {not json\n\n") == ("", "")
    # The content reader the fallback rules use is unchanged.
    assert runtime_module._raw_content(chunk({"content": "hi", "reasoning": "r"})) == "hi"


# == confirmed[1]: at most MAX_TOOL_CALLS_PER_REPLY calls of one reply run ========================

class PackedCalls(ModelClient):
    """First reply: `n` read_file calls on a missing path, 500 to a chunk
    (about 110 characters each). Later replies: a short text."""

    model_id = "packed"

    def __init__(self, n: int, *, name: str = "read_file"):
        self.n, self.name, self.requests = n, name, 0

    async def model_info(self, port):
        return {"object": "list", "data": [{"id": "packed", "object": "model",
                                            "max_model_len": 131072}]}

    def chat_stream(self, port, payload):
        self.requests += 1
        return self._gen(self.requests)

    @staticmethod
    def _chunk(delta, finish=None):
        return sse_event({"id": "c", "object": "chat.completion.chunk",
                          "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    async def _gen(self, nth):
        if nth > 1:
            yield self._chunk({"content": "done"}, "stop")
            yield "data: [DONE]\n\n"
            return
        args = json.dumps({"path": "missing.txt"})
        for start in range(0, self.n, 500):
            yield self._chunk({"tool_calls": [
                {"index": i, "id": f"c{i}", "type": "function",
                 "function": {"name": self.name, "arguments": args}}
                for i in range(start, min(self.n, start + 500))]})
            await asyncio.sleep(0)
        yield self._chunk({}, "tool_calls")
        yield "data: [DONE]\n\n"

    async def chat_completion(self, port, payload):
        return {"choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "summary"}}]}


def test_conf1_the_cap_is_a_fixed_number_no_real_model_reaches():
    assert runtime_module.MAX_TOOL_CALLS_PER_REPLY == 128


async def test_conf1_calls_past_the_cap_are_answered_not_run_in_order_once(tmp_path, runtimes):
    cap = runtime_module.MAX_TOOL_CALLS_PER_REPLY
    total = cap + 7
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    runtime = runtimes(tmp_path, PackedCalls(total))
    log = EventLog(runtime.db)
    view = await runtime.create_session({"model": "packed", **local(root)}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    row = await wait_run_end(runtime, sid, timeout=60)
    assert row["status"] == "completed", row
    results = _turns(runtime, sid, "tool")
    # Every id answered exactly once, in call order.
    assert [t["tool_call_id"] for t in results] == [f"c{i}" for i in range(total)]
    for t in results[:cap]:
        assert "does not exist" in t["content"], t["content"]
    for t in results[cap:]:
        assert t["content"].startswith("Error: not run:"), t["content"]
        assert f"{total} tool calls" in t["content"]
        assert f"at most {cap}" in t["content"]
        assert t["meta"]["ok"] is False
    # The calls past the cap never started.
    started = {e["call_id"] for e in log.of("tool_started", sid)}
    assert started == {f"c{i}" for i in range(cap)}


async def test_conf1_a_reply_at_the_cap_runs_every_call(tmp_path, runtimes):
    cap = runtime_module.MAX_TOOL_CALLS_PER_REPLY
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    runtime = runtimes(tmp_path, PackedCalls(cap))
    view = await runtime.create_session({"model": "packed", **local(root)}, **ADMIN)
    await runtime.send_message(view["id"], "hi", **ADMIN)
    row = await wait_run_end(runtime, view["id"], timeout=60)
    assert row["status"] == "completed"
    results = _turns(runtime, view["id"], "tool")
    assert len(results) == cap
    assert all("does not exist" in t["content"] for t in results)


async def test_conf1_an_interrupt_answers_the_calls_past_the_cap_once(tmp_path, runtimes,
                                                                      monkeypatch):
    # The interrupt lands while the batch is running its allowed calls:
    # every call still gets exactly one result, in order.
    cap = runtime_module.MAX_TOOL_CALLS_PER_REPLY
    total = cap + 50
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    runtime = runtimes(tmp_path, PackedCalls(total))
    gate = asyncio.Event()
    original = runtime_module.HarnessRuntime._execute_item

    async def slow(self, run, item):
        if item.call.call_id == "c3":
            gate.set()
            await asyncio.Future()
        return await original(self, run, item)
    monkeypatch.setattr(runtime_module.HarnessRuntime, "_execute_item", slow)
    view = await runtime.create_session({"model": "packed", **local(root)}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    await asyncio.wait_for(gate.wait(), 30)
    await runtime.interrupt(sid, **ADMIN)
    row = await wait_run_end(runtime, sid, timeout=60)
    assert row["status"] == "paused"
    results = _turns(runtime, sid, "tool")
    assert [t["tool_call_id"] for t in results] == [f"c{i}" for i in range(total)]
    assert all(t["content"].startswith("Error: not run:") for t in results[cap:])


class AnswersInOneStep:
    """How many answers to calls are written before the event loop gets its
    next turn. Counted, not timed, so it is the same on a slow machine."""

    def __init__(self, db, monkeypatch):
        self.now, self.most = 0, 0
        write = db.add_harness_turn

        def counted(*args, **fields):
            turn = write(*args, **fields)
            if turn["role"] == "tool":
                if self.now == 0:
                    asyncio.get_running_loop().call_soon(self._next_step)
                self.now += 1
                self.most = max(self.most, self.now)
            return turn
        monkeypatch.setattr(db, "add_harness_turn", counted)

    def _next_step(self):
        self.now = 0


@pytest.mark.parametrize("workspace", ["local", "none"])
async def test_conf1_a_reply_of_thousands_of_calls_does_not_hold_the_event_loop(
        tmp_path, runtimes, monkeypatch, workspace):
    # 1,500 read_file calls that never wait: before the cap they ran back
    # to back in one loop step (about 1 s on a local session). A ticker
    # that sleeps 10 ms must never see a gap of 0.2 s. With the cap, the
    # 128 calls that run take about 0.1 s here.
    n = 1500
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    runtime = runtimes(tmp_path, PackedCalls(n))
    answers = AnswersInOneStep(runtime.db, monkeypatch)
    request = local(root) if workspace == "local" else {"workspace_kind": "none"}
    view = await runtime.create_session({"model": "packed", **request}, **ADMIN)
    sid = view["id"]
    gaps: list[float] = []
    stop = False

    async def ticker():             # CPU time: see _flood_gap in round 16
        last = time.process_time()
        while not stop:
            await asyncio.sleep(0.01)
            now = time.process_time()
            gaps.append(now - last)
            last = now
    ticking = asyncio.ensure_future(ticker())
    await runtime.send_message(sid, "hi", **ADMIN)
    row = await wait_run_end(runtime, sid, timeout=120)
    stop = True
    await ticking
    # Whether 1,500 calls and their results fit the window afterwards is
    # not what is tested here (the session may pause context_exhausted).
    assert row["status"] in ("completed", "paused"), (row["status"], row["status_reason"])
    ids = [t["tool_call_id"] for t in _turns(runtime, sid, "tool")]
    assert ids[:n] == [f"c{i}" for i in range(n)]
    # Every write yields to the event loop (`await asyncio.sleep(0)`).
    assert answers.most == 1
    # And nothing else holds it for long. One longer gap is allowed: a
    # shared machine that does something else for a moment.
    ordered = sorted(gaps)
    slow = slowdown()
    assert ordered[-2] < 0.2 * slow and ordered[-1] < 0.5 * slow, (slow, ordered[-5:])


# == dupe: an error that quotes a value the model sent is cut ====================================

LONG = 200_000


@pytest.mark.parametrize("kind", ["read_file_path", "unknown_tool", "unknown_argument"])
async def test_dupe_an_error_quoting_a_long_value_is_cut(tmp_path, runtimes, kind):
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    if kind == "read_file_path":
        bad = call("read_file", {"path": "d/" + "A" * LONG})
    elif kind == "unknown_tool":
        bad = call("x" * LONG, {})
    else:
        bad = call("read_file", {"path": "a.txt", "k" * LONG: 1})
    model = ScriptedModel([Reply(tool_calls=[bad]), Reply(content="after")])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", **local(root)}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    row = await wait_run_end(runtime, sid, timeout=60)
    assert row["status"] == "completed", row
    result = _turns(runtime, sid, "tool")[0]["content"]
    cap = tools_module.ERROR_TEXT_MAX_CHARS
    assert result.startswith("Error: ")
    assert len(result) < cap + 200, len(result)
    assert "characters of this error are not shown" in result


def test_dupe_bounded_error_keeps_head_and_tail_and_leaves_short_errors_alone():
    cap = tools_module.ERROR_TEXT_MAX_CHARS
    short = "a.txt does not exist"
    assert tools_module.bounded_error(short) == short
    exact = "e" * cap
    assert tools_module.bounded_error(exact) == exact
    long = "HEAD" + "m" * (3 * cap) + "TAIL does not exist"
    cut = tools_module.bounded_error(long)
    assert cut.startswith("HEAD") and cut.endswith("TAIL does not exist")
    shown = cut.split("[...")[0] + cut.split("...]")[1]
    assert len(shown) == cap
    hidden = len(long) - cap
    assert f"[... {hidden} characters of this error are not shown ...]" in cut


async def test_dupe_an_ordinary_error_is_unchanged(tmp_path, runtimes):
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "nope.txt"}),
                                             call("no_such_tool", {})]),
                           Reply(content="after")])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", **local(root)}, **ADMIN)
    await runtime.send_message(view["id"], "hi", **ADMIN)
    await wait_run_end(runtime, view["id"], timeout=60)
    first, second = (t["content"] for t in _turns(runtime, view["id"], "tool"))
    assert first == "Error: nope.txt does not exist"
    assert second.startswith("Error: unknown tool 'no_such_tool'. Available tools: ")


# == same class as confirmed[1]: a cut reply's "not run" answers ==================================

class CutPacked(PackedCalls):
    """`n` complete read_file calls, then one cut inside its arguments by
    the token limit (finish_reason "length"): the middleware drops the
    last call, and every other one is answered "not run"."""

    async def _gen(self, nth):
        if nth > 1:
            yield self._chunk({"content": "done"}, "stop")
            yield "data: [DONE]\n\n"
            return
        args = json.dumps({"path": "missing.txt"})
        for start in range(0, self.n, 500):
            yield self._chunk({"tool_calls": [
                {"index": i, "id": f"c{i}", "type": "function",
                 "function": {"name": "read_file", "arguments": args}}
                for i in range(start, min(self.n, start + 500))]})
            await asyncio.sleep(0)
        yield self._chunk({"tool_calls": [{"index": self.n, "id": "cut", "type": "function",
                                           "function": {"name": "read_file",
                                                        "arguments": '{"pa'}}]})
        yield self._chunk({}, "length")
        yield "data: [DONE]\n\n"


async def test_class_a_cut_reply_of_many_calls_does_not_hold_the_event_loop(
        tmp_path, runtimes, monkeypatch):
    # 1,500 answers written in one loop step took about 0.4 s; 20,000 took 5 s.
    n = 1500
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    runtime = runtimes(tmp_path, CutPacked(n))
    answers = AnswersInOneStep(runtime.db, monkeypatch)
    view = await runtime.create_session({"model": "packed", **local(root)}, **ADMIN)
    sid = view["id"]
    gaps: list[float] = []
    stop = False

    async def ticker():             # CPU time: see _flood_gap in round 16
        last = time.process_time()
        while not stop:
            await asyncio.sleep(0.01)
            now = time.process_time()
            gaps.append(now - last)
            last = now
    ticking = asyncio.ensure_future(ticker())
    await runtime.send_message(sid, "hi", **ADMIN)
    await wait_run_end(runtime, sid, timeout=120)
    stop = True
    await ticking
    results = _turns(runtime, sid, "tool")
    assert [t["tool_call_id"] for t in results][:n] == [f"c{i}" for i in range(n)]
    assert all(t["meta"]["synthetic"] == "reply_cut_off" for t in results[:n])
    # Every write yields to the event loop (`await asyncio.sleep(0)`).
    assert answers.most == 1
    # And nothing else holds it for long. One longer gap is allowed: a
    # shared machine that does something else for a moment.
    ordered = sorted(gaps)
    slow = slowdown()
    assert ordered[-2] < 0.2 * slow and ordered[-1] < 0.5 * slow, (slow, ordered[-5:])


async def test_class_an_interrupt_while_a_cut_reply_is_answered_answers_every_call_once(
        tmp_path, runtimes, monkeypatch):
    n = 600
    root = tmp_path / "ws"
    make_git_repo(root, {"a.txt": "hi\n"})
    runtime = runtimes(tmp_path, CutPacked(n))
    view = await runtime.create_session({"model": "packed", **local(root)}, **ADMIN)
    sid = view["id"]
    original = runtime_module.HarnessRuntime._write_cut_answer
    interrupted: list = []
    after_cancel: list = []

    def write(self, run, turn, stored, text):
        if asyncio.current_task().cancelling():
            after_cancel.append(stored["id"])     # written by the cancel path
        original(self, run, turn, stored, text)
        if stored["id"] == "c5" and not interrupted:
            interrupted.append(asyncio.ensure_future(runtime.interrupt(sid, **ADMIN)))
    monkeypatch.setattr(runtime_module.HarnessRuntime, "_write_cut_answer", write)
    await runtime.send_message(sid, "hi", **ADMIN)
    row = await wait_run_end(runtime, sid, timeout=60)
    await asyncio.gather(*interrupted)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_user")
    results = _turns(runtime, sid, "tool")
    assert [t["tool_call_id"] for t in results] == [f"c{i}" for i in range(n)]
    assert all(t["meta"]["synthetic"] == "reply_cut_off" for t in results)
    # The interrupt landed part way: the rest were written by the cancel path.
    assert after_cancel and after_cancel[-1] == f"c{n - 1}", after_cancel[:3]
