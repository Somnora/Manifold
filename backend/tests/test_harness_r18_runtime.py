"""Phase 119, review round 18: regression tests for the runtime fixer's findings.

- confirmed[1] (with its dupe): an interrupted compaction summary request
  was never counted against token_budget, though its prompt was sent and
  an interrupted main request always is. Each interrupt and resume during
  a compaction sent another full summary prompt the budget never saw, and
  tokens_estimated stayed false. The summarizer now follows the main
  path's interrupt rule: once the request is sent, an interrupt adds the
  prompt estimate and flags the count as an estimate.
- confirmed[2]: when the summarizer's completion count is not believed
  (missing, or 0), its completion was estimated from the summary text
  only; the message's reasoning was left out. It is now estimated from
  everything the message carried (content, reasoning, any tool-call
  argument), read by the same rule as a streamed reply (_generated_text).

No network, no Docker, no real cloud, no real model.
"""

from __future__ import annotations

import asyncio

import pytest

from app.gateway_middleware import estimate_tokens
from app.harness import context_engine as ce
from app.harness import runtime as runtime_module
from tests.harness_support import (
    Reply,
    ScriptedModel,
    call,
    isolate_home,
    make_git_repo,
    wait_run_end,
)
from tests.test_harness_r1_runtime import ADMIN, local, runtimes  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _shrink_then(runtime, holder, reply: Reply):
    """A scripted reply that, when its request arrives, shrinks the window
    so the NEXT step must compact first (the setup of
    test_harness_runtime._compacting_session)."""
    def respond(payload):
        tokens = estimate_tokens(payload)
        runtime.db.update_harness_session(holder["sid"],
                                          context_window=int(tokens / 0.78 * 0.9))
        holder["shrunk"] = True
        return reply
    return respond


async def _session_that_compacts(tmp_path, runtimes, model, *, token_budget=10**9):
    repo = make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})
    (repo / "long.txt").write_text("".join(f"row {i:03d} of a long file\n" for i in range(400)))
    runtime = runtimes(tmp_path, model, keep_recent_turns=2)
    holder: dict = {}
    model.push(Reply(tool_calls=[call("read_file", {"path": "long.txt"})]),
               _shrink_then(runtime, holder,
                            Reply(tool_calls=[call("read_file", {"path": "README.md"})])),
               Reply(content="done"), Reply(content="done"), Reply(content="done"))
    view = await runtime.create_session({"model": "scripted", **local(repo),
                                         "context_window": 1_000_000,
                                         "max_output_tokens": 256,
                                         "token_budget": token_budget}, **ADMIN)
    holder["sid"] = view["id"]
    return runtime, view["id"], holder


# == confirmed[1]: an interrupted summary request is counted ======================================


class HangingSummary(ScriptedModel):
    """The summarizer's request never answers until the run is interrupted."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.summary_started = asyncio.Event()

    async def chat_completion(self, port, payload):
        self.summary_payloads.append(payload)
        self.summary_started.set()
        await asyncio.Future()


async def test_conf1_an_interrupted_summary_request_is_counted_every_time(tmp_path, runtimes):
    """Interrupted during the summary request: its prompt estimate is added
    and the count is flagged, as for an interrupted main request. A resume
    runs the compaction again; interrupted again, it is counted again."""
    model = HangingSummary()
    runtime, sid, _ = await _session_that_compacts(tmp_path, runtimes, model)
    await runtime.send_message(sid, "read long.txt", **ADMIN)
    for cycle in (1, 2):
        await asyncio.wait_for(model.summary_started.wait(), 20)
        before = runtime.db.get_harness_session(sid)
        out = await runtime.interrupt(sid, **ADMIN)
        after = runtime.db.get_harness_session(sid)
        assert (out["status"], out["reason"]) == ("paused", "interrupted_by_user")
        assert len(model.summary_payloads) == cycle
        added = after["tokens_used"] - before["tokens_used"]
        assert added == estimate_tokens(model.summary_payloads[-1]), (cycle, added)
        assert after["tokens_estimated"] is True
        # The main request's measured prompt stays: the summary request is
        # not the main prefix, and a finished summary leaves it alone too.
        assert after["last_prompt_tokens"] == before["last_prompt_tokens"]
        model.summary_started.clear()
        await runtime.resume(sid, **ADMIN)


async def test_conf1_an_interrupt_before_the_summary_request_is_sent_counts_nothing(
        tmp_path, runtimes):
    """A cancel that lands while the summarizer is still being routed (the
    request never went out) adds nothing: nothing was sent."""
    model = ScriptedModel()
    runtime, sid, holder = await _session_that_compacts(tmp_path, runtimes, model)
    routing = asyncio.Event()
    plan = runtime.gateway.plan

    async def hanging_plan(*a, **k):
        if holder.get("shrunk"):
            # The first plan after the window shrank is the summarizer's.
            routing.set()
            await asyncio.Future()
        return await plan(*a, **k)
    runtime.gateway.plan = hanging_plan
    await runtime.send_message(sid, "read long.txt", **ADMIN)
    await asyncio.wait_for(routing.wait(), 20)
    before = runtime.db.get_harness_session(sid)
    out = await runtime.interrupt(sid, **ADMIN)
    after = runtime.db.get_harness_session(sid)
    assert out["status"] == "paused"
    assert model.summary_payloads == []
    assert after["tokens_used"] == before["tokens_used"]
    assert after["tokens_estimated"] == before["tokens_estimated"]


async def test_conf1_a_finished_summary_is_counted_once(tmp_path, runtimes):
    """Pin: a summary that comes back is counted by its usage, once, and the
    interrupt rule adds nothing to it."""
    model = ScriptedModel(summaries=[Reply(content=SUMMARY, usage={"prompt_tokens": 1000,
                                                                   "completion_tokens": 77})])
    runtime, sid, _ = await _session_that_compacts(tmp_path, runtimes, model)
    seen = []
    account = runtime._account_summary

    def spy(sid_, payload, response, generated):
        start = runtime.db.get_harness_session(sid_)["tokens_used"]
        account(sid_, payload, response, generated)
        seen.append(runtime.db.get_harness_session(sid_)["tokens_used"] - start)
    runtime._account_summary = spy
    await runtime.send_message(sid, "read long.txt", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert seen == [1077]


# == confirmed[2]: a summary with no believed completion count is estimated from all it carried ==

REASONING = "thinking " * 5000              # 45,000 characters
SUMMARY = ("## Goal\nG\n## Decisions and facts established\nN\n## Work done\nW\n"
           "## Current plan / next steps\nP\n## Open problems\nNone")
ARGUMENTS = '{"path": "notes.txt"}'


class ReasoningSummary(ScriptedModel):
    """The summarizer answers with a summary, a long reasoning_content and
    a tool call, and the usage given (or none)."""

    def __init__(self, usage, *, field="reasoning_content", **k):
        super().__init__(**k)
        self.usage, self.field = usage, field

    async def chat_completion(self, port, payload):
        self.summary_payloads.append(payload)
        body = {"choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": SUMMARY, self.field: REASONING,
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "read_file", "arguments": ARGUMENTS}}]}}]}
        if self.usage is not None:
            body["usage"] = self.usage
        return body


@pytest.mark.parametrize("usage,field", [
    ({"prompt_tokens": 50, "completion_tokens": 0}, "reasoning_content"),
    (None, "reasoning_content"),
    ({"prompt_tokens": 50}, "reasoning"),
], ids=["completion-0", "no-usage", "reasoning-field"])
async def test_conf2_an_uncounted_summary_estimates_its_reasoning_and_arguments(
        tmp_path, runtimes, usage, field):
    model = ReasoningSummary(usage, field=field)
    runtime, sid, _ = await _session_that_compacts(tmp_path, runtimes, model)
    seen = []
    account = runtime._account_summary

    def spy(sid_, payload, response, generated):
        start = runtime.db.get_harness_session(sid_)["tokens_used"]
        account(sid_, payload, response, generated)
        seen.append(runtime.db.get_harness_session(sid_)["tokens_used"] - start)
    runtime._account_summary = spy
    await runtime.send_message(sid, "read long.txt", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    prompt = 50 if usage else estimate_tokens(model.summary_payloads[0])
    completion = ce.estimate_tokens_text(SUMMARY + REASONING + ARGUMENTS)
    assert completion > 12_000
    assert seen == [prompt + completion]
    assert row["tokens_estimated"] is True
    compaction = next(t for t in runtime.db.list_harness_turns(sid) if t["role"] == "compaction")
    # The summary itself is still only the content.
    assert compaction["meta"]["summary_source"] == "model"
    assert "thinking" not in compaction["content"]


async def test_conf2_a_reported_completion_count_is_still_believed(tmp_path, runtimes):
    """Pin: a real completion count is used as it came, reasoning or not."""
    model = ReasoningSummary({"prompt_tokens": 50, "completion_tokens": 900})
    runtime, sid, _ = await _session_that_compacts(tmp_path, runtimes, model)
    seen = []
    account = runtime._account_summary

    def spy(sid_, payload, response, generated):
        start = runtime.db.get_harness_session(sid_)["tokens_used"]
        account(sid_, payload, response, generated)
        seen.append(runtime.db.get_harness_session(sid_)["tokens_used"] - start)
    runtime._account_summary = spy
    await runtime.send_message(sid, "read long.txt", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert seen == [950]


def test_conf2_one_reader_for_a_streamed_delta_and_a_whole_message():
    """_generated_text reads a non-streamed message by the same rule
    _raw_parts reads a streamed delta: content, reasoning (reasoning_content,
    else reasoning) and every tool-call argument, an object one written back."""
    fields = {"content": "a", "reasoning_content": "b", "reasoning": "x",
              "tool_calls": [{"function": {"arguments": "c"}},
                             {"function": {"arguments": {"k": 1}}},
                             {"function": {"arguments": 5}}, "junk"]}
    assert runtime_module._generated_text(fields) == 'ab' + 'c' + '{"k": 1}'
    assert runtime_module._generated_text({"content": ["part"], "reasoning": "r"}) == "r"
    assert runtime_module._generated_text({}) == ""
    import json
    chunk = "data: " + json.dumps({"choices": [{"delta": fields}]}) + "\n\n"
    assert runtime_module._raw_parts(chunk) == ("a", runtime_module._generated_text(fields))
