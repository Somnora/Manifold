"""Phase 119: the harness context engine and prompts, tested as pure code.

The prefix invariant is simulated here without the runtime: a growing list
of turn rows (assistant tool calls, tool results, reminders on the newest
turn) is rendered into 10 successive requests, exactly as the run loop
will do, and each request must extend the previous one byte for byte.
The runtime-level version of the same test belongs to the runtime builder.
"""

from __future__ import annotations

import copy
import json
import random

import pytest

from app import gateway_middleware as gm
from app.gateway_middleware import (
    ChatStreamNormalizer,
    MiddlewareOptions,
    ToolCallEvent,
)
from app.harness import context_engine as ce
from app.harness import prompts

SESSION_ID = "hs_test0000001"

READ_FILE = {"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string"},
                                  "start_line": {"type": "integer"}},
                   "required": ["path"], "additionalProperties": False}}}
GREP = {"type": "function", "function": {
    "name": "grep_search", "description": "Search files.",
    "parameters": {"type": "object",
                   "properties": {"pattern": {"type": "string"}},
                   "required": ["pattern"], "additionalProperties": False}}}
EDIT = {"type": "function", "function": {
    "name": "edit_file", "description": "Edit a file.",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string"},
                                  "old_text": {"type": "string"},
                                  "new_text": {"type": "string"}},
                   "required": ["path", "old_text", "new_text"],
                   "additionalProperties": False}}}
TOOLS = [READ_FILE, GREP, EDIT]
DECLARED = gm.declared_tools(TOOLS)


def make_session(tool_mode: str = "native", **overrides) -> dict:
    fallback = tool_mode == "fallback"
    system = prompts.build_system_prompt(
        workspace={"kind": "local", "root": "/work/repo", "sandbox": "host",
                   "checkpoints": True},
        tool_mode=tool_mode, tool_names=[t["function"]["name"] for t in TOOLS],
        pinned=[("AGENTS.md", "Run the tests with make test.")],
        project_brief=None, fallback_tools=TOOLS if fallback else None)
    tools_json = "[]" if fallback else ce.canonical_json(TOOLS)
    session = {
        "id": SESSION_ID, "system_prompt": system, "tools_json": tools_json,
        "tool_mode": tool_mode, "prefix_epoch": 0, "last_call_epoch": None,
        "last_prompt_tokens": None, "temperature": None,
        "max_output_tokens": 16384,
    }
    session.update(overrides)
    return session


class Transcript:
    """Turn rows shaped like HarnessStore returns them."""

    def __init__(self):
        self.turns: list[dict] = []

    def add(self, role: str, **fields) -> dict:
        row = {"id": len(self.turns) + 1, "session_id": SESSION_ID,
               "step_index": len(self.turns), "role": role, "content": None,
               "reasoning_content": None, "tool_calls": None,
               "tool_call_id": None, "tool_name": None, "usage": None,
               "cached_tokens": None, "meta": {}}
        row.update(fields)
        self.turns.append(row)
        return row

    def call(self, call_id: str, name: str, **arguments) -> dict:
        return {"id": call_id, "name": name,
                "arguments": json.dumps(arguments)}

    def attach_reminder(self, text: str) -> bool:
        """What the runtime does before each request."""
        if not ce.needs_reminder(self.turns):
            return False
        newest = self.turns[-1]
        newest["meta"] = {**newest["meta"], "reminder": text}
        return True

    def copy_after_compaction(self, kept: list[dict]) -> None:
        """What add_harness_compaction does with the kept tail."""
        for turn in kept:
            fields = {k: copy.deepcopy(v) for k, v in turn.items()
                      if k not in ("id", "step_index", "role")}
            fields["meta"] = {**turn["meta"],
                              "copied_from_step": turn["step_index"]}
            self.add(turn["role"], **fields)


def run_ten_requests(tool_mode: str):
    """Ten successive requests from a growing transcript, the way the run
    loop builds them. Returns (session, transcript, requests, replies)."""
    session = make_session(tool_mode)
    t = Transcript()
    t.add("user", content="Fix the failing test in calc.py.")
    requests, replies = [], []
    for k in range(10):
        reminder = prompts.build_reminder(
            step=k + 1, max_steps=100, git_delta=[" M calc.py"] if k else [],
            tokens_used=1000 * k, context_tokens=900 * (k + 1),
            context_window=32768)
        assert t.attach_reminder(reminder)
        requests.append(ce.build_messages(session, t.turns,
                                          replay_reasoning=True))
        reply = t.add(
            "assistant", content=f"Looking at step {k}.",
            reasoning_content=f"I should inspect more ({k}).",
            tool_calls=[t.call(f"call_{k}_a", "read_file", path=f"f{k}.py"),
                        t.call(f"call_{k}_b", "grep_search", pattern=f"p{k}")],
            usage={"prompt_tokens": 900 * (k + 1), "completion_tokens": 40})
        replies.append(reply)
        for call in reply["tool_calls"]:
            t.add("tool", tool_call_id=call["id"], tool_name=call["name"],
                  content=f"result of {call['name']} at step {k}\nsecond line",
                  meta={"ok": True})
        if k == 4:
            # A steer message taken from the inbox at the next boundary.
            t.add("user", content="Also update the README.")
    return session, t, requests, replies


# ---------------------------------------------------------------------------
# the prefix invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool_mode", ["native", "fallback"])
def test_prefix_invariant_across_ten_requests(tool_mode):
    session, t, requests, replies = run_ten_requests(tool_mode)
    first = ce.message_hash(requests[0][0])
    assert requests[0][0] == {"role": "system",
                              "content": session["system_prompt"]}
    for k, request in enumerate(requests):
        assert ce.message_hash(request[0]) == first
        # The newest message carries this request's reminder, at its end.
        assert request[-1]["content"].endswith("\n</harness_status>")
        assert f"Step {k + 1} of at most 100" in request[-1]["content"]
    for k in range(9):
        previous, nxt = requests[k], requests[k + 1]
        # Request k+1 is request k, untouched, then k's reply rendered ...
        assert nxt[:len(previous)] == previous
        assert ce.prefix_hashes(nxt)[:len(previous)] == \
            ce.prefix_hashes(previous)
        assert nxt[len(previous)] == ce.render_turn(
            replies[k], tool_mode=tool_mode, replay_reasoning=True)
        # ... then only newer turns.
        assert len(nxt) > len(previous) + 1
    # Every old reminder is still there, byte for byte, and nowhere else.
    # (messages[0] is skipped: the system prompt explains the convention.)
    last = requests[-1]
    reminders = sum(m["content"].count("<harness_status>") for m in last[1:]
                    if isinstance(m.get("content"), str))
    assert reminders == 10


def test_compaction_keeps_the_system_message_and_starts_a_new_epoch():
    session, t, requests, _ = run_ten_requests("native")
    before = ce.build_messages(session, t.turns, replay_reasoning=True)
    plan = ce.plan_compaction(t.turns, keep_recent=4, max_tail_tokens=10_000)
    assert plan is not None
    to_summarize, kept = plan
    # The user's current request (the instruction and the steer) is kept
    # word for word ahead of the tail (review round 2, conf14), and is
    # also in the summarized range.
    request = [turn for turn in t.turns if turn["role"] == "user"]
    assert kept[:2] == request
    assert all(turn in to_summarize for turn in request)
    tail = kept[2:]
    assert tail[0]["role"] in ("user", "assistant")
    covered = ce.compaction_range(to_summarize)
    assert covered == (0, to_summarize[-1]["step_index"])
    content = ce.compaction_turn_content(
        "## Goal\nFix calc.py.\n## Decisions and facts established\nNone.\n"
        "## Work done\nRead files.\n## Current plan / next steps\nEdit.\n"
        "## Open problems\nNone.", ce.active_files(to_summarize), covered)
    t.add("compaction", content=content, meta={
        "covers_from_step": covered[0], "covers_through_step": covered[1],
        "summary_source": "model"})
    t.copy_after_compaction(kept)
    session = {**session, "prefix_epoch": 1}
    assert t.attach_reminder("Step 11.")
    after = ce.build_messages(session, t.turns, replay_reasoning=True)

    # messages[0] is still the same bytes: the cache keeps the system prompt.
    assert ce.message_hash(after[0]) == ce.message_hash(requests[0][0])
    # A new epoch: the prefix diverges right after the system message.
    assert after[1]["role"] == "user"
    assert after[1]["content"].startswith(
        f'<compaction_summary covers_steps="{covered[0]}-{covered[1]}">')
    assert ce.prefix_hashes(after)[1] != ce.prefix_hashes(before)[1]
    # The request follows the summary in the same user message, word for
    # word, each message behind the note that says it is not new.
    assert after[1]["content"].endswith("".join(
        "\n\n" + ce.REPEATED_REQUEST_NOTE + "\n\n" + turn["content"]
        for turn in request))
    # The kept tail renders exactly as the original turns did.
    original_tail = [ce.render_turn(turn, tool_mode="native",
                                    replay_reasoning=True) for turn in tail]
    assert after[2:-1] == original_tail[:-1]
    assert after[-1]["content"].startswith(original_tail[-1]["content"])
    # active_turns now starts at the compaction turn.
    assert ce.active_turns(t.turns)[0]["role"] == "compaction"

    # The next request extends this one, as before the compaction.
    reply = t.add("assistant", content="Done.", usage=None)
    t.add("user", content="Thanks.")
    assert t.attach_reminder("Step 12.")
    later = ce.build_messages(session, t.turns, replay_reasoning=True)
    assert later[:len(after)] == after
    assert later[len(after)] == ce.render_turn(reply, tool_mode="native",
                                               replay_reasoning=True)


def test_a_second_compaction_folds_the_first_summary_in():
    session, t, _, _ = run_ten_requests("native")
    to_summarize, kept = ce.plan_compaction(t.turns, keep_recent=4)
    covered = ce.compaction_range(to_summarize)
    t.add("compaction", content=ce.compaction_turn_content(
        "## Goal\nx", ["calc.py"], covered),
        meta={"covers_from_step": covered[0]})
    t.copy_after_compaction(kept)
    for k in range(3):
        reply = t.add("assistant", content=f"more {k}", tool_calls=[
            t.call(f"c{k}", "edit_file", path=f"new{k}.py", old_text="a",
                   new_text="b")])
        t.add("tool", tool_call_id=f"c{k}", tool_name="edit_file",
              content="ok", meta={"ok": True})
        assert reply
    plan = ce.plan_compaction(t.turns, keep_recent=2)
    assert plan is not None
    again, _ = plan
    assert again[0]["role"] == "compaction"
    # The range reaches back to what the first summary covered.
    assert ce.compaction_range(again)[0] == covered[0]
    # Files touched carries the first summary's list forward.
    assert ce.active_files(again)[0] == "calc.py"


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------


def test_native_rendering():
    t = Transcript()
    t.add("user", content="hi", meta={"reminder": "Step 1."})
    a = t.add("assistant", content=None, reasoning_content="think",
              tool_calls=[t.call("c1", "read_file", path="a.py")])
    t.add("tool", tool_call_id="c1", tool_name="read_file", content="body")
    t.add("assistant", content="All done.", reasoning_content="")
    msgs = ce.build_messages(make_session("native"), t.turns,
                             replay_reasoning=True)
    assert msgs[1] == {"role": "user", "content":
                       "hi\n\n<harness_status>\nStep 1.\n</harness_status>"}
    assert msgs[2] == {
        "role": "assistant", "content": "", "reasoning_content": "think",
        "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "read_file", "arguments": a["tool_calls"][0]["arguments"]}}]}
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "body"}
    # No tool_calls field when there are none; empty reasoning is omitted.
    assert msgs[4] == {"role": "assistant", "content": "All done."}
    # replay_reasoning=False drops reasoning_content everywhere.
    plain = ce.build_messages(make_session("native"), t.turns,
                              replay_reasoning=False)
    assert all("reasoning_content" not in m for m in plain)


def test_fallback_rendering():
    t = Transcript()
    t.add("user", content="read two files")
    t.add("assistant", content="Reading both.",
          tool_calls=[t.call("c1", "read_file", path="b.py", start_line=3),
                      t.call("c2", "read_file", path="a.py")])
    t.add("tool", tool_call_id="c1", tool_name="read_file", content="B")
    t.add("tool", tool_call_id="c2", tool_name="read_file", content="A",
          meta={"reminder": "Step 2."})
    msgs = ce.build_messages(make_session("fallback"), t.turns,
                             replay_reasoning=False)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assistant = msgs[2]
    assert "tool_calls" not in assistant
    assert assistant["content"] == (
        "Reading both."
        '\n<tool_call>{"arguments": {"path": "b.py", "start_line": 3}, '
        '"name": "read_file"}</tool_call>'
        '\n<tool_call>{"arguments": {"path": "a.py"}, '
        '"name": "read_file"}</tool_call>')
    # Both results in ONE user message, in call order, reminder after them.
    assert msgs[3]["content"] == (
        '<tool_result name="read_file" id="c1">\nB\n</tool_result>\n\n'
        '<tool_result name="read_file" id="c2">\nA\n</tool_result>\n\n'
        "<harness_status>\nStep 2.\n</harness_status>")
    # The system prompt carries the tool list and the protocol instead.
    assert "tools" not in ce.request_payload(make_session("fallback"), msgs,
                                             max_tokens=100)
    assert prompts.FALLBACK_PROTOCOL in msgs[0]["content"]
    assert '"required": ["path"]' in msgs[0]["content"]


def test_fallback_replay_is_the_form_the_parser_recovers():
    """What the model sees of its earlier calls is exactly the protocol the
    gateway's leaked-call filter turns back into calls."""
    t = Transcript()
    turn = t.add("assistant", content="Checking.",
                 tool_calls=[t.call("c1", "read_file", path="x.py"),
                             t.call("c2", "grep_search", pattern="def ")])
    text = ce.render_turn(turn, tool_mode="fallback",
                          replay_reasoning=False)["content"]
    norm = ChatStreamNormalizer(MiddlewareOptions(
        declared_tools=DECLARED, id_seed=f"{SESSION_ID}:1"))
    events = norm.feed_chunk({"choices": [{"index": 0, "delta": {
        "content": text}, "finish_reason": "stop"}]})
    events += norm.finish()
    calls = [e.call for e in events if isinstance(e, ToolCallEvent)]
    assert [(c.name, c.parsed) for c in calls] == [
        ("read_file", {"path": "x.py"}), ("grep_search", {"pattern": "def "})]
    assert ce.fallback_repair_reason(text, DECLARED) is None


def test_adjacent_user_messages_are_merged():
    t = Transcript()
    t.add("user", content="first")
    t.add("user", content="second")
    t.add("assistant", content="ok")
    t.add("compaction", content="<compaction_summary covers_steps=\"0-2\">\n"
          "s\n</compaction_summary>")
    t.add("user", content="copied user turn", meta={"copied_from_step": 0})
    msgs = ce.build_messages(make_session(), t.turns, replay_reasoning=True)
    # Only the active turns (from the compaction) are sent, merged.
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[1]["content"].endswith(
        "</compaction_summary>\n\ncopied user turn")
    plain = ce.merge_adjacent_user_messages([
        {"role": "user", "content": "a"}, {"role": "user", "content": "b"},
        {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}])
    assert plain == [{"role": "user", "content": "a\n\nb"},
                     {"role": "assistant", "content": "c"},
                     {"role": "user", "content": "d"}]
    # Fallback: tool results then a steer message become one user message.
    t2 = Transcript()
    t2.add("assistant", content="", tool_calls=[t2.call("c1", "read_file",
                                                         path="a")])
    t2.add("tool", tool_call_id="c1", tool_name="read_file", content="A")
    t2.add("user", content="steer")
    msgs = ce.build_messages(make_session("fallback"), t2.turns,
                             replay_reasoning=True)
    assert [m["role"] for m in msgs] == ["system", "assistant", "user"]
    assert msgs[2]["content"].endswith("</tool_result>\n\nsteer")


def test_reminder_format_and_when_one_is_needed():
    assert ce.with_reminder("body", "Step 3.") == (
        "body\n\n<harness_status>\nStep 3.\n</harness_status>")
    assert ce.render_reminder("x") == "<harness_status>\nx\n</harness_status>"
    assert ce.with_reminder("body", None) == "body"
    t = Transcript()
    assert ce.needs_reminder(t.turns) is False
    for role in ("user", "tool", "compaction"):
        t = Transcript()
        t.add(role, content="x")
        assert ce.needs_reminder(t.turns) is True
        t.turns[-1]["meta"]["reminder"] = "Step 1."
        assert ce.needs_reminder(t.turns) is False
    t = Transcript()
    t.add("assistant", content="x")
    assert ce.needs_reminder(t.turns) is False


def test_unknown_role_is_refused_not_dropped():
    t = Transcript()
    t.add("system", content="nope")
    with pytest.raises(ValueError, match="unknown role"):
        ce.build_messages(make_session(), t.turns, replay_reasoning=True)


def test_request_payload_omits_empty_tools():
    msgs = [{"role": "system", "content": "s"}]
    native = ce.request_payload(make_session(), msgs, max_tokens=500)
    assert native["tools"] == TOOLS and native["tool_choice"] == "auto"
    empty = ce.request_payload(make_session(tools_json="[]"), msgs,
                               max_tokens=500)
    assert "tools" not in empty and "tool_choice" not in empty
    assert "temperature" not in empty
    warm = ce.request_payload(make_session(temperature=0.2), msgs,
                              max_tokens=500)
    assert warm["temperature"] == 0.2
    assert ce.max_tokens_for_call(16384, None, 1000) == 16384
    assert ce.max_tokens_for_call(16384, 32768, 1000) == 16384
    assert ce.max_tokens_for_call(16384, 32768, 30000) == 32768 - 30000 - 256
    assert ce.max_tokens_for_call(16384, 32768, 32700) == 256


def test_same_rows_render_byte_identical_json():
    session, t, _, _ = run_ten_requests("fallback")
    once = json.dumps(ce.build_messages(session, t.turns,
                                        replay_reasoning=True))
    shuffled = copy.deepcopy(t.turns)
    random.Random(7).shuffle(shuffled)
    twice = json.dumps(ce.build_messages(session, shuffled,
                                         replay_reasoning=True))
    assert once == twice
    assert json.dumps(ce.build_messages(copy.deepcopy(session), t.turns,
                                        replay_reasoning=True)) == once


def test_the_token_estimate_is_the_gateways_not_a_copy():
    assert ce.estimate_tokens is gm.estimate_tokens
    assert ce.ESTIMATE_BYTES_PER_TOKEN is gm.ESTIMATE_BYTES_PER_TOKEN
    assert ce.estimate_tokens_text("a" * 7) == 2
    assert ce.estimate_tokens_text("") == 0
    assert ce.estimate_tokens_text(None) == 0


# ---------------------------------------------------------------------------
# token accounting
# ---------------------------------------------------------------------------


def _accounting_transcript():
    t = Transcript()
    t.add("user", content="go", meta={"reminder": "Step 1."})
    t.add("assistant", content="calling",
          tool_calls=[t.call("c1", "read_file", path="a.py")])
    t.add("tool", tool_call_id="c1", tool_name="read_file",
          content="x" * 350)
    return t


def test_context_tokens_uses_the_reported_count_in_the_same_epoch():
    t = _accounting_transcript()
    session = make_session(last_prompt_tokens=1000, last_call_epoch=0,
                           prefix_epoch=0)
    tool_estimate = gm.estimate_tokens({"messages": [ce.render_turn(
        t.turns[2], tool_mode="native", replay_reasoning=True)]})
    tokens, exact = ce.context_tokens(session, t.turns,
                                      last_completion_tokens=50,
                                      last_call_through_step=0)
    assert (tokens, exact) == (1000 + 50 + tool_estimate, False)
    # Only the reply since the call, completion reported: nothing estimated.
    tokens, exact = ce.context_tokens(session, t.turns[:2],
                                      last_completion_tokens=50,
                                      last_call_through_step=0)
    assert (tokens, exact) == (1050, True)
    # Completion not reported: the reply is estimated too.
    reply_and_tool = gm.estimate_tokens({"messages": [
        ce.render_turn(turn, tool_mode="native", replay_reasoning=True)
        for turn in t.turns[1:]]})
    tokens, exact = ce.context_tokens(session, t.turns,
                                      last_completion_tokens=None,
                                      last_call_through_step=0)
    assert (tokens, exact) == (1000 + reply_and_tool, False)


@pytest.mark.parametrize("overrides", [
    {"last_prompt_tokens": 1000, "last_call_epoch": 0, "prefix_epoch": 1},
    {"last_prompt_tokens": 1000, "last_call_epoch": None, "prefix_epoch": 0},
    {"last_prompt_tokens": None, "last_call_epoch": 0, "prefix_epoch": 0},
])
def test_context_tokens_estimates_when_the_report_is_stale_or_missing(
        overrides):
    t = _accounting_transcript()
    session = make_session(**overrides)
    expected = gm.estimate_tokens({
        "messages": ce.build_messages(session, t.turns, replay_reasoning=True),
        "tools": TOOLS})
    tokens, exact = ce.context_tokens(session, t.turns,
                                      last_completion_tokens=50,
                                      last_call_through_step=0)
    # The stale or missing report is not used at all: a pure estimate.
    assert (tokens, exact) == (expected, False)


def test_should_compact_and_truncation():
    assert ce.should_compact(780, 1000, 0.78) is True
    assert ce.should_compact(779, 1000, 0.78) is False
    assert ce.should_compact(10**9, None, 0.78) is False
    assert ce.truncation_suspected(400, 1000) is True
    assert ce.truncation_suspected(600, 1000) is False
    assert ce.truncation_suspected(None, 1000) is False
    session = make_session()
    budget = ce.tail_token_budget(session, 32768, summary_tokens=2000)
    used = (ce.estimate_tokens_text(session["system_prompt"])
            + ce.estimate_tokens_text(session["tools_json"]) + 2000)
    assert budget == 16384 - used


# ---------------------------------------------------------------------------
# compaction planning
# ---------------------------------------------------------------------------


def _owner_of(turns, index):
    for j in range(index - 1, -1, -1):
        if turns[j]["role"] == "assistant":
            return turns[j]
    return None


def _varied_transcript():
    """User turns, tool groups of 1-3 calls, plain replies, a steer."""
    t = Transcript()
    rng = random.Random(3)
    t.add("user", content="start")
    for k in range(12):
        n = rng.choice([0, 1, 2, 3])
        calls = [t.call(f"s{k}c{i}", "read_file", path=f"f{k}{i}")
                 for i in range(n)]
        t.add("assistant", content=f"step {k}", tool_calls=calls or None)
        for call in calls:
            t.add("tool", tool_call_id=call["id"], tool_name="read_file",
                  content="r" * rng.choice([10, 100, 1000]), meta={"ok": True})
        if k % 5 == 4:
            t.add("user", content=f"steer {k}")
    return t


def _assert_coherent(to_summarize, kept):
    if kept:
        assert kept[0]["role"] in ("user", "assistant")
    kept_ids = {id(turn) for turn in kept}
    for index, turn in enumerate(kept):
        if turn["role"] == "tool":
            owner = _owner_of(kept, index)
            assert owner is not None and id(owner) in kept_ids
    summarized = to_summarize
    for index, turn in enumerate(summarized):
        if turn["role"] == "assistant" and turn.get("tool_calls"):
            answered = {r["tool_call_id"] for r in summarized[index + 1:]
                        if r["role"] == "tool"}
            assert {c["id"] for c in turn["tool_calls"]} <= answered


def test_plan_compaction_never_splits_a_tool_group():
    t = _varied_transcript()
    for keep_recent in range(0, len(t.turns) + 2):
        plan = ce.plan_compaction(t.turns, keep_recent=keep_recent)
        if plan is None:
            continue
        to_summarize, kept = plan
        assert to_summarize + kept == ce.active_turns(t.turns)
        _assert_coherent(to_summarize, kept)
        if keep_recent and kept:
            assert len(kept) >= keep_recent


def test_plan_compaction_respects_the_token_bound():
    t = _varied_transcript()

    def estimate(turn):
        return len(turn.get("content") or "")

    # The newest turn is a tool result: the model is about to answer the
    # last assistant turn's group, so that group is kept whatever the bound
    # (review finding conf10). Everything else obeys the bound.
    pending = t.turns[ce.pending_start(t.turns):]
    assert pending[0]["role"] == "assistant" and pending[0]["tool_calls"]
    for bound in (0, 50, 200, 1000, 2500, 10**6):
        plan = ce.plan_compaction(t.turns, keep_recent=6,
                                  max_tail_tokens=bound, estimate=estimate)
        if plan is None:
            continue
        to_summarize, kept = plan
        _assert_coherent(to_summarize, kept)
        assert (kept == pending
                or sum(estimate(turn) for turn in kept) <= bound)
        assert kept[-len(pending):] == pending
    # A bound of zero summarizes everything but that group.
    to_summarize, kept = ce.plan_compaction(
        t.turns, keep_recent=6, max_tail_tokens=0, estimate=estimate)
    assert kept == pending
    assert len(to_summarize) == len(t.turns) - len(pending)


def test_plan_compaction_returns_none_when_there_is_nothing_to_summarize():
    t = Transcript()
    t.add("user", content="a")
    t.add("assistant", content="b")
    assert ce.plan_compaction(t.turns, keep_recent=8) is None
    assert ce.plan_compaction([], keep_recent=2) is None
    # Only the previous summary before the tail: nothing would shrink.
    t = Transcript()
    t.add("compaction", content="<compaction_summary covers_steps=\"0-1\">\n"
          "x\n</compaction_summary>")
    t.add("user", content="a")
    t.add("assistant", content="b")
    assert ce.plan_compaction(t.turns, keep_recent=2) is None


def test_a_group_still_waiting_for_results_is_never_split():
    t = Transcript()
    t.add("user", content="go")
    t.add("assistant", content="x")
    t.add("user", content="more")
    t.add("assistant", content="", tool_calls=[
        t.call("c1", "read_file", path="a"), t.call("c2", "read_file",
                                                    path="b")])
    t.add("tool", tool_call_id="c1", tool_name="read_file", content="A")
    # c2 has no result yet: the tail may start at the assistant, not later.
    # "more" is the user's current request, kept ahead of it (conf14).
    to_summarize, kept = ce.plan_compaction(t.turns, keep_recent=1)
    assert [turn["step_index"] for turn in kept] == [2, 3, 4]
    assert [turn["step_index"] for turn in to_summarize] == [0, 1, 2]


# ---------------------------------------------------------------------------
# the compaction block, its file list and the fallback digest
# ---------------------------------------------------------------------------


def test_active_files_counts_only_writes_that_succeeded():
    t = Transcript()
    t.add("assistant", content="", tool_calls=[
        t.call("e1", "edit_file", path="./src/a.py", old_text="x",
               new_text="y"),
        t.call("e2", "write_file", path="b.py", content="z"),
        t.call("e3", "edit_file", path="denied.py", old_text="x",
               new_text="y"),
        t.call("r1", "read_file", path="read.py")])
    t.add("tool", tool_call_id="e1", tool_name="edit_file", content="ok",
          meta={"ok": True})
    t.add("tool", tool_call_id="e2", tool_name="write_file", content="ok",
          meta={"ok": True})
    t.add("tool", tool_call_id="e3", tool_name="edit_file",
          content="DENIED by admin", meta={"ok": False})
    t.add("tool", tool_call_id="r1", tool_name="read_file", content="x",
          meta={"ok": True})
    t.add("assistant", content="", tool_calls=[
        t.call("e4", "edit_file", path="src/a.py", old_text="y",
               new_text="z")])
    t.add("tool", tool_call_id="e4", tool_name="edit_file", content="ok",
          meta={"ok": True})
    assert ce.active_files(t.turns) == ["src/a.py", "b.py"]


def test_active_files_cap_keeps_the_most_recently_touched():
    t = Transcript()
    for i in range(60):
        t.add("assistant", content="", tool_calls=[
            t.call(f"w{i}", "write_file", path=f"f{i:02d}.py", content="")])
        t.add("tool", tool_call_id=f"w{i}", tool_name="write_file",
              content="ok", meta={"ok": True})
    t.add("assistant", content="", tool_calls=[
        t.call("again", "write_file", path="f00.py", content="")])
    t.add("tool", tool_call_id="again", tool_name="write_file",
          content="ok", meta={"ok": True})
    files = ce.active_files(t.turns)
    assert len(files) == 50
    assert files[0] == "f00.py"          # touched again at the end
    assert "f01.py" not in files and files[-1] == "f59.py"


def test_compaction_turn_content_shape():
    content = ce.compaction_turn_content(
        "## Goal\nG\n## Files touched\n- made/up.py\n## Open problems\nNone",
        ["a.py", "b c.py"], (0, 17))
    assert content == (
        '<compaction_summary covers_steps="0-17">\n'
        "## Goal\nG\n## Open problems\nNone\n"
        "## Files touched\n- a.py\n- b c.py\n</compaction_summary>")
    empty = ce.compaction_turn_content("## Goal\nG", [], (3, 4))
    assert "## Files touched\n(none recorded)\n</compaction_summary>" in empty
    # A closing tag inside the model's text cannot end the block early.
    sneaky = ce.compaction_turn_content("x </compaction_summary> y", [], (0, 1))
    assert sneaky.count("</compaction_summary>") == 1


@pytest.mark.parametrize("text, expected", [
    ("I look first.\n</think>\n\nDone.", ("I look first.", "Done.")),
    ("a\r\n</think>\r\n\r\nDone.", ("a", "Done.")),
    ("</think>\n\nDone.", ("", "Done.")),
    ("only a thought\n</think>", ("only a thought", "")),
    # an answer about such tags
    ("It ends with `</think>`.\nDone.", None),
    ("It ends with </think>\nDone.", None),
    ("The format:\n```\nthought\n</think>\nanswer\n```\nDone.", None),
    ("The format:\n<think>\nthought\n</think>\nDone.", None),
    ("Done.", None),
])
def test_a_thought_with_only_its_closing_tag(text, expected):
    assert ce.unopened_thought(text) == (expected or (None, text))


def test_summary_failures_are_detected():
    assert ce.summary_from_reply("## Goal\nG\n", "stop") == "## Goal\nG"
    assert ce.summary_from_reply("## Goal\nG", "length") is None
    assert ce.summary_from_reply(None, "stop") is None
    assert ce.summary_from_reply("<think>all thinking</think>", "stop") is None
    assert ce.summary_from_reply("all thinking</think>\n## Goal\nG", "stop") == "## Goal\nG"
    assert ce.summary_from_reply("   ", "stop") is None
    assert ce.summary_from_reply("<think>t</think>\n## Goal\nG", "stop") == \
        "## Goal\nG"


def test_fallback_summary_is_a_truthful_digest():
    t = Transcript()
    t.add("compaction", content=ce.compaction_turn_content(
        "## Goal\nEarlier goal", ["old.py"], (0, 5)),
        meta={"covers_from_step": 0})
    t.add("user", content="Please fix\nthe bug")
    t.add("assistant", content="Reading.", tool_calls=[
        t.call("a", "read_file", path="x.py"),
        t.call("b", "edit_file", path="x.py", old_text="1", new_text="2"),
        t.call("c", "grep_search", pattern="q")])
    t.add("tool", tool_call_id="a", tool_name="read_file", content="text",
          meta={"ok": True})
    t.add("tool", tool_call_id="b", tool_name="edit_file",
          content="Error: old_text not found\nclosest lines: ...",
          meta={"ok": False})
    t.add("assistant", content="I will try again next.")
    summary = ce.fallback_summary(t.turns)
    headings = [line for line in summary.split("\n") if line.startswith("## ")]
    assert headings == [f"## {s}" for s in prompts.COMPACTION_SECTIONS]
    assert "summarizing model call failed" in summary
    assert "- [step 1] Please fix the bug" in summary
    assert "### Goal\nEarlier goal" in summary
    assert "read_file" in summary and "-> ok" in summary
    assert "edit_file failed: Error: old_text not found" in summary
    assert "grep_search" in summary and "no result recorded" in summary
    assert "I will try again next." in summary
    assert summary == ce.fallback_summary(copy.deepcopy(t.turns))


def test_transcript_for_the_summarizer_caps_tool_output():
    t = Transcript()
    t.add("user", content="go", meta={"reminder": "Step 1."})
    t.add("assistant", content="", reasoning_content="secret thinking",
          tool_calls=[t.call("c1", "read_file", path="big")])
    t.add("tool", tool_call_id="c1", tool_name="read_file", content="z" * 5000,
          meta={"ok": True})
    text = ce.render_transcript_for_summary(t.turns, cap_per_tool=100)
    assert "[step 0] USER\ngo" in text
    assert "Step 1." not in text and "secret thinking" not in text
    assert "TOOL RESULT read_file (id c1, ok)" in text
    assert "z" * 100 + "\n[... 4900 more characters not shown]" in text
    capped = ce.render_transcript_for_summary(t.turns, max_chars=200)
    assert len(capped) < 300 and "omitted here" in capped


# ---------------------------------------------------------------------------
# spill
# ---------------------------------------------------------------------------


def _writer(name="0007-run_shell-a1b2c3.txt"):
    written = []

    def write(text):
        written.append(text)
        return name
    return write, written


def test_small_output_is_not_spilled():
    write, written = _writer()
    out, name = ce.spill("short", threshold_bytes=100, threshold_tokens=100,
                         head_lines=2, tail_lines=2, write=write)
    assert (out, name, written) == ("short", None, [])


def test_spill_pointer_is_exact():
    lines = [f"line {i:04d} " + "x" * 20 for i in range(1, 1001)]
    text = "\n".join(lines) + "\n"
    write, written = _writer()
    out, name = ce.spill(text, threshold_bytes=16384, threshold_tokens=4096,
                         head_lines=40, tail_lines=40, write=write)
    assert name == "0007-run_shell-a1b2c3.txt" and written == [text]
    shown = out.split("\n")
    assert shown[:40] == lines[:40]
    assert shown[40] == (f"[... 920 lines not shown; the full output is 1000 "
                         f"lines, {len(text.encode())} bytes ...]")
    assert shown[41:81] == lines[960:]
    assert shown[81] == (
        "Full output (1000 lines) saved as @scratch/0007-run_shell-a1b2c3.txt."
        ' Read more with read_file(path="@scratch/0007-run_shell-a1b2c3.txt",'
        " start_line=41, end_line=240).")
    assert len(shown) == 82
    # The pointer's lines are the lines a reader counting split_lines sees.
    assert ce.split_lines(text)[40] == lines[40]


def test_spill_end_line_never_passes_the_last_line():
    text = "\n".join(f"{i % 10}" * 50 for i in range(100))   # 5099 bytes
    write, _ = _writer("n.txt")
    out, _ = ce.spill(text, threshold_bytes=5000, threshold_tokens=10**6,
                      head_lines=40, tail_lines=40, write=write)
    assert out.endswith('start_line=41, end_line=100).')


def test_spill_by_tokens_and_long_lines():
    write, _ = _writer("t.txt")
    out, name = ce.spill("y" * 100, threshold_bytes=10**6,
                         threshold_tokens=10, head_lines=5, tail_lines=5,
                         write=write)
    assert name == "t.txt"
    assert out.endswith('read_file(path="@scratch/t.txt", start_line=1, '
                        "end_line=1).")
    one = "q" * 50000
    out, _ = ce.spill(one, threshold_bytes=16384, threshold_tokens=4096,
                      head_lines=40, tail_lines=40, write=write)
    first = out.split("\n")[0]
    assert first == "q" * 400 + ce.LINE_TRUNCATED_MARKER
    # One 50000-character line is saved as 25 lines read_file can show in
    # full (review finding conf12), and the excerpt says which count is
    # which.
    assert "the full output is 50000 bytes, saved as 25 lines" in out
    assert out.endswith('start_line=1, end_line=25).')


def test_spill_excerpt_shrinks_to_fit_and_pointer_follows():
    # 80 lines of 1000 chars, each cut to 400 + marker, is about 33 KB: more
    # than the 16 KB threshold, so 40+40 halves to 20+20 (still over) and
    # then to 10+10.
    lines = [f"{i:03d}" + "w" * 997 for i in range(100)]
    write, _ = _writer("w.txt")
    out, _ = ce.spill("\n".join(lines), threshold_bytes=16384,
                      threshold_tokens=4096, head_lines=40, tail_lines=40,
                      write=write)
    shown = out.split("\n")
    cut = [line[:400] + ce.LINE_TRUNCATED_MARKER for line in lines]
    assert shown[:10] == cut[:10]
    assert shown[10] == ("[... 80 lines not shown; the full output is 100 "
                         "lines, 100099 bytes ...]")
    assert shown[11:21] == cut[90:]
    assert len("\n".join(shown[:10] + shown[11:21]).encode()) <= 16384
    assert out.endswith("start_line=11, end_line=100).")


# ---------------------------------------------------------------------------
# fallback repair reason
# ---------------------------------------------------------------------------

REPAIR_CASES = [
    ('I will read it.\n<tool_call>{"name": "read_file", "arguments": '
     '{path: "a"}}</tool_call>', "invalid JSON"),
    ('<tool_call>{"name": "delete_all", "arguments": {}}</tool_call>',
     'unknown tool "delete_all"; available tools: edit_file, grep_search, '
     "read_file"),
    ('<tool_call>{"name": "read_file", "arguments": {}}</tool_call>',
     "missing required field(s) for read_file: path"),
    ('<tool_call>{"arguments": {"path": "a"}}</tool_call>',
     'missing field "name"'),
    ('<tool_call>{"name": "read_file", "arguments": ["a"]}</tool_call>',
     '"arguments" must be a JSON object'),
    ('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}'
     "</tool_call>\nDone, I think that worked.", "text after the call"),
    ('Calling <tool_call>{"name": "read_file", "arguments": {"path": "a"}}'
     "</tool_call>", "must start on its own line"),
    ('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}',
     "never closed"),
    ('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}'
     '</tool_call>\n<tool_call>{"name": "nope", "arguments": {}}</tool_call>',
     'call 2: unknown tool "nope"'),
]


@pytest.mark.parametrize("content,reason", REPAIR_CASES)
def test_fallback_repair_reason(content, reason):
    found = ce.fallback_repair_reason(content, DECLARED)
    assert found is not None and reason in found
    # An OpenAI tools list works too.
    assert ce.fallback_repair_reason(content, TOOLS) == found
    # Consistency with the gateway: such a reply recovers no call at all,
    # which is exactly when the runtime asks for the reason.
    norm = ChatStreamNormalizer(MiddlewareOptions(declared_tools=DECLARED,
                                                  id_seed="s:1"))
    events = norm.feed_chunk({"choices": [{"index": 0, "delta": {
        "content": content}, "finish_reason": "stop"}]}) + norm.finish()
    assert not [e for e in events if isinstance(e, ToolCallEvent)]
    # The message the model gets back.
    assert prompts.fallback_repair_message(found).startswith(
        f"Your tool call could not be parsed: {found}. Reply with exactly one "
        "<tool_call>{...}</tool_call> block per call, JSON only.")


@pytest.mark.parametrize("content", [
    "Here is the format:\n```\n<tool_call>{bad json}</tool_call>\n```\n"
    "Use it like that.",
    "~~~\n<tool_call>{\"name\": \"nope\"}</tool_call>\n~~~",
    "All done: the tests pass.",
    "",
    None,
])
def test_fallback_repair_reason_ignores_fenced_blocks_and_plain_answers(
        content):
    assert ce.fallback_repair_reason(content, DECLARED) is None


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------


def _prompt(**overrides):
    args = dict(
        workspace={"kind": "local", "root": "/work/repo", "sandbox": "docker",
                   "sandbox_image": "python:3.12-slim", "checkpoints": True},
        tool_mode="native",
        tool_names=["read_file", "edit_file", "grep_search", "run_shell",
                    "verify_workspace", "git_status"],
        pinned=[("AGENTS.md", "agents"), ("CLAUDE.md", "claude")],
        project_brief="The brief.", fallback_tools=None)
    args.update(overrides)
    return prompts.build_system_prompt(**args)


def test_system_prompt_is_deterministic_and_static():
    first = _prompt()
    assert first == _prompt()
    for part in ("Manifold's coding agent", "/work/repo",
                 "python:3.12-slim", "no network", "## Working rules",
                 "verify_workspace", "@scratch/", "<harness_status>",
                 "<compaction_summary>", "## Repository instructions",
                 "### AGENTS.md\nagents", "### CLAUDE.md\nclaude",
                 "## Project brief\nThe brief.", "## Finishing"):
        assert part in first, part
    assert "<tool_call>" not in first          # native: no text protocol
    assert "\u2014" not in first              # no em dashes in product copy
    host = _prompt(workspace={"kind": "local", "root": "/r",
                              "sandbox": "host", "checkpoints": False})
    assert "waits for a human to approve it" in host
    assert "cannot be rolled back" in host
    assert ".git" not in first.split("## Working rules")[0].split(
        "Paths are relative")[0]        # sandbox_git absent: not mentioned
    ro = _prompt(workspace={"kind": "local", "root": "/r", "sandbox": "docker",
                            "sandbox_git": "read_only"})
    assert ".git directory is read-only inside the container" in ro
    gitfile = _prompt(workspace={"kind": "local", "root": "/r",
                                 "sandbox": "docker",
                                 "sandbox_git": "unavailable"})
    assert "git does not work there" in gitfile
    remote = _prompt(workspace={"kind": "remote_gpu",
                                "root": "/workspace/ephemeral/proj",
                                "sandbox": "remote"})
    assert "remote GPU machine: /workspace/ephemeral/proj" in remote
    assert "builds and tests included, may wait" in remote
    none = _prompt(workspace={"kind": "none", "root": None, "sandbox": "none"},
                   tool_names=["manifold_ops"], pinned=[], project_brief="")
    assert "no workspace" in none and "## Project brief" not in none
    assert "## Repository instructions" not in none
    assert "cannot be read in this session" in none
    assert "edit_file" not in none


def test_system_prompt_fallback_lists_tools_and_protocol():
    text = _prompt(tool_mode="fallback", fallback_tools=TOOLS)
    assert prompts.FALLBACK_PROTOCOL in text
    assert "### read_file\nRead a file.\nParameters (JSON Schema): " in text
    assert text.index("## Tools") < text.index("## How to call a tool")


def test_pinned_files_are_capped_and_skips_are_said():
    text = _prompt(pinned=[("AGENTS.md", "a" * 30), ("CLAUDE.md", "é" * 20)],
                   pinned_max_bytes=40,
                   pinned_skipped=[("LINK.md", "it resolves outside the "
                                    "workspace")])
    assert "### AGENTS.md\n" + "a" * 30 in text
    assert "### CLAUDE.md\n" + "é" * 5 + "\n" in text
    assert "(LINK.md was not loaded: it resolves outside the workspace)" \
        in text
    assert "[Repository instructions cut: 70 bytes in the files, the first " \
        "40 shown (harness.pinned_max_bytes).]" in text


def test_reminder_renders_values_and_omits_unknowns():
    text = prompts.build_reminder(
        step=4, max_steps=100, git_delta=[" M a.py", "?? b.py"],
        tokens_used=12345, tokens_estimated=True, token_budget=100000,
        context_tokens=8192, context_window=32768,
        spend_usd=0.42, spend_usd_upper=0.5, spend_limit_usd=5.0)
    assert text == (
        "Step 4 of at most 100 in this run.\n"
        "Workspace changes since the last checkpoint:\n M a.py\n?? b.py\n"
        "Tokens used by this session: 12,345 of a 100,000 budget "
        "(partly estimated).\n"
        "Context: about 25% of the 32,768-token window (8,192 tokens, "
        "estimated).\n"
        "GPU spend by instances this session launched: $0.42 (at most "
        "$0.50); limit $5.00.")
    bare = prompts.build_reminder(step=1)
    assert bare == "Step 1."            # nothing unknown is shown as zero
    clean = prompts.build_reminder(step=2, git_delta=[],
                                   git_delta_since="the session start")
    assert "Workspace changes since the session start: none." in clean
    unknown_spend = prompts.build_reminder(step=3, spend_limit_usd=1.0)
    assert "spend by instances this session launched: unknown; limit " \
        "$1.00." in unknown_spend
    many = prompts.build_reminder(step=5, git_delta=[f"?? f{i}" for i in
                                                     range(40)])
    assert many.endswith("... and 10 more")


def test_compaction_prompt_asks_for_the_five_sections():
    for section in prompts.COMPACTION_SECTIONS:
        assert f"## {section}\n" in prompts.COMPACTION_PROMPT
    assert prompts.COMPACTION_PROMPT in prompts.COMPACTION_SYSTEM
    messages = prompts.compaction_messages("[step 0] USER\nhi")
    assert messages[0] == {"role": "system",
                           "content": prompts.COMPACTION_SYSTEM}
    assert messages[1]["content"].startswith(
        "<transcript>\n[step 0] USER\nhi\n</transcript>")
    assert prompts.INTERRUPTED_CONTINUE_NOTE == (
        "[Your previous reply was interrupted. Continue from where you "
        "stopped.]")
