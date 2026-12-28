"""Phase 119, review round 11: regression tests for the fallback-mode
repair reason (contested[0]).

A reply cut at its token limit can stop inside the opening tag of a call:
"...\\n<tool_c". The gateway's leaked-call filter holds such an ending
back as a possible tag (it cannot tell yet), and at the end of the stream
gives it back as text. The harness read that text as prose, so:

- after complete calls, the model was told "text after the call", which
  it never wrote: the token limit stopped it while it opened its next call;
- with no complete call before it ("I'll read it.\\n<tool_ca"), the model
  was told nothing and the run ended "completed" with the call never run.

The same reply cut one character later, at "...\\n<tool_call>", was told
its call was cut off. Now a cut inside the tag gets that same answer
whenever the gateway would have read the tag as the start of a call: not
in a code block, and at the start of its line or right after a call it
holds. An ordinary "<" at the end of other text is still text.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import random

import pytest

from app.gateway_middleware import (
    ChatStreamNormalizer,
    LeakedToolCallFilter,
    MiddlewareOptions,
    ToolCallEvent,
    split_think,
    sse_event,
)
from app.harness import context_engine as ce
from tests.harness_support import Reply, ScriptedModel, wait_run_end
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
)


DECLARED = {"read_file": {"type": "object", "properties": {"path": {"type": "string"}},
                          "required": ["path"]}}
BODY = '{"name": "read_file", "arguments": {"path": "README.md"}}'
GOOD = "<tool_call>" + BODY + "</tool_call>"
NOPE = '<tool_call>{"name": "nope", "arguments": {}}</tool_call>'
OPEN = "<tool_call>"
# Every way the token limit can cut the opening tag: "<" up to "<tool_call".
PARTIALS = [OPEN[:size] for size in range(1, len(OPEN))]

UNKNOWN = 'unknown tool "nope"; available tools: read_file'
TEXT_AFTER = ("text after the call: a reply that calls tools must end with its "
              "<tool_call> blocks, with nothing written after them")
CUT_OFF = "the reply was cut off before the tool call was complete"
TOKEN_LIMIT = ("the reply reached its token limit, so its tool calls were not run; "
               "write them again")


def _hedge(reason, tail):
    """The answer for a reply cut inside an opening tag: the same as the
    reply cut just after the tag, with its cut-off reason hedged, because
    the ending may also be other markup (round 11, coordinator)."""
    if reason is None or not reason.endswith(CUT_OFF):
        return reason
    return reason[: -len(CUT_OFF)] + ce.PARTIAL_TAG_REASON.format(tail=tail)


def _reason(content: str, finish: str) -> str | None:
    return ce.unrecovered_call_reason(content, DECLARED, cut_off=finish == "length")


# == the finding ============================================================================


@pytest.mark.parametrize("partial", PARTIALS)
@pytest.mark.parametrize("before, expected", [
    # After complete calls: the next call was cut, and it is numbered.
    (GOOD + "\n", "call 2: " + CUT_OFF),
    (GOOD + "\n" + GOOD + "\n", "call 3: " + CUT_OFF),
    # Right after a held call on the same line: the gateway takes two calls
    # on one line (round 9, contested0), so this is a call start too.
    (GOOD, "call 2: " + CUT_OFF),
    (GOOD + " \t", "call 2: " + CUT_OFF),
    # The first call: before, the model was told nothing.
    ("I'll read it.\n", CUT_OFF),
    ("", CUT_OFF),
    ("  ", CUT_OFF),                   # a blank start of the line is still its start
    # A fenced example before it changes nothing.
    ("```\n" + GOOD + "\n```\n", CUT_OFF),
])
def test_a_reply_cut_inside_its_opening_tag_is_told_its_call_was_cut_off(
        before, expected, partial):
    content = before + partial
    # Cut inside the tag, the reply may have been starting a call (or other
    # markup, such as "<br>"), so the reason hedges and quotes the ending;
    # everything before it, the call number included, is the same answer as
    # the reply cut one character after the tag (round 11, coordinator).
    hedged = expected[: -len(CUT_OFF)] + ce.PARTIAL_TAG_REASON.format(tail=partial)
    assert _reason(content, "length") == hedged
    assert "may have been starting a tool call" in hedged
    assert _reason(before + OPEN, "length") == expected


@pytest.mark.parametrize("partial", PARTIALS)
@pytest.mark.parametrize("before, stop_reason", [
    (GOOD + "\n", TEXT_AFTER),
    (GOOD, TEXT_AFTER),
    ("I'll read it.\n", None),
    ("", None),
])
def test_a_reply_that_ended_normally_keeps_its_answer(before, stop_reason, partial):
    """Control: under finish "stop" the reply was not cut, so the ending is
    text the model wrote, exactly as the gateway reads it."""
    assert _reason(before + partial, "stop") == stop_reason


@pytest.mark.parametrize("partial", PARTIALS)
@pytest.mark.parametrize("before, expected", [
    # Text before it on its line: the gateway would not take a call there.
    ("The value is ", None),
    ("a ", None),
    (GOOD + "\nsee ", TEXT_AFTER),
    (GOOD + " x ", TEXT_AFTER),
    # Text after a held call releases it; its line then holds that call.
    (GOOD + "\xa0", TEXT_AFTER),
    # Inside a code block: an example.
    ("```\n", None),
    ("~~~\n", None),
    (GOOD + "\n```\n", TEXT_AFTER),
    # On a fence line itself (the harness counts that line as fenced).
    ("```", None),
    # An earlier problem is still the one reported.
    (NOPE + " ", UNKNOWN),
])
def test_an_ending_the_gateway_would_not_read_as_a_call_is_still_text(
        before, expected, partial):
    assert _reason(before + partial, "length") == expected


@pytest.mark.parametrize("content, expected", [
    # Inside a block that is still open: the tag text is part of that
    # block's body, and the block itself was cut (unchanged).
    (OPEN + '{"name": "read_file", "arguments": {"path": "<tool_ca', CUT_OFF),
    (GOOD + "\n" + OPEN + "<", "call 2: " + CUT_OFF),
    # A tag shown in a code block and never closed runs on past it: the
    # gateway is inside that block, so the ending is part of its text.
    ("```\n" + OPEN + "\n```\n<tool_ca", None),
    # Not a prefix of the tag: plain text.
    ("I'll read it.\n<t ", None),
    ("I'll read it.\n<tool_call ", None),
    ("I'll read it.\n<table", None),
    (GOOD + "\n<table", TEXT_AFTER),
])
def test_only_a_proper_prefix_of_the_tag_at_the_very_end_counts(content, expected):
    assert _reason(content, "length") == expected


def test_an_earlier_problem_is_numbered_as_the_reply_cut_after_the_tag_numbers_it():
    """A wrong block first: it is still the reason, numbered as it is
    when the cut falls one character after the tag."""
    for partial in PARTIALS:
        assert _reason(NOPE + "\n" + partial, "length") == "call 1: " + UNKNOWN
    assert _reason(NOPE + "\n" + OPEN, "length") == "call 1: " + UNKNOWN


def test_the_walk_stays_linear():
    import time
    for text, reason in [
        (GOOD * 15000 + "<tool_ca", "call 15001: " + CUT_OFF),
        ((GOOD + "\n") * 15000 + "<tool_ca", "call 15001: " + CUT_OFF),
        (" " * 1_000_000 + "x <tool_ca", None),
        ("x" * 1_000_000 + "\n<tool_ca", CUT_OFF),
    ]:
        started = time.process_time()
        assert _reason(text, "length") == _hedge(reason, "<tool_ca")
        assert time.process_time() - started < 1.0


# == end to end =============================================================================


async def _run(tmp_path, repo, runtimes, reply: Reply):
    model = ScriptedModel([reply, Reply(content="plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    reasons = [t["meta"].get("reason") for t in runtime.db.list_harness_turns(sid)
               if t["meta"].get("synthetic") == "fallback_repair"]
    return row, reasons, model, runtime, sid


@pytest.mark.parametrize("content, expected", [
    (GOOD + "\n<tool_c", [_hedge("call 2: " + CUT_OFF, "<tool_c")]),
    ("I'll read it.\n<tool_ca", [_hedge(CUT_OFF, "<tool_ca")]),
])
async def test_the_model_is_told_end_to_end(tmp_path, repo, runtimes, content, expected):
    row, reasons, model, runtime, sid = await _run(
        tmp_path, repo, runtimes, Reply(content=content, finish="length"))
    assert reasons == expected
    assert len(model.payloads) == 2
    assert tool_turns(runtime, sid) == []
    assert row["status"] == "completed"


async def test_prose_with_an_ordinary_less_than_sign_is_no_call_end_to_end(
        tmp_path, repo, runtimes):
    """Control: a text answer cut after an ordinary "<" is a text answer."""
    row, reasons, model, runtime, sid = await _run(
        tmp_path, repo, runtimes, Reply(content="so a <", finish="length"))
    assert reasons == []
    assert len(model.payloads) == 2         # asked for the whole answer (Phase 334)


# == differential against the real gateway ==================================================


def _chunk(delta, finish=None):
    return sse_event({"id": "x", "object": "chat.completion.chunk",
                      "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


class _EndFilter(LeakedToolCallFilter):
    """The real filter, recording at the end of the stream what it held
    back as a possible tag and whether it would have read that tag as the
    start of a call. Its decisions are not changed."""

    held_tag: str | None = None
    call_start: bool | None = None

    def finish(self):
        if not self._holding and self._buf:
            # What feed() does when the next text completes the tag: the
            # tag is at the start of the buffer, so nothing is passed on
            # before it and _may_be_a_call is asked in this state.
            self.held_tag = self._buf
            self.call_start = self._may_be_a_call()
        return super().finish()


PIECES = [GOOD, NOPE, GOOD[:30], "<tool_call>{bad</tool_call>", "<tool_call>",
          "</tool_call>", "```\n", "~~~\n", "```", "\n", " ", "text", "text\n", "\xa0",
          "\r\n", "```\n<tool_call>\n```\n", "<", "a < b"]


def _gateway(content: str, finish: str, rng) -> tuple[list, _EndFilter]:
    """The real ChatStreamNormalizer over `content` in random chunks, its
    leaked-call filter swapped for the recording one."""
    normalizer = ChatStreamNormalizer(MiddlewareOptions(
        declared_tools=DECLARED, tools_allowed=True, split_think=True,
        repair_tools=True, id_seed="s:1"))
    normalizer._leak = _EndFilter(DECLARED)
    recorder = normalizer._leak
    events, i = [], 0
    while i < len(content):
        size = rng.choice([1, 2, 3, 7, 40, 10**6])
        events += normalizer.feed_sse(_chunk({"content": content[i:i + size]}))
        i += size
    events += normalizer.feed_sse(_chunk({}, finish))
    events += normalizer.feed_sse("data: [DONE]\n\n") + normalizer.finish()
    return [e for e in events if isinstance(e, ToolCallEvent)], recorder


def _on_a_fence_line(text: str, start: int) -> bool:
    line = text[text.rfind("\n", 0, start) + 1:start]
    return line.lstrip().startswith(("```", "~~~"))


def _text_reason(content: str, monkeypatch) -> str | None:
    """The answer with a cut tag at the end read as text (round 10's)."""
    with monkeypatch.context() as patch:
        patch.setattr(ce, "_cut_tag_start", lambda *_: None)
        return ce.unrecovered_call_reason(content, DECLARED, cut_off=True)


@pytest.mark.parametrize("seed", range(4))
def test_every_cut_inside_a_tag_is_read_as_the_gateway_reads_it(seed, monkeypatch):
    """Random replies, each cut at every character of a final opening tag,
    run through the real normalizer under finish "length" in random chunks.

    - The harness completes a cut tag only where the gateway held one back
      (the same characters), never inside a block the gateway holds open.
    - The answer is what the gateway's own view gives: where the gateway
      would have read the tag as the start of a call (its _may_be_a_call),
      the answer for the reply cut just after the tag; otherwise the
      answer for the ending read as text.
    - Up to the first problem, the harness reads a call start exactly when
      the gateway does. Not compared: a tag on a fence line itself (the
      harness counts that line as fenced; the gateway refuses the tag as
      not starting its line, so it is not a call either way)."""
    rng = random.Random(seed)
    mismatches, compared, starts = [], 0, 0
    for _ in range(400):
        body = "".join(rng.choice(PIECES) for _ in range(rng.randint(0, 5)))
        for partial in PARTIALS:
            content = body + partial
            calls, gateway = _gateway(content, "length", rng)
            assert calls == []                  # an unfinished reply: none taken
            visible = split_think(content)[1] or ""
            assert visible == content           # no <think> in these replies
            cut = ce._cut_tag_start(visible, DECLARED)
            if gateway.held_tag is None:
                # The gateway is inside an open block: nothing is held back.
                if cut is not None:
                    mismatches.append(("completed inside a block", content))
                continue
            compared += 1
            start = len(visible) - len(gateway.held_tag)
            if not visible.endswith(gateway.held_tag) or (cut is not None and cut != start):
                mismatches.append(("held", content, gateway.held_tag, cut))
                continue
            starts += gateway.call_start
            if gateway.call_start:
                expected = _hedge(
                    ce.unrecovered_call_reason(visible[:start] + OPEN, DECLARED,
                                               cut_off=True),
                    gateway.held_tag)
            else:
                expected = _text_reason(visible, monkeypatch)
            reason = ce.unrecovered_call_reason(visible, DECLARED, cut_off=True)
            if reason != expected:
                mismatches.append(("answer", content, reason, expected))
            problem_before = ce.fallback_repair_reason(visible[:start], DECLARED,
                                                       cut_off=True)
            if (problem_before in (None, ce.TOKEN_LIMIT_REASON) or
                    problem_before.endswith(TEXT_AFTER)) \
                    and not _on_a_fence_line(visible, start) \
                    and gateway.call_start != (cut is not None):
                mismatches.append(("call start", content, gateway.call_start))
    print(f"seed {seed}: compared {compared}, gateway call starts {starts}, "
          f"mismatches {len(mismatches)}")
    assert mismatches == []
    assert compared > 1000 and starts > 100
