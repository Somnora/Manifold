"""Phase 119, review round 9: regression tests for the runtime findings.

The class: the repair reason a fallback-mode model is given disagreed
with what the gateway actually did with its reply. The reason must
explain the gateway's outcome, so the harness now reads the reply's
<tool_call> blocks where the gateway's leaked-call filter reads them.

- conf2: a <tool_call> opened inside a code block and not closed there.
  The gateway reads a block from <tool_call> to the next </tool_call>,
  wherever fences are, so that block swallowed a real call written after
  the code block, and no call was taken. The harness skipped only the
  fenced tag, found the real call well formed and said nothing: the run
  ended "completed" with the call never run and the model never told.

- conf3: finish_reason "length" turned every reply holding the text
  "<tool_call>" into "cut off before the tool call was complete", even
  when the only tag was a fenced example (no repair is due) or the block
  was complete and simply wrong (an unknown tool).

- contested0: the own-line rule judged a block against an earlier call on
  the same line. The gateway never counts a held call as text on the
  line, so it accepts two calls on one line; when it gave them back for
  another reason (text after them, a later bad block), the model was told
  to move a block the gateway had accepted.

- The rule that ends the class: when the gateway took no call from a
  reply holding a <tool_call> outside a fenced code block, the model is
  always told something true, never nothing.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import itertools
import time

import pytest

from app.gateway_middleware import LeakedToolCallFilter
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
GOOD = '<tool_call>{"name": "read_file", "arguments": {"path": "README.md"}}</tool_call>'
NOPE = '<tool_call>{"name": "nope", "arguments": {}}</tool_call>'
UNKNOWN = 'unknown tool "nope"; available tools: read_file'
TEXT_AFTER = ("text after the call: a reply that calls tools must end with its "
              "<tool_call> blocks, with nothing written after them")
OWN_LINE = "the <tool_call> block must start on its own line"
NEVER_CLOSED = "the <tool_call> block is never closed with </tool_call>"
CUT_OFF = "the reply was cut off before the tool call was complete"
# Round 10 (conf6): complete calls dropped because the reply was cut.
TOKEN_LIMIT = ("the reply reached its token limit, so its tool calls were not run; "
               "write them again")
OPEN_IN_CODE_BLOCK = (
    "a <tool_call> inside a code block is not closed before the code block "
    "ends, so the text after it up to the next </tool_call> (or the end of "
    "the reply), including a <tool_call> written after the code block, was "
    "read as one piece of text and not as a call")
UNRECOVERED = (
    "no call could be taken from the reply; write each call as its own "
    "<tool_call> block on its own line, outside any code block, with "
    "nothing written after the last block")

# The finder's reply: the tag shown in a code block, then a real call.
TAG_IN_FENCE = "```\n<tool_call>\n```\n"
FINDERS_REPLY = ("Every call starts with this tag:\n" + TAG_IN_FENCE
                 + "So here is mine:\n" + GOOD + "\n")


def _gateway_calls(text: str) -> list:
    """The calls the gateway's leaked-call filter recovers from a reply
    that ended normally. A reply cut at its token limit gives none: the
    normalizer drops every leaked call of an unfinished reply."""
    leaked = LeakedToolCallFilter(DECLARED)
    out = leaked.feed(text) + leaked.finish()
    return [item for item in out if item[0] == "call"]


def _tag_outside_fences(text: str) -> bool:
    """DESIGN 20.9's trigger, written out independently: a <tool_call>
    on a line that is not inside a ``` or ~~~ fenced code block (the fence
    lines themselves count as inside)."""
    in_fence = False
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = True
            in_fence = not in_fence
        else:
            fenced = in_fence
        if not fenced and "<tool_call>" in line:
            return True
    return False


async def _repairs(tmp_path, repo, runtimes, reply: Reply):
    """Run one fallback session on `reply` (then a plain answer). Returns
    (session row, stored repair reasons, model, runtime, sid)."""
    model = ScriptedModel([reply, Reply(content="plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", tool_mode="fallback", **local(repo))
    row = await wait_run_end(runtime, sid)
    reasons = [t["meta"].get("reason") for t in runtime.db.list_harness_turns(sid)
               if t["meta"].get("synthetic") == "fallback_repair"]
    return row, reasons, model, runtime, sid


# == conf2: a tag left open in a code block swallows the real call ==========================


def test_conf2_the_gateway_takes_no_call_from_the_finders_reply():
    """The premise, pinned: the real call is read as part of the fenced
    block, and the same call alone is recovered."""
    assert _gateway_calls(FINDERS_REPLY) == []
    assert len(_gateway_calls("So here is mine:\n" + GOOD + "\n")) == 1


def test_conf2_a_tag_left_open_in_a_code_block_is_named():
    assert ce.fallback_repair_reason(FINDERS_REPLY, DECLARED) == OPEN_IN_CODE_BLOCK


async def test_conf2_the_model_is_told_end_to_end(tmp_path, repo, runtimes):
    """The run used to end "completed" after one request, with read_file
    never run and no repair turn written."""
    row, reasons, model, runtime, sid = await _repairs(
        tmp_path, repo, runtimes, Reply(content=FINDERS_REPLY))
    assert reasons == [OPEN_IN_CODE_BLOCK]
    assert len(model.payloads) == 2
    assert tool_turns(runtime, sid) == []
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])


@pytest.mark.parametrize("text", [
    TAG_IN_FENCE + "Use it like that.",                    # the example alone
    TAG_IN_FENCE + "prose </tool_call> more prose",        # closed after it, still no call
    "```\n" + GOOD + "\n```\nThat is the format.",         # a whole example call
    "~~~\n<tool_call>\n",                                  # a fence that never closes
])
def test_conf2_a_tag_only_in_a_code_block_still_needs_no_repair(text):
    """Control: nothing outside a fence, nothing to tell (DESIGN 20.9)."""
    assert not _tag_outside_fences(text)
    assert ce.fallback_repair_reason(text, DECLARED) is None
    assert ce.unrecovered_call_reason(text, DECLARED) is None


def test_conf2_a_fenced_block_that_swallows_no_call_is_just_text():
    """A fenced tag closed only after its code block, with no other tag in
    between, swallows nothing: it is text like any other, and what
    follows is judged as before (here: prose after a real call)."""
    text = TAG_IN_FENCE + "prose </tool_call>\n" + GOOD + " done"
    assert _gateway_calls(text) == []
    assert ce.fallback_repair_reason(text, DECLARED) == TEXT_AFTER


# == conf3: finish_reason "length" ==========================================================


async def test_conf3_a_fenced_example_cut_at_the_token_limit_is_not_called_cut_off(
        tmp_path, repo, runtimes):
    content = ("The format is:\n```\n" + GOOD + "\n```\nand then the model keeps "
               "explaining at great length until the token limit hits mid-sente")
    row, reasons, model, _, _ = await _repairs(
        tmp_path, repo, runtimes, Reply(content=content, finish="length"))
    assert reasons == []
    # Since Phase 130 the model is asked whether it meant the call, as for
    # any reply holding one as text. It is not told the call was cut off.
    assert len(model.payloads) == 2
    asked = model.payloads[1]["messages"][-1]["content"]
    assert "there is other text after it" in asked and "cut off" not in asked
    assert row["status"] == "completed"


async def test_conf3_an_unknown_tool_cut_at_the_token_limit_says_unknown_tool(
        tmp_path, repo, runtimes):
    content = NOPE + "\nexplaining more until cut"
    _, reasons, _, _, _ = await _repairs(
        tmp_path, repo, runtimes, Reply(content=content, finish="length"))
    [reason] = reasons
    assert reason.startswith('unknown tool "nope"; available tools: ')


@pytest.mark.parametrize("content, reason", [
    ('<tool_call>{"name": "read_file", "arguments": {"pa', CUT_OFF),  # cut inside the call
    # Complete calls in a reply that was cut: round 10 (conf6) tells the
    # model that, no longer "cut off before the tool call was complete".
    ("I will read it.\n" + GOOD, TOKEN_LIMIT),
    (GOOD + "\n" + GOOD + "\n", TOKEN_LIMIT),
])
async def test_conf3_a_call_cut_at_the_token_limit_is_still_cut_off(
        content, reason, tmp_path, repo, runtimes):
    """Control, the ordinary case the shortcut was for."""
    _, reasons, _, runtime, sid = await _repairs(
        tmp_path, repo, runtimes, Reply(content=content, finish="length"))
    assert reasons == [reason]
    assert tool_turns(runtime, sid) == []


# == contested0: two calls on one line ======================================================


@pytest.mark.parametrize("text, gateway_calls, reason", [
    (GOOD + GOOD, 2, None),                                # the gateway takes both
    (GOOD + " " + GOOD, 2, None),
    (GOOD + GOOD + " done", 0, TEXT_AFTER),                # the real cause: " done"
    (GOOD + GOOD + "\n" + NOPE, 0, "call 3: " + UNKNOWN),  # the real cause: call 3
    (GOOD + "x" + GOOD, 0, "call 2: " + OWN_LINE),         # text before call 2 on its line
    ("x " + GOOD + GOOD, 0, "call 1: " + OWN_LINE),
])
def test_contested0_a_call_after_a_call_on_the_same_line_is_on_its_own_line(
        text, gateway_calls, reason):
    assert len(_gateway_calls(text)) == gateway_calls
    assert ce.fallback_repair_reason(text, DECLARED) == reason


def test_contested0_many_calls_on_one_line_are_judged_in_linear_time():
    """Now that a call after a call on the same line passes, each block's
    line is searched only back to the block before it. Searched back to
    the line's start, 15,000 calls on one line (1.1 MB) took 2.6 s."""
    text = GOOD * 15000 + " done"
    started = time.process_time()
    assert ce.unrecovered_call_reason(text, DECLARED) == TEXT_AFTER
    assert time.process_time() - started < 1.0


async def test_contested0_the_model_is_told_the_real_cause_end_to_end(
        tmp_path, repo, runtimes):
    _, reasons, _, _, _ = await _repairs(
        tmp_path, repo, runtimes, Reply(content=GOOD + GOOD + " done"))
    assert reasons == [TEXT_AFTER]


# == the table: fenced, unfenced, unclosed, several blocks, stop and length ==================


TABLE = [
    # (id, reply, reason when it ended normally, reason when cut at the token limit)
    ("plain", "All done.", None, None),
    ("fenced-example", "```\n" + GOOD + "\n```\nmore", None, None),
    ("fenced-tag-only", TAG_IN_FENCE + "more", None, None),
    ("inline-mention", "Use `<tool_call>` to call.", NEVER_CLOSED, CUT_OFF),
    ("inline-mention-closed", "Use `<tool_call>` and `</tool_call>`.",
     "invalid JSON inside <tool_call>; expected {\"name\": \"<tool>\", \"arguments\": {...}}",
     "invalid JSON inside <tool_call>; expected {\"name\": \"<tool>\", \"arguments\": {...}}"),
    ("call", "Here:\n" + GOOD, "recovered", TOKEN_LIMIT),  # round 10, conf6
    ("call-then-text", GOOD + "\nmore prose", TEXT_AFTER, TEXT_AFTER),
    ("unknown-then-text", NOPE + "\nmore", UNKNOWN, UNKNOWN),
    ("unclosed", '<tool_call>{"name": "read_file"', NEVER_CLOSED, CUT_OFF),
    ("not-own-line", "x " + GOOD, OWN_LINE, OWN_LINE),
    ("tag-open-in-fence-then-call", FINDERS_REPLY, OPEN_IN_CODE_BLOCK, OPEN_IN_CODE_BLOCK),
    ("tag-open-in-fence-then-unclosed", TAG_IN_FENCE + GOOD[:30],
     OPEN_IN_CODE_BLOCK, OPEN_IN_CODE_BLOCK),
    ("two-calls", GOOD + "\n" + GOOD, "recovered", TOKEN_LIMIT),  # round 10, conf6
    ("call-then-unknown", GOOD + "\n" + NOPE, "call 2: " + UNKNOWN, "call 2: " + UNKNOWN),
    ("call-then-unclosed", GOOD + "\n" + GOOD[:30], "call 2: " + NEVER_CLOSED,
     "call 2: " + CUT_OFF),
    ("example-then-call-then-text", "```\n" + NOPE + "\n```\n" + GOOD + "\nok",
     TEXT_AFTER, TEXT_AFTER),
    ("call-then-example", GOOD + "\n```\n" + GOOD + "\n```", TEXT_AFTER, TEXT_AFTER),
]


@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("reply, stop_reason, length_reason",
                         [row[1:] for row in TABLE], ids=[row[0] for row in TABLE])
def test_table_the_reason_explains_what_the_gateway_did(reply, stop_reason, length_reason,
                                                        finish):
    expected = stop_reason if finish == "stop" else length_reason
    recovered = _gateway_calls(reply) if finish == "stop" else []
    if expected == "recovered":
        assert recovered                      # the runtime does not ask
        return
    assert recovered == []
    assert ce.unrecovered_call_reason(reply, DECLARED, cut_off=finish == "length") == expected


# == the rule that ends the class ===========================================================


PIECES = [GOOD, NOPE, "<tool_call>", "</tool_call>", "text", "```", "~~~", "\n", " ",
          "\xa0", TAG_IN_FENCE]


@pytest.mark.parametrize("cut_off", [False, True], ids=["stop", "length"])
def test_class_a_reply_the_gateway_takes_no_call_from_is_told_iff_a_tag_is_outside_a_fence(
        cut_off):
    """Every reply of up to four pieces. When the gateway takes no call,
    the model is told something exactly when a <tool_call> stands outside
    a fenced code block. And for these replies the walk always names a
    cause: the general "no call could be taken" answer is never needed."""
    wrong, general = [], []
    for size in range(1, 5):
        for parts in itertools.product(PIECES, repeat=size):
            reply = "".join(parts)
            if not cut_off and _gateway_calls(reply):
                continue
            reason = ce.unrecovered_call_reason(reply, DECLARED, cut_off=cut_off)
            if (reason is None) == _tag_outside_fences(reply):
                wrong.append((reply, reason))
            if reason == UNRECOVERED:
                general.append(reply)
    assert wrong == []
    assert general == []


def test_class_when_the_walk_finds_nothing_wrong_the_model_is_still_told():
    """The runtime asks only when the gateway took no call. If every block
    reads as a well-placed call anyway, the two parsers disagree somewhere
    (one is the gateway's 256-character line memory); the model is told
    the honest general answer rather than nothing."""
    assert ce.fallback_repair_reason(GOOD, DECLARED) is None
    assert ce.unrecovered_call_reason(GOOD, DECLARED) == UNRECOVERED
    # Cut at the token limit, the gateway dropped the complete call: that is
    # the cause, and the call was not cut off (round 10, conf6).
    assert ce.unrecovered_call_reason(GOOD, DECLARED, cut_off=True) == TOKEN_LIMIT


def test_class_the_answers_read_as_repair_messages():
    """Each new reason is a clause the repair message can carry."""
    from app.harness import prompts
    for reason in (OPEN_IN_CODE_BLOCK, UNRECOVERED):
        message = prompts.fallback_repair_message(reason)
        assert message.startswith(f"Your tool call could not be parsed: {reason}. ")


def test_class_a_real_disagreement_with_the_gateway_still_tells_the_model():
    """One way the two parsers really disagree: the gateway remembers only
    the first 256 characters of a line, so a fence marker split across two
    stream chunks after 300 spaces is not a fence to it, and its fence
    state is off by one from there on. It takes the call as fenced text;
    the harness sees a good call. The walk finds nothing wrong, and the
    model is still told the general answer, not nothing."""
    chunks = [" " * 300 + "``", "`\nx\n```\n" + GOOD]
    leaked = LeakedToolCallFilter(DECLARED)
    out = [piece for chunk in chunks for piece in leaked.feed(chunk)] + leaked.finish()
    text = "".join(chunks)
    assert [kind for kind, _ in out if kind == "call"] == []
    assert ce.fallback_repair_reason(text, DECLARED) is None
    assert ce.unrecovered_call_reason(text, DECLARED) == UNRECOVERED
