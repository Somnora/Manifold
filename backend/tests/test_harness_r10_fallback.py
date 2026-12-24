"""Phase 119, review round 10: regression tests for the fallback-mode
repair reason.

- conf0: a call whose body is a ```json block fenced on one side only.
  The gateway accepts it (it strips the code fence from a call's body),
  and while it HOLDS that call it never looks at the body: its fence
  state is followed only through text it passes on (LeakedToolCallFilter
  _track), and a held body is passed on only if later text gives the
  calls back. The harness scanned the whole reply for fences, held
  bodies included, so the one ``` line inside such a call "opened" a code
  block for everything after it. A later cut-off or unclosed call was
  then read as an example: the model was told "text after the call", and
  later calls were misnumbered ("call 2: unknown tool" for a valid call 2).

- conf6: cut at its token limit, a reply whose every block was a
  complete, valid call was told "the reply was cut off before the tool
  call was complete". The calls were complete; the middleware drops the
  calls of a reply that did not finish. The model is now told that.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import random

import pytest

from app import gateway_middleware
from app.gateway_middleware import LeakedToolCallFilter
from app.harness import context_engine as ce
from app.harness import prompts
from tests.harness_support import Reply, ScriptedModel, wait_run_end
from tests.speed import slowdown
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
# The finder's two shapes: a ```json block in the call, fenced on one side
# only as the fence scan counts it (the opening ``` is not at a line start).
FJ2 = "<tool_call>```json\n" + BODY + "\n```</tool_call>"
FJ3 = "<tool_call>```json\n" + BODY + "\n```\n</tool_call>"
NOPE = '<tool_call>{"name": "nope", "arguments": {}}</tool_call>'
CUT = GOOD[:40]                       # a call cut part way through

UNKNOWN = 'unknown tool "nope"; available tools: read_file'
TEXT_AFTER = ("text after the call: a reply that calls tools must end with its "
              "<tool_call> blocks, with nothing written after them")
NEVER_CLOSED = "the <tool_call> block is never closed with </tool_call>"
CUT_OFF = "the reply was cut off before the tool call was complete"
TOKEN_LIMIT = ("the reply reached its token limit, so its tool calls were not run; "
               "write them again")


def _gateway_calls(text: str, chunks: list[str] | None = None) -> list:
    """The calls the gateway's leaked-call filter recovers from a reply
    that ended normally (cut at its token limit, the normalizer drops
    them all)."""
    leaked = LeakedToolCallFilter(DECLARED)
    out = []
    for chunk in chunks or [text]:
        out += leaked.feed(chunk)
    out += leaked.finish()
    return [item for item in out if item[0] == "call"]


async def _repairs(tmp_path, repo, runtimes, reply: Reply):
    """Run one fallback session on `reply` (then a plain answer). Returns
    (stored repair turns, model, runtime, sid)."""
    model = ScriptedModel([reply, Reply(content="plain answer")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", tool_mode="fallback", **local(repo))
    await wait_run_end(runtime, sid)
    repairs = [t for t in runtime.db.list_harness_turns(sid)
               if t["meta"].get("synthetic") == "fallback_repair"]
    return repairs, model, runtime, sid


# == conf0: a held call's body does not open a code block ===================================


def test_conf0_the_gateway_takes_a_call_with_a_fenced_json_body():
    """The premise, pinned: both shapes are good calls to the gateway, so
    the gateway holds them and does not read their bodies for fences."""
    assert len(_gateway_calls(FJ2)) == 1
    assert len(_gateway_calls(FJ3)) == 1
    assert len(_gateway_calls(FJ3 + "\n" + GOOD)) == 2
    assert len(_gateway_calls(FJ2 + "\n" + FJ3 + "\n" + GOOD)) == 3


TABLE = [
    # (id, reply, reason when it ended normally, reason when cut at the token limit)
    # "recovered": the gateway took the calls, so the runtime does not ask.
    ("fj2-then-cut", FJ2 + "\n" + CUT, "call 2: " + NEVER_CLOSED, "call 2: " + CUT_OFF),
    ("fj3-then-cut", FJ3 + "\n" + CUT, "call 2: " + NEVER_CLOSED, "call 2: " + CUT_OFF),
    ("fj2-then-call", FJ2 + "\n" + GOOD, "recovered", TOKEN_LIMIT),
    ("fj3-fj3-unknown", FJ3 + "\n" + FJ3 + "\n" + NOPE,
     "call 3: " + UNKNOWN, "call 3: " + UNKNOWN),
    ("fj3-call-unknown", FJ3 + "\n" + GOOD + "\n" + NOPE,
     "call 3: " + UNKNOWN, "call 3: " + UNKNOWN),
    ("fj2-fj3-then-cut", FJ2 + FJ3 + "\n" + CUT,
     "call 3: " + NEVER_CLOSED, "call 3: " + CUT_OFF),
    # Controls. Text after a held call gives it back, and from then on the
    # gateway does read its body: the ``` line in it opens a code block,
    # so the later call is fenced text. Nothing changes here.
    ("fj3-text-then-call-in-its-code-block", FJ3 + "\nmore\n" + GOOD,
     TEXT_AFTER, TEXT_AFTER),
    ("fj3-text-then-unknown-in-its-code-block", FJ3 + "\nmore\n" + NOPE,
     TEXT_AFTER, TEXT_AFTER),
    # ... and a fence line in that text closes the code block again.
    ("fj3-fence-then-call", FJ3 + "\n```\n" + GOOD, "recovered", TEXT_AFTER),
    ("fj3-fence-then-unknown", FJ3 + "\n```\n" + NOPE, "call 2: " + UNKNOWN,
     "call 2: " + UNKNOWN),
    # The plain-call controls the finder compared against.
    ("plain-then-cut", GOOD + "\n" + CUT, "call 2: " + NEVER_CLOSED, "call 2: " + CUT_OFF),
    ("plain-plain-unknown", GOOD + "\n" + GOOD + "\n" + NOPE,
     "call 3: " + UNKNOWN, "call 3: " + UNKNOWN),
]


@pytest.mark.parametrize("finish", ["stop", "length"])
@pytest.mark.parametrize("reply, stop_reason, length_reason",
                         [row[1:] for row in TABLE], ids=[row[0] for row in TABLE])
def test_conf0_the_reason_follows_the_gateways_view_of_fences(reply, stop_reason,
                                                              length_reason, finish):
    expected = stop_reason if finish == "stop" else length_reason
    recovered = _gateway_calls(reply) if finish == "stop" else []
    if expected == "recovered":
        assert recovered
        return
    assert recovered == []
    assert ce.unrecovered_call_reason(reply, DECLARED, cut_off=finish == "length") == expected


async def test_conf0_the_model_is_told_its_second_call_was_cut_off_end_to_end(
        tmp_path, repo, runtimes):
    """The finder's reply: the model was told it wrote text after its calls."""
    repairs, model, runtime, sid = await _repairs(
        tmp_path, repo, runtimes, Reply(content=FJ2 + "\n" + CUT, finish="length"))
    assert [t["meta"]["reason"] for t in repairs] == ["call 2: " + CUT_OFF]
    assert len(model.payloads) == 2
    assert tool_turns(runtime, sid) == []


def _on_a_fence_line(text: str, start: int) -> bool:
    line = text[text.rfind("\n", 0, start) + 1:start]
    return line.lstrip().startswith(("```", "~~~"))


class _RecordingFilter(LeakedToolCallFilter):
    """The real gateway filter, recording for each block where it opens,
    whether the filter was inside a code block there, and whether it took
    the block as a call. Nothing about its decisions is changed."""

    def __init__(self, declared):
        super().__init__(declared)
        self.fed = 0
        self.opens: list[list] = []      # [start, in_fence, call_ok, parsed]

    def feed(self, text):
        self.fed += len(text)
        return super().feed(text)

    def _may_be_a_call(self):
        # feed() has just cut its buffer to the text after the tag.
        start = self.fed - len(self._buf) - len(self.OPEN)
        call_ok = super()._may_be_a_call()
        self.opens.append([start, self._in_fence, call_ok, False])
        return call_ok


PIECES = [GOOD, FJ2, FJ3, NOPE, CUT, "<tool_call>{bad</tool_call>", "<tool_call>",
          "</tool_call>", "```\n", "~~~\n", "```", "\n", " ", "text", "text\n",
          "\xa0", "\u3000", "\r\n", "```\n<tool_call>\n```\n"]


@pytest.mark.parametrize("seed", range(4))
def test_conf0_every_block_is_read_exactly_as_the_gateway_reads_it(seed, monkeypatch):
    """Differential against the real filter, random replies in random
    chunks. Each block the harness reads starts where the gateway opens
    one. Up to the first block with a problem (the one reported):
    - it is fenced exactly when the gateway's own fence state says so;
    - an unfenced block has no problem exactly when the gateway took it
      as a call (held it), so the block reported is one it refused.
    Not compared: whether a tag written on a fence line itself is fenced.
    The gateway counts that line only when it ends, so it refuses such a
    tag as not starting its line; the harness calls it fenced. Either way
    it is not a call, and the fence state after the line is the same."""
    recording: list[_RecordingFilter] = []
    real_parse = gateway_middleware.parse_leaked_call

    def parse(inner, declared):
        parsed = real_parse(inner, declared)
        recording[-1].opens[-1][3] = parsed is not None
        return parsed

    # The filter calls parse_leaked_call only for a block that may be a
    # call (call_ok), right after it opened, so the result is that block's.
    monkeypatch.setattr(gateway_middleware, "parse_leaked_call", parse)
    rng = random.Random(seed)
    mismatches, compared = [], 0
    for _ in range(1500):
        text = "".join(rng.choice(PIECES) for _ in range(rng.randint(1, 7)))
        chunks, i = [], 0
        while i < len(text):
            size = rng.choice([1, 2, 3, 7, 40, 10**6])
            chunks.append(text[i:i + size])
            i += size
        gateway = _RecordingFilter(DECLARED)
        recording.append(gateway)
        for chunk in chunks:
            gateway.feed(chunk)
        gateway.finish()
        blocks = ce._gateway_blocks(text, DECLARED)
        if [block.start for block in blocks] != [start for start, *_ in gateway.opens]:
            mismatches.append(("boundaries", text))
            continue
        compared += 1
        for block, (_, in_fence, call_ok, parsed) in zip(blocks, gateway.opens):
            if not _on_a_fence_line(text, block.start) and block.fenced != in_fence:
                mismatches.append(("fenced", text, block.start))
            held = call_ok and parsed and block.end is not None
            if not block.fenced and (block.problem is None) != held:
                mismatches.append(("verdict", text, block.start, block.problem))
            if block.problem:
                break                   # the reported one; nothing after it is judged
    assert mismatches == []
    assert compared == 1500


@pytest.mark.parametrize("text, gateway_calls, reason", [
    # Two calls on one line: the gateway holds both (round 9, contested0).
    (GOOD + GOOD, 2, None),
    (GOOD + " " + GOOD, 2, None),
    # A no-break space or an ideographic space is not JSON whitespace: it
    # gives the held call back as text, and the next block's line then
    # holds that call's text, so the gateway refuses it as not starting
    # its line. That is said, not "text after the call" for a later spot.
    (GOOD + "\xa0" + GOOD, 0, "call 2: the <tool_call> block must start on its own line"),
    (GOOD + "\u3000" + GOOD + "\n" + NOPE, 0,
     "call 2: the <tool_call> block must start on its own line"),
    # With a newline in the gap, the next block does start its line: the
    # gateway takes it alone, and gives it back for the text after it.
    (GOOD + "\xa0\n" + GOOD, 1, "recovered"),
    (GOOD + "\xa0\n" + GOOD + " done", 0, TEXT_AFTER),
])
def test_same_class_a_blocks_line_is_the_gateways_line(text, gateway_calls, reason):
    assert len(_gateway_calls(text)) == gateway_calls
    if reason != "recovered":
        assert ce.fallback_repair_reason(text, DECLARED) == reason


def test_same_class_the_walk_stays_linear():
    """Thousands of held calls on one line need no line search; a block
    after a non-JSON space searches back once and is the reported one."""
    import time
    for text, reason in [
        (GOOD * 15000 + " done", TEXT_AFTER),
        (GOOD * 15000 + "\xa0" + GOOD, "call 15001: the <tool_call> block must start on "
                                       "its own line"),
        (FJ3 * 15000 + "\n" + CUT, "call 15001: " + NEVER_CLOSED),
        ("x\n" * 50000 + (GOOD + "\n") * 15000 + NOPE, "call 15001: " + UNKNOWN),
    ]:
        started = time.process_time()
        assert ce.unrecovered_call_reason(text, DECLARED) == reason
        took = time.process_time() - started
        assert took < 1.0 * slowdown()


# == conf6: complete calls dropped at the token limit =======================================


@pytest.mark.parametrize("content", [
    "Reading it.\n" + GOOD,                    # the finder's reply
    GOOD + "\n" + GOOD + "\n",
    FJ3,
])
def test_conf6_complete_calls_cut_at_the_token_limit_are_not_called_cut_off(content):
    assert _gateway_calls(content)             # complete, good calls
    assert ce.fallback_repair_reason(content, DECLARED, cut_off=True) is None
    assert ce.unrecovered_call_reason(content, DECLARED, cut_off=True) == TOKEN_LIMIT


@pytest.mark.parametrize("content, reason", [
    (CUT, CUT_OFF),                            # really cut part way through
    ("Reading it.\n" + GOOD + "\n" + CUT, "call 2: " + CUT_OFF),
    ("Use `<tool_call>` to call.", CUT_OFF),   # an inline mention never closes
])
def test_conf6_a_block_that_never_closed_is_still_cut_off(content, reason):
    """Control: a block the token limit really cut keeps its reason."""
    assert ce.unrecovered_call_reason(content, DECLARED, cut_off=True) == reason


def test_conf6_the_reason_reads_as_a_repair_message():
    message = prompts.fallback_repair_message(TOKEN_LIMIT)
    assert message.startswith(f"Your tool call could not be parsed: {TOKEN_LIMIT}. ")


async def test_conf6_the_model_is_told_the_reply_reached_its_token_limit_end_to_end(
        tmp_path, repo, runtimes):
    repairs, model, runtime, sid = await _repairs(
        tmp_path, repo, runtimes, Reply(content="Reading it.\n" + GOOD, finish="length"))
    assert [t["meta"]["reason"] for t in repairs] == [TOKEN_LIMIT]
    assert TOKEN_LIMIT in repairs[0]["content"]
    assert "cut off" not in repairs[0]["content"]
    assert len(model.payloads) == 2
    assert tool_turns(runtime, sid) == []
