"""A model that writes the same words over and over (Phase 371): the reply is
stopped, the model is asked once more, and only after three of those the
session waits for a person."""

import asyncio
import json
import random

import pytest

from app.circles import (
    IN_ANSWER,
    IN_THOUGHT,
    LONG,
    SHORT,
    STOPPED_HERE,
    Circles,
    same_again,
)
from app.gateway_router import short_answer
from tests.harness_support import Reply, ScriptedModel, call, wait_run_end
from tests.test_harness_r12_core import turns
from tests.test_harness_runtime import local, repo, runtimes, start  # noqa: F401

SUM = "17 + 25. "              # what Qwen3-0.6B really wrote, for 16,384 tokens
SAME_THOUGHT = ("I should look at the configuration first, because the error could come from "
                "there, and then I will run the tests again. But wait, maybe the import is "
                "wrong, so let me read the file once more before I change anything in it. ")


def words(count: int, seed: int = 1) -> str:
    """Text without a pattern, from few words: harder than real prose."""
    known = ("the file has a wrong name so we read it again and look for that test in "
             "every folder before a change is made or a new one comes").split()
    pick = random.Random(seed)
    return " ".join(pick.choice(known) for _ in range(count))


def almost_the_same(rounds: int) -> str:
    return "".join("Let me add 17 and 25. " + SUM * (i % 4 + 1) for i in range(rounds))


@pytest.mark.parametrize("text, thought, answer", [
    (SUM * 2000, SHORT, SHORT), (almost_the_same(400), SHORT, SHORT),
    ("一二三。" * 3000, SHORT, SHORT),
    (SAME_THOUGHT * 100, SHORT, LONG), (words(250) * 30, LONG, 0),
    # With a counter it is a thought in circles, or a list somebody asked for.
    ("".join(f"Step {i}: let me check the file again to be sure. " for i in range(900)), SHORT, 0),
    ("\n".join(f"tests/test_api.py::test_case_{i} PASSED" for i in range(900)), 0, 0),
    ("\n".join(f"| {i} | {i * i} | row {i} |" for i in range(3000)), 0, 0),
    (words(20_000), 0, 0),
    ("x" * (SHORT - 1), 0, 0),                      # too little to tell
    (words(4000) + SUM * 100, 0, 0),                # it may still find out by itself
])
def test_what_counts_as_circles(text, thought, answer):
    assert (same_again(text, IN_THOUGHT), same_again(text, IN_ANSWER)) == (thought, answer)


def test_the_same_in_pieces():
    circles, fine = Circles(IN_ANSWER), words(3000)
    text = fine + SUM * 2000
    for at in range(0, len(text), 5):
        if circles.add(text[at:at + 5]):
            break
    read = text[:at + 5]
    assert len(fine) + SHORT * 0.9 < len(read) < len(fine) + SHORT + 1000
    kept = circles.without(read)
    assert kept.endswith(STOPPED_HERE) and kept.startswith(fine[:-1000])
    assert kept.count(SUM) < 150
    assert Circles(IN_ANSWER).without(text) == text


class Endless(ScriptedModel):
    """Writes the same words until somebody closes the stream."""

    closed = 0

    async def _stream(self, payload):
        if not self.replies or self.replies[0] not in ("thinks", "says"):
            async for event in super()._stream(payload):
                yield event
            return
        kind = "reasoning_content" if self.replies.popleft() == "thinks" else "content"
        self.payloads.append(payload)
        try:
            while True:
                yield self._chunk({kind: SUM})
                await asyncio.sleep(0)
        finally:
            self.closed += 1


@pytest.mark.parametrize("how, field", [("thinks", "reasoning_content"), ("says", "content")])
async def test_it_is_stopped_and_asked_again(tmp_path, runtimes, how, field):    # noqa: F811
    model = Endless([how, Reply(content="The sum is 42.")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "What is 17 + 25?")
    row = await wait_run_end(runtime, sid)
    assert (row["status"], model.closed) == ("completed", 1)
    assert 0 < row["tokens_used"] < 40_000 and row["tokens_estimated"]
    stopped, note, answer = turns(runtime, sid)[-3:]
    assert stopped["meta"]["circles"] is True and stopped[field].endswith(STOPPED_HERE)
    assert len(stopped[field]) < 3000
    assert note["meta"]["synthetic"] == "circles" and "over and over" in note["content"]
    assert answer["content"] == "The sum is 42."


async def test_autopilot_does_not_wait_for_the_end_of_it_either():
    model = Endless(["thinks"])
    answer = await asyncio.wait_for(short_answer(model, 8000, {"messages": []}, 2048), 30)
    assert (answer.text, answer.cut, model.closed) == ("", True, 1)


async def test_three_in_a_row_wait_for_a_person(tmp_path, runtimes):    # noqa: F811
    model = Endless(["thinks", "says", "thinks"])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "What is 17 + 25?")
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"], model.closed) == ("paused", "no_answer", 3)
    assert row["last_error"] == (
        "The model's last 3 replies had no usable answer. The last one: it went on with the "
        "same words over and over, so Manifold stopped it.")


@pytest.mark.parametrize("mode", ["native", "fallback"])
async def test_a_file_may_hold_the_same_line_many_times(
        tmp_path, repo, runtimes, mode):      # noqa: F811
    zeros = "0,0,0,0\n" * 5000
    args = {"path": "zeros.csv", "content": zeros}
    block = json.dumps({"name": "write_file", "arguments": args})
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", args)]) if mode == "native"
        else Reply(content=f"<tool_call>{block}</tool_call>"),
        Reply(content="Written.")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "write zeros", tool_mode=mode, **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row["last_error"]
    assert (repo / "zeros.csv").read_text(encoding="utf-8") == zeros
