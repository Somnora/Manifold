"""Phase 119: the agent harness's event feed (app/harness/events.py).

Coalescing is checked with an injected clock and no event loop, so it is
deterministic; the wakeup and timer tests run on pytest's loop with short
real timeouts. Everything is a temp SQLite file.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from app.db import Database
from app.harness.events import DELTA_KINDS, FLUSH_CHARS, FLUSH_SECONDS, EventHub
from app.harness.persistence import HarnessStore
from tests.test_harness_store import make_session


class FakeClock:
    # Starts at 0 and is set to absolute times, so the 50 ms comparisons
    # are exact (1000.0 + 0.01 + 0.04 is not 1000.05 in floating point).
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def hub(db: Database, clock: FakeClock) -> EventHub:
    return EventHub(HarnessStore(db), clock=clock)


def rows(db: Database, session_id: str = "hs_a") -> list[tuple[str, dict]]:
    return [(e["kind"], e["data"]) for e in db.harness_events_after(session_id)]


def test_the_defaults_match_the_design():
    assert (FLUSH_CHARS, FLUSH_SECONDS) == (512, 0.05)
    assert DELTA_KINDS == ("reasoning_delta", "text_delta", "tool_output_delta")


# -- coalescing (no event loop, injected clock) ------------------------------------


def test_the_first_delta_is_written_at_once_then_held_for_50ms(db, hub, clock):
    assert hub.delta("hs_a", "text_delta", "Hel") is not None   # first words show now
    clock.now = 0.01
    assert hub.delta("hs_a", "text_delta", "lo") is None
    clock.now = 0.049
    assert hub.delta("hs_a", "text_delta", ", wor") is None      # 49 ms: still held
    clock.now = 0.05
    assert hub.delta("hs_a", "text_delta", "ld") is not None     # 50 ms: written
    assert rows(db) == [("text_delta", {"text": "Hel"}),
                        ("text_delta", {"text": "lo, world"})]


def test_512_held_characters_are_written_without_waiting(db, hub):
    hub.delta("hs_a", "reasoning_delta", "x")                    # the first, at once
    assert hub.delta("hs_a", "reasoning_delta", "a" * 300) is None
    assert hub.delta("hs_a", "reasoning_delta", "b" * 211) is None   # 511 held
    assert hub.delta("hs_a", "reasoning_delta", "c") is not None     # 512
    assert [len(d["text"]) for _, d in rows(db)] == [1, 512]


def test_tool_output_is_coalesced_per_call(db, hub, clock):
    hub.delta("hs_a", "tool_output_delta", "A1\n", call_id="call_a")
    hub.delta("hs_a", "tool_output_delta", "B1\n", call_id="call_b")
    clock.now += 0.01
    hub.delta("hs_a", "tool_output_delta", "A2\n", call_id="call_a")
    hub.delta("hs_a", "tool_output_delta", "B2\n", call_id="call_b")
    hub.delta("hs_a", "tool_output_delta", "A3\n", call_id="call_a")
    assert len(rows(db)) == 2                                    # both held
    hub.flush("hs_a")
    assert rows(db) == [
        ("tool_output_delta", {"text": "A1\n", "call_id": "call_a"}),
        ("tool_output_delta", {"text": "B1\n", "call_id": "call_b"}),
        ("tool_output_delta", {"text": "A2\nA3\n", "call_id": "call_a"}),
        ("tool_output_delta", {"text": "B2\n", "call_id": "call_b"}),
    ]


def test_sessions_are_coalesced_separately(db, hub, clock):
    hub.delta("hs_a", "text_delta", "a1")
    hub.delta("hs_b", "text_delta", "b1")                        # its own first: at once
    hub.delta("hs_a", "text_delta", "a2")
    hub.flush("hs_b")                                            # nothing held for b
    assert rows(db, "hs_a") == [("text_delta", {"text": "a1"})]
    assert rows(db, "hs_b") == [("text_delta", {"text": "b1"})]
    hub.flush("hs_a")
    assert rows(db, "hs_a")[-1] == ("text_delta", {"text": "a2"})


def test_empty_text_writes_nothing_and_kinds_are_checked(db, hub):
    assert hub.delta("hs_a", "text_delta", "") is None
    assert rows(db) == []
    with pytest.raises(ValueError):
        hub.delta("hs_a", "assistant_turn", "x")
    with pytest.raises(ValueError):
        hub.publish("hs_a", "text_delta", {"text": "x"})


# -- ordering --------------------------------------------------------------------


def test_a_durable_event_is_never_overtaken_by_held_text(db, hub, clock):
    hub.delta("hs_a", "text_delta", "I will run")
    clock.now += 0.001
    hub.delta("hs_a", "text_delta", " the tests.")                # held
    event_id = hub.publish("hs_a", "assistant_turn", {"step_index": 1})
    events = db.harness_events_after("hs_a")
    assert [(e["kind"], e["data"]) for e in events] == [
        ("text_delta", {"text": "I will run"}),
        ("text_delta", {"text": " the tests."}),
        ("assistant_turn", {"step_index": 1}),
    ]
    assert events[-1]["id"] == event_id
    assert events[1]["id"] < event_id


def test_held_reasoning_is_written_before_the_answer_that_follows_it(db, hub, clock):
    hub.delta("hs_a", "reasoning_delta", "Let me ")
    clock.now += 0.001
    hub.delta("hs_a", "reasoning_delta", "think.")                # held
    hub.delta("hs_a", "text_delta", "Done.")                     # another kind
    assert rows(db) == [("reasoning_delta", {"text": "Let me "}),
                        ("reasoning_delta", {"text": "think."}),
                        ("text_delta", {"text": "Done."})]


def test_a_flush_is_a_boundary_the_next_delta_shows_at_once(db, hub, clock):
    hub.delta("hs_a", "text_delta", "one")
    clock.now += 0.001
    hub.delta("hs_a", "text_delta", "two")
    assert len(hub.flush("hs_a")) == 1
    assert hub.flush("hs_a") == []                               # nothing left
    clock.now += 0.001
    assert hub.delta("hs_a", "text_delta", "three") is not None
    assert [d["text"] for _, d in rows(db)] == ["one", "two", "three"]


def test_end_turn_prunes_deltas_and_keeps_every_durable_row(db, hub, clock):
    hub.publish("hs_a", "turn_started", {"step_index": 1, "model_ref": "m",
                                         "prefix_epoch": 0})
    hub.delta("hs_a", "reasoning_delta", "hmm")
    hub.delta("hs_a", "text_delta", "Answer")
    clock.now += 0.001
    hub.delta("hs_a", "text_delta", " text")                      # held until end_turn
    hub.publish("hs_a", "assistant_turn", {"step_index": 1, "content": "Answer text"})
    hub.delta("hs_b", "text_delta", "another session")

    assert hub.end_turn("hs_a") == 3
    assert [kind for kind, _ in rows(db)] == ["turn_started", "assistant_turn"]
    assert rows(db, "hs_b") == [("text_delta", {"text": "another session"})]
    assert hub.end_turn("hs_a") == 0                             # nothing new to prune


# -- waiting (real event loop) ---------------------------------------------------------


async def test_wait_returns_existing_events_at_once(db, hub):
    first = hub.publish("hs_a", "session_status", {"status": "running", "reason": None})
    second = hub.publish("hs_a", "turn_started", {"step_index": 0})
    started = time.monotonic()
    got = await hub.wait("hs_a", 0, timeout=5)
    assert [e["id"] for e in got] == [first, second]
    assert [e["id"] for e in await hub.wait("hs_a", first, timeout=5)] == [second]
    assert time.monotonic() - started < 1


async def test_wait_wakes_on_publish(db, hub):
    cursor = hub.publish("hs_a", "session_status", {"status": "running", "reason": None})

    async def publish_soon():
        await asyncio.sleep(0.05)
        hub.publish("hs_a", "tool_started", {"call_id": "c1", "name": "read_file"})

    started = time.monotonic()
    publisher = asyncio.create_task(publish_soon())
    got = await hub.wait("hs_a", cursor, timeout=5)
    await publisher
    assert [e["kind"] for e in got] == ["tool_started"]
    assert time.monotonic() - started < 2                         # woken, not timed out


async def test_wait_times_out_with_an_empty_list(db, hub):
    cursor = hub.publish("hs_a", "session_status", {"status": "idle", "reason": None})
    hub.publish("hs_b", "session_status", {"status": "running", "reason": None})

    async def other_session_activity():
        await asyncio.sleep(0.02)
        hub.publish("hs_b", "turn_started", {"step_index": 0})

    started = time.monotonic()
    noise = asyncio.create_task(other_session_activity())
    assert await hub.wait("hs_a", cursor, timeout=0.15) == []
    await noise
    assert time.monotonic() - started >= 0.14
    assert await hub.wait("hs_a", cursor, timeout=0) == []


# A reader that pays for each answer (an agent over MCP) waits until there is
# something to do, and does not get the text twice.


async def test_wait_until_needed_sleeps_through_text_and_steps_until_the_rest(
        db, hub, monkeypatch):
    sid = make_session(db, status="running")["id"]
    reads = []
    read = db.harness_events_after
    monkeypatch.setattr(db, "harness_events_after",
                        lambda *a, **k: reads.append(k) or read(*a, **k))

    async def run():
        await asyncio.sleep(0.02)
        for _ in range(50):
            hub.delta(sid, "text_delta", "word " * 200)    # over 512: written at once
            await asyncio.sleep(0)
        hub.publish(sid, "assistant_turn", {"content": "word " * 50})
        await asyncio.sleep(0.02)
        assert not waiting.done()                     # a step is not the end of a run
        db.set_harness_status(sid, "completed", None)
        hub.publish(sid, "session_status", {"status": "completed", "reason": None})

    waiting = asyncio.create_task(hub.wait_until_needed(sid, 0, timeout=5))
    await run()
    got = await asyncio.wait_for(waiting, 2)
    assert [e["kind"] for e in got] == ["assistant_turn", "session_status"]
    # Fifty pieces of text did not wake it once: it read at the start, at the
    # turn and at the end.
    assert len(reads) == 3


async def test_wait_until_needed_ends_when_a_person_has_to_decide(db, hub):
    sid = make_session(db, status="running")["id"]
    waiting = asyncio.create_task(hub.wait_until_needed(sid, 0, timeout=5))
    await asyncio.sleep(0.02)
    hub.publish(sid, "approval_requested", {"approval_id": "a1"})
    db.set_harness_status(sid, "waiting_approval", None)
    hub.publish(sid, "session_status", {"status": "waiting_approval", "reason": None})
    got = await asyncio.wait_for(waiting, 2)
    assert [e["kind"] for e in got] == ["approval_requested", "session_status"]
    # Read already, and nobody decided yet: it waits for news, not in a loop.
    started = time.monotonic()
    assert await hub.wait_until_needed(sid, got[-1]["id"], timeout=0.1) == []
    assert time.monotonic() - started >= 0.09


async def test_wait_until_needed_says_what_happened_when_the_time_is_over(db, hub):
    sid = make_session(db, status="running")["id"]
    hub.publish(sid, "tool_started", {"call_id": "c1"})
    hub.delta(sid, "tool_output_delta", "collected", call_id="c1")
    started = time.monotonic()
    got = await hub.wait_until_needed(sid, 0, timeout=0.15)
    assert time.monotonic() - started >= 0.14
    assert [e["kind"] for e in got] == ["tool_started"]
    assert await hub.wait_until_needed(sid, got[-1]["id"], timeout=0) == []


async def test_a_screen_and_an_agent_can_wait_for_the_same_session(db, hub):
    sid = make_session(db, status="running")["id"]
    agent = asyncio.create_task(hub.wait_until_needed(sid, 0, timeout=5))
    screen = asyncio.create_task(hub.wait(sid, 0, timeout=5))
    await asyncio.sleep(0.02)
    hub.delta(sid, "text_delta", "Hel")
    assert [e["kind"] for e in await asyncio.wait_for(screen, 2)] == ["text_delta"]
    assert not agent.done()
    db.set_harness_status(sid, "completed", None)
    hub.publish(sid, "session_status", {"status": "completed", "reason": None})
    assert [e["kind"] for e in await asyncio.wait_for(agent, 2)] == ["session_status"]


async def test_held_text_is_written_by_the_timer_without_another_delta(db, clock):
    hub = EventHub(HarnessStore(db), clock=clock, flush_seconds=0.03)
    first = hub.delta("hs_a", "tool_output_delta", "collected 12 items\n", call_id="c1")
    assert hub.delta("hs_a", "tool_output_delta", "tests/test_x.py ", call_id="c1") is None
    # The command now goes quiet: the held line must still reach a reader.
    got = await hub.wait("hs_a", first, timeout=2)
    assert [(e["kind"], e["data"]) for e in got] == [
        ("tool_output_delta", {"text": "tests/test_x.py ", "call_id": "c1"})]


async def test_a_flush_cancels_the_pending_timer(db, clock):
    hub = EventHub(HarnessStore(db), clock=clock, flush_seconds=0.03)
    hub.delta("hs_a", "text_delta", "a")
    hub.delta("hs_a", "text_delta", "b")                          # held, timer armed
    hub.flush("hs_a")
    await asyncio.sleep(0.08)                                     # the timer would have fired
    assert [d["text"] for _, d in rows(db)] == ["a", "b"]
