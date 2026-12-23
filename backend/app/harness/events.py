"""The agent harness's event feed and live wakeups (Phase 119).

What it is for: every session has one ordered feed of events (status
changes, streamed text, tool starts and results, approvals, ...). The feed
is durable: each event is a harness_events row, so a client that
reconnects, or a backend that restarted, reads the same history. On top of
the rows this hub adds two in-process things:

- Wakeups. `wait()` parks a reader on a per-session asyncio.Event that the
  next write sets, so the SSE route and the MCP long-poll answer within
  milliseconds without polling the database.
- Delta coalescing. A model streams text a few characters at a time, and a
  row per token would be thousands of tiny writes. Deltas are buffered per
  (session, kind, call_id) and written as one row once 512 characters are
  held or 50 ms have passed since that buffer was last written. They are
  pruned (end_turn) once the turn row that carries the full text is saved.

What it must never do:
- Reorder a session's feed. Held deltas are written before the next
  durable event of the session (publish() flushes first), and held text of
  one kind is written before a delta of another kind is taken (reasoning
  stays ahead of the answer that follows it).
- Sit on text. flush() and end_turn() write whatever is held, and a timer
  writes held text one flush interval later even when no further delta
  arrives (a command that prints a line and then runs silently for minutes
  must not hide that line).
- Delete anything but delta rows (db.prune_harness_deltas enforces it).
- Run off the event loop's thread. asyncio.Event is not thread-safe; every
  method is called from the loop that owns the runtime.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Callable

from app.db import HARNESS_DELTA_KINDS
from app.harness.context_engine import storable_text, storable_value

FLUSH_CHARS = 512
FLUSH_SECONDS = 0.05

DELTA_KINDS = HARNESS_DELTA_KINDS


@dataclass
class _Buffer:
    parts: list[str] = field(default_factory=list)
    size: int = 0
    # clock() when this buffer was last written; None = never written,
    # which makes the next delta due at once (the first words of a reply
    # appear immediately).
    last_write: float | None = None


class EventHub:
    """Durable per-session event log plus in-process wakeups.

    `clock` drives the 50 ms coalescing rule and is injectable for tests;
    `wait()` timeouts and the held-text timer use the event loop's own
    clock.
    """

    def __init__(self, store, *, clock: Callable[[], float] = time.monotonic,
                 flush_chars: int = FLUSH_CHARS,
                 flush_seconds: float = FLUSH_SECONDS):
        self._db = store.db
        self._clock = clock
        self._flush_chars = flush_chars
        self._flush_seconds = flush_seconds
        # session -> {(kind, call_id): buffer}, in the order buffers opened.
        self._buffers: dict[str, dict[tuple[str, str | None], _Buffer]] = {}
        # (session, streamed text too?) -> what a parked reader waits on.
        self._waiters: dict[tuple[str, bool], asyncio.Event] = {}
        self._timers: dict[str, asyncio.TimerHandle] = {}
        # The newest delta row this hub wrote per session: end_turn prunes
        # through it.
        self._last_delta_id: dict[str, int] = {}

    # -- writing -----------------------------------------------------------------

    def publish(self, session_id: str, kind: str, data: dict) -> int:
        """Write one durable event and wake the session's readers. Held
        deltas of the session are written first, so the feed keeps the
        order things happened in. Returns the event id."""
        if kind in DELTA_KINDS:
            raise ValueError(f"{kind} is streamed text: use delta()")
        self.flush(session_id)
        # The event made storable and servable: the long-poll answers in
        # strict UTF-8 JSON, which cannot hold a lone surrogate (a file name
        # that is not UTF-8, an escape a model wrote), NaN or an infinity
        # (a number a model or its server wrote), and Python's JSON code
        # fails on nesting hundreds of levels deep. Every event goes through
        # here and storable_value never raises, so no event can make the
        # feed unservable (review round 4 found three events that did with
        # a surrogate; round 5 two more with NaN and with deep nesting).
        data = storable_value(data)
        event_id = self._db.add_harness_event(session_id, kind, data)
        self._wake(session_id)
        return event_id

    def delta(self, session_id: str, kind: str, text: str, *,
              call_id: str | None = None) -> int | None:
        """Add streamed text. Returns the id of the row written now, or
        None when the text is being held for coalescing."""
        if kind not in DELTA_KINDS:
            raise ValueError(f"{kind} is not a delta kind")
        if not text:
            return None
        # A lone surrogate (a model server's unpaired JSON escape) cannot be
        # encoded as UTF-8: the long-poll's JSON response would fail on it.
        # It becomes U+FFFD, as in the turn the text ends up in (conf10).
        text = storable_text(text)
        buffers = self._buffers.setdefault(session_id, {})
        for other_key, other in buffers.items():
            if other_key[0] != kind and other.parts:
                self._write(session_id, other_key, other)
        key = (kind, call_id)
        buffer = buffers.setdefault(key, _Buffer())
        buffer.parts.append(text)
        buffer.size += len(text)
        now = self._clock()
        due = (buffer.size >= self._flush_chars
               or buffer.last_write is None
               or now - buffer.last_write >= self._flush_seconds)
        if not due:
            self._arm_timer(session_id)
            return None
        event_id = self._write(session_id, key, buffer)
        if not self._holds_text(session_id):
            self._cancel_timer(session_id)
        return event_id

    def flush(self, session_id: str) -> list[int]:
        """Write every held delta of the session, in the order its buffer
        opened, and forget the buffers: a boundary (a durable event, the
        end of a turn) starts coalescing afresh. Returns the ids written."""
        self._cancel_timer(session_id)
        buffers = self._buffers.pop(session_id, {})
        return [self._write(session_id, key, buffer)
                for key, buffer in buffers.items() if buffer.parts]

    def end_turn(self, session_id: str) -> int:
        """Call after the assistant turn row (which carries the full text)
        is saved: flush, then delete the session's delta rows through the
        newest one. Durable events are untouched. Returns rows deleted."""
        self.flush(session_id)
        through = self._last_delta_id.pop(session_id, None)
        if through is None:
            return 0
        return self._db.prune_harness_deltas(session_id, through)

    # -- reading -----------------------------------------------------------------

    async def wait(self, session_id: str, after_id: int,
                   timeout: float) -> list[dict]:
        """Events after `after_id`: at once if there are any, else the
        first ones written within `timeout` seconds, else [] (at most 500
        per call; page with the last id)."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout)
        while True:
            events = self._servable(self._db.harness_events_after(session_id, after_id))
            if events:
                return events
            remaining = deadline - loop.time()
            if remaining <= 0:
                return []
            # No await between the read above and _park taking its Event, so
            # a write cannot slip in unseen: it lands either before the read
            # or after the Event exists, and then sets it.
            if not await self._park(session_id, remaining, streamed_text=True):
                return self._servable(self._db.harness_events_after(session_id, after_id))

    async def wait_until_needed(self, session_id: str, after_id: int,
                                timeout: float) -> list[dict]:
        """The events after `after_id` for a reader that pays for every
        answer it gets, such as an agent over MCP: without streamed text,
        and not at the first event but once the session is no longer
        running (it came to rest, or a tool call waits for an approval) or
        `timeout` seconds have passed. At most 500; page with the last id.

        wait() is for a screen: it answers at the first piece of text, so a
        reader that needs a few seconds per call would get every reply in
        hundreds of pieces and once more whole."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout)
        while True:
            events = self._servable(self._db.harness_events_after(
                session_id, after_id, streamed_text=False))
            session = self._db.get_harness_session(session_id)
            if events and (session is None or session["status"] != "running"):
                return events
            remaining = deadline - loop.time()
            if remaining <= 0:
                return events
            # As in wait(): no await between the reads and _park.
            await self._park(session_id, remaining, streamed_text=False)

    async def _park(self, session_id: str, seconds: float, *,
                    streamed_text: bool) -> bool:
        """Until the session's next event (streamed_text=False: its next one
        that is not a piece of text) is written, or `seconds` pass. True
        when there was one."""
        key = (session_id, streamed_text)
        waiter = self._waiters.get(key)
        if waiter is None:
            waiter = self._waiters[key] = asyncio.Event()
        try:
            await asyncio.wait_for(waiter.wait(), seconds)
        except asyncio.TimeoutError:
            return False
        return True

    @staticmethod
    def _servable(events: list[dict]) -> list[dict]:
        """Rows as the long-poll can serve them. publish() already stores
        servable data; this covers rows an older build wrote (sqlite's JSON
        text keeps NaN and Infinity, and they read back as floats), or
        anything written to the table without going through publish()."""
        for event in events:
            event["data"] = storable_value(event["data"])
        return events

    # -- internals ---------------------------------------------------------------

    def _write(self, session_id: str, key: tuple[str, str | None],
               buffer: _Buffer) -> int:
        kind, call_id = key
        data: dict = {"text": "".join(buffer.parts)}
        if call_id is not None:
            data["call_id"] = call_id
        event_id = self._db.add_harness_event(session_id, kind, data)
        buffer.parts.clear()
        buffer.size = 0
        buffer.last_write = self._clock()
        self._last_delta_id[session_id] = event_id
        self._wake(session_id, streamed_text=True)
        return event_id

    def _wake(self, session_id: str, *, streamed_text: bool = False) -> None:
        # Set and drop the Event: the next reader makes a fresh one, so a
        # set Event never lingers and turns later waits into busy loops.
        # A piece of text wakes only the readers that asked for them.
        for wants_text in (True,) if streamed_text else (True, False):
            waiter = self._waiters.pop((session_id, wants_text), None)
            if waiter is not None:
                waiter.set()

    def _holds_text(self, session_id: str) -> bool:
        return any(b.parts for b in self._buffers.get(session_id, {}).values())

    def _arm_timer(self, session_id: str) -> None:
        if session_id in self._timers:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop (a synchronous caller, e.g. a unit test): the next
            # delta, flush() or end_turn() writes the held text.
            return
        self._timers[session_id] = loop.call_later(
            self._flush_seconds, self._timer_fired, session_id)

    def _cancel_timer(self, session_id: str) -> None:
        timer = self._timers.pop(session_id, None)
        if timer is not None:
            timer.cancel()

    def _timer_fired(self, session_id: str) -> None:
        # A timed write, not a boundary: buffers keep their last_write so
        # coalescing carries on for a stream that resumes.
        self._timers.pop(session_id, None)
        for key, buffer in list(self._buffers.get(session_id, {}).items()):
            if buffer.parts:
                self._write(session_id, key, buffer)
