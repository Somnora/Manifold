"""Is the model repeating one failing tool call? Pure: no I/O, no clock.

A model can get stuck: a call fails, it reads the error, and it sends
exactly the same call again. Every round costs a model call and changes
nothing. LoopGuard counts those failures. From the third one the model is
told so in its reminder (HINT_AFTER, prompts.build_reminder). At
harness.max_repeated_failures the run pauses with `repeated_failure`, so a
person can look.

Two calls are the same when the tool and its arguments are. The count
starts over when sending the call again makes sense:

- another call succeeded that may have changed something (an edit, a
  build). This is the ordinary edit-and-test loop: the same test command
  fails many times while the code changes between the runs;
- a message arrived, or the run ended (every run has its own guard).

A failure that took SLOW_SECONDS or longer does not count. A command that
waits for something (`sleep 30 && curl ...` while a model server starts)
fails the same way many times on purpose.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

HINT_AFTER = 3
SLOW_SECONDS = 5.0


@dataclass(frozen=True)
class Outcome:
    """How one tool call of a reply ended."""

    tool: str
    arguments: Any            # the arguments, or the raw text when it was not JSON
    ok: bool | None           # None: how it ended is not known
    read_only: bool           # it cannot have changed anything
    seconds: float = 0.0


@dataclass(frozen=True)
class Repeat:
    """The call the newest reply repeated: how often it has now failed."""

    tool: str
    failures: int


def _fingerprint(outcome: Outcome) -> str:
    """One short key per (tool, arguments): the arguments can be a whole
    file, so the text itself is not kept."""
    text = json.dumps([outcome.tool, outcome.arguments], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


class LoopGuard:
    """The repeated failures of one run."""

    def __init__(self) -> None:
        self._failures: dict[str, int] = {}
        # What the newest reply repeated most, None when none of its calls
        # failed (or only slowly).
        self.repeat: Repeat | None = None

    def reset(self) -> None:
        self._failures.clear()
        self.repeat = None

    def reply_done(self, outcomes: Iterable[Outcome]) -> None:
        """Count the calls of one reply, in the order they ran."""
        self.repeat = None
        counted: set[str] = set()
        for outcome in outcomes:
            if outcome.ok is not False:
                if not outcome.read_only:
                    self.reset()
                    counted.clear()
                continue
            if outcome.seconds >= SLOW_SECONDS:
                continue
            key = _fingerprint(outcome)
            if key not in counted:
                # Several copies in one reply are one attempt: the model
                # had not seen the first one fail when it wrote the next.
                counted.add(key)
                self._failures[key] = self._failures.get(key, 0) + 1
            failures = self._failures[key]
            if self.repeat is None or failures > self.repeat.failures:
                self.repeat = Repeat(tool=outcome.tool, failures=failures)
