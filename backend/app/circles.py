"""Is the model writing the same thing over and over? Pure: no I/O, no clock.

A small or strongly compressed model that thinks can get stuck: "17 + 25. 17 +
25. 17 + 25." It never stops by itself, so it wrote until its output limit
(16,384 tokens, minutes on a rented GPU), was asked again and could do the same
twice more. An agent session stops such a reply, and `short_answer` such a
thought of a brain that Autopilot or the config writer asked (Phase 371).

How it is seen: zlib finds what stands there more than once. The end of a reply
in which it finds hardly anything new says nothing new to a reader either, also
when the words change a little from one round to the next.

Only what the model thinks and says is looked at, never the arguments of a tool
call: a file may well be the same line a thousand times.
"""

from __future__ import annotations

import zlib

# How many characters of the newest text are looked at. The short one finds a
# sentence that comes again and again soon, the long one a whole page that does.
SHORT, LONG = 6_000, 20_000

# How little zlib may leave of a text that says nothing new. Measured over this
# repository and a long agent session: never under 0.10. The same words again:
# 0.004 to 0.04; with a counter in them ("Step 12: let me check again") 0.056.
# A list of a hundred test names is nearly as even, 0.062, and may be the answer
# that somebody asked for. So an answer has to be more even than a thought.
IN_THOUGHT, IN_ANSWER = 0.06, 0.02

# Characters between two looks.
LOOK_EVERY = 1_000

# What is kept of the circles, so that a reader sees what they were, and the
# note behind it. The rest would only show the model the way back in.
KEPT = 300
STOPPED_HERE = "\n[Manifold stopped the reply here: it went on with the same words over and over]"


def same_again(text: str, limit: float) -> int:
    """How many characters at the end of `text` hardly say anything new; 0 when
    they do, or when there is too little text to tell. `limit`: IN_THOUGHT or
    IN_ANSWER."""
    for window in (SHORT, LONG):
        if len(text) >= window:
            end = text[-window:].encode("utf-8", "replace")
            if len(zlib.compress(end)) < limit * len(end):
                return window
    return 0


class Circles:
    """One kind of text of one reply (its thinking, or its answer), piece by
    piece as it arrives."""

    def __init__(self, limit: float) -> None:
        self._limit = limit
        self._end = ""
        self._unseen = 0
        self.length = 0         # same_again, as of the last look

    def add(self, piece: str) -> bool:
        """Whether the model goes round in circles, `piece` included."""
        self._end = (self._end + piece)[-LONG:]
        self._unseen += len(piece)
        if self._unseen >= LOOK_EVERY:
            self._unseen = 0
            self.length = same_again(self._end, self._limit)
        return self.length > 0

    def without(self, text: str) -> str:
        """The whole text, cut where the circles were noticed first."""
        if not self.length:
            return text
        return text[:max(0, len(text) - self.length) + KEPT] + STOPPED_HERE
