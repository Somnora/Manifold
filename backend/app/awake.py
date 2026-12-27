"""Were we there to see it? (Phases 258 and 259)

"Nothing happened for twenty minutes" is only true when Manifold looked during
them. A computer that sleeps, or an app that was closed, sees nothing, and the
first look afterwards finds every time limit long over: a machine that worked
all night was idle, and one that had just started had failed.

So whoever is about to say that something took too long asks `long_enough`
first. A sleep is a long step of the wall clock between two looks: a Mac's own
clock stands still in one, and the one on Windows does not.
"""

import logging
import time
from datetime import datetime, timezone

logger = logging.getLogger("manifold.awake")

# How often somebody has to look at least, and what is more than a late look.
LOOK_SECONDS = 5.0
STOOD_STILL_SECONDS = 60.0
# How long to watch, after a sleep or a start, before a limit counts as over.
# Every connection is up again by then, or it is really gone.
WATCH_FIRST_SECONDS = 300.0


class Awake:
    def __init__(self, wall=time.time):
        self.wall = wall
        self._looked_at = wall()
        self._since = float("-inf")         # no sleep, and no start, known of
        self.untold = 0.0                   # seconds nobody watched, until told

    def begin(self, before: str | None = None) -> None:
        """The app starts. What was between `before`, when the last run of it
        still watched, and now, nobody saw. None: not known, or the first run."""
        self._since = self._looked_at = self.wall()
        if before is not None:
            then = datetime.fromisoformat(before)
            if then.tzinfo is None:
                then = then.replace(tzinfo=timezone.utc)
            self.untold = max(0.0, self._since - then.timestamp())

    def seconds(self) -> float:
        """How long we have been watching without a break."""
        now = self.wall()
        step, self._looked_at = now - self._looked_at, now
        if step > STOOD_STILL_SECONDS:
            self._since = now
            self.untold += step
            logger.warning("stood still for %.0fs: this computer was asleep, or "
                           "gave Manifold no time", step)
        elif step < 0:                      # somebody set the clock back
            self._since += step
        return now - self._since

    def long_enough(self, limit: float) -> bool:
        """May somebody say now that something took longer than `limit`?"""
        return self.seconds() >= min(limit, WATCH_FIRST_SECONDS)
