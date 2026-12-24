"""How slow is this machine right now?

Some tests put a limit on how long pure computation may take. A Mac moves work
to its slow cores when it is busy, and the same code then takes six times as long.
A limit in seconds fails there, and says nothing about the code.

    assert took < 0.5 * slowdown()

At the usual speed the limit is what it says.
"""

import json
import time

# What the computation below takes on a fast core of an Apple M-series laptop,
# in seconds of CPU time.
USUAL_SECONDS = 0.0028


def _fixed_work() -> float:
    started = time.process_time()
    for i in range(700):
        text = json.dumps({"id": i, "names": [f"n{k}" for k in range(20)]})
        assert len(json.loads(text)["names"]) == 20
    return time.process_time() - started


def slowdown() -> float:
    """1.0 at the usual speed or faster, 6.0 when everything takes six times as
    long. Asked after the work, when the machine is as slow as it was for it."""
    return max(1.0, sorted(_fixed_work() for _ in range(3))[1] / USUAL_SECONDS)
