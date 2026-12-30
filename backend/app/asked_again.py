"""An agent that looks at the same log again and again (Phase 477).

One real session ran 244 commands on its machine. 167 of them were the same
four, every seven seconds, to see how far a detached command was. Each look is
a whole turn of the model, and one call to detached_status would have waited.
Its description says so, but nobody reads that again in the middle of the work.
So the answer to the command says it. Pure, apart from the clock.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from collections.abc import Callable

WITHIN_SECONDS = 600.0
# The first and the second look are how anybody finds out where a thing stands.
FROM_THE_NTH = 3
# Commands remembered at a time, over all machines.
MOST = 256


class AskedAgain:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._seen: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()

    def times(self, instance_id: str, command: str) -> int:
        """How often this command came for this machine within the last ten
        minutes, with this one."""
        now, key = self._clock(), (instance_id, command)
        seen = self._seen.setdefault(key, deque())
        self._seen.move_to_end(key)
        while seen and now - seen[0] > WITHIN_SECONDS:
            seen.popleft()
        seen.append(now)
        while len(self._seen) > MOST:
            self._seen.popitem(last=False)
        return len(seen)


def wait_for_detached(instance_id: str, handle: str) -> str:
    return (f'detached_status(instance_id="{instance_id}", handle="{handle}", '
            f'wait_seconds=1500) answers as soon as it has ended, with the end '
            f'of its output. A smaller wait_seconds shows how far it is, and '
            f'after=next_after only what is new.')


def advice(times: int, command: str, detached: list[dict],
           job: str | None) -> str | None:
    """What to do instead of the same command once more, or None. `detached`
    are the commands that run on the machine, the newest last; `job` is one
    that runs there and will end."""
    if times < FROM_THE_NTH:
        return None
    if detached:
        named = [row for row in detached if row["handle"] in command]
        row = (named or detached)[-1]
        what = f"the detached command {row['handle']} runs"
        how = wait_for_detached(row["instance_id"], row["handle"])
    elif job:
        what = f"the job {job} runs"
        how = (f'stream_job_logs(task_id="{job}") answers when it has ended, or '
               f'after a while with what it wrote.')
    else:
        return None
    return (f"This is the same command again, {times} times within ten minutes, "
            f"while {what} here. One call can wait for that: {how}")
