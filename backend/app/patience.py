"""How long an agent goes on asking a model that gives no answer (Phase 277).

This computer wakes up and has no network for a moment, an SSH connection is made
again, a provider is busy. All of that passes, and it used to end the work of a whole
night: a session was "failed" after half a minute, or at once when the connection
broke in the middle of a reply.
"""

from .gateway_router import RouteError

FIRST_WAIT_SECONDS = 5.0
LONGEST_WAIT_SECONDS = 30.0
# For requests that cost nothing: they never left, or the server said "not now".
PATIENCE_SECONDS = 600.0
# How often it asks for a model that is still on its way to this computer. That can
# take hours, costs nothing, and does not use up the patience (Phase 676).
ON_ITS_WAY_SECONDS = 10.0
# How often a session looks whether the machine it works on answers again.
MACHINE_LOOK_SECONDS = 3.0
# How often a request is sent again that a server had, and may have worked on: each
# one is paid for, and it may be the request itself that breaks the server.
LOST_ANSWERS = 3


class Patience:
    """For one reply. A new one starts when the model has answered."""

    def __init__(self) -> None:
        self.tries = 0
        self.waited = 0.0
        self._lost = 0

    def wait_after(self, error: RouteError) -> float | None:
        """Seconds until the same request goes out again. None: not again."""
        if error.on_its_way:
            return ON_ITS_WAY_SECONDS
        if error.lost:
            self._lost += 1
        elif error.retry_after is None:
            return None
        if self._lost > LOST_ANSWERS or self.waited >= PATIENCE_SECONDS:
            return None
        wait = min(float(error.retry_after or FIRST_WAIT_SECONDS) * 2 ** self.tries,
                   LONGEST_WAIT_SECONDS)
        self.tries += 1
        self.waited += wait
        return wait
