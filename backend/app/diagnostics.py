"""Make an intermittent freeze diagnose itself.

The owner reports the app freezing after being left alone: tabs stop
responding and the dashboard shows "No answer after 30s (/instances)".
Investigating it produced nothing, for one boring reason - the backend
logs to the terminal uvicorn was launched in, so by the time anyone looks,
the window is gone and the freeze left NO RECORD ANYWHERE. Every question
about it ("was the backend actually slow?", "which call hung?") was
unanswerable after the fact.

Three cheap things fix that, and together they answer the only question
worth asking first:

  THE FORK. The dashboard's own client timeout is 30s. So "no answer
  after 30s" has two completely different causes, and they need opposite
  fixes:
    - the BACKEND was slow  -> slow_request log lines name the endpoint
                               and the seconds it took
    - the backend was FINE  -> no slow_request lines at all, which means
                               the webview stalled and fired its own
                               timeout against a backend that answered

  THE MECHANISM. If everything is slow at once, the event loop is
  blocked - one synchronous call in an async handler stops every request
  in the process. A heartbeat that measures its own oversleep detects
  exactly that, and costs one timer per second.

Nothing here changes behaviour: it only writes things down. All of it is
best-effort - a diagnostic that can break the app it watches is worse than
no diagnostic.
"""

from __future__ import annotations

import asyncio
import logging
import logging.handlers
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import parse_qsl

logger = logging.getLogger("manifold.diagnostics")

# Bounded on purpose: this runs on a laptop for weeks, and can never eat a disk.
LOG_MAX_BYTES = 5_000_000
LOG_BACKUPS = 3

# These say at INFO what they do: asyncssh each channel, with the whole text
# of the command that runs in it, and httpx each request, with its whole URL.
# Nine of ten lines were theirs, so the file went back ten days, and a command
# or a signed URL can hold a secret (Phase 148). Their warnings are kept, and
# connections.py says itself when a machine connects.
CHATTY_LIBRARIES = ("asyncssh", "httpx")

# The loop's heartbeat writes a line each time it has beaten this often (once
# a minute): the time of the last line is how the doctor knows when a backend
# that is gone was last there (liveness.last_log_timestamp).
ALIVE_EVERY = 60


def setup_file_logging(data_root: Path) -> Path | None:
    """Mirror the app's logs into DATA_ROOT/logs/manifold.log.

    Returns the path, or None if it could not be set up - a read-only home
    directory must never stop the backend from starting. Idempotent: a
    reload that re-runs this will not stack handlers, which would otherwise
    write every line N times and quietly multiply the log's size.
    """
    try:
        log_dir = data_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "manifold.log"
        root = logging.getLogger()
        for existing in root.handlers:
            if getattr(existing, "_manifold_file_handler", False):
                return path
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS,
            encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        handler._manifold_file_handler = True     # type: ignore[attr-defined]
        root.addHandler(handler)
        # uvicorn's default config drops app-level INFO from the root
        # logger; without this the file would hold almost nothing.
        if root.level > logging.INFO or root.level == logging.NOTSET:
            root.setLevel(logging.INFO)
        for name in CHATTY_LIBRARIES:
            logging.getLogger(name).setLevel(logging.WARNING)
        return path
    except OSError as exc:
        logger.debug("file logging not set up: %s", exc)
        return None


# A route whose time is its caller's (a command that runs) puts the seconds here.
ASKED_TO_WAIT = "manifold.asked_to_wait"


def _asked_to_wait(scope) -> float:
    """The seconds the caller asked the backend to hold this request
    (`wait_seconds`, or `timeout` when waiting for a launch; a command brings
    its own in the body). Holding it that long is what was asked for, not
    slowness, and a log full of such lines hides the ones that explain a freeze."""
    try:
        asked = dict(parse_qsl(scope["query_string"].decode("latin-1")))
        return max(0.0, float(scope.get(ASKED_TO_WAIT) or asked.get("wait_seconds")
                              or asked.get("timeout") or 0))
    except ValueError:
        return 0.0          # not a number: the route refuses it


class RequestTimer:
    """Logs each request whose answer took longer than the threshold to begin,
    counted from the moment all of the request was here: a file that is being
    uploaded takes as long as its line (Phase 577).

    Pure ASGI, not `@app.middleware("http")`: that one ends a streamed answer
    properly when it fails in the middle, so half a file looked like all of it
    (Phase 166). A failure in the timing can never turn a working request into
    an error.
    """

    def __init__(self, app, threshold_seconds: float):
        self.app = app
        self.threshold = threshold_seconds

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started: float | None = time.monotonic()

        def note() -> None:
            nonlocal started
            if started is None:
                return
            elapsed, started = time.monotonic() - started, None
            try:
                if elapsed - _asked_to_wait(scope) >= self.threshold:
                    logger.warning(
                        "slow_request %s %s took %.1fs (threshold %.1fs)",
                        scope["method"], scope["path"], elapsed, self.threshold)
            except Exception:   # noqa: BLE001 - never break a served request
                pass

        async def arrive():
            nonlocal started
            message = await receive()
            if started is not None and message["type"] == "http.request" and message.get("body"):
                started = time.monotonic()
            return message

        async def begin(message):
            if message["type"] == "http.response.start":
                note()
            await send(message)

        try:
            await self.app(scope, arrive, begin)
        finally:
            note()


# Where this package's code comes from, as Python names it in a stack: a folder
# here, just "app" in the packaged app.
THIS_FILE = setup_file_logging.__code__.co_filename
OWN_CODE = os.path.dirname(THIS_FILE)


def describe_stack(ran: list[traceback.FrameSummary]) -> str:
    """What the event loop was running, in one line, the innermost place
    first: the line that ran, and the last few lines of Manifold's own code
    that led there. Only names and line numbers, never a value. "" when it ran
    nothing: it was waiting for something to do."""
    if not ran:
        return ""

    def place(frame) -> str:
        parts = frame.filename.replace("\\", "/").split("/")
        return f"{'/'.join(parts[-2:])}:{frame.lineno} {frame.name}"

    # RequestTimer, above, is around every request and says nothing.
    own = [f for f in ran[:-1] if f.filename.startswith(OWN_CODE + os.sep)
           and not (f.filename == THIS_FILE and f.name in ("__call__", "begin"))]
    return " < ".join(place(f) for f in [ran[-1], *reversed(own[-4:])])


class LoopWatch:
    """Looks at the event loop from a thread of its own while it is late.

    Only from there can it be seen: when the loop runs again, what held it is
    over. The thread wakes about once a second, and looks at the stack only
    when the next beat is half a second late (Phase 150). The coroutine that
    beats has to make it."""

    LATE_SECONDS = 0.5              # when it begins to look
    LOOKS = 10                      # at most this often in one standstill

    def __init__(self, interval_seconds: float):
        self._interval = interval_seconds
        self._loop_thread = threading.get_ident()
        # What is below the caller on the stack is the event loop itself, and
        # whoever started it. That stays, whichever kind of loop it is.
        self._loop_depth, below = 0, sys._getframe(1).f_back
        while below is not None:
            self._loop_depth, below = self._loop_depth + 1, below.f_back
        self._stop = threading.Event()
        self._looks: list[str] = []
        self._paused = 0.0          # how late this thread itself was woken
        self._beat = time.monotonic()
        self._look_at = self._beat + interval_seconds + self.LATE_SECONDS
        self._used = time.process_time()
        threading.Thread(target=self._run, name="loop-watch", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def beat(self) -> str:
        """The loop is alive. What was seen since the last beat, in words."""
        now, used, looks = time.monotonic(), time.process_time(), self._looks
        # The thread may still be asleep although it should have looked.
        paused = max(self._paused, now - self._look_at)
        spent, self._used = used - self._used, used
        self._looks, self._paused, self._beat = [], 0.0, now
        said = []
        if paused >= self.LATE_SECONDS:
            said.append(f"The whole app stood still for {paused:.1f}s: the computer "
                        f"gave it no time, or one long step of compiled code ran")
        places = list(dict.fromkeys(look for look in looks if look))
        said += [f"seen at {place}" for place in places[:3]]
        if looks and not places:
            said.append("no code was running, the loop was waiting to be woken")
        said.append(f"processor time used: {spent:.1f}s")
        return ". ".join(said)

    def _run(self) -> None:
        while not self._stop.wait(max(0.0, self._look_at - time.monotonic())):
            woken = time.monotonic()
            self._paused = max(self._paused, woken - max(self._look_at, self._beat))
            due = self._beat + self._interval + self.LATE_SECONDS
            if woken < due:                     # it has beaten since
                self._look_at = due
                continue
            frame = sys._current_frames().get(self._loop_thread)
            if frame is not None and len(self._looks) < self.LOOKS:
                self._looks.append(describe_stack(
                    traceback.extract_stack(frame)[self._loop_depth:]))
            del frame
            self._look_at = woken + self.LATE_SECONDS


async def loop_lag_monitor(threshold_seconds: float = 1.0,
                           interval_seconds: float = 1.0,
                           *, clock=time.monotonic, sleep=asyncio.sleep,
                           iterations: int | None = None) -> None:
    """Log whenever the event loop oversleeps by more than the threshold,
    and once a minute that it is there.

    `await sleep(1)` returning after 9 seconds means the loop had no chance
    to run for 8 of them: something synchronous held it. That is the one
    condition under which EVERY endpoint goes slow at once, and it is
    otherwise invisible - each individual handler looks innocent.

    `iterations` bounds the loop for tests; None runs forever.
    """
    count = 0
    watch = LoopWatch(interval_seconds)
    try:
        while iterations is None or count < iterations:
            count += 1
            before = clock()
            await sleep(interval_seconds)
            lag = clock() - before - interval_seconds
            seen = watch.beat()
            if lag >= threshold_seconds:
                # WARNING, not INFO: this is never normal, and it is the line
                # that says "the backend froze" rather than "a call was slow".
                logger.warning(
                    "event_loop_blocked for %.1fs (slept %.1fs, expected %.1fs) - "
                    "every request was stalled during this window. %s",
                    lag, lag + interval_seconds, interval_seconds, seen)
            if count % ALIVE_EVERY == 0:
                logger.info("alive")
    finally:
        watch.stop()
