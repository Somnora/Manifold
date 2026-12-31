"""The freeze must leave evidence next time.

An intermittent freeze was reported three times and investigated with
nothing to go on: uvicorn logs to the terminal it was launched in, so each
occurrence erased its own record. These pin the three things that change
that, and the most important assertion in the file is the last one - that
the heartbeat actually fires when the loop is blocked, because a detector
that cannot detect is worse than none.
"""

import asyncio
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from urllib.parse import urlencode

import asyncssh
import httpx
import pytest

from app.connections import ManagedConnection
from app.diagnostics import (
    ASKED_TO_WAIT,
    CHATTY_LIBRARIES,
    OWN_CODE,
    LoopWatch,
    RequestTimer,
    loop_lag_monitor,
    setup_file_logging,
)
from tests.harness_support import PATIENCE_SECONDS
from tests.ssh_box import Box
from tests.test_connection import SSH


# -- file logging ---------------------------------------------------------------


def test_logs_land_in_a_file_under_the_data_dir(tmp_path):
    path = setup_file_logging(tmp_path)
    assert path == tmp_path / "logs" / "manifold.log"
    logging.getLogger("manifold.test").warning("a freeze happened here")
    for h in logging.getLogger().handlers:
        h.flush()
    assert "a freeze happened here" in path.read_text()


def test_setting_it_up_twice_does_not_double_every_line(tmp_path):
    """--reload re-runs the entry point. Stacked handlers would write every
    line N times and quietly multiply the file's size."""
    root = logging.getLogger()
    before = len(root.handlers)
    setup_file_logging(tmp_path)
    setup_file_logging(tmp_path)
    setup_file_logging(tmp_path)
    assert len(root.handlers) == before + 1


def test_an_unwritable_home_never_stops_the_backend(tmp_path):
    """A diagnostic that can prevent the app from starting is worse than no
    diagnostic."""
    blocked = tmp_path / "ro"
    blocked.mkdir()
    blocked.chmod(0o400)
    try:
        assert setup_file_logging(blocked / "sub") is None
    finally:
        blocked.chmod(0o700)


async def test_the_file_has_what_happened_and_no_commands(tmp_path):
    """Nine of ten lines were about SSH channels and web requests, with the
    whole text of each command and URL. The file went back ten days."""
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(str(tmp_path / "id"))
    async with Box(tmp_path / "box") as box:
        path = setup_file_logging(tmp_path)
        conn = ManagedConnection("127.0.0.1", replace(
            SSH, private_key_path=str(tmp_path / "id"), reconnect_base_seconds=0.02,
            reconnect_max_seconds=0.02), port=box.port)

        def said() -> list[str]:
            return [line.partition("127.0.0.1: ")[2] for line in path.read_text().splitlines()
                    if "manifold.connections: 127.0.0.1: " in line]

        async def until(count: int) -> None:
            async with asyncio.timeout(PATIENCE_SECONDS):
                while len(said()) < count:
                    await asyncio.sleep(0.01)
        conn.start()
        await until(1)
        await conn.run("echo HF_TOKEN=not-for-the-log")
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda request: httpx.Response(200))) as web:
            await web.get("https://files.example/a?signature=not-for-the-log")
        logging.getLogger("asyncssh").warning("something is wrong")
        port = box.port
        box.server.close()                      # nobody new, then those that are there:
        box.break_links()                       # since Python 3.12 the wait is for both
        await box.server.wait_closed()
        await until(3)
        await asyncio.sleep(0.2)                # it tries again and again
        box.server = await asyncssh.listen("127.0.0.1", port, server_host_keys=[box.key],
                                           server_factory=NobodyAsks)
        await until(4)
        await conn.close()
    assert [text.partition(":")[0] for text in said()] == [
        "connected", "the connection has ended", "no connection, trying again",
        "connected", "the connection has ended"]
    text = path.read_text()
    assert "not-for-the-log" not in text and "something is wrong" in text


class NobodyAsks(asyncssh.SSHServer):
    def begin_auth(self, username):
        return False


@pytest.fixture(autouse=True)
def _drop_file_handlers():
    """Keep test log handlers out of the other tests (and out of the
    developer's own log file)."""
    yield
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_manifold_file_handler", False):
            root.removeHandler(h)
            h.close()
    for name in CHATTY_LIBRARIES:
        logging.getLogger(name).setLevel(logging.NOTSET)


# -- slow requests --------------------------------------------------------------


async def ask(route, threshold: float, path="/instances", **query) -> list[dict]:
    """What a client gets from `route` with the timer around it."""
    async def app(_scope, _receive, send):
        await route()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = []

    async def send(message):
        sent.append(message)

    await RequestTimer(app, threshold)(
        {"type": "http", "method": "GET", "path": path,
         "query_string": urlencode(query).encode()}, None, send)
    return sent


async def test_a_slow_request_is_logged_with_its_path(caplog):
    async def slow():
        await asyncio.sleep(0.05)

    with caplog.at_level(logging.WARNING):
        sent = await ask(slow, 0.01)

    assert sent[1]["body"] == b"ok", "the response must pass through untouched"
    [line] = [r.message for r in caplog.records if "slow_request" in r.message]
    assert "GET /instances took 0." in line


async def test_a_fast_request_says_nothing(caplog):
    """Silence is the OTHER half of the answer: no slow_request line during
    a freeze means the backend was fine and the browser stalled."""
    async def fast():
        pass

    with caplog.at_level(logging.WARNING):
        await ask(fast, 5.0)

    assert [r for r in caplog.records if "slow_request" in r.message] == []


async def test_a_wait_the_caller_asked_for_is_not_slowness(caplog):
    """A long poll that is held as long as it was asked to be was on time.
    173 of the 522 slow_request lines of a real log were launches being
    waited for, and following a harness session would add one a minute."""
    async def held():
        await asyncio.sleep(0.05)

    def lines():
        return [r.message for r in caplog.records if "slow_request" in r.message]

    with caplog.at_level(logging.WARNING):
        for query in ({"wait_seconds": "45"}, {"timeout": "45.0"}):
            await ask(held, 0.01, "/launches/x/wait", **query)
        assert lines() == []
        # Held for longer than was asked, or for no reason, is still told.
        for query in ({"wait_seconds": "0.01"}, {"wait_seconds": "nonsense"}, {}):
            await ask(held, 0.01, "/launches/x/wait", **query)
        assert len(lines()) == 3


async def test_an_upload_and_a_command_take_their_own_time(caplog):
    """Phase 577: 311 of 630 such lines in a real log were files being sent
    and commands that ran."""
    chunks = [{"type": "http.request", "body": b"x", "more_body": True}] * 3 + [
        {"type": "http.request", "body": b"x", "more_body": False}]

    async def request(work_after: float, scope_extra: dict):
        left = list(chunks)

        async def receive():
            await asyncio.sleep(0.03)
            return left.pop(0)

        async def app(scope, receive, send):
            while (await receive())["more_body"]:
                pass
            scope.update(scope_extra)
            await asyncio.sleep(work_after)
            await send({"type": "http.response.start", "status": 200, "headers": []})

        async def send(_message):
            pass
        await RequestTimer(app, 0.08)(
            {"type": "http", "method": "PUT", "path": "/x", "query_string": b""}, receive, send)

    def lines():
        return [r.message for r in caplog.records if "slow_request" in r.message]
    with caplog.at_level(logging.WARNING):
        await request(0, {})                        # 0.12 s on the line
        await request(0.1, {ASKED_TO_WAIT: 5})      # a command with a limit of 5 s
        assert lines() == []
        await request(0.1, {})                      # all is here, and it takes its time
        assert len(lines()) == 1


async def test_a_failing_request_still_raises_its_own_error(caplog):
    """Timing must never swallow or replace the real failure."""
    async def boom():
        raise ValueError("the actual bug")

    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match="the actual bug"):
            await ask(boom, 0.0)


# -- the event-loop heartbeat ---------------------------------------------------


async def test_a_blocked_loop_is_reported(caplog):
    """THE assertion. A fake clock reproduces the condition exactly: sleep
    was asked for 1s and 9s of wall time passed, so the loop had no chance
    to run for 8 of them."""
    ticks = iter([100.0, 109.0])

    async def instant(_seconds):
        return None

    with caplog.at_level(logging.WARNING):
        await loop_lag_monitor(threshold_seconds=1.0, interval_seconds=1.0,
                               clock=lambda: next(ticks), sleep=instant,
                               iterations=1)

    blocked = [r for r in caplog.records if "event_loop_blocked" in r.message]
    assert len(blocked) == 1
    assert "8.0s" in blocked[0].message


async def test_a_healthy_loop_stays_quiet(caplog):
    ticks = iter([100.0, 101.01])

    async def instant(_seconds):
        return None

    with caplog.at_level(logging.WARNING):
        await loop_lag_monitor(threshold_seconds=1.0, interval_seconds=1.0,
                               clock=lambda: next(ticks), sleep=instant,
                               iterations=1)

    assert [r for r in caplog.records if "event_loop_blocked" in r.message] == []


async def test_the_log_says_once_a_minute_that_the_app_is_there(tmp_path):
    """The time of the last line is all that is known about when a backend
    that is gone was last there."""
    from app.liveness import last_log_timestamp
    path = setup_file_logging(tmp_path)

    async def instant(_seconds):
        return None
    await loop_lag_monitor(interval_seconds=1.0, clock=lambda: 0.0, sleep=instant,
                           iterations=59)
    assert last_log_timestamp(path.parent) is None
    await loop_lag_monitor(interval_seconds=1.0, clock=lambda: 0.0, sleep=instant,
                           iterations=180)
    assert path.read_text().count("manifold.diagnostics: alive\n") == 3
    assert last_log_timestamp(path.parent) is not None


async def test_the_monitor_really_catches_a_real_blocking_call(caplog):
    """No fake clock: a genuine synchronous sleep inside the loop, caught by
    the real timer. This is the exact shape of the bug it exists to find -
    one blocking call, every request stalled."""
    async def blocking_sleep(seconds):
        await asyncio.sleep(seconds)
        time.sleep(0.15)          # synchronous: nothing else can run

    with caplog.at_level(logging.WARNING):
        await loop_lag_monitor(threshold_seconds=0.05, interval_seconds=0.01,
                               sleep=blocking_sleep, iterations=1)

    assert any("event_loop_blocked" in r.message for r in caplog.records)


async def stood_still(caplog, block, loop_seconds: float = 0.05) -> str:
    """What the log says when `block` runs on the loop beside the heartbeat."""
    with caplog.at_level(logging.WARNING, logger="manifold.diagnostics"):
        heart = asyncio.create_task(loop_lag_monitor(interval_seconds=loop_seconds))
        await asyncio.sleep(loop_seconds * 3)
        await asyncio.create_task(block())
        async with asyncio.timeout(PATIENCE_SECONDS):
            while not caplog.records:
                await asyncio.sleep(0.01)
        heart.cancel()
    [record] = caplog.records
    return record.getMessage()


async def test_it_says_which_line_held_the_loop(caplog):
    """In December the app stood still 16 times in ten days, once for eight
    seconds, and the log said nothing but that."""
    code = "def slow_step(wait):\n    wait()\n\nasync def route(wait):\n    slow_step(wait)\n"
    ours: dict = {}
    exec(compile(code, os.path.join(OWN_CODE, "a_route.py"), "exec"), ours)

    def a_library_waits(secret="not-for-the-log"):
        time.sleep(1.6)
    said = await stood_still(caplog, lambda: ours["route"](a_library_waits))
    assert re.search(r"window\. seen at tests/test_diagnostics\.py:\d+ a_library_waits < "
                     r"app/a_route\.py:2 slow_step < app/a_route\.py:5 route\. "
                     r"processor time used: \d\.\ds$", said), said
    assert "not-for-the-log" not in said


async def test_it_says_when_the_loop_was_busy_working(caplog):
    async def busy():
        until = time.monotonic() + 1.5
        while time.monotonic() < until:
            pass
    said = await stood_still(caplog, busy)
    used = float(re.search(r"processor time used: ([\d.]+)s", said)[1])
    assert " busy" in said and used >= 0.5


@pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="no SIGSTOP here")
@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
def test_it_says_when_the_computer_stopped_the_whole_app(loop):
    """No line of ours is to blame for that, and none may be named."""
    pytest.importorskip(loop)
    child = subprocess.Popen([sys.executable, "-u", "-c", (
        "import asyncio, logging, sys\n"
        f"import {loop} as kind\n"
        "from app.diagnostics import loop_lag_monitor\n"
        "logging.basicConfig(level=logging.WARNING, stream=sys.stdout)\n"
        "async def main():\n"
        "    beat = asyncio.create_task(loop_lag_monitor(interval_seconds=0.2))\n"
        "    await asyncio.sleep(0.5)\n"
        "    print('ready')\n"
        "    await beat\n"
        "loop = kind.new_event_loop()\n"
        "loop.run_until_complete(main())\n")], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline() == "ready\n"
        child.send_signal(signal.SIGSTOP)
        time.sleep(2.2)
        child.send_signal(signal.SIGCONT)
        said = child.stdout.readline()
    finally:
        child.kill()
        child.communicate()
    assert "event_loop_blocked" in said and "The whole app stood still for" in said, said
    assert "seen at" not in said, said


@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
def test_a_loop_that_waits_is_not_taken_for_code_that_runs(loop):
    """The heartbeat is late and nothing holds the loop: the lines that wait
    for work, and those that started the loop, are not what went wrong."""
    async def nobody_beats():
        watch = LoopWatch(0.01)
        try:
            await asyncio.sleep(0.9)
            return watch.beat()
        finally:
            watch.stop()
    kind = pytest.importorskip(loop).new_event_loop()
    try:
        said = kind.run_until_complete(nobody_beats())
    finally:
        kind.close()
    assert said.startswith("no code was running, the loop was waiting to be woken. "), said


async def test_what_was_seen_belongs_to_one_standstill(caplog):
    """One too short to be told is not blamed for the next."""
    async def short():
        time.sleep(0.8)

    async def long():
        time.sleep(1.4)
    with caplog.at_level(logging.WARNING, logger="manifold.diagnostics"):
        heart = asyncio.create_task(loop_lag_monitor(interval_seconds=0.05))
        for block in (short, long):
            await asyncio.sleep(0.2)
            await asyncio.create_task(block())
        await asyncio.sleep(0.2)
        heart.cancel()
    said = caplog.records[-1].getMessage()
    assert " long" in said and " short" not in said


async def test_the_watching_thread_ends_with_the_heartbeat():
    def watching():
        return [t for t in threading.enumerate() if t.name == "loop-watch"]
    before = set(watching())
    heart = asyncio.create_task(loop_lag_monitor(interval_seconds=0.05))
    await asyncio.sleep(0.1)
    [mine] = set(watching()) - before
    assert mine.daemon                          # it never holds up a quit
    heart.cancel()
    async with asyncio.timeout(PATIENCE_SECONDS):
        while mine.is_alive():
            await asyncio.sleep(0.01)


def test_diagnostics_settings_have_usable_defaults():
    """Off by default would recreate the exact situation this fixes."""
    from app.config import DiagnosticsSettings
    d = DiagnosticsSettings()
    assert d.log_to_file is True
    # Must fire well before the dashboard's own 30s client timeout, or it
    # cannot explain the message the user actually sees.
    assert 0 < d.slow_request_seconds < 30
    assert d.loop_lag_seconds > 0
