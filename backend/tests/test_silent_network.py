"""Phase 291: a network that goes silent is a lost connection like any other.

Seen on 2026-12-27 with a real machine whose packets were dropped: after some
35 seconds the Mac gave up with `TimeoutError`, which is no ConnectionError.
The job was recorded as failed ("internal dispatch error: Operation timed
out") and ran on, billed and unwatched. The connection here is a real one, to
the stand-in for a GPU box, and ends with the error that the system gave."""

import asyncio
import errno
import os

import pytest

from app.connections import CommandTimeout
from tests.harness_support import PATIENCE_SECONDS
from tests.test_job_log_after_break import rig, until   # noqa: F401 - a fixture

SILENT = [errno.ETIMEDOUT, errno.ENETDOWN, errno.ENETUNREACH, errno.EHOSTUNREACH]


def goes_silent(conn, code: int) -> None:
    """As asyncio does it when the system refuses to read or write."""
    conn.ssh_connection()._transport._force_close(OSError(code, os.strerror(code)))


@pytest.mark.parametrize("code", SILENT)
async def test_a_job_runs_on_while_its_network_is_gone(rig, code):  # noqa: F811
    rig.box.pull()
    d = await rig.backend()
    run = asyncio.create_task(d._run_task_guarded(rig.task(), "i-1", rig.conn))
    rig.box.say("one\n")
    await until(lambda: rig.printed() == ["one"])
    goes_silent(rig.conn, code)
    rig.box.say("two, while nobody was there\n")
    await until(lambda: len(rig.printed()) == 2 or run.done())
    assert rig.task()["status"] == "running", rig.task()["error"]
    rig.box.end(0)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert rig.task()["status"] == "succeeded"


@pytest.mark.parametrize("code", SILENT)
async def test_a_command_says_that_the_connection_was_lost(rig, code):  # noqa: F811
    """`TimeoutError` is also what a command raises that took too long."""
    await rig.backend()
    asked = asyncio.create_task(rig.conn.run("sleep 60"))
    await until(lambda: rig.box.commands)
    goes_silent(rig.conn, code)
    with pytest.raises(ConnectionError) as said:
        await asked
    assert not isinstance(said.value, CommandTimeout)


async def test_a_fault_of_ours_does_not_end_the_job(rig, monkeypatch):  # noqa: F811
    """An auto-managed machine was even terminated under the running job."""
    rig.box.pull()
    d = await rig.backend()
    stream = d._stream_run

    async def breaks(*args):
        running = asyncio.create_task(stream(*args))
        await until(lambda: rig.printed() == ["one"])
        running.cancel()
        raise RuntimeError("a fault")
    monkeypatch.setattr(d, "_stream_run", breaks)
    run = asyncio.create_task(d._run_task_guarded(rig.task(), "i-1", rig.conn))
    rig.box.say("one\n")
    await until(lambda: any("internal dispatch error: a fault; reattached" in x
                            for x in rig.log()) or run.done())
    rig.box.say("two\n")
    rig.box.end(3)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert rig.printed() == ["one", "two"]
    assert (rig.task()["status"], rig.task()["exit_code"]) == ("failed", 3)


async def test_a_job_that_nobody_can_ask_for_ends(rig, monkeypatch):    # noqa: F811
    d = await rig.backend()

    async def breaks(*_args, **_kwargs):
        raise RuntimeError("a fault")
    monkeypatch.setattr(d, "_stream_run", breaks)
    monkeypatch.setattr(d, "_settle_from_box", breaks)
    await d._run_task_guarded(rig.task(), "i-1", rig.conn)
    assert rig.task()["error"] == "internal dispatch error: a fault"
