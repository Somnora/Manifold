"""Phase 263: a machine that bills and does not answer rings the bell.

Nothing ends such a machine, because its files could not be saved. That is
right, and nobody was told: it billed until somebody happened to look.
"""

import asyncio
from types import SimpleNamespace

import pytest

from app.config import SSHSettings
from app.connections import ConnectionState, ManagedConnection
from tests.test_idle_matrix import Harness


@pytest.fixture
def rig(tmp_path, db):
    harness = Harness(tmp_path, db)
    clock = SimpleNamespace(now=10_000.0)
    told = []
    d = harness.dispatcher
    d._clock = lambda: clock.now
    d.awake = SimpleNamespace(long_enough=lambda limit: clock.awake, seconds=lambda: 9e9)
    clock.awake = True
    d.notifier = SimpleNamespace(
        notify=lambda kind, title, body="", ref=None: told.append((kind, title, body)))

    def add(instance_id="i-1", **how):
        launch_id = harness.add_instance(instance_id, **how)
        harness.orch.connections[instance_id].last_error = "no answer"
        harness.orch._live_ids = {*(harness.orch._live_ids or ()), instance_id}
        return launch_id

    def link(up, instance_id="i-1"):
        harness.orch.connections[instance_id].state = (
            ConnectionState.CONNECTED if up else ConnectionState.RECONNECTING)

    async def minutes(n):
        for _ in range(n):
            clock.now += 60
            d.touch_activity("i-1")         # the idle timeout is not the subject
            await d._check_idle()

    return SimpleNamespace(harness=harness, d=d, add=add, link=link, db=db, told=told,
                           minutes=minutes, clock=clock, orch=harness.orch)


async def test_it_is_said_once_with_what_it_costs(rig):
    rig.add()
    await rig.minutes(3)
    rig.link(False)
    await rig.minutes(10)
    assert rig.told == []
    await rig.minutes(30)
    [(kind, title, body)] = rig.told
    assert (kind, title) == ("instance_unreachable", "gpu_1x_a10 cannot be reached")
    assert "costs $1.29 an hour" in body
    assert "for 10 minutes (no answer)" in body
    assert rig.harness.terminated == []
    [row] = [e for e in rig.db.list_audit() if e["action"] == "instance_unreachable"]
    assert "no SSH connection for 10 min" in row["detail"]


async def test_a_short_break_says_nothing(rig):
    rig.add()
    for _ in range(5):
        rig.link(False)
        await rig.minutes(9)
        rig.link(True)
        await rig.minutes(1)
    assert rig.told == []


async def test_one_that_comes_and_goes_rings_four_times_a_day(rig):
    rig.add()
    for _ in range(24 * 60 // 20):
        rig.link(False)
        await rig.minutes(15)
        rig.link(True)
        await rig.minutes(5)
    assert len(rig.told) == 4


async def test_after_a_restart_it_has_ten_minutes_and_is_said_again(rig):
    rig.add()
    rig.link(False)
    await rig.minutes(15)
    assert len(rig.told) == 1 and "try Restart on its card" in rig.told[0][2]
    rig.orch.restarted.add("i-1")
    await rig.minutes(10)
    assert len(rig.told) == 1
    await rig.minutes(1)
    assert len(rig.told) == 2


async def test_not_when_this_computer_has_no_network(rig):
    """The clouds do not answer either, so nobody says that it runs."""
    rig.add()
    rig.link(False)
    rig.orch._live_ids = set()
    await rig.minutes(60)
    assert rig.told == []
    rig.orch._live_ids = {"i-1"}
    await rig.minutes(1)
    assert len(rig.told) == 1


async def test_not_right_after_a_sleep(rig):
    rig.add()
    rig.link(False)
    rig.clock.awake = False
    await rig.minutes(60)
    assert rig.told == []


async def test_a_boot_has_limits_of_its_own(rig):
    launch_id = rig.add(connected=False)
    rig.db.update_launch(launch_id, status="booting")
    await rig.minutes(60)
    assert rig.told == []
    # Ten minutes from when it was ready, not from its start.
    rig.db.update_launch(launch_id, status="active")
    await rig.minutes(10)
    assert rig.told == []
    await rig.minutes(1)
    assert len(rig.told) == 1


async def test_somebody_elses_machine_only_if_it_answered_before(rig):
    """Started outside Manifold, it may have another SSH key for good."""
    rig.add(launch=False, connected=False)
    await rig.minutes(60)
    assert rig.told == []
    rig.link(True)
    await rig.minutes(1)
    rig.link(False)
    await rig.minutes(11)
    [(_, title, body)] = rig.told
    assert title == "i-1 cannot be reached"
    assert body.startswith("It runs, but Manifold")


async def test_an_ended_machine_is_forgotten(rig):
    """Google gives a name again."""
    rig.add()
    rig.link(False)
    await rig.minutes(11)
    del rig.orch.connections["i-1"]
    await rig.minutes(1)
    rig.add()
    rig.link(False)
    await rig.minutes(11)
    assert len(rig.told) == 2


@pytest.mark.parametrize("error, says", [
    (TimeoutError(), "no answer"),
    (ConnectionResetError(), "ConnectionResetError"),
    (OSError("Connection refused"), "Connection refused"),
])
async def test_why_is_never_empty(error, says):
    """A timeout has no text, so the card showed no reason at all."""
    tried = asyncio.Event()

    async def connect():
        raise error

    async def sleep(_):
        tried.set()
        await asyncio.Event().wait()
    conn = ManagedConnection("192.0.2.1", SSHSettings(), connect_fn=connect, sleep=sleep)
    conn.start()
    try:
        await asyncio.wait_for(tried.wait(), 10)
        assert conn.last_error == says
    finally:
        await conn.close()
