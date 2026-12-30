"""Phase 263: a machine that bills and does not answer rings the bell.

Nothing ends such a machine, because its files could not be saved. That is
right, and nobody was told: it billed until somebody happened to look. One that
has never answered has no files, so the idle timeout ends it (Phase 270).
"""

import asyncio
from types import SimpleNamespace

import pytest

from app.config import LaunchPolicy, SSHSettings
from app.connections import ConnectionState, ManagedConnection
from app.dispatcher import Dispatcher
from app.lambda_api import MockLambdaClient
from app.orchestrator import OBSERVED_STOP_STATUSES, Orchestrator
from app.task_queue import SQLiteTaskQueue
from tests.conftest import make_settings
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


# == it has never answered at all (Phase 270) =====================================


def never(rig, instance_id="i-1", **fields):
    """As a boot leaves it whose machine never took an SSH connection: closed
    as failed, and set back to active because its cloud lists it."""
    launch = rig.add(instance_id, connected=False)
    rig.db.update_launch(launch, ssh_unanswered_at="2026-12-27T01:00:00+00:00", **fields)
    return launch


async def test_the_idle_timeout_ends_one_that_never_answered(rig):
    """Every job and file comes over that connection, so there is nothing to
    save. It billed until somebody came."""
    never(rig, idle_timeout_seconds=1800)
    await rig.minutes(11)
    [(kind, title, body)] = rig.told
    assert (kind, title) == ("instance_unreachable", "gpu_1x_a10 has never answered")
    assert "costs $1.29 an hour" in body and "ends it in 20 minutes unless it answers" in body
    assert rig.d.activity_status("i-1") == {
        "state": "never_answered", "busy": None, "age_seconds": 0.0,
        "reason": "it has never answered over SSH, so nothing was put on it; the idle "
                  "timeout ends it in 20 min unless it answers"}
    silent = rig.d.never_answered_for("i-1", rig.db.find_launch_by_instance("i-1"))
    assert rig.d.idle_status("i-1", silent) == {
        "idle_seconds": 600, "timeout_seconds": 1800, "keep_alive": False}
    await rig.minutes(19)
    assert rig.harness.terminated == []
    await rig.minutes(1)
    [(ended, how)] = rig.harness.terminated
    assert ended == "i-1" and how["force"] is False
    assert "never answered over SSH" in how["reason"] and len(rig.told) == 1


async def test_one_with_a_script_of_its_own_is_left_alone(rig):
    """The script may have written something there, and ran without us."""
    never(rig, idle_timeout_seconds=1800, max_lifetime_seconds=3600,
          launched_at="2026-12-20T01:00:00+00:00")
    rig.db._execute("UPDATE launches SET bootstrap = 'python train.py'")
    await rig.minutes(100)
    assert rig.harness.terminated == []


@pytest.mark.parametrize("fields", [
    {"connected_at": "2026-12-27T01:00:00+00:00"},
    {"keep_alive": 1},
    {"ssh_unanswered_at": None}])               # nobody wrote down that it never did
async def test_every_other_machine_out_of_reach_is_left_alone(rig, fields):
    never(rig, idle_timeout_seconds=1800)
    rig.db.update_launch(rig.db.find_launch_by_instance("i-1")["id"], **fields)
    await rig.minutes(100)
    assert rig.harness.terminated == []
    assert "Manifold ends it" not in rig.told[0][2]


async def test_one_that_answers_after_all_is_an_ordinary_machine(rig):
    launch = never(rig, idle_timeout_seconds=1800)
    await rig.minutes(25)
    rig.link(True)
    rig.db.update_launch(launch, ssh_unanswered_at=None)    # as the connection does
    await rig.minutes(1)
    rig.link(False)
    await rig.minutes(100)
    assert rig.harness.terminated == []


async def test_a_restart_gives_it_the_whole_time_again(rig):
    never(rig, idle_timeout_seconds=1800)
    await rig.minutes(25)
    rig.orch.restarted.add("i-1")
    await rig.minutes(29)
    assert rig.harness.terminated == []
    await rig.minutes(2)
    assert len(rig.harness.terminated) == 1


async def test_it_is_not_ended_while_this_computer_may_be_the_reason(rig):
    never(rig, idle_timeout_seconds=1800)
    await rig.minutes(25)
    rig.orch._live_ids = set()                  # its cloud does not list it now
    await rig.minutes(20)
    assert rig.harness.terminated == []
    rig.orch._live_ids = {"i-1"}
    rig.clock.awake = False                     # and then the computer slept
    await rig.minutes(5)
    assert rig.harness.terminated == []
    rig.clock.awake = True
    await rig.minutes(1)
    assert len(rig.harness.terminated) == 1


@pytest.mark.parametrize("cloud_says, why", [
    ("active", "(connection refused)"),
    # Manifold never connects to these two, and the idle check only went
    # through its connections: no bell, no end, no max lifetime (Phase 271).
    ("unhealthy", "(its cloud calls it unhealthy)"),
    ("booting", "(its cloud calls it booting)")])
async def test_from_the_launch_to_its_end(tmp_path, db, cloud_says, why):
    """Everything between them is real: the boot's own time limit, the sync that
    sets the launch back to active, the idle check and the termination."""
    settings = make_settings(tmp_path, launch=LaunchPolicy(
        boot_timeout_seconds=5 if cloud_says == "active" else 0.05,
        boot_poll_seconds=0.01, provisioning_timeout_seconds=0.05))

    def refused(_host):
        async def dial():
            raise ConnectionError("connection refused")
        return dial

    class Cloud(MockLambdaClient):
        async def get_instance(self, instance_id):
            found = await super().get_instance(instance_id)
            if found and found.status in ("active", "booting"):
                found.status = cloud_says
            return found

    client = Cloud(polls_until_active=0)
    orch = Orchestrator(settings, client, db, connect_fn=refused)
    told = []
    orch.notifier = SimpleNamespace(
        notify=lambda kind, title, body="", ref=None: told.append((kind, body)))
    d = Dispatcher(settings, orch, SQLiteTaskQueue(db), {}, db, client)
    d.notifier = orch.notifier
    d.awake = SimpleNamespace(long_enough=lambda limit: True, seconds=lambda: 9e9)
    clock = SimpleNamespace(now=1000.0)
    d._clock = lambda: clock.now
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")
    assert (await orch.wait_for_launch(launch["id"], timeout=5.0))["status"] == "failed"
    [machine] = client.instances
    await orch.instances_with_state()
    assert db.get_launch(launch["id"])["status"] == (
        "active" if cloud_says == "active" else "failed")
    assert (machine in orch.connections) == (cloud_says == "active")
    for _ in range(int(settings.idle.timeout_seconds // 60)):
        await d._check_idle()
        clock.now += 60
    assert client.instances[machine].status == cloud_says
    [card] = await orch.instances_with_state()
    assert card["connection_state"] != "connected" and card["connection_error"] in why
    await d._check_idle()
    assert client.instances[machine].status in OBSERVED_STOP_STATUSES
    assert db.get_launch(launch["id"])["status"] == "terminated"
    # Not also "was not checked for unsaved files": there were none.
    assert [kind for kind, _ in told] == ["setup_incomplete", "instance_unreachable"]
    assert why in told[1][1]
    assert orch.without_a_connection() == {}
    await orch.shutdown()


async def test_its_max_lifetime_ends_it_too(rig):
    never(rig, keep_alive=1, max_lifetime_seconds=3600,
          launched_at="2026-12-20T01:00:00+00:00")
    await rig.minutes(1)
    assert [ended for ended, _ in rig.harness.terminated] == ["i-1"]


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
    assert title == "instance i-1 cannot be reached"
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


def test_only_one_that_never_answered_has_a_countdown_without_a_connection(client):
    from tests.test_safety_hook import launch_and_wait, wait_connected
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    app = client.app
    app.state.orchestrator.connections[iid].state = ConnectionState.RECONNECTING

    def idle():
        [machine] = client.get("/instances").json()["instances"]
        assert machine["connection_state"] == "reconnecting"
        return machine["idle"]

    assert idle() is None
    app.state.dispatcher._out_of_reach[iid] = app.state.dispatcher._clock() - 300
    app.state.orchestrator.db._execute(
        "UPDATE launches SET connected_at = NULL, ssh_unanswered_at = '2026-12-27T01:00:00+00:00'")
    assert 299 <= idle()["idle_seconds"] <= 330 and idle()["keep_alive"] is False
    assert client.post(f"/instances/{iid}/keep-alive", json={"enabled": True}).status_code == 200
    assert idle()["keep_alive"] is True
