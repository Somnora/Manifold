"""Phases 258 and 259: this computer slept, or Manifold was closed, while a
machine ran.

Nobody ends an idle machine meanwhile, and right after it the sweep has no
reading from its window: a machine that worked since the evening looked idle.
And every time limit of a launch was over at once: a healthy one had failed.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import awake
from app.awake import Awake
from app.config import LaunchPolicy
from app.connections import ConnectionState, NoConnection
from app.dispatcher import NOT_LISTED_SECONDS
from app.lambda_api import MockLambdaClient
from app.orchestrator import Orchestrator
from tests.conftest import make_settings, mock_connect_fn
from tests.test_idle_gpu_busy import sample
from tests.test_idle_matrix import Harness
from tests.test_provisioning_gate import Box, open_gate

NIGHT = 8 * 3600.0


@pytest.fixture
def box(tmp_path, db):
    """One idle-looking machine, and a wall clock that the test moves."""
    harness = Harness(tmp_path, db)
    launch_id = harness.add_instance("i-1")      # idle for longer than allowed
    wall = SimpleNamespace(now=1_000_000.0)
    d = harness.dispatcher
    d.awake.__init__(lambda: wall.now)
    told = []
    d.notifier = SimpleNamespace(
        notify=lambda kind, title, body="", ref=None: told.append((kind, title, body)))

    def passes(seconds, *, asleep=False):
        """Time goes by; awake, it is looked at every five seconds."""
        if asleep:
            wall.now += seconds
            return
        for _ in range(int(seconds // 5)):
            wall.now += 5
            d._tell_what_nobody_watched()

    return SimpleNamespace(harness=harness, d=d, told=told, passes=passes,
                           launch_id=launch_id, db=db)


async def test_a_machine_is_not_ended_for_what_nobody_saw(box):
    """At 100% when the computer went to sleep; the first look after it."""
    sample(box.harness, "i-1", 100, seconds_ago=NIGHT)
    box.passes(NIGHT, asleep=True)
    await box.d._check_idle()
    assert box.harness.terminated == []
    seen = box.d.activity_status("i-1")
    assert (seen["state"], seen["busy"]) == ("unknown", None)
    assert "watches again since 0s" in seen["reason"]
    # It still works: the readings since then say so.
    box.passes(awake.WATCH_FIRST_SECONDS)
    sample(box.harness, "i-1", 100)
    await box.d._check_idle()
    assert box.harness.terminated == []
    assert box.d.activity_status("i-1")["state"] == "gpu_busy"


async def test_an_idle_machine_is_ended_soon_after_a_sleep(box):
    """Five minutes, not another whole window, and a short waking in the night
    does not count for the next one."""
    box.passes(NIGHT, asleep=True)
    box.passes(200)
    box.passes(3600, asleep=True)
    box.passes(200)
    await box.d._check_idle()
    assert box.harness.terminated == []
    box.passes(105)                              # seen at the first look
    sample(box.harness, "i-1", 0)
    await box.d._check_idle()
    assert [i for i, _ in box.harness.terminated] == ["i-1"]


async def test_a_short_window_is_not_made_longer(box, monkeypatch):
    monkeypatch.setattr(box.d, "_effective_timeout", lambda iid: 120.0)
    box.passes(NIGHT, asleep=True)
    box.passes(125)
    await box.d._check_idle()
    assert [i for i, _ in box.harness.terminated] == ["i-1"]


async def test_no_sleep_changes_nothing(box):
    box.passes(50, asleep=True)                  # late, and no sleep
    await box.d._check_idle()
    assert [i for i, _ in box.harness.terminated] == ["i-1"]


async def test_a_clock_that_is_set_back_does_not_stop_the_sweep(box):
    box.passes(NIGHT, asleep=True)
    box.passes(305)
    box.passes(-3600, asleep=True)
    await box.d._check_idle()
    assert [i for i, _ in box.harness.terminated] == ["i-1"]


def launched(box, hours_ago, **fields):
    at = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    box.db.update_launch(box.launch_id, launched_at=at.isoformat(), **fields)


def test_what_the_night_cost_is_told_once(box):
    launched(box, 10)
    box.passes(4 * 3600, asleep=True)
    box.passes(20)                               # a closed laptop wakes shortly
    box.passes(4 * 3600, asleep=True)
    box.passes(50)
    assert box.told == []
    box.passes(600)
    [(kind, title, body)] = box.told
    assert (kind, title) == ("ran_unwatched", "Manifold saw nothing for 8 h 0 min")
    assert "gpu_1x_a10 kept running, about $10.32." in body, body       # 8 h at $1.29
    assert [e["action"] for e in box.db.list_audit(limit=5)].count("nobody_watched") == 1


@pytest.mark.parametrize("why", ["no machine", "a short sleep", "launched since"])
def test_nothing_is_told_when_there_is_nothing_to_tell(box, why):
    launched(box, 1 if why == "launched since" else 10,
             **({"status": "terminated"} if why == "no machine" else {}))
    box.passes(300 if why == "a short sleep" else NIGHT, asleep=True)
    box.passes(600)
    assert box.told == []


def test_a_price_that_is_not_known_is_not_made_up(box):
    launched(box, 10, hourly_rate_cents=None)
    box.passes(NIGHT, asleep=True)
    box.passes(65)
    assert "gpu_1x_a10 kept running. Idle" in box.told[0][2]


async def test_the_look_runs_with_the_others(box, monkeypatch):
    monkeypatch.setattr(awake, "LOOK_SECONDS", 0.01)
    import asyncio
    seen = asyncio.Event()
    monkeypatch.setattr(box.d, "_tell_what_nobody_watched", seen.set)
    box.d.start()
    try:
        await asyncio.wait_for(seen.wait(), 5)
    finally:
        await box.d.stop()


# -- a launch, and this computer slept or Manifold was closed (Phase 259) ---------


def test_a_limit_counts_when_somebody_watched():
    now = SimpleNamespace(t=1000.0)
    seen = Awake(lambda: now.t)
    assert seen.long_enough(1200)                # no sleep and no start known of
    seen.begin()
    assert not seen.long_enough(1200) and not seen.long_enough(30)
    now.t += 30
    assert seen.long_enough(30) and not seen.long_enough(1200)
    for _ in range(6):
        now.t += 50
        seen.seconds()
    assert seen.long_enough(1200)                # 330 s
    now.t += NIGHT
    assert not seen.long_enough(1200) and seen.untold == NIGHT


@pytest.mark.parametrize("what", ["asleep", "closed"])
async def test_a_launch_is_not_failed_by_a_night(tmp_path, db, what):
    """SSH answered, the machine was still installing Docker, and the lid was
    closed. In the morning it is ready, and its connection comes up again."""
    box = Box(init_done=False)
    gate = await open_gate(tmp_path, db, box)
    try:
        await gate.sweep()
        long_ago = (datetime.now(timezone.utc) - timedelta(hours=8)).isoformat()
        db.update_launch(gate.launch_id, connected_at=long_ago)
        now = SimpleNamespace(t=1000.0)
        gate.orch.awake.__init__(lambda: now.t)
        if what == "asleep":
            now.t += NIGHT
        else:
            gate.orch.awake.begin()              # as main.py does at a start
        gate.conn.state = ConnectionState.RECONNECTING
        await gate.sweep()
        assert gate.launch()["status"] == "booting", gate.launch()["error"]
        gate.conn.state = ConnectionState.CONNECTED
        await gate.sweep()                       # it answers: "not yet"
        assert gate.launch()["status"] == "booting"
        box.init_done = True
        await gate.sweep()
        assert gate.launch()["status"] == "active"
    finally:
        await gate.orch.shutdown()


async def test_a_launch_that_stays_away_still_fails(tmp_path, db):
    gate = await open_gate(tmp_path, db, Box(init_done=False))
    try:
        now = SimpleNamespace(t=1000.0)
        gate.orch.awake.__init__(lambda: now.t)
        db.update_launch(gate.launch_id, connected_at="2020-01-01T00:00:00+00:00")
        now.t += NIGHT
        gate.conn.state = ConnectionState.RECONNECTING
        await gate.sweep()
        for _ in range(6):
            now.t += 50
            await gate.sweep()
        assert gate.launch()["status"] == "failed"
        assert len(gate.audits("provisioning_timeout")) == 1
    finally:
        await gate.orch.shutdown()


async def test_a_boot_is_not_given_up_at_the_first_look(tmp_path, db, monkeypatch):
    """The clock on Windows goes on in a sleep, so the boot limit is over after
    one, and the first question to the cloud finds no network yet."""
    cloud = MockLambdaClient()
    orch = Orchestrator(make_settings(tmp_path, launch=LaunchPolicy(
        boot_timeout_seconds=0, boot_poll_seconds=0.01)), cloud, db,
        connect_fn=mock_connect_fn)
    real, asked = cloud.get_instance, []

    async def get_instance(instance_id):
        asked.append(instance_id)
        if len(asked) < 4:
            raise ConnectionError("no network yet")
        return await real(instance_id)

    monkeypatch.setattr(cloud, "get_instance", get_instance)
    monkeypatch.setattr(orch.awake, "long_enough", lambda limit: False)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")
    settled = await orch.wait_for_launch(launch["id"], timeout=5.0)
    assert len(asked) >= 4 and settled["status"] == "active", settled["error"]
    await orch.shutdown()


@pytest.mark.parametrize("woke", [True, False])
async def test_a_machine_is_not_gone_after_one_look(box, woke):
    """Not listed once in the evening and once in the morning is two looks and
    not five minutes, whatever a clock says that went on."""
    orch, d = box.harness.orch, box.d
    if woke:
        box.passes(NIGHT, asleep=True)
    orch._not_listed_since["i-1"] = float("-inf")
    assert orch._missing_for_long("i-1") is (not woke)
    d._machine_of_a_job = lambda launch, iid: "not listed"
    why = d._gone_for_good("i-1", {"i-1": d._clock() - 2 * NOT_LISTED_SECONDS})
    assert (why is None) is woke


def test_the_app_begins_to_watch_when_it_starts(client):
    assert client.app.state.orchestrator.awake.seconds() < 60


# -- Manifold is closed while a machine runs (Phase 260) ----------------------------


def test_closing_says_which_machines_run_on(box, caplog):
    box.d.say_what_runs_on(ping=True)
    assert box.told == []                        # no launch, nothing runs
    launched(box, 2)
    box.d.say_what_runs_on(ping=True)
    [(kind, title, body)] = box.told
    assert (kind, title) == ("ran_unwatched", "gpu_1x_a10 keeps running")
    assert "It costs $1.29 an hour. Until you open it again, nothing ends it" in body
    box.told.clear()
    box.harness.add_instance("i-outside", launch=False)
    box.d.say_what_runs_on(ping=False)           # uvicorn --reload: only the log
    assert box.told == [] and "2 machines keep running" in caplog.text
    assert "cost" not in caplog.records[-1].getMessage()     # one price is not known
    box.d.db = None                              # whatever happens, the stop goes on
    box.d.say_what_runs_on(ping=True)


@pytest.mark.parametrize("status", ["failed", "active"])
def test_a_machine_without_a_connection_costs_as_much(box, status):
    """Its cloud calls it unhealthy, so Manifold never connected to it, or not
    again after a restart (Phase 272). The first was left out of both messages.
    The second kept the one about the night from being said at all."""
    launched(box, 10)
    orch = box.harness.orch
    del orch.connections["i-1"]
    box.db.update_launch(box.launch_id, status=status)
    orch._unlinked["i-1"] = NoConnection("its cloud calls it unhealthy")
    box.d.say_what_runs_on(ping=True)
    assert box.told.pop()[1] == "gpu_1x_a10 keeps running"
    box.passes(NIGHT, asleep=True)
    box.passes(100)
    [(_, title, body)] = box.told
    assert title == "Manifold saw nothing for 8 h 0 min" and "$10.32" in body


def test_what_it_cost_is_told_at_the_next_start(box):
    launched(box, 10)
    stopped = datetime.fromtimestamp(box.d.awake.wall(), timezone.utc) - timedelta(hours=8)
    box.d.awake.begin(stopped.isoformat())
    box.passes(50)
    assert box.told == []
    box.passes(20)
    [(_, title, body)] = box.told
    assert title == "Manifold saw nothing for 8 h 0 min"
    assert body.startswith("It was closed, or this computer was asleep.") and "$10.32" in body


def test_nothing_is_said_of_a_machine_that_may_be_gone(box):
    """Ended on its cloud's own page meanwhile: the row does not know yet."""
    launched(box, 10)
    there = box.harness.orch.connections.pop("i-1")
    box.passes(NIGHT, asleep=True)
    box.passes(900)
    assert box.told == [] and box.d.awake.untold == NIGHT + 5
    box.harness.orch.connections["i-1"] = there              # it is there after all
    box.db.create_launch(requested_type="gpu_1x_h100", region="us-east-1", filesystem="f",
                         connection_mode="direct-ssh", hourly_rate_cents=249)
    box.passes(5)
    assert "gpu_1x_a10 kept running, about $10.32." in box.told[0][2]
    box.told.clear()
    box.harness.orch.connections.clear()
    launched(box, 10, status="terminated")                   # and this time not
    box.passes(NIGHT, asleep=True)
    box.passes(900)
    assert box.told == [] and box.d.awake.untold == 0


def test_when_somebody_last_watched(db):
    assert db.last_watched_at() is None
    def reading(at):
        db.record_telemetry_sample("i-1", gpu_name="A10", vram_used_mib=1, vram_total_mib=2,
                                   util_pct=0, util_pct_mean=0.0, gpu_count=1, at=at)
    reading("2026-12-26T10:00:00+00:00")         # it was killed: no recorded stop
    assert db.last_watched_at() == "2026-12-26T10:00:00+00:00"
    db._execute("INSERT INTO audit_log (at, actor, action) VALUES "
                "('2026-12-26T11:00:00+00:00', 'backend', 'backend_stopped')")
    assert db.last_watched_at() == "2026-12-26T11:00:00+00:00"
    reading("2026-12-26T12:00:00+00:00")
    assert db.last_watched_at() == "2026-12-26T12:00:00+00:00"
    seen = Awake(lambda: datetime(2026, 12, 26, 13, tzinfo=timezone.utc).timestamp())
    seen.begin(db.last_watched_at())
    assert seen.untold == 3600
    seen.begin(None)                             # the first run ever
    assert Awake().untold == 0
