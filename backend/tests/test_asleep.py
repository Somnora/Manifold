"""Phase 258: this computer slept while a machine ran.

Nobody ends an idle machine meanwhile, and right after it the sweep has no
reading from its window: a machine that worked since the evening looked idle.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import dispatcher as module
from tests.test_idle_gpu_busy import sample
from tests.test_idle_matrix import TIMEOUT, Harness

NIGHT = 8 * 3600.0


@pytest.fixture
def box(tmp_path, db):
    """One idle-looking machine, and a wall clock that the test moves."""
    harness = Harness(tmp_path, db)
    launch_id = harness.add_instance("i-1")      # idle for longer than allowed
    wall = SimpleNamespace(now=1_000_000.0)
    d = harness.dispatcher
    d._wall = lambda: wall.now
    d._seen_awake_at = wall.now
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
            d._tell_what_a_sleep_cost()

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
    assert "woke up 0s ago" in seen["reason"]
    # It still works: the readings since then say so.
    box.passes(module.WATCH_FIRST_SECONDS)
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
    assert (kind, title) == ("computer_slept", "Manifold saw nothing for 8 h 0 min")
    assert "gpu_1x_a10 kept running, about $10.32." in body       # 8 h at $1.29
    assert [e["action"] for e in box.db.list_audit(limit=5)].count("stood_still") == 1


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
    monkeypatch.setattr(module, "AWAKE_LOOK_SECONDS", 0.01)
    import asyncio
    seen = asyncio.Event()
    monkeypatch.setattr(box.d, "_tell_what_a_sleep_cost", seen.set)
    box.d.start()
    try:
        await asyncio.wait_for(seen.wait(), 5)
    finally:
        await box.d.stop()
