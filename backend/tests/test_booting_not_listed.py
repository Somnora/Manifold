"""A machine that was just made may be missing from its cloud's answers for a
while (Phase 174).

On 2026-12-16 a launch was closed as failed in the second it was made, because
the list did not have the machine yet. The machine booted, ran and billed for 34
minutes before Manifold knew of it again.
"""

import asyncio
import time
from dataclasses import replace

import pytest

from app import orchestrator as orchestrator_module
from app.lambda_api import MockLambdaClient
from app.orchestrator import Orchestrator
from tests.conftest import mock_connect_fn
from tests.test_reconcile import _BlinkingLambda, _live_instance, _orchestrator, _seed

LAUNCH = {"instance_type": "gpu_1x_a10", "region": "us-east-1",
          "filesystem": "manifold-data"}


class Clock:
    """time.monotonic of the orchestrator, moved by hand."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(orchestrator_module, "time", clock)
    return clock


class SlowToList(MockLambdaClient):
    """Says "no such machine" to the first questions about a new one."""

    def __init__(self, lacks: int):
        super().__init__()
        self.lacks, self.asked = lacks, 0

    async def get_instance(self, instance_id):
        self.asked += 1
        if self.asked <= self.lacks:
            return await super().get_instance("no-such-machine")   # Lambda's 404
        return await super().get_instance(instance_id)


async def test_a_new_machine_that_is_not_known_yet_is_waited_for(settings, db, clock):
    cloud = SlowToList(lacks=3)
    orch = Orchestrator(settings, cloud, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(**LAUNCH)
    row = await orch.wait_for_launch(launch["id"])
    assert cloud.asked > 3
    assert (row["status"], row["error"], row["terminated_at"]) == ("active", None, None)
    await orch.shutdown()


async def test_a_list_without_it_does_not_close_the_launch(settings, db, clock):
    cloud = _BlinkingLambda()
    instance_id = await _live_instance(cloud, status="booting")
    lid = _seed(db, instance_id, "booting", launched_at="2026-12-16T22:08:39+00:00")
    orch = _orchestrator(settings, db, cloud)
    cloud.blink = True
    for _ in range(4):
        await orch.instances_with_state()
        clock.now += 60
    assert db.get_launch(lid)["status"] == "booting"
    assert [r["id"] for r in db.tracked_live_launches("lambda")] == [lid]

    # Listed once, the five minutes begin again.
    cloud.blink = False
    await orch.instances_with_state()
    cloud.blink = True
    clock.now += 60
    await orch.instances_with_state()
    clock.now += 299
    await orch.instances_with_state()
    assert db.get_launch(lid)["status"] == "booting"

    clock.now += 2
    await orch.instances_with_state()
    row = db.get_launch(lid)
    assert row["status"] == "failed" and "disappeared" in row["error"]
    await orch.shutdown()


async def test_the_wait_gives_up_after_five_minutes(settings, db, clock):
    cloud = SlowToList(lacks=10 ** 9)
    orch = Orchestrator(settings, cloud, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(**LAUNCH)
    while cloud.asked < 5:
        await asyncio.sleep(0.01)
    assert db.get_launch(launch["id"])["status"] == "booting"
    clock.now += 301
    row = await orch.wait_for_launch(launch["id"])
    assert row["status"] == "failed" and "no longer exists" in row["error"]
    assert orch._not_listed_since == {}
    await orch.shutdown()


async def test_the_wait_ends_when_the_sweep_has_closed_the_launch(settings, db, clock):
    """Both count the same five minutes. The one that comes second must not
    begin them again and write a later end."""
    class Cloud(SlowToList):
        answers = asyncio.Event()

        async def get_instance(self, instance_id):
            try:
                return await super().get_instance(instance_id)
            finally:
                await self.answers.wait()

        async def list_instances(self, **how):
            return []

    cloud = Cloud(lacks=10 ** 9)
    cloud.answers.set()
    orch = Orchestrator(settings, cloud, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(**LAUNCH)
    while not orch._not_listed_since:
        await asyncio.sleep(0.01)
    cloud.answers.clear()
    asked = cloud.asked
    while cloud.asked == asked:         # the wait is in a question now
        await asyncio.sleep(0.01)
    clock.now += 301
    await orch.instances_with_state()
    closed = db.get_launch(launch["id"])
    assert closed["status"] == "failed" and "disappeared" in closed["error"]
    cloud.answers.set()
    await asyncio.wait_for(orch.wait_for_launch(launch["id"]), 5)
    assert db.get_launch(launch["id"]) == closed
    await orch.shutdown()


@pytest.mark.parametrize("afterwards", ["terminated", None])
async def test_a_machine_ended_while_it_boots_is_ended_and_not_failed(
        settings, db, clock, afterwards):
    """The wait went on after somebody ended the machine, and wrote "failed"
    over it, with a later end."""
    class Cloud(MockLambdaClient):
        """Boots without end; says what it says after a termination."""

        async def get_instance(self, instance_id):
            instance = await super().get_instance(instance_id)
            if instance.status != "terminated":
                instance.status = "booting"
            elif not afterwards:
                return await super().get_instance("no-such-machine")
            return instance

    cloud = Cloud()
    orch = Orchestrator(settings, cloud, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(**LAUNCH)
    while not (row := db.get_launch(launch["id"]))["lambda_instance_id"]:
        await asyncio.sleep(0.01)
    await orch.terminate(row["lambda_instance_id"], force=True)
    ended = db.get_launch(launch["id"])
    row = await asyncio.wait_for(orch.wait_for_launch(launch["id"]), 5)
    assert (row["status"], row["error"]) == ("terminated", None)
    assert row["terminated_at"] == ended["terminated_at"]
    await orch.shutdown()


class AnswersLate(MockLambdaClient):
    """Answers a question about a machine after it was ended meanwhile."""

    def __init__(self):
        super().__init__()
        self.asked, self.ended = asyncio.Event(), asyncio.Event()

    async def get_instance(self, instance_id):
        if not self.ended.is_set():
            self.asked.set()
            await self.ended.wait()
        machine = await super().get_instance(instance_id)
        return machine and replace(machine, status="terminating")


async def test_a_machine_that_was_ended_while_booting_did_not_fail(settings, db):
    """Two launches in the owner's list read "failed: instance entered status
    'terminating' while booting". Manifold itself had ended them, as asked."""
    cloud = AnswersLate()
    orch = Orchestrator(settings, cloud, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(**LAUNCH)
    await asyncio.wait_for(cloud.asked.wait(), 5)
    machine = db.get_launch(launch["id"])["lambda_instance_id"]
    await orch.terminate(machine, force=True)
    cloud.ended.set()
    await asyncio.wait_for(orch.wait_for_launch(launch["id"]), 5)
    row = db.get_launch(launch["id"])
    assert (row["status"], row["error"]) == ("terminated", None)
    await orch.shutdown()
