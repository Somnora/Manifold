"""A job is not over because one list lacked its machine (Phase 172).

A cloud's list can miss a machine that runs on. Its launch is closed then and
opened again when the next list has it (Phase 160), but its job stayed failed:
the jobs that waited for it were skipped, and the machine of an auto-managed job
was ended while the job was still running there.
"""

import asyncio

import pytest

from app import dispatcher as dispatcher_module
from app.db import Database
from tests.test_premerge_dispatcher import Rig, no_sleep, templates   # noqa: F401

RUNNING, DONE = (0, "running\n", ""), (0, "0\n", "")


class Lost(Rig):
    """A job runs on i-1, and nobody holds a connection to it. `cloud` says
    whether the cloud lists the machine; the clock is set by hand."""

    def __init__(self, tmp_path, db, templates, *, launched=True):
        super().__init__(tmp_path, db, templates)
        self.now = 1000.0
        self.dispatcher._clock = lambda: self.now
        self.launch_id = self.launch("i-1", filesystem="manifold-data")
        self.machine = self.client.instances["i-1"]
        if not launched:
            db._execute("DELETE FROM launches")
        self.task_id = self.queue.enqueue(template="gpu-smoke", parameters={})
        self.queue.mark_running(self.task_id, "i-1")
        db.set_task_storage_mode(self.task_id, "scratch")

    async def listed(self, yes: bool) -> None:
        if yes:
            self.client.instances["i-1"] = self.machine
        else:
            self.client.instances.pop("i-1", None)
        await self.orch.instances_with_state()
        await self.look()

    async def look(self, *, minutes: float = 0.0) -> None:
        """Time passes, and the job is asked about a few times."""
        self.now += minutes * 60
        for _ in range(20):
            await asyncio.sleep(0)

    @property
    def task(self) -> dict:
        return self.queue.get(self.task_id)

    @property
    def log(self) -> str:
        return "\n".join(r["line"] for r in self.queue.get_logs(self.task_id))


@pytest.fixture
def lost(tmp_path, db, templates, no_sleep):   # noqa: F811
    return Lost(tmp_path, db, templates)


@pytest.fixture
async def waits(lost):
    """The job is being looked after, as after a lost connection."""
    looking = asyncio.create_task(
        lost.dispatcher._readopt(lost.task, reason="connection lost"))
    yield looking
    looking.cancel()
    await asyncio.gather(looking, return_exceptions=True)


async def test_a_job_goes_on_when_its_machine_is_listed_again(lost, waits):
    await lost.listed(False)
    assert lost.db.get_launch(lost.launch_id)["status"] == "terminated"
    await lost.look(minutes=4)
    assert lost.task["status"] == "running"
    assert "does not list instance i-1 any more; waiting 5 minutes" in lost.log

    await lost.listed(True)
    lost.connect("i-1", [RUNNING, DONE])
    await asyncio.wait_for(waits, 5)
    assert (lost.task["status"], lost.task["error"]) == ("succeeded", None)


async def test_a_machine_that_is_gone_fails_its_job_after_a_while(lost, waits):
    await lost.listed(False)
    await lost.look(minutes=4)
    assert lost.task["status"] == "running"
    await lost.look(minutes=2)
    await asyncio.wait_for(waits, 5)
    assert lost.task["status"] == "failed"
    assert "i-1 is no longer running at its provider" in lost.task["error"]
    assert lost.log.count("waiting 5 minutes") == 1


async def test_a_machine_that_was_ended_here_fails_its_job_at_once(lost, waits):
    await lost.orch.terminate("i-1", force=True)
    await asyncio.wait_for(waits, 5)
    assert "the instance was terminated before the task ended" in lost.task["error"]


async def test_ending_it_while_it_is_not_listed_ends_the_wait(lost, waits):
    await lost.listed(False)
    lost.db.update_launch(lost.launch_id, status="terminated", resolved_at=None)
    await asyncio.wait_for(waits, 5)
    assert lost.task["status"] == "failed"


async def test_the_wait_begins_again_each_time(lost, waits):
    """Twice missing for four minutes is not eight minutes gone."""
    for _ in range(2):
        await lost.listed(False)
        await lost.look(minutes=4)
        await lost.listed(True)
    assert lost.task["status"] == "running"
    assert lost.log.count("waiting 5 minutes") == 2


async def test_it_is_the_same_for_a_machine_manifold_did_not_launch(
        tmp_path, db, templates, no_sleep):   # noqa: F811
    lost = Lost(tmp_path, db, templates, launched=False)
    looking = asyncio.create_task(lost.dispatcher._readopt(lost.task))
    await lost.listed(False)
    await lost.look(minutes=4)
    assert lost.task["status"] == "running"
    await lost.look(minutes=2)
    await asyncio.wait_for(looking, 5)
    assert "no longer running at its provider" in lost.task["error"]


async def test_the_machine_of_an_auto_managed_job_is_not_ended_under_it(lost, waits):
    lost.db._execute("UPDATE tasks SET auto_manage = 1 WHERE id = ?", (lost.task_id,))
    lost.db.set_task_lifecycle(lost.task_id, "running", launch_id=lost.launch_id)
    ended = []

    async def terminate(instance_id, **_):
        ended.append(instance_id)
        return {"terminated": True}
    lost.orch.terminate = terminate

    await lost.listed(False)
    await lost.listed(True)
    lost.connect("i-1", [RUNNING])
    for _ in range(4):
        await lost.dispatcher._auto_manage_once()
    assert ended == [] and lost.task["lifecycle"] == "running"


async def test_the_jobs_that_wait_for_it_go_on_waiting(lost, waits):
    child = lost.queue.enqueue(template="gpu-smoke", parameters={},
                               depends_on=[lost.task_id])
    await lost.listed(False)
    assert lost.queue.get(child)["status"] == "queued"


def test_a_job_costs_until_its_machine_ended(tmp_path):
    db = Database(tmp_path / "costs.db")
    launch_id = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="f",
        connection_mode="direct-ssh", hourly_rate_cents=6000)
    db.update_launch(launch_id, status="terminated", lambda_instance_id="i-1",
                     terminated_at="2026-12-24T10:10:00+00:00")
    costs = {}
    for ends in ("10:15", "10:05"):
        task_id = db.create_task(template="gpu-smoke", parameters={})
        db.update_task(task_id, status="failed", instance_id="i-1",
                       started_at="2026-12-24T10:00:00+00:00",
                       finished_at=f"2026-12-24T{ends}:00+00:00")
        costs[ends] = db.task_costs()[task_id]
    assert costs["10:15"] == {"runtime_seconds": 600.0, "actual_cost_cents": 1000}
    assert costs["10:05"] == {"runtime_seconds": 300.0, "actual_cost_cents": 500}
    db.close()


def test_the_wait_is_longer_than_some_sweeps(settings):
    assert dispatcher_module.NOT_LISTED_SECONDS > 5 * settings.launch.adopt_poll_seconds
