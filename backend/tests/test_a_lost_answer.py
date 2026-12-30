"""Phase 298: a cloud starts a machine, and its answer is lost.

The launch was "failed", and with it the jobs that waited for it. A minute later
Manifold found the machine and counted its cost, and nobody used it."""

import asyncio

import httpx
import pytest

from app.dispatcher import CANCELLED_BY_USER
from app.orchestrator import TerminationBlocked
from tests.test_auto_managed_ends import job_of, until
from tests.test_launch import _lose_the_reply
from tests.test_premerge_dispatcher import Rig, templates   # noqa: F401 - a fixture

LAUNCH = dict(instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")


@pytest.fixture
def rig(tmp_path, db, templates):  # noqa: F811
    return Rig(tmp_path, db, templates)


async def lost(rig, *, create: bool) -> str:
    """A launch whose answer was lost. `create`: the machine was started."""
    asks = rig.client.launch_instance
    _lose_the_reply(rig.client, httpx.ReadTimeout("lost"), create=create)
    launch = await rig.orch.request_launch(**LAUNCH)
    assert (await rig.orch.wait_for_launch(launch["id"]))["status"] == "failed"
    rig.client.launch_instance = asks
    return launch["id"]


async def look(rig, job: str) -> dict:
    rig.dispatcher._settle_without_machine()
    await rig.dispatcher._auto_manage_once()
    return rig.queue.get(job)


async def test_the_launch_and_its_job_go_on_with_the_machine(rig):
    launch = await lost(rig, create=True)
    job = job_of(rig, launch)
    for _ in range(2):
        task = await look(rig, job)
        assert (task["status"], task["lifecycle"]) == ("queued", "launching")
        assert task["lifecycle_detail"].startswith("the cloud did not say")

    await rig.orch.instances_with_state()           # and there it is
    found = rig.db.get_launch(launch)
    assert (found["status"], found["error"]) == ("booting", None)
    [box] = rig.client.instances.values()
    assert found["lambda_instance_id"] == box.id
    assert (await look(rig, job))["lifecycle"] == "launching"

    await until(lambda: rig.db.get_launch(launch)["status"] == "active", "its boot")
    assert (await look(rig, job))["lifecycle"] == "ready"
    assert len(rig.client.launch_calls) == 1        # one machine, not two
    await rig.orch.shutdown()


async def test_a_deployed_model_waits_as_well(rig):
    launch = await lost(rig, create=True)
    job = rig.queue.enqueue(template="gpu-smoke", parameters={}, target_launch_id=launch)
    rig.dispatcher._settle_without_machine()
    assert rig.dispatcher._pick_dispatchable() == []
    assert rig.queue.get(job)["status"] == "queued"
    await rig.orch.instances_with_state()
    await until(lambda: rig.db.get_launch(launch)["status"] == "active", "its boot")
    [(task, instance_id, _conn)] = rig.dispatcher._pick_dispatchable()
    assert (task["id"], instance_id) == (job, next(iter(rig.client.instances)))
    await rig.orch.shutdown()


async def test_a_job_asks_again_when_nothing_was_started(rig, monkeypatch):
    launch = await lost(rig, create=False)
    job = job_of(rig, launch)
    await rig.orch.instances_with_state()
    assert (await look(rig, job))["lifecycle"] == "launching"       # too soon to say
    monkeypatch.setattr("app.orchestrator.UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await rig.orch.instances_with_state()
    assert rig.db.get_launch(launch)["error"].endswith(
        "Lambda AI has listed no machine for this launch since, so as far as that "
        "shows none was started.")
    task = await look(rig, job)
    assert (task["status"], task["lifecycle"]) == ("queued", "waiting")
    assert task["lifecycle_detail"].endswith("and has none; a GPU is asked for again")

    # Not for ever: a cloud can break at this very request.
    for left in (1, 0):
        rig.db.set_task_lifecycle(job, "launching", launch_id=launch)
        assert ((await look(rig, job))["lifecycle"] == "waiting") is bool(left)
    assert rig.queue.get(job)["status"] == "failed"
    await rig.orch.shutdown()


async def test_when_nobody_can_tell_which_machine_it_is_the_job_fails(rig):
    launch = await lost(rig, create=True)
    job = job_of(rig, launch)
    rig.orch._ambiguous_creates[launch] = "two machines have that name"
    task = await look(rig, job)
    assert (task["status"], task["lifecycle"]) == ("failed", "failed")
    assert "Whether a machine was started is unknown" in task["error"]


async def test_it_goes_on_after_a_restart_as_well(rig):
    """Manifold was closed between finding the machine and the end of its boot."""
    launch = await lost(rig, create=True)
    await rig.orch.instances_with_state()
    await rig.orch.shutdown()
    rig.orch._launch_tasks.clear()
    assert await rig.orch.resume_pending_launches() == 1
    await until(lambda: rig.db.get_launch(launch)["status"] == "active", "its boot")
    await asyncio.sleep(0)
    await rig.orch.shutdown()


@pytest.mark.parametrize("refuses", [0, 2])
async def test_a_machine_that_is_found_after_its_job_was_cancelled_is_ended(
        rig, refuses, monkeypatch):
    launch = await lost(rig, create=True)
    job = job_of(rig, launch)
    await look(rig, job)
    await rig.dispatcher.cancel_task(job)
    await rig.orch.instances_with_state()
    assert rig.db.get_launch(launch)["status"] == "booting"

    asked, real = [], rig.client.terminate_instance

    async def terminate(instance_id):
        asked.append(instance_id)
        if len(asked) <= refuses:
            raise httpx.ConnectError("no network")
        return await real(instance_id)
    monkeypatch.setattr(rig.client, "terminate_instance", terminate)
    for _ in range(refuses + 2):
        await look(rig, job)
    assert rig.db.get_launch(launch)["status"] == "terminated"
    assert len(asked) == refuses + 1 and len(set(asked)) == 1
    task = rig.queue.get(job)
    assert task["lifecycle"] == "cancelled"
    assert task["lifecycle_detail"].endswith("was found after that and was ended")
    await rig.orch.shutdown()


async def test_the_machine_of_a_job_that_was_not_cancelled_is_left_alone(rig):
    launch = await lost(rig, create=True)
    job = job_of(rig, launch)
    await look(rig, job)
    await rig.orch.instances_with_state()
    assert rig.db.found_for_cancelled_jobs(CANCELLED_BY_USER) == []
    # Nor one that was cancelled in the usual way, whose machine is over.
    await rig.dispatcher.cancel_task(job)
    assert rig.db.get_launch(launch)["status"] == "terminated"
    assert rig.db.found_for_cancelled_jobs(CANCELLED_BY_USER) == []
    await rig.orch.shutdown()


@pytest.mark.parametrize("why", ["blocked", "used"])
async def test_a_found_machine_that_is_kept_is_not_ended_later(rig, monkeypatch, why):
    """Phase 309. After a restart it was tried again, whoever used it by then."""
    launch = await lost(rig, create=True)
    job = job_of(rig, launch)
    await look(rig, job)
    await rig.dispatcher.cancel_task(job)
    await rig.orch.instances_with_state()
    [box] = rig.client.instances.values()
    asked = []

    async def terminate(instance_id, **_):
        asked.append(instance_id)
        raise TerminationBlocked(instance_id, [{"path": "/home/ubuntu/a", "size_bytes": 1}])
    monkeypatch.setattr(rig.orch, "terminate", terminate)
    if why == "used":
        rig.queue.enqueue(template="gpu-smoke", parameters={}, target_instance_id=box.id)
    for _ in range(3):          # nothing is remembered from one to the next
        await look(rig, job)
    detail = rig.queue.get(job)["lifecycle_detail"]
    if why == "used":
        assert asked == [] and detail == CANCELLED_BY_USER
    else:
        assert asked == [box.id] and f"{box.id} was found after that and was kept: " in detail
    await rig.orch.shutdown()
