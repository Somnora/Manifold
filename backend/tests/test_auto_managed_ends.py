"""A job with a machine of its own, when that machine is not wanted any more or
is gone before the job starts (Phase 246).

Cancelling such a job while its GPU was still being asked for only closed the
job: the launch went on, and the machine came up for nobody. And a job whose
machine was ended while it started stayed as it was for ever, with every later
job of its kind behind it, because they run one at a time.
"""

import asyncio
from dataclasses import replace

import pytest

from app import orchestrator as orchestrator_module
from app.config import LaunchPolicy
from app.lambda_api import INSUFFICIENT_CAPACITY, LambdaAPIError
from app.orchestrator import LaunchRejected, TerminationRefused, launch_progress
from app.spend import launch_cost
from tests.test_premerge_dispatcher import (Rig, hold_in_preflight,
                                            templates)   # noqa: F401 - a fixture

LAUNCH = {"instance_type": "gpu_1x_a10", "region": "us-east-1",
          "filesystem": "manifold-data"}


@pytest.fixture
def rig(tmp_path, db, templates):  # noqa: F811
    return Rig(tmp_path, db, templates)


def job_of(rig, launch_id: str, lifecycle: str = "launching") -> str:
    task_id = rig.queue.enqueue(
        template="gpu-smoke", parameters={}, auto_manage=True,
        gpu_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")
    rig.db.set_task_lifecycle(task_id, lifecycle, launch_id=launch_id)
    return task_id


async def until(true, what: str) -> None:
    for _ in range(300):
        if true():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"waited in vain for {what}")


# == cancelled while the GPU is asked for ======================================================


async def test_a_cancelled_job_asks_for_no_gpu_any_more(rig):
    rig.orch.settings = replace(rig.settings, launch=LaunchPolicy(
        max_attempts=5, backoff_base_seconds=600, backoff_max_seconds=600))
    rig.client.scripted_launch_errors = [LambdaAPIError(INSUFFICIENT_CAPACITY, "none left")]
    launch = (await rig.orch.request_launch(**LAUNCH))["id"]
    job = job_of(rig, launch)
    await until(lambda: rig.db.get_launch(launch)["status"] == "retrying", "a refusal")

    await rig.dispatcher.cancel_task(job)
    task = rig.queue.get(job)
    assert (task["status"], task["error"], task["lifecycle"]) == (
        "failed", "cancelled by user", "cancelled")
    assert rig.db.get_launch(launch)["status"] == "terminated"
    await until(lambda: rig.orch._launch_tasks[launch].done(), "the launch to end")
    assert len(rig.client.launch_calls) == 1 and rig.client.instances == {}
    assert rig.db.active_auto_managed_task() is None
    await rig.orch.shutdown()


async def test_a_launch_that_is_just_being_recorded_is_stopped_too(rig, monkeypatch):
    """The cancel closed the job, and then the job got its launch."""
    checking, go_on = asyncio.Event(), asyncio.Event()
    request = rig.orch.request_launch

    async def slowly(**kwargs):
        checking.set()
        await go_on.wait()
        return await request(**kwargs)
    monkeypatch.setattr(rig.orch, "request_launch", slowly)
    job = rig.queue.enqueue(
        template="gpu-smoke", parameters={}, auto_manage=True,
        gpu_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")
    turn = asyncio.create_task(rig.dispatcher._auto_manage_once())
    await asyncio.wait_for(checking.wait(), 5)
    cloud = Slow(rig)                           # it has not been asked for a machine
    cancel = asyncio.create_task(rig.dispatcher.cancel_task(job))
    await asyncio.sleep(0.05)
    assert not cancel.done() and rig.queue.get(job)["status"] == "queued"

    ended = []

    async def terminate(instance_id, **_):
        ended.append(instance_id)
        return {"terminated": True}
    rig.orch.terminate = terminate
    go_on.set()
    cloud.answer.set()
    await asyncio.wait_for(asyncio.gather(turn, cancel), 5)
    task = rig.queue.get(job)
    assert (task["lifecycle"], task["error"]) == ("cancelled", "cancelled by user")
    assert ended == list(rig.client.instances)   # one that came up was ended
    assert rig.db.active_auto_managed_task() is None
    await rig.orch.shutdown()


class Slow:
    """A cloud that answers a request for a machine when it is told to."""

    def __init__(self, rig):
        self.asked, self.answer = asyncio.Event(), asyncio.Event()
        create = rig.client.launch_instance

        async def launch_instance(**kwargs):
            self.asked.set()
            await self.answer.wait()
            return await create(**kwargs)
        rig.client.launch_instance = launch_instance


async def test_a_machine_that_was_being_started_is_ended(rig):
    cloud, ended = Slow(rig), []

    async def terminate(instance_id, **_):
        ended.append(instance_id)
        return {"terminated": True}
    rig.orch.terminate = terminate
    launch = (await rig.orch.request_launch(**LAUNCH))["id"]
    job = job_of(rig, launch)
    await asyncio.wait_for(cloud.asked.wait(), 5)

    cancel = asyncio.create_task(rig.dispatcher.cancel_task(job))
    await asyncio.sleep(0.05)
    assert not cancel.done()                    # nobody knows yet what was started
    with pytest.raises(LaunchRejected, match="being cancelled already"):
        await rig.dispatcher.cancel_task(job)
    cloud.answer.set()
    await asyncio.wait_for(cancel, 5)
    assert ended == list(rig.client.instances) and len(ended) == 1
    assert rig.queue.get(job)["lifecycle"] == "cancelled"
    await rig.orch.shutdown()


async def test_a_cancelled_job_that_was_about_to_start_does_not(rig, monkeypatch):
    """Its checks before the start went on, and marked it as running after it
    had been cancelled."""
    gate = hold_in_preflight(rig, monkeypatch)

    async def terminate(instance_id, **_):
        return {"terminated": True}
    monkeypatch.setattr(rig.orch, "terminate", terminate)
    job = job_of(rig, rig.launch("i-1", filesystem="manifold-data"), "ready")
    rig.connect("i-1")
    rig.dispatcher._gpu_ready.add("i-1")
    rig.dispatcher._dispatch_once()
    start = rig.dispatcher._dispatching[job]
    await asyncio.sleep(0)

    await rig.dispatcher.cancel_task(job)
    gate.set()
    await asyncio.wait([start], timeout=5)
    assert start.cancelled()
    task = rig.queue.get(job)
    assert (task["status"], task["error"], task["lifecycle"], task["started_at"]) == (
        "failed", "cancelled by user", "cancelled", None)


async def test_nothing_is_cancelled_when_the_cloud_does_not_answer(rig, monkeypatch):
    monkeypatch.setattr(orchestrator_module, "STOP_LAUNCH_SECONDS", 0.3)
    cloud = Slow(rig)
    launch = (await rig.orch.request_launch(**LAUNCH))["id"]
    job = job_of(rig, launch)
    await asyncio.wait_for(cloud.asked.wait(), 5)
    with pytest.raises(LaunchRejected, match="has not answered yet"):
        await rig.dispatcher.cancel_task(job)
    task = rig.queue.get(job)
    assert (task["status"], task["lifecycle"]) == ("queued", "launching")
    assert not rig.orch._launch_tasks[launch].done()
    await rig.orch.shutdown()


# == a launch without a job (Phase 247) ========================================================


async def test_a_launch_that_has_no_machine_yet_can_be_cancelled(rig):
    rig.orch.settings = replace(rig.settings, launch=LaunchPolicy(
        max_attempts=5, backoff_base_seconds=600, backoff_max_seconds=600))
    rig.client.scripted_launch_errors = [LambdaAPIError(INSUFFICIENT_CAPACITY, "none left")]
    launch = (await rig.orch.request_launch(**LAUNCH, created_by="ann"))["id"]
    await until(lambda: rig.db.get_launch(launch)["status"] == "retrying", "a refusal")
    with pytest.raises(TerminationRefused, match="requested by 'ann'.*should be cancelled"):
        await rig.orch.cancel_launch(launch, caller="bob")
    assert rig.db.get_launch(launch)["status"] == "retrying"

    assert await rig.orch.cancel_launch(launch, caller="ann") == {"cancelled": launch}
    now = "2026-12-26T10:00:00+00:00"
    row = launch_progress(rig.db.get_launch(launch), 600, now)
    assert (row["status"], row["settled"]) == ("terminated", True)
    # Whoever waits for it is not told that a machine was terminated.
    assert row["phase_detail"] == "Cancelled before a machine was started"
    assert launch_cost(row, now_iso=now)["state"] == "never_started"
    # With no answer from the cloud nobody knows that, so it is not said.
    unknown = launch_progress({**row, "create_unconfirmed_at": now}, 600, now)
    assert "before a machine" not in unknown["phase_detail"]
    await until(lambda: rig.orch._launch_tasks[launch].done(), "the launch to end")
    assert len(rig.client.launch_calls) == 1 and rig.client.instances == {}
    with pytest.raises(LaunchRejected, match=r"over already \(terminated\)"):
        await rig.orch.cancel_launch(launch, caller="ann")
    await rig.orch.shutdown()


async def test_one_that_has_its_machine_is_not(rig):
    launch = rig.launch("i-1", filesystem="manifold-data")
    with pytest.raises(LaunchRejected, match="machine i-1 was started already"):
        await rig.orch.cancel_launch(launch)
    assert rig.db.get_launch(launch)["status"] == "active"
    with pytest.raises(LaunchRejected, match="not found"):
        await rig.orch.cancel_launch("nothing")


# == the machine is gone before the job starts =================================================


async def turns(rig, count: int = 4) -> None:
    for _ in range(count):
        rig.dispatcher._settle_without_machine()
        await rig.dispatcher._auto_manage_once()


@pytest.mark.parametrize("lifecycle, then", [("launching", "failed"), ("ready", "done")])
async def test_a_job_ends_with_its_machine(rig, lifecycle, then):
    launch = rig.launch("i-1", filesystem="manifold-data")
    job = job_of(rig, launch, lifecycle)
    rig.db.update_launch(launch, status="terminated", terminated_at="2026-12-26T10:00:00+00:00")
    await turns(rig)
    task = rig.queue.get(job)
    assert (task["status"], task["lifecycle"]) == ("failed", then)
    assert "i-1 was terminated before it started" in task["error"]
    assert rig.db.active_auto_managed_task() is None        # the next one may start


# == the machine never gets ready (Phase 268) ===================================================

TOO_SLOW = ("the machine did not become active within 40 min; it may still be running and "
            "cost money: terminate it if you do not want it.")


@pytest.mark.parametrize("error, said", [
    (TOO_SLOW, "the machine did not become active within 40 min"),
    ("internal error: a bug; its machine may still be running and cost money: terminate "
     "it if you do not want it.", "internal error: a bug"),
    # From before Phase 508.
    ("instance i-1 could not be seen to become active within 5s; the last read failed (X). "
     "It may still be running and billing; check the dashboard and terminate it if unwanted.",
     "instance i-1 could not be seen to become active within 5s; the last read failed (X)"),
    ("instance entered status 'unhealthy' while booting",
     "instance entered status 'unhealthy' while booting")])
async def test_its_job_ends_a_machine_that_does_not_get_ready(rig, error, said):
    """The job was closed and its machine billed on. One that never answers over
    SSH is ended by nothing else, because the idle check cannot see it."""
    launch = rig.launch("i-1", filesystem="manifold-data")
    job = job_of(rig, launch)
    later = rig.queue.enqueue(template="gpu-smoke", parameters={}, depends_on=[job])
    rig.db.update_launch(launch, status="failed", error=error)
    asked = []
    end = rig.client.terminate_instance

    async def terminate_instance(instance_id):
        asked.append(instance_id)
        if len(asked) == 1:
            raise LambdaAPIError("internal", "try again")
        return await end(instance_id)
    rig.client.terminate_instance = terminate_instance

    await rig.dispatcher._auto_manage_once()
    task = rig.queue.get(job)
    assert (task["status"], task["lifecycle"]) == ("failed", "terminating")
    assert task["error"] == f"{said}. Manifold ends that machine"
    assert rig.db.owns_a_machine(rig.db.get_task(job))
    with pytest.raises(LambdaAPIError):         # the loop writes it down and comes again
        await rig.dispatcher._auto_manage_once()
    assert rig.queue.get(job)["lifecycle"] == "terminating"
    await rig.dispatcher._auto_manage_once()
    task = rig.queue.get(job)
    assert (task["lifecycle"], task["lifecycle_detail"]) == (
        "done", "the machine was ended; it had not become ready")
    assert asked == ["i-1", "i-1"]
    assert rig.db.get_launch(launch)["status"] == "terminated"
    assert rig.db.active_auto_managed_task() is None
    assert rig.queue.get(later)["status"] == "skipped"      # it waited for this job


async def test_the_bell_says_it_once(rig):
    """The job says that it failed and why; "it costs money until it is ended"
    beside it would be wrong a moment later."""
    rung = []

    class Bell:
        def notify(self, kind, title, body="", **_more):
            rung.append(kind)
    rig.orch.notifier = Bell()
    launch = rig.launch("i-1", filesystem="manifold-data")
    rig.db.update_launch(launch, status="booting")
    rig.orch._fail_provisioning(launch, "instance i-1 did not finish provisioning")
    assert rung == ["setup_incomplete"]
    rig.db.update_launch(launch, status="booting")
    job_of(rig, launch)
    rig.orch._fail_provisioning(launch, "instance i-1 did not finish provisioning")
    assert rung == ["setup_incomplete"]


@pytest.mark.parametrize("fields", [
    {"lambda_instance_id": None, "error": "the cloud refused the launch"},
    {"terminated_at": "2026-12-26T10:00:00+00:00", "error": "instance i-1 no longer exists"}])
async def test_a_launch_that_left_no_machine_ends_none(rig, fields):
    launch = rig.launch("i-1", filesystem="manifold-data")
    job = job_of(rig, launch)
    rig.db.update_launch(launch, status="failed", **fields)
    await turns(rig)
    task = rig.queue.get(job)
    assert (task["status"], task["lifecycle"], task["error"]) == (
        "failed", "failed", fields["error"])


async def test_one_list_without_it_ends_no_job(rig):
    """The launch is opened again when the next list has the machine."""
    launch = rig.launch("i-1", filesystem="manifold-data")
    job = job_of(rig, launch, "ready")
    rig.db.update_launch(launch, status="terminated", terminated_at="2026-12-26T10:00:00+00:00",
                         resolved_at="2026-12-26T10:00:00+00:00")
    await turns(rig)
    assert rig.queue.get(job)["status"] == "queued"


async def test_a_job_that_is_being_cancelled_is_left_to_that(rig):
    launch = rig.launch("i-1", filesystem="manifold-data")
    job = job_of(rig, launch)
    rig.db.update_launch(launch, status="terminated", terminated_at="2026-12-26T10:00:00+00:00")
    rig.dispatcher._cancelling.add(job)
    await turns(rig)
    task = rig.queue.get(job)
    assert (task["status"], task["lifecycle"]) == ("queued", "launching")


# == removed while something goes on for it (Phase 249) ========================================


async def test_the_history_keeps_a_job_until_its_machine_is_ended(rig):
    """Clearing it took the row that leads to the machine, which then ran on
    until the idle timeout."""
    launch = rig.launch("i-1", filesystem="manifold-data")
    ending, over = job_of(rig, launch, "syncing"), job_of(rig, launch, "done")
    for job in (ending, over):
        rig.db.update_task(job, status="succeeded", exit_code=0)
    assert "machine is not ended yet" in rig.dispatcher.why_not_removed(rig.queue.get(ending))
    assert rig.dispatcher.why_not_removed(rig.queue.get(over)) is None

    assert rig.queue.clear_finished() == 1
    assert [t["id"] for t in rig.queue.list()] == [ending]
    assert rig.db.auto_managed_instance_ids() == {"i-1"}
    rig.db.set_task_lifecycle(ending, "done")
    assert rig.queue.clear_finished() == 1


async def test_a_queued_job_with_something_under_way_is_cancelled_instead(rig):
    launch = rig.launch("i-1", filesystem="manifold-data")

    def why(job: str) -> str:
        return rig.dispatcher.why_not_removed(rig.queue.get(job)) or ""

    assert "is starting a machine for it" in why(job_of(rig, launch))
    deployed = rig.queue.enqueue(template="gpu-smoke", parameters={}, target_launch_id=launch)
    assert "a machine was launched for it" in why(deployed)
    rig.db.update_launch(launch, status="terminated")
    assert why(deployed) == ""

    loose = rig.queue.enqueue(template="gpu-smoke", parameters={})
    assert why(loose) == ""
    rig.dispatcher._dispatching[loose] = start = asyncio.get_running_loop().create_future()
    assert f"just being started. Cancel it instead (POST /tasks/{loose}/cancel)" in why(loose)
    start.cancel()
    assert why(loose) == ""


@pytest.mark.parametrize("copied, said", [
    (True, "its files are saved, the machine is being ended"),
    (False, "its files could not be copied; the machine is ended only if none would be lost")])
async def test_the_card_says_whether_the_files_were_copied(rig, monkeypatch, copied, said):
    """It said "sync done" also when nothing had been copied (Phase 490)."""
    launch = (await rig.orch.request_launch(**LAUNCH))["id"]
    await until(lambda: rig.db.get_launch(launch)["lambda_instance_id"], "a machine")
    job = job_of(rig, launch, "syncing")

    async def sync(instance_id):
        if not copied:
            raise LaunchRejected(409, "no connection")
    monkeypatch.setattr(rig.orch, "sync_ephemeral", sync)
    await rig.dispatcher._auto_sync(rig.db.get_task(job))
    task = rig.queue.get(job)
    assert (task["lifecycle"], task["lifecycle_detail"]) == ("terminating", said)
