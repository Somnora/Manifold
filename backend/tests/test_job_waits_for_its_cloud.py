"""A job that brings its own GPU, and a cloud that cannot be asked (Phase 275).

It failed for good, and five seconds later the next one did: a night without a
network emptied the queue.
"""

import asyncio

import httpx
import pytest

from app.lambda_api import LambdaAPIError, RealLambdaClient
from app.orchestrator import LaunchRejected, nothing_came_of
from app.providers.base import ProviderAuthRefused, ProviderUnreachable
from tests.test_premerge_dispatcher import Rig, templates   # noqa: F401 - a fixture


@pytest.fixture
def rig(tmp_path, db, templates, monkeypatch):  # noqa: F811
    rig = Rig(tmp_path, db, templates)
    rig.told, rig.now, rig.error = [], [0.0], None
    real = rig.client.list_instance_types

    async def types():
        if rig.error:
            raise rig.error
        return await real()

    async def image_is_there(_template, **_):
        return None

    class Bell:
        def notify(self, kind, title, body="", ref=None):
            rig.told.append((title, body))

        def notify_once(self, kind, title, body="", ref=None):
            if ref not in self.rung:
                self.rung.add(ref)
                self.notify(kind, title, body, ref)
        rung = set()
    Bell.rung = set()
    monkeypatch.setattr(rig.client, "list_instance_types", types)
    monkeypatch.setattr(rig.dispatcher, "_image_preflight", image_is_there)
    monkeypatch.setattr(rig.dispatcher, "_clock", lambda: rig.now[0])
    monkeypatch.setattr(rig.dispatcher.awake, "long_enough", lambda limit: True)
    rig.dispatcher.notifier = Bell()
    return rig


def job(rig) -> str:
    return rig.queue.enqueue(
        template="gpu-smoke", parameters={}, auto_manage=True,
        gpu_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")


async def look(rig, task_id: str) -> tuple:
    await rig.dispatcher._auto_manage_once()
    task = rig.queue.get(task_id)
    return task["status"], task["lifecycle"], task["lifecycle_detail"]


@pytest.mark.parametrize("error", [
    ProviderUnreachable("Lambda could not be reached."),
    ProviderAuthRefused("Lambda could not be reached."),
    LambdaAPIError("internal", "Lambda could not be reached.", status=500),
    LambdaAPIError("global/invalid-api-key", "Lambda could not be reached", status=401)])
async def test_a_queue_outlives_a_cloud_that_does_not_answer(rig, error):
    job(rig), job(rig)
    first, second = (task["id"] for task in rig.db.pending_auto_managed_tasks())
    rig.error = error
    for _ in range(3):
        assert await look(rig, first) == (
            "queued", "waiting", "its cloud cannot be asked for a GPU right now: "
                                 "Lambda could not be reached.")
    assert rig.queue.get(second)["status"] == "queued" and rig.told == []
    rig.error = None
    rig.now[0] += 100               # and the catalog is read again
    assert (await look(rig, first))[1] == "launching"
    await rig.orch.shutdown()


async def test_an_error_nobody_expected_is_named_and_does_not_quote(rig):
    rig.error = RuntimeError("Authorization: secret")
    assert (await look(rig, job(rig)))[2].endswith("right now: RuntimeError.")


async def test_the_bell_rings_once_when_that_lasts(rig):
    task_id = job(rig)
    rig.error = ProviderUnreachable("No answer")
    for now in (0, 5, 590):
        rig.now[0] = now
        await look(rig, task_id)
    assert rig.told == []
    for now in (600, 605, 1300):
        rig.now[0] = now
        await look(rig, task_id)
    [(title, body)] = rig.told
    assert title == "A job waits: its cloud cannot be asked"
    assert body == (f"job {task_id} (gpu-smoke) wants a gpu_1x_a10. No answer. The "
                    f"job starts by itself once that works again.")


async def test_two_short_outages_are_not_a_long_one(rig, monkeypatch):
    task_id = job(rig)

    async def busy(**_):
        raise LaunchRejected(409, "One runs already.", "concurrency")
    for now, silent in ((0, True), (300, False), (650, True)):
        rig.now[0], rig.error = now, ProviderUnreachable("No") if silent else None
        with monkeypatch.context() as patch:
            if not silent:
                patch.setattr(rig.orch, "request_launch", busy)
            await look(rig, task_id)
    assert rig.queue.get(task_id)["lifecycle"] == "waiting" and rig.told == []


async def test_what_can_never_start_still_fails(rig, monkeypatch):
    async def refused(**_):
        raise LaunchRejected(422, "Over the budget.", "budget")
    monkeypatch.setattr(rig.orch, "request_launch", refused)
    assert (await look(rig, job(rig)))[:2] == ("failed", "failed")


# == the launch was admitted, and nothing came of it ===========================


@pytest.mark.parametrize("fields, why", [
    (dict(error="launch was interrupted by a backend restart before an instance "
                "was created; relaunch it"), "Manifold was restarted during the launch"),
    (dict(error="Manifold was restarted before a machine was created for this launch; "
                "launch again"), "Manifold was restarted during the launch"),
    (dict(error="Lambda could not be reached for this, so nothing was sent "
                "(ConnectError)."), "the cloud could not be reached")])
async def test_a_job_whose_launch_never_reached_the_cloud_asks_again(rig, fields, why):
    task_id, launch_id = job(rig), rig.launch("i-none", filesystem="manifold-data")
    rig.db.update_launch(launch_id, status="failed", lambda_instance_id=None, **fields)
    rig.db.set_task_lifecycle(task_id, "launching", launch_id=launch_id)
    assert await look(rig, task_id) == ("queued", "waiting",
                                        f"{why}; a GPU is asked for again")
    rig.client.instances.clear()
    assert (await look(rig, task_id))[1] == "launching"
    assert rig.queue.get(task_id)["launch_id"] != launch_id
    await rig.orch.shutdown()


@pytest.mark.parametrize("fields", [
    dict(status="active"),
    dict(status="failed", error="Your quota is 0."),
    dict(status="failed", error="nothing was sent", lambda_instance_id="i-1"),
    dict(status="failed", error="interrupted by a backend restart",
         create_unconfirmed_at="2026-12-27T00:00:00+00:00")])
def test_any_other_end_is_final_or_open(fields):
    assert nothing_came_of(fields) is None


async def test_a_start_of_which_no_machine_was_written_down_is_not_repeated(rig):
    """The cloud had answered, so a machine may run that nobody knows of."""
    launch_id = rig.launch("i-none", filesystem="manifold-data")
    rig.db.update_launch(launch_id, status="booting", lambda_instance_id=None)
    rig.client.instances.clear()
    await rig.orch.resume_pending_launches()
    launch = rig.db.get_launch(launch_id)
    assert launch["status"] == "failed" and nothing_came_of(launch) is None
    await rig.orch.shutdown()


async def ended(rig, launch_id: str) -> dict:
    for _ in range(300):
        launch = rig.db.get_launch(launch_id)
        if launch["status"] == "failed":
            return launch
        await asyncio.sleep(0.01)
    raise AssertionError(launch)


@pytest.mark.parametrize("error", [
    httpx.ConnectError("offline"),
    RealLambdaClient._no_answer(httpx.ConnectError("offline"), "this, so nothing was sent")])
async def test_a_create_that_was_never_sent_is_known_as_that(rig, monkeypatch, error):
    async def offline(**_):
        raise error
    monkeypatch.setattr(rig.client, "launch_instance", offline)
    monkeypatch.setattr("app.orchestrator.LAUNCH_TURN_SECONDS", 0)
    task_id = job(rig)
    await look(rig, task_id)
    launch = await ended(rig, rig.queue.get(task_id)["launch_id"])
    assert nothing_came_of(launch) == "the cloud could not be reached"


async def test_and_so_is_one_that_a_restart_cut_off(rig):
    launch_id = rig.launch("i-none", filesystem="manifold-data")
    rig.db.update_launch(launch_id, status="launching", lambda_instance_id=None)
    rig.client.instances.clear()
    await rig.orch.resume_pending_launches()
    assert nothing_came_of(rig.db.get_launch(launch_id)) == (
        "Manifold was restarted during the launch")
    await rig.orch.shutdown()
