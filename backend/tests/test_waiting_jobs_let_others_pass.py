"""A job that waits for its GPU holds no machine, and no other job (Phase 276).

Auto-managed jobs run one at a time, and one that waited for a rare GPU, for
days perhaps, counted as the one that runs.
"""

import pytest

from app.lambda_api import LambdaAPIError
from app.orchestrator import LaunchRejected
from app.providers.base import ProviderUnreachable
from tests.test_job_waits_for_its_cloud import rig, templates   # noqa: F401 - fixtures

RARE = "gpu_1x_gh200"       # free nowhere in the mock's catalog


@pytest.fixture
def queue(rig):  # noqa: F811
    """Queues one job for each GPU type, in this order. A stamp has seconds, so
    the order is written down."""
    def add(*types, provider="lambda"):
        ids = []
        for gpu in types:
            ids.append(rig.queue.enqueue(
                template="gpu-smoke", parameters={}, auto_manage=True, gpu_type=gpu,
                region="us-east-1", filesystem="manifold-data"))
            count = len(rig.db.pending_auto_managed_tasks())
            rig.db._execute("UPDATE tasks SET created_at = ?, provider = ? WHERE id = ?",
                            (f"2026-12-27T00:00:{count:02}+00:00", provider, ids[-1]))
        return ids
    return add


def states(rig, ids) -> list[str]:  # noqa: F811
    return [rig.queue.get(i)["lifecycle"] for i in ids]


async def test_a_job_for_a_free_gpu_passes_one_for_a_rare_one(rig, queue):  # noqa: F811
    rare, usual, last = ids = queue(RARE, "gpu_1x_a10", "gpu_1x_a10")
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["waiting", "launching", "queued"]

    # Now it is the other one that both wait for, and they say so.
    for waiting in (rare, last):
        assert rig.dispatcher._auto_managed_wait(rig.queue.get(waiting)) == (
            f"jobs on a machine of their own run one at a time, and job {usual} (gpu-smoke) "
            f"is launching")
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["waiting", "launching", "queued"]

    # It is over, and the older one has the first turn again.
    rig.db.set_task_lifecycle(usual, "done")
    rig.client.instance_types[RARE].regions_with_capacity.append("us-east-1")
    rig.now[0] += 100
    rig.client.instances.clear()
    for launch in rig.db.list_launches():
        rig.db.update_launch(launch["id"], status="terminated")
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["launching", "done", "queued"]
    await rig.orch.shutdown()


async def test_no_free_slot_is_none_for_everybody(rig, queue, monkeypatch):  # noqa: F811
    ids, asked = queue("gpu_1x_a10", "gpu_1x_a10"), []

    async def busy(**kwargs):
        asked.append(kwargs)
        raise LaunchRejected(409, "One runs already.", "concurrency")
    monkeypatch.setattr(rig.orch, "request_launch", busy)
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["waiting", "queued"] and len(asked) == 1
    assert [rig.dispatcher._auto_managed_wait(rig.queue.get(i)) for i in ids] == [
        "waiting for a free instance slot (One runs already.)",
        f"jobs on a machine of their own run one at a time, and job {ids[0]} (gpu-smoke) is waiting"]


async def test_a_job_that_can_never_start_keeps_nobody(rig, queue, monkeypatch):  # noqa: F811
    ids, real = queue("gpu_8x_h100_sxm5", "gpu_1x_a10"), rig.orch.request_launch

    async def request(**kwargs):
        if kwargs["instance_type"] != "gpu_1x_a10":
            raise LaunchRejected(422, "Over the budget.", "budget")
        return await real(**kwargs)
    rig.client.instance_types["gpu_8x_h100_sxm5"].regions_with_capacity.append("us-east-1")
    monkeypatch.setattr(rig.orch, "request_launch", request)
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["failed", "launching"]
    await rig.orch.shutdown()


async def test_a_silent_cloud_is_asked_once_and_the_other_one_too(
        rig, queue, monkeypatch):  # noqa: F811
    ids = queue("a", "b", provider="gcp") + queue("gpu_1x_a10")
    asked, real = [], rig.orch.request_launch

    async def request(**kwargs):
        asked.append(kwargs["provider"])
        if kwargs["provider"] == "gcp":
            raise LaunchRejected(503, "Google did not answer.", "provider")
        return await real(**kwargs)
    monkeypatch.setattr(rig.orch, "request_launch", request)
    await rig.dispatcher._auto_manage_once()
    assert asked == ["gcp", "lambda"]
    assert states(rig, ids) == ["waiting", "waiting", "launching"]
    await rig.orch.shutdown()


async def test_one_that_is_cancelled_while_the_first_is_asked_for_is_not_launched(
        rig, queue, monkeypatch):  # noqa: F811
    first, second = queue("gpu_1x_a10", "gpu_1x_a10")

    async def request(**_):
        await rig.dispatcher.cancel_task(second)
        raise LaunchRejected(422, "Over the budget.", "budget")
    monkeypatch.setattr(rig.orch, "request_launch", request)
    await rig.dispatcher._auto_manage_once()
    assert states(rig, [first, second]) == ["failed", "cancelled"]


async def test_a_waiting_job_does_not_hide_a_teardown_that_is_blocked(rig, queue):  # noqa: F811
    """The limits ask which job holds the machine; the oldest one only waits."""
    rare, stuck = queue(RARE, "gpu_1x_a10")
    rig.db.set_task_lifecycle(rare, "waiting")
    rig.db.set_task_lifecycle(stuck, "terminating",
                              launch_id=rig.launch("i-1", filesystem="manifold-data"))
    assert rig.db.active_auto_managed_task()["id"] == stuck
    assert rig.dispatcher._auto_owned_active({"i-1"}) == set()


@pytest.mark.parametrize("error", [ProviderUnreachable("No"), LambdaAPIError("x", "No")])
async def test_a_whole_queue_costs_a_silent_cloud_one_question(rig, queue, error):  # noqa: F811
    ids = queue(*["gpu_1x_a10"] * 4)
    rig.error, asked, real = error, [], rig.orch.request_launch

    async def request(**kwargs):
        asked.append(1)
        return await real(**kwargs)
    rig.orch.request_launch = request
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["waiting"] * 4 and len(asked) == 1
    for task_id in ids:
        assert rig.dispatcher._auto_managed_wait(rig.queue.get(task_id)) == (
            "its cloud cannot be asked for a GPU right now: No.")
