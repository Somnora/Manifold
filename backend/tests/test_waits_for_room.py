"""A job that brings its own GPU, and other machines that are in its way (Phase 304).

With more than one machine allowed, a job failed for good when a running machine
used up the spend limit or held its volume, although it only had to wait.
"""

import dataclasses

import pytest

from app.config import Guardrails
from app.dispatcher import NO_ROOM
from app.orchestrator import LaunchRejected, nothing_came_of
from app.providers import MockGCPProvider
from tests.test_job_waits_for_its_cloud import rig, templates   # noqa: F401 - fixtures
from tests.test_waiting_jobs_let_others_pass import queue, states   # noqa: F401 - a fixture

A10, A100, H100 = "gpu_1x_a10", "gpu_1x_a100_sxm4", "gpu_1x_h100_sxm5"   # $1.29, $1.99, $4.29
VOLUME = "manifold-vol-demo"


@pytest.fixture
def room(rig):  # noqa: F811
    """The limits, and a machine somebody works on: an A10 for $1.29."""
    def of(usd: float, machines: int = 3):
        rig.orch.settings = dataclasses.replace(rig.settings, guardrails=Guardrails(
            max_concurrent_instances=machines, max_hourly_spend_usd=usd))
        rig.launch("i-mine", filesystem="manifold-data")
    return of


def end_all(rig):  # noqa: F811
    rig.client.instances.clear()
    for launch in rig.db.list_launches():
        rig.db.update_launch(launch["id"], status="terminated")


async def test_a_job_waits_until_the_spend_limit_has_room(rig, queue, room):  # noqa: F811
    room(3.00)
    dear, cheap, last = ids = queue(A100, A10, A100)
    await rig.dispatcher._auto_manage_once()
    # The smaller one behind it fits beside the machine that runs.
    assert states(rig, ids) == ["waiting", "launching", "queued"]
    said = rig.queue.get(dear)["lifecycle_detail"]
    assert said.startswith(f"{NO_ROOM} (Budget guard: launching {A100} ($1.99/hr)")
    assert "$3.28, over the $3.00 limit" in said
    assert rig.queue.get(dear)["status"] == "queued"

    rig.db.set_task_lifecycle(cheap, "done")
    end_all(rig)
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["launching", "done", "queued"]
    await rig.orch.shutdown()


async def test_a_job_over_the_limit_by_itself_fails_at_once(rig, queue, room):  # noqa: F811
    room(4.00)
    ids = queue(H100)
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["failed"]
    assert "over the $4.00 limit" in rig.queue.get(ids[0])["error"]


async def test_the_limit_of_whoever_queued_it_counts_the_same_way(rig, queue, room):  # noqa: F811
    room(20.00)
    rig.db.create_principal(name="kim", role="operator", token_hash="x",
                            created_by="owner", max_hourly_spend_usd=3.00)
    rig.db._execute("UPDATE launches SET created_by = 'kim'")
    ids = queue(A100, H100)
    rig.db._execute("UPDATE tasks SET created_by = 'kim'")
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["waiting", "failed"]
    assert "Principal budget guard: 'kim'" in rig.queue.get(ids[0])["lifecycle_detail"]


async def test_jobs_that_are_alike_cost_one_question(rig, queue, room, monkeypatch):  # noqa: F811
    room(3.00)
    ids, asked, real = queue(*[A100] * 4), [], rig.orch.request_launch

    async def request(**kwargs):
        asked.append(1)
        return await real(**kwargs)
    monkeypatch.setattr(rig.orch, "request_launch", request)
    await rig.dispatcher._auto_manage_once()
    assert states(rig, ids) == ["waiting"] * 4 and len(asked) == 1
    assert len({rig.queue.get(i)["lifecycle_detail"] for i in ids}) == 1


async def test_a_job_waits_for_a_volume_that_another_machine_holds(rig, queue, room):  # noqa: F811
    room(20.00)
    gcp = MockGCPProvider()
    rig.orch.providers.register("gcp", gcp)
    gcp.volumes[VOLUME]["users"].append("manifold-other")
    rig.db.create_volume(name=VOLUME, zone="us-central1-a", size_gb=200)
    task_id, = queue("g2-standard-4", provider="gcp")
    rig.db._execute("UPDATE tasks SET region = 'us-central1-a', filesystem = ?", (VOLUME,))
    await rig.dispatcher._auto_manage_once()
    task = rig.queue.get(task_id)
    assert (task["status"], task["lifecycle"]) == ("queued", "waiting")
    assert task["lifecycle_detail"].startswith(
        f"{NO_ROOM} (Volume '{VOLUME}' is attached to manifold-other.")

    gcp.volumes[VOLUME]["users"].clear()
    await rig.dispatcher._auto_manage_once()
    assert states(rig, [task_id]) == ["launching"]
    await rig.orch.shutdown()


def test_a_launch_that_lost_the_volume_at_the_last_moment_is_asked_for_again():
    """What gcp_provider.py says today is held against this in test_volumes.py;
    this is the sentence of the releases before (Phase 549)."""
    launch = {"status": "failed", "error":
              "The data volume 'crops' is already attached to another instance, so this "
              "launch could not take it."}
    assert nothing_came_of(launch) == "another machine took its volume first"
    assert nothing_came_of({**launch, "lambda_instance_id": "i-1"}) is None


@pytest.mark.parametrize("nodes, later", [(2, True), (3, False)])
async def test_a_guard_says_whether_there_will_be_room(rig, room, nodes, later):  # noqa: F811
    room(3.00, machines=9)
    with pytest.raises(LaunchRejected) as refused:
        await rig.orch._guard_capacity(
            cloud_provider=rig.orch.providers.get_provider("lambda"),
            instance_type=A10, unit_price_cents=129, added_count=nodes)
    assert (refused.value.reason_code, refused.value.room_later) == ("budget", later)
