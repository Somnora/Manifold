"""Phase 262: a machine that was turned off is not gone.

`sudo shutdown` on a Google machine turns it off. Manifold closed it as ended
and it left every page, while its disk went on costing money with the files on
it. And a machine that ended without us rang no bell at all.
"""

from types import SimpleNamespace

import pytest

from app import orchestrator as orchestrator_module
from app.dispatcher import Dispatcher
from app.harness.tools.manifold_ops import _guard_message
from app.orchestrator import TerminationBlocked, TurnedOff
from app.providers.gcp_provider import MockGCPProvider, RealGCPProvider
from tests.test_reconcile import _orchestrator


@pytest.fixture
async def rig(settings, db, mock_client, monkeypatch):
    """One Google machine of ours that runs, and a clock for the bell."""
    google = MockGCPProvider()
    orch = _orchestrator(settings, db, mock_client, [("gcp", google)])
    told, logged = [], []
    orch.notifier = SimpleNamespace(
        notify=lambda kind, title, body="", ref=None: told.append((kind, title, body)))
    orch.worklog = SimpleNamespace(
        record=lambda title, lines: logged.append((title, lines)))
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(orchestrator_module.time, "monotonic", lambda: clock.now)
    box_id = await google.launch_instance("us-central1-a", "g2-standard-4", [], [],
                                          name="trainbox")
    launch_id = db.create_launch(
        requested_type="g2-standard-4", region="us-central1-a", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=71, provider="gcp")
    db.update_launch(launch_id, status="active", lambda_instance_id=box_id,
                     launched_at="2026-12-26T10:00:00+00:00",
                     active_at="2026-12-26T10:05:00+00:00")
    box = google.instances[box_id]
    box.disk_gb = 200

    def turn_off():
        box.status, box.turned_off = "terminated", True

    def turn_on():
        box.status, box.turned_off = "active", False

    yield SimpleNamespace(
        orch=orch, google=google, box=box, id=box_id, db=db, told=told,
        logged=logged, clock=clock, turn_off=turn_off, turn_on=turn_on,
        launch=lambda: db.get_launch(launch_id))
    await orch.shutdown()


async def fleet_after(rig, seconds):
    rig.clock.now += seconds
    return await rig.orch.fleet()


# -- what Google says ----------------------------------------------------------


@pytest.mark.parametrize("status, ours, off", [
    ("RUNNING", "active", False),
    ("STOPPING", "terminated", None),       # on its way: off, or deleted
    ("SUSPENDING", "terminated", None),
    ("TERMINATED", "terminated", True),
    ("SUSPENDED", "terminated", True),
    ("STOPPED", "terminated", True),
    ("DEPROVISIONING", "terminated", None),  # this one was "booting"
])
def test_what_google_calls_terminated_is_turned_off(status, ours, off):
    def disk(gb, goes_with_it):
        return SimpleNamespace(disk_size_gb=gb, auto_delete=goes_with_it,
                               boot=goes_with_it, device_name="d")
    info = RealGCPProvider("p", "us-central1-a")._to_info(SimpleNamespace(
        name="trainbox", status=status, network_interfaces=[],
        disks=[disk(200, True), disk(500, False)],
        machine_type="zones/us-central1-a/machineTypes/g2-standard-4"),
        "us-central1-a")
    assert (info.status, info.turned_off) == (ours, off)
    # The data volume is kept when the machine is deleted: it is not counted.
    assert info.disk_gb == 200
    assert info.is_running is (ours == "active")


# -- the list, and the bell -----------------------------------------------------


async def test_it_stays_on_the_page_with_what_its_disk_costs(rig):
    assert (await rig.orch.fleet())["turned_off"] == []
    rig.turn_off()
    fleet = await rig.orch.fleet()
    assert fleet["instances"] == []
    [row] = fleet["turned_off"]
    assert (row["id"], row["name"], row["provider"]) == (rig.id, "trainbox", "gcp")
    assert (row["disk_gb"], row["disk_usd_per_month"]) == (200, 20.0)
    # The GPU costs nothing since then.
    assert rig.launch()["status"] == "terminated"
    assert rig.launch()["terminated_at"]


async def test_a_disk_of_unknown_size_gets_no_price(rig):
    rig.box.disk_gb = None
    rig.turn_off()
    [row] = (await rig.orch.fleet())["turned_off"]
    assert (row["disk_gb"], row["disk_usd_per_month"]) == (None, None)
    await fleet_after(rig, 61)
    assert "but its disk still does. Its files" in rig.told[0][2]


async def test_the_bell_says_it_once(rig):
    await rig.orch.fleet()
    rig.turn_off()
    await rig.orch.fleet()
    await fleet_after(rig, 30)
    assert rig.told == []
    for _ in range(3):
        await fleet_after(rig, 31)
    [(kind, title, body)] = rig.told
    assert kind == "instance_gone"
    assert title.endswith("was turned off, not deleted")
    assert "its 200 GB disk still does, about $20 a month" in body


async def test_a_machine_that_vanished_rings_too(rig):
    await rig.orch.fleet()
    del rig.google.instances[rig.id]
    assert (await rig.orch.fleet())["turned_off"] == []
    await fleet_after(rig, 61)
    [(kind, title, body)] = rig.told
    assert (kind, title) == ("instance_gone", "g2-standard-4 is gone")
    assert "Manifold did not end it" in body


async def test_one_that_is_back_at_once_rings_no_bell(rig):
    """One answer lacked it, or it was only started again."""
    rig.turn_off()
    await rig.orch.fleet()
    rig.turn_on()
    fleet = await fleet_after(rig, 61)
    assert [i["id"] for i in fleet["instances"]] == [rig.id]
    assert fleet["turned_off"] == []
    assert rig.launch()["status"] == "active"
    await fleet_after(rig, 61)
    assert rig.told == []


async def test_while_it_goes_down_nobody_knows_which(rig):
    """A shutdown can take longer than a minute. "It is gone" was wrong then,
    and so would be deleting it."""
    await rig.orch.fleet()
    rig.box.status, rig.box.turned_off = "terminated", None
    assert (await rig.orch.fleet())["turned_off"] == []
    await fleet_after(rig, 90)
    assert rig.told == []
    with pytest.raises(TurnedOff, match="is shutting down"):
        await rig.orch.terminate(rig.id)
    rig.turn_off()
    await fleet_after(rig, 5)
    assert [title for _, title, _ in rig.told] == [
        "g2-standard-4 was turned off, not deleted"]


async def test_a_silent_cloud_is_no_proof(rig, monkeypatch):
    del rig.google.instances[rig.id]
    await rig.orch.fleet()

    async def fails(*, fresh=False):
        raise RuntimeError("503")
    with monkeypatch.context() as patch:
        patch.setattr(rig.google, "list_instances", fails)
        await fleet_after(rig, 120)
        assert rig.told == []
    await fleet_after(rig, 1)
    assert len(rig.told) == 1


async def test_what_manifold_ended_itself_rings_no_bell(rig):
    await rig.orch.fleet()
    await rig.orch.terminate(rig.id, force=True)
    await rig.orch.fleet()
    await fleet_after(rig, 120)
    assert rig.told == []
    # The same when one answer had lacked the machine just before that.
    rig.db.update_launch(rig.launch()["id"], status="active", terminated_at=None)
    await rig.orch.fleet()
    await rig.orch.terminate(rig.id, force=True)
    await fleet_after(rig, 120)
    assert rig.told == []


# -- deleting it -----------------------------------------------------------------


async def test_it_is_not_deleted_with_files_that_nobody_can_see(rig):
    rig.turn_off()
    await rig.orch.fleet()
    with pytest.raises(TurnedOff) as refused:
        await rig.orch.terminate(rig.id)
    assert "nothing was deleted" in str(refused.value)
    assert rig.id in rig.google.instances and rig.box.turned_off
    # A model reads the same sentence, not "0 file(s) could not be saved".
    assert _guard_message(refused.value) == str(refused.value)


async def test_nor_when_it_was_turned_off_a_moment_ago(rig):
    """The connection is dead and nobody has asked the cloud since."""
    await rig.orch.fleet()
    rig.turn_off()
    with pytest.raises(TurnedOff):
        await rig.orch.terminate(rig.id)
    assert rig.box.turned_off


async def test_a_running_one_that_cannot_be_looked_at_is_still_ended(rig):
    await rig.orch.fleet()
    assert (await rig.orch.terminate(rig.id))["terminated"]
    assert rig.box.status == "terminated"


async def test_force_deletes_it_and_the_gpu_ended_when_it_was_turned_off(rig):
    rig.turn_off()
    await rig.orch.fleet()
    ended = rig.launch()["terminated_at"]
    assert len(rig.logged) == 1
    await rig.orch.terminate(rig.id, force=True)
    assert (await rig.orch.fleet())["turned_off"] == []
    assert rig.launch()["terminated_at"] == ended
    assert len(rig.logged) == 1          # one lifetime, one entry


# -- who ends machines by themselves ------------------------------------------------


class _Off:
    """The orchestrator of a machine that is turned off."""

    async def terminate(self, instance_id, **_):
        raise TurnedOff(instance_id)


async def test_a_job_whose_machine_was_turned_off_is_done():
    moves = []
    dispatcher = SimpleNamespace(
        orchestrator=_Off(), _job_instance_id=lambda job: "box",
        db=SimpleNamespace(get_launch=lambda _id: {"status": "active"}),
        _transition=lambda job, to, **kw: moves.append((to, kw["detail"])))
    await Dispatcher._auto_terminate(dispatcher, {"id": "j", "launch_id": "l"})
    [(to, detail)] = moves
    assert to == "done"
    assert "turned off" in detail


def test_it_counts_as_a_refusal_for_whoever_knows_only_those():
    assert issubclass(TurnedOff, TerminationBlocked)
