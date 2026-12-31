"""Phase 581: somebody ended a machine, and Manifold ended first.

Saving its files can take longer than the minute that a quit waits, and nothing
had written the request down. The machine ran on, and nobody ended it.
"""

import asyncio
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import orchestrator as orchestrator_module
from app.connections import ConnectionState
from app.data_safety import summarize
from app.main import create_app
from app.orchestrator import HomeFilesAtRisk, TerminationBlocked
from app.providers.base import ProviderUnreachable
from tests.conftest import mock_connect_fn, wait_for_launch_status
from tests.test_asleep import box  # noqa: F401 - a fixture
from tests.test_clusters_multinode import FakeConn
from tests.test_reconcile import _live_instance, _orchestrator, _seed

SAVED = {"files_found": 1, "check_error": None, "unsaved": [],
         "synced_to": "/lambda/nfs/disk/backup/"}
UNSAVED = SAVED | {"unsaved": [{"path": "/x/model.pt", "size_bytes": 5}]}
NO_HOME = {"count": 0, "size_bytes": 0, "files": [], "check_error": None}


@pytest.fixture
async def rig(settings, db, mock_client, monkeypatch):
    """A machine of the owner's, and as many backends on it as a test starts."""
    monkeypatch.setattr(orchestrator_module, "ENDING_LOOKS_EVERY_SECONDS", 0.01)
    iid = await _live_instance(mock_client)
    launch = _seed(db, iid, "active", launched_at="2026-12-30T10:00:00+00:00")
    db._execute("UPDATE launches SET created_by = 'owner'")
    told, made, here = [], [], []

    def backend(*, state=ConnectionState.CONNECTED, report=SAVED, home=NO_HOME, saves=None):
        orch = _orchestrator(settings, db, mock_client)
        orch.notifier = SimpleNamespace(
            notify=lambda kind, title, body="", ref=None: told.append((kind, title, body)))
        orch.connections[iid] = FakeConn(state=state)

        async def rescue(_):
            here.extend(orch._save_here)
            if saves is not None:
                await saves.wait()
            return report

        async def look(_):
            return home
        orch.rescue, orch._look_in_home = rescue, look
        made.append(orch)
        return orch

    async def is_over(orch):
        await asyncio.wait_for(asyncio.gather(*orch._left_endings.values()), 5)

    yield SimpleNamespace(
        id=iid, db=db, cloud=mock_client, told=told, saved_here=here,
        backend=backend, is_over=is_over,
        launch=lambda: db.get_launch(launch),
        runs=lambda: mock_client.instances[iid].status == "active",
        audit=lambda: [e["action"] for e in db.list_audit(limit=50)])
    for orch in made:
        await orch.shutdown()


async def cut_short(rig, *, closing=True, **asked):
    """The first backend, stopped while it saves the files."""
    first = rig.backend(saves=asyncio.Event())
    task = asyncio.create_task(first.terminate(rig.id, **{"caller": "owner"} | asked))
    await asyncio.sleep(0.02)
    first.closing = closing
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert rig.runs() and rig.launch()["status"] == "active"


# -- it goes on --------------------------------------------------------------------


async def test_the_next_start_goes_on_with_it(rig):
    await cut_short(rig, lose_home_files=True, save_here=True, reason="done for today")
    [row] = rig.db.endings()
    assert (row["asked_by"], row["sent_at"]) == ("owner", None)
    second = rig.backend()
    second.finish_endings()
    await rig.is_over(second)
    assert not rig.runs() and rig.launch()["status"] == "terminated"
    assert rig.db.endings() == [] and rig.saved_here == [rig.id, rig.id]
    [(kind, title, body)] = rig.told
    assert (kind, title.endswith(" is ended now")) == ("ran_unwatched", True)
    assert summarize(SAVED) in body
    assert "termination_goes_on" in rig.audit()


async def test_asked_twice_it_is_ended_once(rig):
    await cut_short(rig)
    await cut_short(rig, save_here=True)
    assert len(rig.db.endings()) == 2
    second = rig.backend()
    second.finish_endings()
    await rig.is_over(second)
    assert not rig.runs() and rig.db.endings() == [] and len(rig.told) == 1


async def test_stopped_again_it_stays_written_down(rig):
    await cut_short(rig)
    second = rig.backend(saves=asyncio.Event())
    second.finish_endings()
    await asyncio.sleep(0.05)
    await second.shutdown()
    assert rig.runs() and rig.told == []
    third = rig.backend()
    third.finish_endings()
    await rig.is_over(third)
    assert not rig.runs() and rig.db.endings() == []


async def test_it_waits_until_it_can_save_the_files(rig):
    await cut_short(rig)
    second = rig.backend(state=ConnectionState.RECONNECTING)
    second.finish_endings()
    await asyncio.sleep(0.05)
    assert rig.runs()
    second.connections[rig.id].state = ConnectionState.CONNECTED
    await rig.is_over(second)
    assert not rig.runs()


@pytest.mark.parametrize("listed, runs", [(True, "still runs"), (False, "may still run")])
async def test_without_a_connection_it_says_so(rig, monkeypatch, listed, runs):
    monkeypatch.setattr(orchestrator_module, "ENDING_WAITS_SECONDS", 0.03)
    await cut_short(rig)
    second = rig.backend(state=ConnectionState.RECONNECTING)
    second._live_ids = {rig.id} if listed else None        # no cloud has answered yet
    second.finish_endings()
    await rig.is_over(second)
    assert rig.runs() and rig.db.endings() == []
    [(_, title, body)] = rig.told
    assert title.endswith(f" {runs}")
    assert "it has no connection to it" in body and "It costs $1.29 an hour." in body


async def test_with_nothing_to_save_it_needs_no_connection(rig):
    await cut_short(rig)
    rig.db._execute("UPDATE endings SET choices = replace(choices, '\"force\": false', "
                    "'\"force\": true')")
    second = rig.backend(state=ConnectionState.RECONNECTING)
    second._live_ids = {rig.id}
    second.finish_endings()
    await rig.is_over(second)
    assert not rig.runs() and "nothing was saved, as asked" in rig.told[0][2]


async def test_files_that_nobody_was_asked_about_keep_it(rig):
    await cut_short(rig, lose_home_files=False)
    second = rig.backend(home=NO_HOME | {"count": 3, "size_bytes": 2_000})
    second._live_ids = {rig.id}
    second.finish_endings()
    await rig.is_over(second)
    assert rig.runs() and rig.db.endings() == []
    [(_, title, body)] = rig.told
    assert title.endswith(" still runs")
    assert "3 file(s), 2.0 KB, in the home folder, would be deleted with it" in body


# -- what is not written down ---------------------------------------------------------


async def test_somebody_who_stops_it_is_not_overruled(rig):
    await cut_short(rig, closing=False)
    assert rig.db.endings() == []


@pytest.mark.parametrize("what, refused", [
    ({"home": NO_HOME | {"count": 1}}, HomeFilesAtRisk),
    ({"report": UNSAVED}, TerminationBlocked)])
async def test_a_refusal_is_an_answer(rig, what, refused):
    with pytest.raises(refused):
        await rig.backend(**what).terminate(rig.id, caller="owner", lose_home_files=False)
    assert rig.runs() and rig.db.endings() == []


async def test_manifolds_own_ones_are_decided_again(rig):
    """The idle check or a job's end: whether it still holds is looked at anew."""
    await cut_short(rig, caller=None)
    second = rig.backend()
    second._live_ids = {rig.id}
    second.finish_endings()
    await rig.is_over(second)
    assert rig.runs() and rig.db.endings() == [] and rig.told == []


async def test_a_full_disk_does_not_keep_it_running(rig, monkeypatch):
    def full(*_, **__):
        raise sqlite3.OperationalError("database or disk is full")
    for name in ("begin_ending", "ending_sent", "forget_ending"):
        monkeypatch.setattr(rig.db, name, full)
    await rig.backend().terminate(rig.id, caller="owner")
    assert not rig.runs()


# -- its cloud ended it, and nobody heard ----------------------------------------------


async def unheard(rig, monkeypatch, *, carried_out=True):
    orch, real = rig.backend(), rig.cloud.terminate_instance

    async def terminate(instance_id):
        if carried_out:
            await real(instance_id)
        raise ProviderUnreachable("no answer")
    monkeypatch.setattr(rig.cloud, "terminate_instance", terminate)
    with pytest.raises(ProviderUnreachable):
        await orch.terminate(rig.id, caller="owner")
    [row] = rig.db.endings()
    assert row["asked_by"] is None and row["sent_at"]      # not asked again by itself
    return orch, row


async def test_an_ending_without_an_answer_was_ours(rig, monkeypatch):
    orch, row = await unheard(rig, monkeypatch)
    monkeypatch.setattr(orchestrator_module, "SAY_IT_ENDED_SECONDS", 0)
    await orch.fleet()
    await orch.fleet()
    assert rig.launch()["status"] == "terminated"
    assert rig.launch()["terminated_at"] == row["sent_at"]
    assert "instance_terminated" in rig.audit()
    assert "external_termination_detected" not in rig.audit()
    assert rig.told == [] and rig.db.endings() == []


async def test_one_that_runs_on_was_not_ended_by_that(rig, monkeypatch):
    orch, _ = await unheard(rig, monkeypatch, carried_out=False)
    await orch.fleet()
    assert rig.db.endings()                         # the answer may only be late
    rig.db._execute("UPDATE endings SET sent_at = '2026-12-30T10:00:00+00:00'")
    await orch.fleet()
    assert rig.db.endings() == [] and rig.launch()["status"] == "active"
    rig.cloud.instances[rig.id].status = "terminated"
    await orch.fleet()
    assert "external_termination_detected" in rig.audit()


# -- closing and opening the app ------------------------------------------------------------


def test_closing_says_which_machines_are_not_ended(box):  # noqa: F811
    box.db.update_launch(box.launch_id, launched_at="2026-12-30T10:00:00+00:00")
    box.d.say_what_is_not_ended(ping=True)
    assert box.told == []                                  # nobody asked
    box.db.begin_ending("i-1", asked_by="owner", force=False)
    box.d.say_what_runs_on(ping=True)
    assert box.told == []                                  # not "nothing ends it"
    box.d.say_what_is_not_ended(ping=True)
    [(kind, title, body)] = box.told
    assert (kind, title) == ("ran_unwatched", "gpu_1x_a10 is not ended yet")
    assert body.endswith("goes on when you open it again. Until then it costs $1.29 an hour.")


def test_the_app_goes_on_with_it_when_it_starts(client, settings, mock_client, mock_storage,
                                                mock_sidecar, tmp_path):
    launch = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data"}).json()["launch"]["id"]
    iid = wait_for_launch_status(client, launch, "active")["lambda_instance_id"]
    client.app.state.orchestrator.db.begin_ending(
        iid, asked_by="api", force=False, lose_home_files=True, save_here=False, reason="")
    again = create_app(settings, lambda_client=mock_client, connect_fn=mock_connect_fn,
                       storage_factory=lambda fs: mock_storage,
                       sidecar_factory=lambda conn: mock_sidecar,
                       notification_sender=lambda *_: None, env_path=tmp_path / ".env")
    with TestClient(again) as second:
        wait_for_launch_status(second, launch, "terminated")
        rung = second.get("/notifications").json()["notifications"]
        assert any(n["title"].endswith("is ended now") for n in rung)
