"""Capacity watches: notify when a wanted type/region gains capacity, and
optionally auto-launch through the guarded pipeline."""

import asyncio
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import IdleSettings, LaunchPolicy, TaskSettings, WatchSettings
from app.dispatcher import Dispatcher, _places
from app.lambda_api import (INSUFFICIENT_CAPACITY, REGION_NAMES, LambdaAPIError,
                            MockLambdaClient)
from app.main import create_app
from app.orchestrator import LaunchRejected, Orchestrator
from app.providers.base import ProviderUnreachable
from app.task_queue import SQLiteTaskQueue
from tests.conftest import launch_calls, make_settings, mock_connect_fn

# As the bell says it (Phase 560), and not "gpu_1x_a10 in us-east-1".
A10 = f"{MockLambdaClient().instance_types['gpu_1x_a10'].description} in Virginia, USA (us-east-1)"


def wait_until(predicate, timeout=8.0, interval=0.02, message="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for {message}")


def make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                   auto_launch_enabled=False):
    settings = make_settings(
        tmp_path,
        tasks=TaskSettings(poll_seconds=0.02),
        idle=IdleSettings(timeout_seconds=60, poll_seconds=10),  # inert here
        watches=WatchSettings(poll_seconds=0.05,
                              auto_launch_enabled=auto_launch_enabled),
    )
    return create_app(
        settings,
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
    )


def test_a_watch_for_any_region_says_where_it_became_free(
    tmp_path, mock_client, mock_storage, mock_sidecar
):
    """Phase 556. Somebody without files does not care where, and had to pick one of
    18 regions and hope."""
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar)
    with TestClient(app) as client:
        def ask(**more):
            return client.post("/watches", json={"instance_type": "gpu_1x_gh200", **more})

        def now():
            return client.get("/watches").json()["watches"][0]

        watch = ask().json()["watch"]
        assert (watch["region"], watch["free_in"]) == (None, None)
        wait_until(lambda: now()["last_checked"], message="the first look")
        assert now()["status"] == "watching"
        mock_client.instance_types["gpu_1x_gh200"].regions_with_capacity = [
            "us-west-2", "somewhere-new"]
        wait_until(lambda: now()["status"] == "available", message="capacity to be seen")
        assert now()["free_in"] == ["us-west-2", "somewhere-new"] and now()["region"] is None
        bell = client.get("/notifications").json()["notifications"][0]
        assert bell["title"].endswith(" is free")
        assert bell["body"] == ("In Arizona, USA (us-west-2) and somewhere-new. Launch it "
                                "on the Machines page while it lasts.")
        said = [e["detail"] for e in client.get("/audit").json()["entries"]]
        assert any("gpu_1x_gh200 in any region" in one for one in said)
        assert any("gpu_1x_gh200 in us-west-2, somewhere-new" in one for one in said)

        launches = ask(auto_launch=True, filesystem="manifold-data")
        assert launches.status_code == 400 and "name that region" in launches.json()["detail"]
        assert ask(region=" ").status_code == 422


def test_many_places_are_counted():
    codes = list(REGION_NAMES)
    assert _places(["x"]) == "x" and _places(["a", "b", "c"]) == "a, b and c"
    assert _places(codes).endswith(f" and {len(codes) - 4} more")


def test_watch_flips_to_available_when_capacity_appears(
    tmp_path, mock_client, mock_storage, mock_sidecar
):
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar)
    with TestClient(app) as client:
        # gh200 starts out of capacity everywhere (empty region list).
        resp = client.post("/watches", json={
            "instance_type": "gpu_1x_gh200", "region": "us-east-1",
        })
        assert resp.status_code == 201
        watch_id = resp.json()["watch"]["id"]

        # A few polls: still watching.
        time.sleep(0.2)
        watch = next(w for w in client.get("/watches").json()["watches"]
                     if w["id"] == watch_id)
        assert watch["status"] == "watching"
        assert watch["last_checked"] is not None

        # Capacity appears (Lambda-side event, simulated on the mock).
        mock_client.instance_types["gpu_1x_gh200"].regions_with_capacity = [
            "us-east-1"
        ]
        watch = wait_until(
            lambda: (w := next(
                w for w in client.get("/watches").json()["watches"]
                if w["id"] == watch_id
            ))["status"] == "available" and w,
            message="watch to flip to available",
        )
        assert watch["triggered_at"] is not None

        # A watch WITHOUT auto-launch IS this notification (it was silent
        # before: the hook existed but was never wired to the bell).
        notes = client.get("/notifications").json()["notifications"]
        assert any(n["kind"] == "capacity_available" for n in notes)


def test_watch_wrong_region_does_not_trigger(
    tmp_path, mock_client, mock_storage, mock_sidecar
):
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar)
    with TestClient(app) as client:
        watch_id = client.post("/watches", json={
            "instance_type": "gpu_1x_gh200", "region": "us-west-1",
        }).json()["watch"]["id"]
        # Capacity appears — but only in us-east-1.
        mock_client.instance_types["gpu_1x_gh200"].regions_with_capacity = [
            "us-east-1"
        ]
        time.sleep(0.3)
        watch = next(w for w in client.get("/watches").json()["watches"]
                     if w["id"] == watch_id)
        assert watch["status"] == "watching"     # region must match exactly


def test_auto_launch_goes_through_guards(
    tmp_path, mock_storage, mock_sidecar
):
    """Auto-launch uses request_launch, so the budget guard applies: a watch
    on an over-budget type is refused (Phase 330), and one that was set before
    the budget changed sees capacity but is refused the launch."""
    mock_client = MockLambdaClient()
    mock_client.instance_types["gpu_8x_h100_sxm5"].regions_with_capacity = []
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                         auto_launch_enabled=True)
    with TestClient(app) as client:
        wanted = {"instance_type": "gpu_8x_h100_sxm5",  # $31.92/hr >> $4 budget
                  "region": "us-east-1", "filesystem": "manifold-data",
                  "auto_launch": True}
        refused = client.post("/watches", json=wanted)
        assert refused.status_code == 409
        assert "never launch" in refused.json()["detail"]
        assert "Budget guard" in refused.json()["detail"]
        only_told = client.post("/watches", json={**wanted, "auto_launch": False})
        assert only_told.status_code == 201
        watch_id = app.state.orchestrator.db.create_watch(
            **wanted, created_by="local", provider="lambda")

        mock_client.instance_types["gpu_8x_h100_sxm5"].regions_with_capacity = [
            "us-east-1"
        ]
        wait_until(
            lambda: next(
                w for w in client.get("/watches").json()["watches"]
                if w["id"] == watch_id
            )["status"] == "available",
            message="watch trigger",
        )
        time.sleep(0.2)  # give any (wrong) launch a chance to happen
        # The guard held: capacity was seen, nothing launched.
        assert mock_client.launch_calls == []
        actions = [r["action"] for r in app.state.orchestrator.db._execute(
            "SELECT action FROM audit_log ORDER BY id"
        ).fetchall()]
        assert "watch_auto_launch_rejected" in actions


def test_auto_launch_launches_within_budget(
    tmp_path, mock_storage, mock_sidecar
):
    mock_client = MockLambdaClient()
    mock_client.instance_types["gpu_1x_a10"].regions_with_capacity = []
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                         auto_launch_enabled=True)
    with TestClient(app) as client:
        watch_id = client.post("/watches", json={
            "instance_type": "gpu_1x_a10",
            "region": "us-east-1",
            "filesystem": "manifold-data",
            "auto_launch": True,
        }).json()["watch"]["id"]

        mock_client.instance_types["gpu_1x_a10"].regions_with_capacity = [
            "us-east-1"
        ]
        wait_until(
            lambda: next(
                w for w in client.get("/watches").json()["watches"]
                if w["id"] == watch_id
            )["status"] == "launched",
            message="auto-launch",
        )
        assert len(launch_calls(mock_client)) == 1
        assert mock_client.launch_calls[0]["instance_type"] == "gpu_1x_a10"
        [launch] = app.state.orchestrator.db.list_launches()
        assert launch["purpose"] == "launched by a capacity watch"


# -- what comes of the launch (Phase 274) ---------------------------------------

TAKEN = LambdaAPIError(INSUFFICIENT_CAPACITY, "Not enough capacity")


@pytest.fixture
def rig(tmp_path, db):
    """A watch for an A10 that is free, and the bell. The clock is the watch's
    own `triggered_at`; every look is asked for by the test."""
    cloud = MockLambdaClient()
    orch = Orchestrator(
        make_settings(tmp_path, watches=WatchSettings(auto_launch_enabled=True),
                      launch=LaunchPolicy(max_attempts=1, backoff_base_seconds=0,
                                          boot_poll_seconds=0.01)),
        cloud, db, connect_fn=mock_connect_fn)
    d = Dispatcher(orch.settings, orch, SQLiteTaskQueue(db), {}, db, cloud)
    told = []
    d.notifier = SimpleNamespace(notify=lambda kind, title, body="", ref=None:
                                 told.append((title, body)))
    watch_id = db.create_watch(instance_type="gpu_1x_a10", region="us-east-1",
                               filesystem="manifold-data", auto_launch=True)

    async def look():
        """One look, and then whatever launch it started, to its end or machine."""
        await d._check_watches()
        launch = db.get_launch(db.get_watch(watch_id)["launch_id"] or "")
        if launch:
            for _ in range(500):
                launch = db.get_launch(launch["id"])
                if launch["lambda_instance_id"] or launch["status"] == "failed":
                    break
                await asyncio.sleep(0.01)
        d._settle_watch_launches()
        return db.get_watch(watch_id)

    return SimpleNamespace(cloud=cloud, orch=orch, d=d, db=db, told=told, look=look,
                           watch_id=watch_id, free=cloud.instance_types["gpu_1x_a10"])


async def test_the_bell_rings_when_there_is_a_machine(rig):
    watch = await rig.look()
    assert watch["status"] == "launched"
    assert rig.told == [(f"Your watch got a {A10}",
                         "It is starting, and costs $1.29 an hour until it is ended.")]
    assert (await rig.look())["status"] == "launched" and len(rig.cloud.launch_calls) == 1
    await rig.orch.shutdown()


async def test_a_watch_goes_on_when_somebody_else_was_faster(rig):
    """It said "launched" and was over, with no machine and no word."""
    rig.cloud.scripted_launch_errors = [TAKEN] * 9
    watch = await rig.look()
    assert (watch["status"], watch["detail"]) == ("watching", "somebody else was faster")
    assert rig.told == []
    tries = len(rig.cloud.launch_calls)
    await rig.look()                    # the catalog still says "free": not at once
    assert len(rig.cloud.launch_calls) == tries
    rig.free.regions_with_capacity, regions = [], rig.free.regions_with_capacity
    await rig.look()                    # now it knows better, and then a new one is free
    rig.free.regions_with_capacity = regions
    rig.cloud.scripted_launch_errors = []
    assert (await rig.look())["status"] == "launched" and len(rig.told) == 1
    await rig.orch.shutdown()


async def test_it_tries_again_after_ten_minutes_all_the_same(rig):
    rig.cloud.scripted_launch_errors = [TAKEN] * 9
    await rig.look()
    rig.cloud.scripted_launch_errors = []
    past = (datetime.now(timezone.utc) - timedelta(seconds=601)).isoformat()
    rig.db.update_watch(rig.watch_id, triggered_at=past)
    assert (await rig.look())["status"] == "launched"
    await rig.orch.shutdown()


@pytest.mark.parametrize("error", [
    ProviderUnreachable("no answer"), LambdaAPIError("internal", "no answer", status=500)])
async def test_a_cloud_that_does_not_answer_does_not_end_a_watch(rig, monkeypatch, error):
    """The watch's own look at the catalog is answered, the launch's is not."""
    real, asked = rig.cloud.list_instance_types, []

    async def once():
        asked.append(1)
        if len(asked) > 1:
            raise error
        return await real()
    monkeypatch.setattr(rig.cloud, "list_instance_types", once)
    watch = await rig.look()
    assert len(asked) > 1 and watch["status"] == "watching", watch
    assert "no answer" in watch["detail"]
    assert rig.told == [] and rig.cloud.launch_calls == []


async def test_a_watch_that_is_cancelled_during_the_look_launches_nothing(
        rig, monkeypatch):
    real = rig.cloud.list_instance_types

    async def cancelled_meanwhile():
        rig.db.update_watch(rig.watch_id, status="cancelled")
        return await real()
    monkeypatch.setattr(rig.cloud, "list_instance_types", cancelled_meanwhile)
    assert (await rig.look())["status"] == "cancelled"
    assert rig.cloud.launch_calls == [] and rig.told == []


@pytest.mark.parametrize("end, says", [
    (LaunchRejected(503, "no answer", "provider"), []),
    (LaunchRejected(409, "One instance runs already.", "concurrency"), []),
    (None, [f"{A10} is being launched all the same"])])
async def test_one_cancelled_during_its_launch_stays_cancelled(
        rig, monkeypatch, end, says):
    async def request(**_):
        rig.db.update_watch(rig.watch_id, status="cancelled")
        if end:
            raise end
        return {"id": "l-1"}
    monkeypatch.setattr(rig.orch, "request_launch", request)
    assert (await rig.look())["status"] == "cancelled"
    assert [title for title, _ in rig.told] == says


async def test_a_refusal_is_said(rig, monkeypatch):
    """The bell had said "Auto-launching", and only the audit log knew better."""
    async def refused(**_):
        raise LaunchRejected(409, "One instance runs already.", "concurrency")
    monkeypatch.setattr(rig.orch, "request_launch", refused)
    watch = await rig.look()
    assert (watch["status"], watch["detail"]) == ("available", "One instance runs already.")
    [(title, body)] = rig.told
    assert title == f"{A10} was free, and was not launched"
    assert body.startswith("One instance runs already. The watch is over")


@pytest.mark.parametrize("launch, status, rings", [
    (dict(status="failed", error="Your quota is 0."), "failed", 1),
    (dict(status="failed", error="launch was interrupted by a backend restart before "
          "an instance was created; relaunch it"), "watching", 0),
    (dict(status="terminated"), "cancelled", 0),            # a person cancelled it
    (dict(status="terminated", lambda_instance_id="i-1"), "launched", 0),   # and ended
    (dict(status="failed", create_unconfirmed_at="2026-12-27T00:00:00+00:00",
          error="No answer"), "launching", 0),              # maybe there is a machine
    (dict(status="retrying", error="attempt 1: no capacity"), "launching", 0)])
async def test_the_other_ends_of_a_launch(rig, launch, status, rings):
    row = rig.db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        connection_mode="direct-ssh", hourly_rate_cents=129)
    rig.db.update_launch(row, **launch)
    rig.db.update_watch(rig.watch_id, status="launching", launch_id=row)
    rig.d._settle_watch_launches()
    assert rig.db.get_watch(rig.watch_id)["status"] == status
    assert len(rig.told) == rings
    assert not rings or "Your quota is 0. The watch is over." in rig.told[0][1]


def test_auto_launch_config_kill_switch(
    tmp_path, mock_storage, mock_sidecar
):
    """auto_launch on the watch but disabled in config -> notify only."""
    mock_client = MockLambdaClient()
    mock_client.instance_types["gpu_1x_a10"].regions_with_capacity = []
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                         auto_launch_enabled=False)
    with TestClient(app) as client:
        watch_id = client.post("/watches", json={
            "instance_type": "gpu_1x_a10",
            "region": "us-east-1",
            "filesystem": "manifold-data",
            "auto_launch": True,
        }).json()["watch"]["id"]
        mock_client.instance_types["gpu_1x_a10"].regions_with_capacity = [
            "us-east-1"
        ]
        wait_until(
            lambda: next(
                w for w in client.get("/watches").json()["watches"]
                if w["id"] == watch_id
            )["status"] == "available",
            message="watch trigger",
        )
        time.sleep(0.15)
        assert mock_client.launch_calls == []


def test_watch_validation(client):
    assert client.post("/watches", json={
        "instance_type": "gpu_1x_nonsense", "region": "us-east-1",
    }).status_code == 400
    # auto_launch needs a filesystem, and its region must match.
    assert client.post("/watches", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "auto_launch": True,
    }).status_code == 400
    assert client.post("/watches", json={
        "instance_type": "gpu_1x_a10", "region": "us-west-1",
        "filesystem": "manifold-data", "auto_launch": True,
    }).status_code == 400


def test_a_watch_may_be_set_while_there_is_no_room(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    """The machine that runs now may be gone when the watched one is free."""
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                         auto_launch_enabled=True)
    with TestClient(app) as client:
        client.post("/instances", json={
            "instance_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": "manifold-data"})
        set_ = client.post("/watches", json={
            "instance_type": "gpu_1x_gh200", "region": "us-east-1",
            "filesystem": "manifold-data", "auto_launch": True})
        assert set_.status_code == 201, set_.text


def test_cancel_watch(client):
    watch_id = client.post("/watches", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
    }).json()["watch"]["id"]
    resp = client.delete(f"/watches/{watch_id}")
    assert resp.json()["watch"]["status"] == "cancelled"
