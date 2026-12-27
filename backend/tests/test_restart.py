"""Phase 264: a machine that does not answer can be restarted from here.

Ending it was the only thing Manifold could do about a hung machine, and that
deletes its files.
"""

import asyncio
import inspect
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from app import orchestrator as orchestrator_module
from app.connections import ConnectionState
from app.lambda_api import LambdaAPIError, MockLambdaClient, RealLambdaClient
from app.orchestrator import Orchestrator, RestartRefused, TerminationRefused
from app.providers.base import ProviderError, ProviderUnreachable
from app.providers.gcp_provider import MockGCPProvider, RealGCPProvider
from tests.conftest import make_settings, mock_connect_fn
from tests.test_safety_hook import launch_and_wait, wait_connected
from tests.test_shadeform_provider import (
    INFO, INSTANCE_ID, FakeShadeform, instance, ok, provider)


class Link:
    """A connection to a machine that has not answered for ten minutes."""

    def __init__(self):
        self.state = ConnectionState.RECONNECTING
        self.last_error = "no answer"
        self.no_answer_since = time.monotonic() - 600
        self.was_up = True
        self.restart_asked_at = None


class Awake:
    long = True

    def long_enough(self, _limit):
        return self.long


@pytest.fixture
def box(tmp_path, db):
    orch = Orchestrator(make_settings(tmp_path), MockLambdaClient(), db,
                        connect_fn=mock_connect_fn)
    orch.awake = Awake()
    launch = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        connection_mode="direct-ssh", hourly_rate_cents=129, created_by="mia")
    db.update_launch(launch, status="active", lambda_instance_id="i-1")
    orch.connections["i-1"] = Link()
    orch.asked = []
    orch.fails = None

    async def restart_instance(instance_id):
        orch.asked.append(instance_id)
        if orch.fails:
            raise orch.fails
    orch.client.restart_instance = restart_instance
    orch.launch_id = launch
    return orch


async def test_a_machine_that_hangs_is_restarted(box, db):
    assert await box.restart("i-1", caller="mia") == {
        "instance_id": "i-1", "restarting": True}
    assert box.asked == ["i-1"]
    link = box.connections["i-1"]
    assert link.restart_asked_at
    [row] = [e for e in db.list_audit() if e["action"] == "restart_instance"]
    assert row["actor"] == "mia" and "no answer for 10 min (no answer)" in row["detail"]
    # It is starting now. A second one would break that off.
    with pytest.raises(RestartRefused, match="less than two minutes"):
        await box.restart("i-1", caller="mia")
    assert box.asked == ["i-1"]


@pytest.mark.parametrize("change, why", [
    (lambda b: setattr(b.connections["i-1"], "state", ConnectionState.CONNECTED),
     "It answers"),
    (lambda b: setattr(b.connections["i-1"], "no_answer_since", time.monotonic() - 60),
     "less than two minutes"),
    (lambda b: setattr(b.awake, "long", False), "less than two minutes"),
    (lambda b: b.db.update_launch(b.launch_id, status="booting"), "still starting"),
    (lambda b: b.connections.clear(), "knows no running machine"),
])
async def test_when_it_is_not_restarted(box, change, why):
    change(box)
    with pytest.raises(RestartRefused, match=why):
        await box.restart("i-1", caller="mia")
    assert box.asked == []


async def test_somebody_elses_only_by_name(box):
    with pytest.raises(TerminationRefused, match="certain it should be restarted"):
        await box.restart("i-1", caller="agent")
    assert box.asked == []
    await box.restart("i-1", caller="agent", confirm_owner="mia")
    assert box.asked == ["i-1"]


async def test_one_from_outside_that_never_let_us_in(box):
    """It may work well, with an SSH key that Manifold does not have."""
    box.connections["i-9"] = Link()
    box.connections["i-9"].was_up = False
    with pytest.raises(RestartRefused, match="never let Manifold in"):
        await box.restart("i-9", caller="mia")
    box.connections["i-9"].was_up = True
    await box.restart("i-9", caller="mia")
    assert box.asked == ["i-9"]


async def test_a_refusal_of_the_cloud_can_be_tried_again_at_once(box):
    box.fails = LambdaAPIError(code="x", message="vm-action-in-progress", status=409)
    for _ in range(2):
        with pytest.raises(LambdaAPIError):
            await box.restart("i-1", caller="mia")
    assert len(box.asked) == 2 and box.connections["i-1"].restart_asked_at is None
    # A lost answer cannot: it may be restarting.
    box.fails = ProviderUnreachable("no answer")
    with pytest.raises(ProviderUnreachable):
        await box.restart("i-1", caller="mia")
    with pytest.raises(RestartRefused):
        await box.restart("i-1", caller="mia")


async def test_google_restarts_only_what_runs():
    google = MockGCPProvider()
    with pytest.raises(ProviderError):
        await google.restart_instance("gone")


async def test_what_google_is_asked(monkeypatch):
    from google.cloud import compute_v1
    sent = []

    class Client:
        def reset(self, **what):
            # As the real one takes it, or this raises.
            inspect.signature(compute_v1.InstancesClient.reset).bind(self, **what)
            sent.append(what)
            return SimpleNamespace(result=lambda timeout: None)
    google = RealGCPProvider("p", "us-central1-a", public_key_fn=lambda: "ssh-ed25519 AAAA t")

    async def find(instance_id):
        return (object(), "us-east1-c") if instance_id == "box" else None
    monkeypatch.setattr(google, "_find", find)
    monkeypatch.setattr(google, "_compute", lambda: SimpleNamespace(InstancesClient=Client))
    await google.restart_instance("box")
    assert sent == [{"project": "p", "zone": "us-east1-c", "instance": "box"}]
    with pytest.raises(ProviderError, match="no machine gone"):
        await google.restart_instance("gone")


async def test_what_shadeform_is_asked():
    restart = f"POST /instances/{INSTANCE_ID}/restart"
    fake = FakeShadeform({INFO: ok(instance()), restart: httpx.Response(200)})
    await provider(fake).restart_instance(INSTANCE_ID)
    assert len(fake.calls(restart)) == 1
    fake = FakeShadeform({INFO: ok(instance()), restart: httpx.Response(400, text="no")})
    with pytest.raises(ProviderError, match="refused restarting"):
        await provider(fake).restart_instance(INSTANCE_ID)
    # Somebody else's on the same account.
    fake = FakeShadeform({INFO: ok(instance(tags=[]))})
    with pytest.raises(ProviderError, match="will not restart it"):
        await provider(fake).restart_instance(INSTANCE_ID)
    assert fake.calls(restart) == []


async def test_what_lambda_is_asked():
    sent = []

    def answer(request):
        sent.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"data": {"restarted_instances": []}})
    client = RealLambdaClient("k", transport=httpx.MockTransport(answer))
    await client.restart_instance("i-1")
    assert sent == [("POST", "/api/v1/instance-operations/restart",
                     {"instance_ids": ["i-1"]})]


def test_the_route(client):
    instance_id = launch_and_wait(client)
    wait_connected(client, instance_id)
    answer = client.post(f"/instances/{instance_id}/restart")
    assert answer.status_code == 409 and "It answers" in answer.json()["detail"]
    row = next(i for i in client.get("/instances").json()["instances"]
               if i["id"] == instance_id)
    assert row["restart_asked_at"] is None


async def test_a_connection_knows_since_when_nobody_answers():
    from app.config import SSHSettings
    from app.connections import ManagedConnection
    closed = asyncio.Event()
    up = asyncio.Event()

    class Session:
        async def wait_closed(self):
            up.set()
            await closed.wait()

        def close(self):
            closed.set()

    async def connect():
        if closed.is_set():
            raise OSError("refused")
        return Session()
    conn = ManagedConnection("192.0.2.1", SSHSettings(), connect_fn=connect)
    conn.restart_asked_at = "2026-12-26T00:00:00+00:00"
    conn.start()
    try:
        assert conn.no_answer_since and not conn.was_up
        await asyncio.wait_for(up.wait(), 10)
        assert conn.was_up
        assert conn.no_answer_since is None and conn.restart_asked_at is None
        closed.set()
        while conn.no_answer_since is None:
            await asyncio.sleep(0.01)
    finally:
        await conn.close()


def test_two_minutes():
    assert orchestrator_module.RESTART_AFTER_SECONDS == 120


@pytest.mark.parametrize("cloud_says", ["unhealthy", "booting"])
async def test_a_machine_that_never_got_a_connection_can_be_restarted(box, db, cloud_says):
    """Its cloud never called it active, so Manifold never connected to it, and
    said that it knew no such machine (Phase 271)."""
    del box.connections["i-1"]
    box.client.instances["i-1"] = SimpleNamespace(
        id="i-1", name="m", status=cloud_says, ip=None, region="us-east-1", provider="lambda",
        instance_type="gpu_1x_a10", gpu_description="", hourly_rate_cents=129,
        file_system_names=[], is_running=True)
    [card] = await box.instances_with_state()
    assert card["connection_error"] == f"its cloud calls it {cloud_says}"
    with pytest.raises(RestartRefused, match="less than two minutes"):
        await box.restart("i-1", caller="mia")
    box.without_a_connection()["i-1"].no_answer_since -= 600
    await box.restart("i-1", caller="mia")
    assert box.asked == ["i-1"]
    [card] = await box.instances_with_state()
    assert card["restart_asked_at"]
    with pytest.raises(RestartRefused, match="less than two minutes"):      # a second click
        await box.restart("i-1", caller="mia")


async def test_one_that_boots_is_not_called_a_problem(box, db):
    del box.connections["i-1"]
    db.update_launch(box.launch_id, status="booting")
    box.client.instances["i-1"] = SimpleNamespace(
        id="i-1", name="m", status="booting", ip=None, region="us-east-1", provider="lambda",
        instance_type="gpu_1x_a10", gpu_description="", hourly_rate_cents=129,
        file_system_names=[], is_running=True)
    [card] = await box.instances_with_state()
    assert card["connection_error"] == "" and box.without_a_connection() == {}


async def test_a_cloud_that_misses_one_answer_does_not_start_the_time_again(box):
    """The idle timeout of a machine without a connection would never run out
    under a cloud that fails now and then."""
    del box.connections["i-1"]
    box.client.instances["i-1"] = SimpleNamespace(
        id="i-1", name="m", status="unhealthy", ip=None, region="us-east-1",
        provider="lambda", instance_type="gpu_1x_a10", gpu_description="",
        hourly_rate_cents=129, file_system_names=[], is_running=True)
    await box.instances_with_state()
    first = box.without_a_connection()["i-1"]
    lists = box.client.list_instances

    async def silent():
        raise LambdaAPIError("internal", "no answer", status=500)
    box.client.list_instances = silent
    box.clouds.changed("lambda")
    assert (await box.fleet())["clouds_not_answering"]
    assert box.without_a_connection()["i-1"] is first
    box.client.list_instances = lists
    box.client.instances.clear()                            # and now it is gone
    box.clouds.changed("lambda")
    await box.fleet()
    assert box.without_a_connection() == {}
