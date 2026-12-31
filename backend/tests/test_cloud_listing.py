"""Phase 137: a cloud that does not answer holds nobody up, and is not silence
about its instances.

In a real outage GET /instances took up to 185 seconds, because the clouds
were asked one after the other with no limit. And a cloud that failed was
skipped: its running, billing instances were missing from the list, and the
page said "No instances running. Nothing is billing."
"""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from app import cloud_listing
from app.cloud_listing import CloudListing
from app.lambda_api import LambdaAPIError
from app.orchestrator import Orchestrator
from app.providers.base import (ProviderAuthRefused, ProviderUnavailable,
                                ProviderUnreachable)
from app.providers.gcp_provider import MockGCPProvider, RealGCPProvider
from app.providers.lambda_provider import LambdaProvider
from app.providers.registry import ProviderRegistry
from tests.conftest import mock_connect_fn
from tests.test_reconcile import launch_connected


def boxes(*names) -> list:
    return [SimpleNamespace(id=name) for name in names]


class Cloud:
    """A cloud whose answers the test hands out."""

    def __init__(self, listed=()):
        self.listed = list(listed)
        self.error = None
        self.gate = None          # an unset event: it does not answer yet
        self.asked = 0

    async def list_instances(self, *, fresh=False):
        self.asked += 1
        listed = list(self.listed)
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return listed


def listing(clock=time.monotonic, **clouds) -> CloudListing:
    registry = ProviderRegistry()
    for name, cloud in clouds.items():
        registry.register(name, cloud)
    return CloudListing(registry, clock=clock)


async def ask(clouds: CloudListing) -> dict:
    return {answer.provider: answer for answer in await clouds.ask()}


@pytest.fixture
def impatient(monkeypatch):
    monkeypatch.setattr(cloud_listing, "ANSWER_SECONDS", 0.2)
    monkeypatch.setattr(cloud_listing, "SILENT_ANSWER_SECONDS", 0.02)


async def test_a_silent_cloud_does_not_hold_up_the_others(impatient):
    silent, other = Cloud(boxes("a")), Cloud(boxes("b"))
    silent.gate = asyncio.Event()
    clouds = listing(silent=silent, other=other)
    began = time.monotonic()
    got = await ask(clouds)
    assert time.monotonic() - began < 2
    assert got["other"].answered and got["other"].instances == boxes("b")
    assert not got["silent"].answered and got["silent"].set_up
    assert "no answer after" in got["silent"].problem
    assert (got["silent"].instances, got["silent"].listed_at) == ([], None)


async def test_a_question_is_asked_once_and_a_late_answer_counts(impatient):
    cloud = Cloud(boxes("old"))
    clouds = listing(cloud=cloud)
    first = (await ask(clouds))["cloud"]
    assert first.answered and first.listed_at

    cloud.gate, cloud.listed = asyncio.Event(), boxes("new")
    asked = cloud.asked
    many = await asyncio.gather(*(ask(clouds) for _ in range(10)))
    for _ in range(5):
        many.append(await ask(clouds))
    # Everyone got the old list, marked as such, from ONE more question.
    assert cloud.asked == asked + 1
    for got in many:
        assert not got["cloud"].answered
        assert (got["cloud"].instances, got["cloud"].listed_at) == (
            boxes("old"), first.listed_at)

    cloud.gate.set()                     # the answer comes; nobody waits for it
    await asyncio.sleep(0.01)
    cloud.error = ProviderUnreachable("down again")
    late = (await ask(clouds))["cloud"]
    assert not late.answered and late.instances == boxes("new")
    assert late.problem == "down again"


async def test_waiting_is_short_while_a_cloud_stays_silent(monkeypatch):
    """The page asks every two seconds. Only the first question of an outage
    may cost it the full wait."""
    monkeypatch.setattr(cloud_listing, "ANSWER_SECONDS", 0.5)
    monkeypatch.setattr(cloud_listing, "SILENT_ANSWER_SECONDS", 0.01)
    cloud = Cloud()
    cloud.error = ProviderUnreachable("refused")
    clouds = listing(cloud=cloud)
    await ask(clouds)                    # it failed at once: silent from here
    cloud.gate = asyncio.Event()
    began = time.monotonic()
    got = (await ask(clouds))["cloud"]
    assert time.monotonic() - began < 0.4
    assert got.problem == "refused"      # the reason, not "no answer yet"
    # It answers, late: the next one waits in full again.
    cloud.error = None
    cloud.gate.set()
    await asyncio.sleep(0.01)
    assert (await ask(clouds))["cloud"].answered


async def test_a_question_that_hangs_is_asked_again(impatient, monkeypatch):
    """A request on a dead connection hangs. The next one gets a new one."""
    monkeypatch.setattr(cloud_listing, "GIVE_UP_SECONDS", 0.3)
    cloud = Cloud(boxes("box"))
    cloud.gate = asyncio.Event()                # never set
    clouds = listing(cloud=cloud)
    assert not (await ask(clouds))["cloud"].answered
    (hanging,) = clouds._tasks
    cloud.gate = None
    await asyncio.wait({hanging})
    assert "no answer after" in hanging.result().problem
    assert (await ask(clouds))["cloud"].instances == boxes("box")
    assert cloud.asked == 2


async def test_nobody_gets_a_list_from_before_a_change(impatient, monkeypatch):
    """Terminate, then refresh: a listing asked before that still has the box."""
    monkeypatch.setattr(cloud_listing, "ANSWER_SECONDS", 30)
    box, other = boxes("box", "other")
    cloud = Cloud([box, other])
    clouds = listing(cloud=cloud)
    await ask(clouds)
    gate = cloud.gate = asyncio.Event()
    before = asyncio.create_task(ask(clouds))
    await asyncio.sleep(0.01)
    cloud.gate, cloud.listed = None, [other]
    clouds.changed("cloud", ended="box")
    assert (await ask(clouds))["cloud"].instances == [other]
    gate.set()                           # the old answer comes last
    assert (await before)["cloud"].instances == [other]
    cloud.error = ProviderUnreachable("down")
    assert (await ask(clouds))["cloud"].instances == [other]


async def test_what_manifold_ended_is_not_shown_as_last_seen(impatient):
    cloud = Cloud(boxes("box"))
    clouds = listing(cloud=cloud)
    await ask(clouds)
    cloud.error = ProviderUnreachable("down")
    assert (await ask(clouds))["cloud"].instances == boxes("box")
    clouds.changed("cloud", ended="box")
    assert (await ask(clouds))["cloud"].instances == []


async def test_quitting_ends_the_open_questions(impatient):
    cloud = Cloud()
    cloud.gate = asyncio.Event()
    clouds = listing(cloud=cloud)
    await ask(clouds)
    (task,) = clouds._tasks
    await clouds.close()
    assert task.cancelled() and not clouds._tasks


async def test_not_set_up_is_not_silent():
    no_project, no_key = Cloud(), Cloud()
    no_project.error = ProviderUnavailable("no project")
    no_key.error = LambdaAPIError("manifold/not-configured", "No key", 503)
    refused = Cloud()
    refused.error = ProviderAuthRefused("key refused")
    broken = Cloud()
    broken.error = httpx.ReadTimeout("")        # no text of its own
    got = await ask(listing(a=no_project, b=no_key, c=refused, d=broken))
    assert [got[n].set_up for n in "abcd"] == [False, False, True, True]
    assert got["d"].problem == "ReadTimeout"


async def test_a_long_outage_is_a_few_lines_in_the_log(caplog):
    now = [0.0]
    cloud = Cloud()
    cloud.error = ProviderUnreachable("403: no permission")
    clouds = listing(clock=lambda: now[0], gcp=cloud)
    with caplog.at_level(logging.INFO, logger="app.cloud_listing"):
        for _ in range(900):             # half an hour of polling
            await ask(clouds)
            now[0] += 2
        cloud.error = None
        await ask(clouds)
    said = [r.getMessage() for r in caplog.records]
    assert said == ["gcp did not say what is running: 403: no permission"] * 3 + [
        "gcp says again what is running"]


# -- the list of instances -------------------------------------------------------


def lambda_down(client, monkeypatch, error=None):
    async def down(*, fresh=False):
        raise error or LambdaAPIError("global/internal-error", "try later", 500)
    provider = client.app.state.orchestrator.providers.get_provider("lambda")
    monkeypatch.setattr(provider, "list_instances", down)


def test_an_answered_list_says_that_every_cloud_answered(client):
    assert client.get("/instances").json() == {
        "instances": [], "clouds_not_answering": [], "turned_off": [],
        "mock": False}


def test_a_running_box_stays_on_the_list_when_its_cloud_is_silent(client, monkeypatch):
    launch_id, instance_id = launch_connected(client)
    before = client.get("/instances").json()
    assert before["clouds_not_answering"] == []
    assert "as_of" not in before["instances"][0]

    lambda_down(client, monkeypatch)
    now = client.get("/instances").json()
    (box,), (cloud,) = now["instances"], now["clouds_not_answering"]
    assert box["id"] == instance_id and box["hourly_rate_usd"] > 0
    assert box["connection_state"] == "connected"        # SSH does not need Lambda
    assert box["as_of"] == cloud["last_answer_at"]
    assert cloud["provider"] == "lambda" and "try later" in cloud["problem"]
    assert cloud["name"] == "Lambda AI"
    assert cloud["on_record"] == []                      # it is shown
    # Nothing was concluded from the silence.
    orch = client.app.state.orchestrator
    assert instance_id in orch.connections
    assert orch.db.get_launch(launch_id)["status"] == "active"


def test_a_box_never_listed_since_the_start_is_on_record(client, monkeypatch):
    """Manifold was started while the cloud was already silent."""
    launch_id, instance_id = launch_connected(client)
    orch = client.app.state.orchestrator
    orch.clouds = CloudListing(orch.providers)
    lambda_down(client, monkeypatch)
    now = client.get("/instances").json()
    assert now["instances"] == []
    (cloud,) = now["clouds_not_answering"]
    assert cloud["last_answer_at"] is None
    assert cloud["on_record"] == [{
        "id": instance_id, "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "hourly_rate_usd": orch.db.get_launch(launch_id)["hourly_rate_cents"] / 100,
        "launch_id": launch_id}]


def test_a_box_ended_through_manifold_is_not_shown_as_last_seen(client, monkeypatch):
    launch_id, instance_id = launch_connected(client)
    lambda_down(client, monkeypatch)
    assert client.get("/instances").json()["instances"][0]["id"] == instance_id
    assert client.delete(f"/instances/{instance_id}?force=true").status_code == 200
    now = client.get("/instances").json()
    assert now["instances"] == []
    assert now["clouds_not_answering"][0]["on_record"] == []


async def test_a_launch_guard_does_not_wait_for_a_silent_other_cloud(
        settings, db, mock_client, monkeypatch):
    monkeypatch.setattr("app.orchestrator.ANSWER_SECONDS", 0.05)
    registry = ProviderRegistry()
    registry.register("lambda", LambdaProvider(mock_client))
    gcp = MockGCPProvider()
    registry.register("gcp", gcp)
    orch = Orchestrator(settings, registry, db, connect_fn=mock_connect_fn)

    async def hangs(*, fresh=False):
        await asyncio.sleep(60)
    monkeypatch.setattr(gcp, "list_instances", hangs)
    live, rows, warnings = await asyncio.wait_for(
        orch._other_provider_load(registry.get_provider("lambda")), 10)
    assert (live, rows) == ([], [])
    assert "gcp could not be listed (no answer within" in warnings[0]


# -- Google ----------------------------------------------------------------------


async def test_a_hanging_read_of_google_is_given_up_and_blocks_no_thread(monkeypatch):
    """The shared pool has a dozen threads. As many hanging reads used to
    stop everything else that needs one."""
    monkeypatch.setattr("app.providers.gcp_provider.READ_SECONDS", 0.1)
    google = RealGCPProvider("p", "us-central1-a")
    release = threading.Event()
    try:
        reads = await asyncio.gather(
            *(google._read(release.wait) for _ in range(60)), return_exceptions=True)
        assert {type(r) for r in reads} == {ProviderUnreachable}
        assert "did not answer within" in str(reads[0])
        # A thread from the shared pool is there at once.
        assert await asyncio.wait_for(asyncio.to_thread(lambda: "ran"), 10) == "ran"
        assert all(t.daemon for t in threading.enumerate() if t.name == "google-read")
    finally:
        release.set()


async def test_googles_library_is_not_loaded_on_the_event_loop(monkeypatch):
    """It takes two seconds, in which nothing else was answered."""
    google = RealGCPProvider("p", "us-central1-a")
    loaded_in = []

    def compute():
        loaded_in.append(threading.current_thread())
        raise ProviderUnavailable("not installed")
    monkeypatch.setattr(google, "_compute", compute)
    with pytest.raises(ProviderUnavailable):
        await google.list_instances()
    assert loaded_in and loaded_in[0] is not threading.main_thread()


async def test_an_expired_google_login_stops_no_machine():
    """Plain ProviderUnavailable means "runs nothing of ours", which closed
    the connection to an adopted box that was still running."""
    class RefreshError(Exception):
        pass

    def expired():
        raise RefreshError("Reauthentication is needed.")
    with pytest.raises(ProviderAuthRefused):
        await RealGCPProvider("p", "us-central1-a")._read(expired)
