"""Out-of-band termination: Lambda is the source of truth, Manifold follows.

James terminated an instance from outside Manifold and the dashboard kept
showing it. These tests pin the reconcile behavior that fixes that.

The second half pins what the sweep may and may not WRITE: an observed stop
gets terminated_at, an inferred one only ever gets resolved_at, and no row is
judged at all unless its own provider answered.
"""

import asyncio
import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

from app import spend
from app.connections import ConnectionState
from app.db import utcnow
from app.lambda_api import MockLambdaClient
from app.orchestrator import Orchestrator
from app.providers.base import CloudInstanceInfo, ProviderAuthRefused
from app.providers.gcp_provider import MockGCPProvider, RealGCPProvider
from app.providers.lambda_provider import LambdaProvider
from app.providers.registry import ProviderRegistry
from tests.conftest import mock_connect_fn, wait_for_launch_status
from tests.harness_support import PATIENCE_SECONDS


def launch_connected(client, timeout=5.0):
    resp = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data",
    })
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    instance_id = launch["lambda_instance_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        inst = next(i for i in client.get("/instances").json()["instances"]
                    if i["id"] == instance_id)
        if inst["connection_state"] == "connected":
            return launch["id"], instance_id
        time.sleep(0.02)
    raise AssertionError("never connected")


def test_externally_terminated_instance_disappears(client, mock_client):
    launch_id, instance_id = launch_connected(client)

    # Terminate BEHIND Manifold's back (console/API), as James did. Lambda
    # keeps reporting the instance as 'terminated' for a while.
    mock_client.instances[instance_id].status = "terminated"

    # The very next poll drops the card...
    assert client.get("/instances").json()["instances"] == []

    # ...reaps the SSH supervisor (no reconnect-looping at a dead host)...
    orch = client.app.state.orchestrator
    assert instance_id not in orch.connections

    # ...and closes the history row so cost stops accruing.
    row = next(l for l in client.get("/launches").json()["launches"]
               if l["id"] == launch_id)
    assert row["status"] == "terminated"
    assert row["terminated_at"] is not None

    # The reconciliation is audited.
    audit = client.get("/audit").json()["entries"]
    assert any(e["action"] == "external_termination_detected" for e in audit)


def test_instance_deleted_entirely_from_lambda(client, mock_client):
    """Same, but the instance vanished from the list altogether."""
    launch_id, instance_id = launch_connected(client)
    del mock_client.instances[instance_id]

    assert client.get("/instances").json()["instances"] == []
    assert instance_id not in client.app.state.orchestrator.connections
    row = next(l for l in client.get("/launches").json()["launches"]
               if l["id"] == launch_id)
    assert row["status"] == "terminated"


def test_orphaned_active_row_closed_without_connection(client, mock_client, db):
    """A launch row left 'active' from a session where the instance was
    terminated while the backend was down still gets closed."""
    launch_id = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", connection_mode="direct-ssh",
        hourly_rate_cents=129,
    )
    db.update_launch(launch_id, status="active",
                     lambda_instance_id="i-long-gone")

    client.get("/instances")   # any poll reconciles
    row = next(l for l in client.get("/launches").json()["launches"]
               if l["id"] == launch_id)
    assert row["status"] == "terminated"


def test_healthy_instances_untouched_by_reconcile(client, mock_client):
    _, instance_id = launch_connected(client)
    # Repeated polls must not disturb a live instance or its connection.
    for _ in range(3):
        instances = client.get("/instances").json()["instances"]
    assert [i["id"] for i in instances] == [instance_id]
    conn = client.app.state.orchestrator.connections[instance_id]
    assert conn.state == ConnectionState.CONNECTED


# -- what the sweep may write (Phase 76) --------------------------------------

def _orchestrator(settings, db, mock_client, extra=()):
    """An orchestrator over the mock Lambda client plus any extra providers."""
    registry = ProviderRegistry()
    registry.register("lambda", LambdaProvider(mock_client))
    for name, provider in extra:
        registry.register(name, provider)
    return Orchestrator(settings, registry, db, connect_fn=mock_connect_fn)


async def _live_instance(mock_client, name="node-a", status="active"):
    instance_id = await mock_client.launch_instance(
        instance_type="gpu_1x_a10", region="us-east-1",
        ssh_key_names=["test-ssh-key"], filesystem_names=[], name=name)
    mock_client.instances[instance_id].status = status
    mock_client.instances[instance_id].ip = "10.0.0.5"
    return instance_id


def _seed(db, instance_id, status, *, provider="lambda", **fields):
    lid = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", connection_mode="direct-ssh",
        hourly_rate_cents=129, provider=provider)
    db.update_launch(lid, status=status, lambda_instance_id=instance_id,
                     **fields)
    return lid


@pytest.mark.asyncio
async def test_live_instances_are_stamped_with_last_seen_at(
        settings, db, mock_client):
    """Cheap evidence, gathered while the sweep is already iterating: without
    it, a launch that later stops unobserved has no defensible lower bound."""
    instance_id = await _live_instance(mock_client)
    lid = _seed(db, instance_id, "active", launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)

    await orch.instances_with_state()

    assert db.get_launch(lid)["last_seen_at"] is not None
    await orch.shutdown()


@pytest.mark.asyncio
async def test_unobserved_stop_records_resolved_at_not_terminated_at(
        settings, db, mock_client):
    """A failed row whose instance is gone stopped at a time nobody watched.
    Recording a guessed terminated_at would turn that unknown into a lie."""
    lid = _seed(db, "i-long-gone", "failed",
                launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)

    await orch.instances_with_state()

    row = db.get_launch(lid)
    assert row["terminated_at"] is None      # we never saw it stop
    assert row["resolved_at"] is not None    # but we know when we found out
    assert row["status"] == "failed"
    await orch.shutdown()


@pytest.mark.asyncio
async def test_observed_stop_stamps_both_columns(settings, db, mock_client):
    """An active row whose instance vanished IS an observed disappearance, so
    terminated_at stays legitimate — with resolved_at alongside it so the cost
    model can still tell the two apart."""
    lid = _seed(db, "i-vanished", "active",
                launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)

    await orch.instances_with_state()

    row = db.get_launch(lid)
    assert row["status"] == "terminated"
    assert row["terminated_at"] is not None
    assert row["resolved_at"] is not None
    await orch.shutdown()


@pytest.mark.asyncio
async def test_a_booting_row_whose_instance_vanished_is_closed(
        settings, db, mock_client, monkeypatch):
    """Nobody else closes this row, and it counted up forever.

    The boot wait and the provisioning gate both work through a connection,
    and this same sweep reaps that connection one loop earlier - so a launch
    whose box was terminated from the console mid-boot kept rendering
    "installing drivers and runtime" on a machine that no longer existed,
    and the idle sweep skips 'booting', so nothing ever said the box might
    still be billing. 'failed' because it never became usable; observed
    stamps because the evidence is the same one the active branch acts on
    (the row's own provider answered, and this id was not in the answer).
    """
    monkeypatch.setattr("app.orchestrator.BOOTING_NOT_LISTED_SECONDS", 0.0)
    lid = _seed(db, "i-vanished-mid-boot", "booting",
                launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)

    await orch.instances_with_state()

    row = db.get_launch(lid)
    assert row["status"] == "failed"
    assert "while it was still starting" in row["error"]
    assert "Manifold did not terminate it" in row["error"]
    assert row["terminated_at"] is not None
    assert row["resolved_at"] is not None
    assert any(e["action"] == "external_termination_detected"
               for e in db.list_audit())
    await orch.shutdown()


@pytest.mark.asyncio
async def test_a_booting_row_whose_instance_is_alive_is_left_alone(
        settings, db, mock_client):
    """The other half: a box mid-provision is exactly where a launch is
    SUPPOSED to sit, and closing it would fail every healthy GCE launch
    (~7 minutes of cloud-init) on its first poll."""
    instance_id = await _live_instance(mock_client, status="booting")
    lid = _seed(db, instance_id, "booting",
                launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)

    await orch.instances_with_state()

    assert db.get_launch(lid)["status"] == "booting"
    await orch.shutdown()


@pytest.mark.asyncio
async def test_orphaned_failed_row_is_repaired_when_its_instance_is_alive(
        settings, db, mock_client):
    """The boot-timeout case: the row gave up, the instance came up anyway and
    is billing. Repair the status, but never invent the boot timestamp."""
    instance_id = await _live_instance(mock_client)
    lid = _seed(db, instance_id, "failed", error="boot timed out",
                launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)

    await orch.instances_with_state()

    row = db.get_launch(lid)
    assert row["status"] == "active"
    assert row["active_at"] is None      # we never saw this boot finish
    assert any(e["action"] == "orphan_repaired" for e in db.list_audit())
    await orch.shutdown()


class _BlinkingLambda(MockLambdaClient):
    """Lists nothing while `blink` is set, though its machines run on."""

    blink = False

    async def list_instances(self, *, fresh: bool = False):
        return [] if self.blink else await super().list_instances(fresh=fresh)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["active", "booting"])
async def test_an_end_read_from_one_list_is_taken_back(
        settings, db, status, monkeypatch):
    """A machine that one list lacked and the next one has did not end. Its
    launch used to stay closed: it cost $0 from then on, and nothing that
    counts running machines counted it."""
    monkeypatch.setattr("app.orchestrator.BOOTING_NOT_LISTED_SECONDS", 0.0)
    cloud = _BlinkingLambda()
    instance_id = await _live_instance(cloud)
    lid = _seed(db, instance_id, status, launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, cloud)

    cloud.blink = True
    await orch.instances_with_state()
    closed = db.get_launch(lid)
    assert closed["status"] == {"active": "terminated",
                                "booting": "failed"}[status]
    assert closed["terminated_at"] and closed["resolved_at"]

    cloud.blink = False
    await orch.instances_with_state()
    row = db.get_launch(lid)
    assert row["status"] == "active"
    assert (row["terminated_at"], row["resolved_at"], row["error"]) == (
        None, None, None)
    assert spend.launch_cost(row, now_iso=utcnow())["state"] == "billing"
    assert [r["id"] for r in db.tracked_live_launches("lambda")] == [lid]
    said = [e["detail"] for e in db.list_audit()
            if e["action"] == "orphan_repaired"]
    assert len(said) == 1 and "the end was taken back" in said[0]
    await orch.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_before", [False, True])
async def test_a_machine_manifold_ended_stays_ended_while_it_is_still_listed(
        settings, db, mock_client, closed_before):
    """A cloud can list a machine for a while after it was ended here. That
    is no reason to open its launch again, also not when a sweep had closed
    the row before (`closed_before`)."""
    instance_id = await _live_instance(mock_client)
    lid = _seed(db, instance_id, "active",
                launched_at="2026-08-10T20:00:00+00:00")
    if closed_before:
        db.update_launch(lid, status="terminated",
                         terminated_at="2026-08-10T21:00:00+00:00",
                         resolved_at="2026-08-10T21:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)
    listed = copy.copy(mock_client.instances[instance_id])
    await orch.terminate(instance_id, force=True)
    ended = db.get_launch(lid)
    assert ended["status"] == "terminated" and ended["resolved_at"] is None

    listed.status = "active"
    mock_client.instances[instance_id] = listed
    assert [i["id"] for i in await orch.instances_with_state()] == [instance_id]
    row = db.get_launch(lid)
    assert row["status"] == "terminated"
    assert row["terminated_at"] == ended["terminated_at"]
    await orch.shutdown()


@pytest.mark.asyncio
async def test_a_reused_name_does_not_take_an_end_back(
        settings, db, mock_client):
    """On GCP the id is the machine's name. What runs under the name of an
    ended launch may be a new machine that somebody else started."""

    class NameIsId(MockGCPProvider):
        instance_id_is_name = True

    gcp = NameIsId()
    made = await gcp.launch_instance(
        instance_type="g2-standard-4", region="us-central1-a",
        ssh_key_names=[], filesystem_names=[], name="trainbox")
    for inst in await gcp.list_instances():
        inst.status = "active"
    lid = _seed(db, made, "terminated", provider="gcp",
                launched_at="2026-08-10T20:00:00+00:00",
                terminated_at="2026-08-10T21:00:00+00:00",
                resolved_at="2026-08-10T21:00:00+00:00")
    before = db.get_launch(lid)
    orch = _orchestrator(settings, db, mock_client, extra=[("gcp", gcp)])

    listed = await orch.instances_with_state()
    assert [(i["id"], i["status"]) for i in listed] == [(made, "active")]
    after = db.get_launch(lid)
    assert (after["status"], after["terminated_at"], after["resolved_at"]) == (
        before["status"], before["terminated_at"], before["resolved_at"])
    await orch.shutdown()


@pytest.mark.asyncio
async def test_an_ended_cluster_comes_back_with_its_machine(settings, db):
    """The sweep on the timer leaves ended clusters alone, so nothing else
    would ever open it again."""
    cloud = _BlinkingLambda()
    instance_id = await _live_instance(cloud)
    lid = _seed(db, instance_id, "active",
                launched_at="2026-08-10T20:00:00+00:00")
    db.create_cluster(cluster_id="c1", name="c", gpu_type="gpu_1x_a10",
                      region="us-east-1", filesystem="manifold-data",
                      node_count=1)
    db.add_cluster_node(cluster_id="c1", instance_id=lid, role="head",
                        node_index=0)
    orch = _orchestrator(settings, db, cloud)

    cloud.blink = True
    await orch.instances_with_state()
    assert orch.sweep_cluster_now("c1") == "terminated"
    assert db.get_cluster("c1")["terminated_at"]
    assert db.live_cluster_ids() == []

    cloud.blink = False
    await orch.instances_with_state()
    cluster = db.get_cluster("c1")
    assert (cluster["status"], cluster["terminated_at"]) == ("active", None)
    assert db.live_cluster_ids() == ["c1"]
    await orch.shutdown()


@pytest.mark.asyncio
async def test_orphan_stays_failed_while_its_instance_is_still_booting(
        settings, db, mock_client):
    """Repairing a booting instance would re-enter the boot pipeline with no
    waiter behind it, so only a genuinely active instance repairs a row."""
    instance_id = await _live_instance(mock_client, status="booting")
    lid = _seed(db, instance_id, "failed",
                launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client)

    await orch.instances_with_state()

    assert db.get_launch(lid)["status"] == "failed"
    await orch.shutdown()


@pytest.mark.asyncio
async def test_rows_of_a_provider_that_did_not_list_are_left_alone(
        settings, db, mock_client):
    """Per-provider scoping. GCP cannot be read at all, so its rows are not
    evidence of anything — while Lambda's rows still reconcile normally."""

    class _UnreadableGCP(RealGCPProvider):
        """Without the network. A bare RealGCPProvider reaches Google's live
        API with the developer's own ADC when it is valid (see the note in
        test_adopted_connection_is_reaped_when_a_provider_is_unavailable
        below); the mocks-only rule forbids that."""

        async def list_instances(self, *, fresh: bool = False):
            from app.providers.base import ProviderUnavailable
            raise ProviderUnavailable("this provider cannot be read")

    gcp = _UnreadableGCP(project_id="my-proj", default_zone="us-central1-a")
    lambda_row = _seed(db, "i-lambda-gone", "active",
                       launched_at="2026-08-10T20:00:00+00:00")
    gcp_row = _seed(db, "gcp-1", "active", provider="gcp",
                    launched_at="2026-08-10T20:00:00+00:00")
    orch = _orchestrator(settings, db, mock_client, extra=[("gcp", gcp)])

    await orch.instances_with_state()

    assert db.get_launch(lambda_row)["status"] == "terminated"
    still_open = db.get_launch(gcp_row)
    assert still_open["status"] == "active"
    assert still_open["resolved_at"] is None
    await orch.shutdown()


# -- reaping an adopted connection (Phase 76) ---------------------------------


class _OutageProvider(MockGCPProvider):
    """A provider that works in general and just failed THIS call. It may well
    be running the instance we are about to write off, so it must still block
    conclusions — unlike one that cannot be read at all."""

    async def list_instances(self, *, fresh: bool = False):
        raise RuntimeError("provider returned 503")


def _adopt(orch, mock_client, instance_id):
    """A managed connection with no launch row behind it: what adoption leaves
    for an instance Manifold did not launch."""
    orch._open_connection("direct-ssh", mock_client.instances[instance_id])
    assert instance_id in orch.connections


@pytest.mark.asyncio
async def test_adopted_connection_is_reaped_when_a_provider_is_unavailable(
        settings, db, mock_client):
    """A provider that cannot be READ owns nothing: no launch of ours ever
    reached it, so it has no answer to owe and must not veto conclusions.

    The regression this pins: GCP is always registered, and setting
    GCP_PROJECT_ID from the Settings page makes it raise ProviderUnavailable.
    Counting that as "has not answered yet" silently disabled reaping for
    every adopted connection, leaving supervisors reconnect-looping at dead
    hosts forever."""
    instance_id = await _live_instance(mock_client)

    class _UnavailableProvider(RealGCPProvider):
        """The contract under test, without the network.

        This used to construct a real RealGCPProvider with a fake project
        and rely on the STUB raising ProviderUnavailable. Once Phase 87
        made the provider real, the test's verdict depended on the
        developer's gcloud state: expired ADC raised the mapped
        ProviderUnavailable (pass), a VALID login reached Google's live
        API and got a 403 for the fake project (fail). A test whose result
        changes when the developer signs into gcloud is reaching the real
        network, which the mocks-only rule exists to prevent.
        """

        async def list_instances(self, *, fresh: bool = False):
            from app.providers.base import ProviderUnavailable
            raise ProviderUnavailable("this provider cannot be read")

    gcp = _UnavailableProvider(project_id="my-proj",
                               default_zone="us-central1-a")
    orch = _orchestrator(settings, db, mock_client, extra=[("gcp", gcp)])
    _adopt(orch, mock_client, instance_id)

    del mock_client.instances[instance_id]        # terminated out of band
    await orch.instances_with_state()

    assert instance_id not in orch.connections
    # An adopted instance has no launch row to close, so the audit row is the
    # only trace its disappearance leaves.
    assert any(entry["action"] == "external_termination_detected"
               for entry in db.list_audit())
    await orch.shutdown()


@pytest.mark.asyncio
async def test_adopted_connection_survives_a_transient_provider_failure(
        settings, db, mock_client):
    """The other half of the same distinction: a provider that broke on this
    call might be the one running this instance, so an incomplete snapshot
    must not reap a healthy connection."""
    instance_id = await _live_instance(mock_client)
    orch = _orchestrator(settings, db, mock_client,
                         extra=[("gcp", _OutageProvider())])
    _adopt(orch, mock_client, instance_id)

    del mock_client.instances[instance_id]
    await orch.instances_with_state()

    assert instance_id in orch.connections
    assert not any(entry["action"] == "external_termination_detected"
                   for entry in db.list_audit())
    await orch.shutdown()


@pytest.mark.asyncio
async def test_adopted_connection_survives_an_unreachable_provider(
        settings, db, mock_client):
    """Phase 117. ProviderUnreachable is a ProviderUnavailable (so every
    guard treats it as "nothing was read"), but here it must land on the
    TRANSIENT side: a provider that is set up and timed out on this call
    may be running the very instance about to be written off. Read as
    plain 'unavailable', one Shadeform 503 would reap every adopted
    connection."""
    from app.providers.base import ProviderUnavailable, ProviderUnreachable
    from app.providers.shadeform_provider import MockShadeformProvider

    class _TimedOut(MockShadeformProvider):
        async def list_instances(self, *, fresh: bool = False):
            raise ProviderUnreachable("Shadeform did not answer within 30s.")

    assert issubclass(ProviderUnreachable, ProviderUnavailable)
    instance_id = await _live_instance(mock_client)
    orch = _orchestrator(settings, db, mock_client,
                         extra=[("shadeform", _TimedOut())])
    _adopt(orch, mock_client, instance_id)

    del mock_client.instances[instance_id]
    await orch.instances_with_state()

    assert instance_id in orch.connections
    assert orch._listed_providers == {"lambda"}
    assert orch._unavailable_providers == set()
    await orch.shutdown()


@pytest.mark.asyncio
async def test_shadeform_without_a_key_does_not_block_reaping(
        settings, db, mock_client):
    """The always-registered, never-configured case (what every install
    without a Shadeform key runs): it cannot be read at all, so it owns
    nothing and must not veto conclusions. No request is made."""
    from app.providers.shadeform_provider import RealShadeformProvider

    instance_id = await _live_instance(mock_client)
    orch = _orchestrator(settings, db, mock_client,
                         extra=[("shadeform", RealShadeformProvider(""))])
    _adopt(orch, mock_client, instance_id)

    del mock_client.instances[instance_id]
    await orch.instances_with_state()

    assert instance_id not in orch.connections
    assert orch._unavailable_providers == {"shadeform"}
    await orch.shutdown()


# -- Phase 101: the reconcile no longer waits for someone to look -------------


def test_the_backend_notices_without_anyone_looking(client, mock_client):
    """The gap this closes: reconciliation used to ride ONLY the authed
    /instances poll. No dashboard open + no agent polling = a box
    terminated out-of-band kept its launch row open and its SSH
    supervisor reconnect-looping until the next human look. The
    dispatcher's own adoption tick now carries the reconcile."""
    launch_id, instance_id = launch_connected(client)
    mock_client.instances[instance_id].status = "terminated"

    # Deliberately NO client.get("/instances") - nobody is looking. The
    # tick must run on the APP's loop (it awaits supervisor teardown, and
    # those tasks live there), so it goes through the TestClient portal.
    client.portal.call(client.app.state.dispatcher._adopt_tick)

    orch = client.app.state.orchestrator
    assert instance_id not in orch.connections, (
        "the supervisor kept reconnect-looping at a dead host")
    row = next(l for l in client.get("/launches").json()["launches"]
               if l["id"] == launch_id)
    assert row["status"] == "terminated"
    assert row["resolved_at"] is not None
    audit = client.get("/audit").json()["entries"]
    assert any(e["action"] == "external_termination_detected" for e in audit)


def test_a_second_tick_invents_nothing(client, mock_client):
    """Reconciling an already-settled row must be a no-op, not a second
    death certificate."""
    _, instance_id = launch_connected(client)
    mock_client.instances[instance_id].status = "terminated"
    client.portal.call(client.app.state.dispatcher._adopt_tick)
    client.portal.call(client.app.state.dispatcher._adopt_tick)

    audit = client.get("/audit").json()["entries"]
    detections = [e for e in audit
                  if e["action"] == "external_termination_detected"]
    assert len(detections) == 1, detections


# -- Phase 137: conclusions only from a list that is new enough -------------------


def external_ends(client) -> list[str]:
    return [e["detail"] for e in client.get("/audit").json()["entries"]
            if e["action"] == "external_termination_detected"]


class _HeldCloud(MockGCPProvider):
    """A second cloud that is asked and answers when the test says so."""

    def __init__(self):
        super().__init__()
        self.asked, self.answer = threading.Event(), threading.Event()

    async def list_instances(self, *, fresh: bool = False):
        if not fresh:                    # the launch guards ask fresh
            self.asked.set()
            await asyncio.to_thread(self.answer.wait, PATIENCE_SECONDS)
        return []


def test_a_new_instance_is_not_judged_by_an_older_list(client):
    """It happened on 2026-12-16. Lambda had sent its list, then a launch got
    its instance, and Google was still being waited for. The new instance was
    not on that list, so it was "no longer running": the launch was closed as
    failed in the second it was made, while the instance booted and billed."""
    orch = client.app.state.orchestrator
    google = _HeldCloud()
    orch.providers.register("gcp", google)
    with ThreadPoolExecutor(1) as pool:
        poll = pool.submit(client.get, "/instances")
        try:
            assert google.asked.wait(PATIENCE_SECONDS)
            launch_id = client.post("/instances", json={
                "instance_type": "gpu_1x_a10", "region": "us-east-1",
                "filesystem": "manifold-data"}).json()["launch"]["id"]
            deadline = time.monotonic() + PATIENCE_SECONDS
            while not orch.db.get_launch(launch_id)["lambda_instance_id"]:
                assert time.monotonic() < deadline
                time.sleep(0.01)
        finally:
            google.answer.set()
        listed = poll.result(PATIENCE_SECONDS).json()["instances"]
    launch = orch.db.get_launch(launch_id)
    assert launch["status"] in ("booting", "active"), launch["error"]
    assert external_ends(client) == []
    assert [i["id"] for i in listed] == [launch["lambda_instance_id"]]


def test_manifolds_own_termination_is_not_someone_elses(
        client, mock_client, monkeypatch):
    """The cloud lists an instance as ending before it has answered the call
    that ends it. A poll in between wrote "terminated outside Manifold": 11 of
    the 19 such records in a real audit log were Manifold's own work."""
    launch_id, instance_id = launch_connected(client)
    ending, answer = threading.Event(), threading.Event()
    terminate = mock_client.terminate_instance

    async def slow(the_id):
        result = await terminate(the_id)
        ending.set()
        await asyncio.to_thread(answer.wait, PATIENCE_SECONDS)
        return result
    monkeypatch.setattr(mock_client, "terminate_instance", slow)

    with ThreadPoolExecutor(1) as pool:
        ended = pool.submit(client.delete, f"/instances/{instance_id}?force=true")
        try:
            assert ending.wait(PATIENCE_SECONDS)
            assert client.get("/instances").json()["instances"] == []
            row = client.get(f"/launches/{launch_id}").json()
            assert row["status"] == "active"      # nobody knows better yet
        finally:
            answer.set()
        assert ended.result(PATIENCE_SECONDS).status_code == 200
    assert client.get(f"/launches/{launch_id}").json()["status"] == "terminated"
    assert client.get("/instances").json()["instances"] == []
    assert external_ends(client) == []


async def test_a_termination_that_failed_is_judged_again(
        settings, db, mock_client, monkeypatch):
    instance_id = await _live_instance(mock_client)
    launch_id = _seed(db, instance_id, "active")
    orch = _orchestrator(settings, db, mock_client)

    async def refuses(the_id):
        raise RuntimeError("no answer")
    monkeypatch.setattr(mock_client, "terminate_instance", refuses)
    with pytest.raises(RuntimeError):
        await orch.terminate(instance_id, force=True)
    del mock_client.instances[instance_id]
    await orch.instances_with_state()
    assert db.get_launch(launch_id)["status"] == "terminated"


async def test_sweeps_at_the_same_time_reap_each_connection_once(
        settings, db, mock_client):
    """The page, the cost chip and two background loops ask at once. Two
    vanished instances made one of them fail on a connection that another had
    already taken."""
    orch = _orchestrator(settings, db, mock_client)
    closed = []

    class Connection:
        def __init__(self, name):
            self.name = self.host = name

        async def close(self):
            await asyncio.sleep(0.01)
            closed.append(self.name)

    for name in ("gone-1", "gone-2", "gone-3"):
        orch.connections[name] = Connection(name)
    await asyncio.gather(*(orch.instances_with_state() for _ in range(4)))
    assert sorted(closed) == ["gone-1", "gone-2", "gone-3"]
    assert orch.connections == {}


async def test_an_adopted_box_is_judged_by_the_cloud_that_listed_it(
        settings, db, mock_client):
    """It has no launch row to name its cloud. Every cloud had to answer
    before it was let go, so an expired login at one kept Manifold dialing
    dead boxes of another; and to end it, Lambda was asked whatever cloud it
    was on."""
    class Google(MockGCPProvider):
        listed, error, ended = [], None, []

        async def list_instances(self, *, fresh: bool = False):
            if self.error:
                raise self.error
            return self.listed

        async def terminate_instance(self, instance_id):
            self.ended.append(instance_id)
            return True

    google = Google()
    google.listed = [CloudInstanceInfo(
        id="google-box", name="g", status="active", ip_address="10.0.0.9",
        region="us-central1-a", instance_type="n1-t4", provider="gcp",
        price_cents_per_hour=73, created_at=datetime.now(timezone.utc))]
    orch = _orchestrator(settings, db, mock_client, extra=[("gcp", google)])
    lambda_box = await _live_instance(mock_client)
    assert await orch.adopt_running_instances(startup=False) == 2

    google.error = ProviderAuthRefused("Your Google login has expired")
    del mock_client.instances[lambda_box]
    await orch.instances_with_state()
    assert set(orch.connections) == {"google-box"}
    assert not orch.instance_known_gone("google-box")
    assert orch.instance_known_gone(lambda_box)

    await orch.terminate("google-box", force=True)
    assert google.ended == ["google-box"]
