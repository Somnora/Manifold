"""Integration tests for the cluster API: one-node workspaces, the shape
refusals, and teardown of nodes still being created. The Phase 118
multi-node foundations have their own file, test_clusters_multinode.py."""

import asyncio

import pytest
import httpx

from app.config import Guardrails
from app.db import Database, utcnow
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.orchestrator import LaunchPlan, LaunchRejected, Orchestrator
import app.mcp_server as mcp_server
from app.mcp_server import (
    launch_cluster as mcp_launch_cluster,
    list_clusters as mcp_list_clusters,
    get_cluster_details as mcp_get_cluster_details,
    terminate_cluster as mcp_terminate_cluster,
)
from tests.conftest import make_settings, mock_connect_fn


@pytest.fixture
def cluster_app(tmp_path, mock_client, mock_storage, mock_sidecar):
    """Real app with mock infrastructure for workspace testing. Multi-node
    ships switched off (clusters.max_nodes: 1); this app allows 8, said
    explicitly, so the limit's own refusal can be tested."""
    from app.config import ClusterSettings
    settings = make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=4, max_hourly_spend_usd=20.0),
        clusters=ClusterSettings(max_nodes=8))
    application = create_app(
        settings,
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
    )
    return application


@pytest.fixture
async def mcp_cluster_wired(cluster_app):
    """Point the MCP module at the cluster test app in-process."""
    from asgi_lifespan import LifespanManager
    async with LifespanManager(cluster_app) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://manifold.test",
        )
        yield manager.app
        await mcp_server._client.aclose()
        mcp_server._client = old


def test_db_cluster_methods(tmp_path):
    """Historical multi-node rows stay readable and terminable."""
    db_path = tmp_path / "test.db"
    db = Database(db_path)

    cluster_id = "cl_12345"
    db.create_cluster(
        cluster_id=cluster_id,
        name="test-ray-cluster",
        gpu_type="gpu_8x_h100_sxm5",
        region="us-east-1",
        filesystem="fs-test",
        node_count=2,
    )

    db.add_cluster_node(
        cluster_id=cluster_id,
        instance_id="inst_head",
        role="head",
        node_index=0,
        ip="10.0.0.1",
        status="running",
    )
    db.add_cluster_node(
        cluster_id=cluster_id,
        instance_id="inst_worker1",
        role="worker",
        node_index=1,
        ip="10.0.0.2",
        status="running",
    )

    db.update_cluster_status(
        cluster_id,
        status="active",
        head_instance_id="inst_head",
        head_ip="10.0.0.1",
    )

    cluster = db.get_cluster(cluster_id)
    assert cluster is not None
    assert cluster["id"] == cluster_id
    assert cluster["name"] == "test-ray-cluster"
    assert cluster["status"] == "active"
    assert cluster["head_instance_id"] == "inst_head"
    assert len(cluster["nodes"]) == 2
    assert cluster["nodes"][0]["role"] == "head"
    assert cluster["nodes"][1]["role"] == "worker"

    clusters = db.list_clusters()
    assert len(clusters) == 1
    assert clusters[0]["id"] == cluster_id


@pytest.mark.asyncio
async def test_cluster_api_routes_and_mcp_tools(mcp_cluster_wired):
    """The REST/MCP compatibility surface launches exactly one node."""
    # 1. Launch a GPU workspace via the MCP tool.
    res_launch = await mcp_launch_cluster(
        instance_type="gpu_1x_a10",
        region="us-east-1",
        filesystem="manifold-data",
        node_count=1,
        name="inference-workspace",
    )
    assert "id" in res_launch
    cluster_id = res_launch["id"]
    assert res_launch["name"] == "inference-workspace"
    assert res_launch["node_count"] == 1
    assert len(res_launch["nodes"]) == 1

    # 2. List clusters
    res_list = await mcp_list_clusters()
    assert len(res_list["clusters"]) >= 1
    assert any(c["id"] == cluster_id for c in res_list["clusters"])

    # 3. Get cluster details
    res_details = await mcp_get_cluster_details(cluster_id)
    assert res_details["id"] == cluster_id
    assert res_details["nodes"][0]["role"] == "head"

    async def burns(at_last: float) -> None:
        """The page multiplied the price list by the node count, so a
        workspace that had ended went on costing $1.29 an hour."""
        for _ in range(200):
            listed = (await mcp_list_clusters())["clusters"]
            burn = [c["burn_usd_per_hour"] for c in listed if c["id"] == cluster_id]
            if burn == [at_last]:
                break
            await asyncio.sleep(0.02)
        assert burn == [at_last]
        details = await mcp_get_cluster_details(cluster_id)
        assert details["burn_usd_per_hour"] == at_last

    await burns(1.29)

    # 4. Terminate cluster
    res_term = await mcp_terminate_cluster(cluster_id)
    assert res_term["cluster_id"] == cluster_id
    assert res_term["terminated"] is True
    await burns(0)


@pytest.mark.asyncio
async def test_api_refuses_more_nodes_than_max_nodes_before_launch(
        mcp_cluster_wired, mock_client):
    """Phase 118: multi-node is a shape the backend accepts up to
    clusters.max_nodes (8 in this app; it ships as 1). Past it the request
    is refused before any provider call or row, never trimmed to what
    fits."""
    response = await mcp_server._client.post("/clusters/launch", json={
        "instance_type": "gpu_1x_a10",
        "region": "us-east-1",
        "filesystem": "manifold-data",
        "node_count": 9,
        "name": "must-not-launch",
    })
    assert response.status_code == 400
    assert "at most 8 nodes" in response.json()["detail"]
    assert "clusters.max_nodes" in response.json()["detail"]
    assert mock_client.launch_calls == []
    assert (await mcp_server._client.get("/clusters")).json()[
        "clusters"] == []


# -- guard + race coverage -----------------------------------------------------


def make_orchestrator(tmp_path, client, **setting_overrides):
    """Bare orchestrator over mocks, the same wiring conftest uses."""
    settings = make_settings(tmp_path, **setting_overrides)
    db = Database(settings.db_path)
    orch = Orchestrator(settings, client, db, connect_fn=mock_connect_fn)
    return orch, db


class StallingLambdaClient(MockLambdaClient):
    """launch_instance blocks forever — a launch frozen mid-flight, so a
    test can terminate a cluster while its nodes are still provisioning."""

    def __init__(self):
        super().__init__()
        self.release = asyncio.Event()   # never set: launches hang

    async def launch_instance(self, **kwargs):
        await self.release.wait()
        return await super().launch_instance(**kwargs)


@pytest.mark.asyncio
async def test_cluster_over_concurrency_limit_rejected_atomically(
        tmp_path, mock_client):
    """A single-node workspace obeys the ordinary concurrency guard."""
    orch, db = make_orchestrator(tmp_path, mock_client)   # limit 1, $4/hr
    db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", connection_mode="direct-ssh",
        hourly_rate_cents=129)
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(
            instance_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", node_count=1)
    assert exc.value.reason_code == "concurrency"
    assert db.list_clusters() == []
    assert mock_client.launch_calls == []


@pytest.mark.asyncio
async def test_cluster_over_budget_rejected_atomically(tmp_path, mock_client):
    """A single-node workspace obeys the ordinary hourly budget guard."""
    orch, db = make_orchestrator(tmp_path, mock_client, guardrails=Guardrails(
        max_concurrent_instances=10, max_hourly_spend_usd=1.00))
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(
            instance_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", node_count=1)
    assert exc.value.reason_code == "budget"
    assert db.list_clusters() == []
    assert mock_client.launch_calls == []


@pytest.mark.asyncio
async def test_budget_guard_counts_pending_launches(tmp_path, mock_client):
    """The two-quick-launch race on the BUDGET axis: two a10s already
    admitted (pending, not yet cloud-visible) at $1.29/hr each already
    exceed a $2.00 budget, so both ordinary and workspace launch surfaces
    must refuse another instance on budget — not concurrency (the cap is
    deliberately high) — and neither may leave a row behind."""
    orch, db = make_orchestrator(tmp_path, mock_client, guardrails=Guardrails(
        max_concurrent_instances=10, max_hourly_spend_usd=2.00))
    for _ in range(2):
        db.create_launch(                       # pending: no instance id yet
            requested_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", connection_mode="direct-ssh",
            hourly_rate_cents=129)
    assert db.pending_launch_spend_cents() == 258

    # A 3rd single launch.
    with pytest.raises(LaunchRejected) as exc:
        await orch.request_launch(
            instance_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data")
    assert exc.value.reason_code == "budget"

    # A single-node workspace, judged the same way.
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(
            instance_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", node_count=1)
    assert exc.value.reason_code == "budget"
    assert db.list_clusters() == []
    assert mock_client.launch_calls == []


@pytest.mark.asyncio
async def test_multi_node_switched_off_is_rejected_before_spend(
        tmp_path, mock_client):
    """clusters.max_nodes: 1 is the switch that turns multi-node off: a
    two-machine request fails before a row or provider launch exists,
    with the reason code the one-machine refusal always had."""
    from app.config import ClusterSettings
    orch, db = make_orchestrator(
        tmp_path, mock_client, clusters=ClusterSettings(max_nodes=1),
        guardrails=Guardrails(max_concurrent_instances=8,
                              max_hourly_spend_usd=50.0))
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(
            instance_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", node_count=2)
    assert exc.value.status_code == 400
    assert exc.value.reason_code == "multi_node_unsupported"
    assert "node_count=2" in exc.value.detail
    assert "switched off" in exc.value.detail
    assert db.list_clusters() == []
    assert db.list_launches() == []
    assert mock_client.launch_calls == []


@pytest.mark.asyncio
async def test_terminate_cancels_a_node_whose_create_is_in_flight(tmp_path):
    """Terminating a cluster whose node is still being created must cancel
    its launch task, or the task would go on to create a billed machine
    whose row already says terminated.

    Phase 118 (the Phase 117 rule, applied to clusters): the cancel lands
    INSIDE the create call here, so whether the cloud started a machine is
    unknown. The node is recorded as an unconfirmed create, not as
    terminated, so the reconcile sweep can still find its machine, and the
    cluster stays open until that is settled. A teardown run again after
    the sweep has settled it as "nothing was started" closes the cluster.
    """
    from app.orchestrator import UNCONFIRMED_CREATE_GRACE_SECONDS
    from datetime import datetime, timedelta, timezone
    client = StallingLambdaClient()
    orch, db = make_orchestrator(tmp_path, client, guardrails=Guardrails(
        max_concurrent_instances=8, max_hourly_spend_usd=50.0))
    cluster = await orch.launch_cluster(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", node_count=1)
    cluster_id = cluster["id"]
    tasks = [orch._launch_tasks[n["instance_id"]] for n in cluster["nodes"]]
    launch_id = cluster["nodes"][0]["instance_id"]
    for _ in range(50):             # let the task reach its create call
        if db.get_launch(launch_id)["create_unconfirmed_at"]:
            break
        await asyncio.sleep(0)
    assert all(not t.done() for t in tasks)
    assert db.get_launch(launch_id)["create_unconfirmed_at"]

    res = await orch.terminate_cluster(cluster_id)
    assert all(t.cancelled() for t in tasks)
    assert res["terminated"] is False
    [report] = res["reports"]
    assert report["outcome"] == "create_unconfirmed"
    assert report["terminated"] is False and report["error"]
    launch = db.get_launch(launch_id)
    assert launch["status"] == "failed"
    assert launch["create_unconfirmed_at"]           # the stamp is kept
    assert launch["create_unconfirmed_name"] == report["hostname"]
    assert db.get_cluster(cluster_id)["status"] != "terminated"

    # The reconcile sweep finds no machine by that name after the grace
    # period and concludes nothing was started.
    sent = (datetime.now(timezone.utc)
            - timedelta(seconds=UNCONFIRMED_CREATE_GRACE_SECONDS + 60))
    db.update_launch(launch_id,
                     create_unconfirmed_at=sent.isoformat(timespec="seconds"))
    orch._reconcile_launches({}, {"lambda"}, {})
    assert db.get_launch(launch_id)["resolved_at"]

    again = await orch.terminate_cluster(cluster_id)
    assert again["terminated"] is True
    assert again["reports"][0]["outcome"] == "not_running"
    assert db.get_cluster(cluster_id)["status"] == "terminated"
    assert client.instances == {}


@pytest.mark.asyncio
async def test_terminate_closes_a_node_waiting_between_create_attempts(
        tmp_path):
    """A node backing off between capacity retries has no create in
    flight: cancelling it starts nothing, so it is closed as terminated
    on the spot and the cluster with it."""
    from app.config import LaunchPolicy
    from app.lambda_api import LambdaAPIError
    no_capacity = LambdaAPIError(
        code="instance-operations/launch/insufficient-capacity",
        message="Not enough capacity", status=400)
    client = MockLambdaClient(scripted_launch_errors=[no_capacity] * 10)
    orch, db = make_orchestrator(
        tmp_path, client,
        guardrails=Guardrails(max_concurrent_instances=8,
                              max_hourly_spend_usd=50.0),
        launch=LaunchPolicy(max_attempts=5, backoff_base_seconds=60,
                            backoff_max_seconds=60, boot_timeout_seconds=5,
                            boot_poll_seconds=0))
    cluster = await orch.launch_cluster(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", node_count=1)
    launch_id = cluster["nodes"][0]["instance_id"]
    for _ in range(20):
        await asyncio.sleep(0)
        if db.get_launch(launch_id)["status"] == "retrying":
            break
    launch = db.get_launch(launch_id)
    assert launch["status"] == "retrying"
    assert not launch["create_unconfirmed_at"]       # nothing in flight

    res = await orch.terminate_cluster(cluster["id"])
    assert res["terminated"] is True
    assert res["reports"][0]["outcome"] == "terminated"
    assert db.get_launch(launch_id)["status"] == "terminated"
    assert db.get_cluster(cluster["id"])["status"] == "terminated"
    assert client.instances == {}


@pytest.mark.asyncio
async def test_cluster_nodes_expose_real_instance_id_and_live_status(tmp_path):
    """The frontend contract: get_cluster / list_clusters enrich each node
    with the REAL cloud instance id (`lambda_instance_id`, null until the node
    boots) and the launch row's LIVE status as `launch_status`, while keeping
    the stored `instance_id` (the launch id) as the stable node key. Since
    Phase 118 `status` is the node's own (kept current by the cluster
    sweep) and is no longer overwritten with the launch's."""
    client = StallingLambdaClient()      # launches hang, so the rows stay put
    orch, db = make_orchestrator(        # and we drive them deterministically
        tmp_path, client,
        guardrails=Guardrails(max_concurrent_instances=8,
                              max_hourly_spend_usd=50.0))
    cluster = await orch.launch_cluster(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", node_count=1)
    cluster_id = cluster["id"]

    # Before booting: the launch has no real instance id yet, so the node
    # exposes lambda_instance_id=None but still carries the launch-id key.
    fresh = db.get_cluster(cluster_id)
    for node in fresh["nodes"]:
        assert node["lambda_instance_id"] is None
        assert node["instance_id"]        # launch id present as the node key

    # Drive each node's launch to 'booting' with a real cloud instance id,
    # exactly as the launch pipeline does when Lambda accepts the launch.
    expected = {}
    for node in fresh["nodes"]:
        launch_id = node["instance_id"]
        real_id = f"i-real-{launch_id[:6]}"
        expected[launch_id] = real_id
        db.update_launch(launch_id, status="booting", lambda_instance_id=real_id)

    booted = db.get_cluster(cluster_id)
    for node in booted["nodes"]:
        assert node["launch_status"] == "booting"          # live, not frozen
        assert node["lambda_instance_id"] == expected[node["instance_id"]]
        assert node["instance_id"] in expected             # key unchanged

    # list_clusters carries the same enrichment.
    lc = next(c for c in db.list_clusters() if c["id"] == cluster_id)
    for node in lc["nodes"]:
        assert node["lambda_instance_id"] == expected[node["instance_id"]]

    # Reap the hung launch tasks so the test leaves nothing pending.
    tasks = list(orch._launch_tasks.values())
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_launch_aborts_when_row_already_terminated(
        tmp_path, mock_client):
    """Defense-in-depth for the terminate-while-launching race: a launch
    whose row was closed must abort instead of creating an instance."""
    orch, db = make_orchestrator(tmp_path, mock_client)
    launch_id = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", connection_mode="direct-ssh",
        hourly_rate_cents=129)
    db.update_launch(launch_id, status="terminated", terminated_at=utcnow())
    plan = LaunchPlan(
        launch_id=launch_id, region="us-east-1", filesystem="manifold-data",
        connection_mode="direct-ssh", ssh_key_name="test-ssh-key",
        types_to_try=["gpu_1x_a10"], prices={"gpu_1x_a10": 129},
        name="race-victim")
    assert await orch._launch_with_retry(plan) is None
    assert mock_client.launch_calls == []


@pytest.mark.asyncio
async def test_mcp_launch_cluster_forwards_a_named_provider(
        mcp_cluster_wired):
    """Phase 114: the tool sends `provider` only when the agent names one,
    so an unnamed call follows the account default exactly like
    launch_gpu, and a named one reaches the route's own refusal."""
    refused = await mcp_launch_cluster(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", node_count=1, provider="azure")
    assert "azure" in refused["error"]
    launched = await mcp_launch_cluster(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", node_count=1, provider="lambda")
    assert launched["node_count"] == 1
