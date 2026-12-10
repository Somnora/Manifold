"""Integration tests for the legacy-shaped, single-node GPU workspace API."""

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
    """Real app with mock infrastructure for workspace testing."""
    settings = make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=4, max_hourly_spend_usd=20.0))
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

    # 4. Terminate cluster
    res_term = await mcp_terminate_cluster(cluster_id)
    assert res_term["cluster_id"] == cluster_id
    assert res_term["terminated"] is True


@pytest.mark.asyncio
async def test_api_refuses_multi_node_before_launch(mcp_cluster_wired, mock_client):
    """The HTTP contract tells old clients the capability is absent; it
    never silently turns their two-machine request into one machine."""
    response = await mcp_server._client.post("/clusters/launch", json={
        "instance_type": "gpu_1x_a10",
        "region": "us-east-1",
        "filesystem": "manifold-data",
        "node_count": 2,
        "name": "must-not-launch",
    })
    assert response.status_code == 400
    assert "Multi-node GPU clusters are not available" in response.json()["detail"]
    assert mock_client.launch_calls == []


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
async def test_multi_node_workspace_rejected_before_spend(tmp_path, mock_client):
    """A former swarm request fails before a row or provider launch exists."""
    orch, db = make_orchestrator(tmp_path, mock_client)
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(
            instance_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", node_count=2)
    assert exc.value.status_code == 400
    assert exc.value.reason_code == "multi_node_unsupported"
    assert "node_count=2" in exc.value.detail
    assert "set node_count to 1" in exc.value.detail
    assert db.list_clusters() == []
    assert mock_client.launch_calls == []


@pytest.mark.asyncio
async def test_terminate_provisioning_cluster_cancels_inflight_launches(
        tmp_path):
    """Terminating a cluster whose nodes have no instance yet must cancel
    their launch tasks — otherwise each task goes on to create a real
    billed instance whose row already says terminated."""
    client = StallingLambdaClient()
    orch, db = make_orchestrator(tmp_path, client, guardrails=Guardrails(
        max_concurrent_instances=8, max_hourly_spend_usd=50.0))
    cluster = await orch.launch_cluster(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", node_count=1)
    cluster_id = cluster["id"]
    tasks = [orch._launch_tasks[n["instance_id"]] for n in cluster["nodes"]]
    assert all(not t.done() for t in tasks)

    res = await orch.terminate_cluster(cluster_id)
    assert res["terminated"] is True
    assert all(t.cancelled() for t in tasks)
    # The tasks died before their launch calls went through: nothing was
    # ever created on the cloud, and every node row is closed.
    assert client.instances == {}
    for node in cluster["nodes"]:
        assert db.get_launch(node["instance_id"])["status"] == "terminated"
    assert db.get_cluster(cluster_id)["status"] == "terminated"


@pytest.mark.asyncio
async def test_cluster_nodes_expose_real_instance_id_and_live_status(tmp_path):
    """The frontend contract: get_cluster / list_clusters enrich each node
    with the REAL cloud instance id (`lambda_instance_id`, null until the node
    boots) and a LIVE `status` resolved from the launch row — while keeping the
    stored `instance_id` (the launch id) as the stable node key."""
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
        assert node["status"] == "booting"                 # live, not frozen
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
