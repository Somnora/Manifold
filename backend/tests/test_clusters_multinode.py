"""Phase 118: the foundations of N-node clusters.

What is pinned here, and only this (the mesh between the nodes is a later
stage and has its own tests):

- the SHAPE of a cluster request is judged before any I/O;
- the whole cluster is ADMITTED once and WRITTEN in one transaction, so a
  guard refusal or a failure half way leaves nothing behind, and a launch
  running concurrently can never be admitted between two nodes;
- the schema migration from a database written before this phase;
- the reconcile sweep derives a cluster's status from its nodes and never
  destroys anything;
- teardown is concurrent, rescue-first, idempotent, per-node truthful and
  never loses a node that would not go down;
- the idle sweep and the ceilings treat a cluster as one unit;
- the routes keep their roles, and the MCP tool forwards the new fields.

Everything runs against mocks: no network, no spend.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.mcp_server as mcp_server
from app.config import ClusterSettings, Guardrails, IdleSettings, LaunchPolicy
from app.connections import ConnectionState
from app.data_safety import backup_destination, copy_command
from app.db import Database, utcnow
from app.dispatcher import Dispatcher
from app.lambda_api import InstanceInfo, MockLambdaClient
from app.main import create_app
from app.orchestrator import (
    LaunchRejected,
    Orchestrator,
    TerminationRefused,
    cluster_hostname,
    derive_cluster_state,
)
from app.providers.gcp_provider import MockGCPProvider
from app.providers.lambda_provider import LambdaProvider
from app.providers.registry import ProviderRegistry
from app.task_queue import SQLiteTaskQueue
from app.templates import load_templates
from tests.conftest import make_settings, mock_connect_fn

ROOMY = Guardrails(max_concurrent_instances=16, max_hourly_spend_usd=500.0)
# Multi-node ships switched off (clusters.max_nodes: 1, the owner's rollout
# decision). Every test here that launches more than one node says so
# explicitly through this, never by relying on a default.
MULTI_NODE = ClusterSettings(max_nodes=8)
A10 = dict(instance_type="gpu_1x_a10", region="us-east-1",
           filesystem="manifold-data")
A10_CENTS = 129


def make_orch(tmp_path, client=None, **overrides):
    overrides.setdefault("guardrails", ROOMY)
    overrides.setdefault("clusters", MULTI_NODE)
    settings = make_settings(tmp_path, **overrides)
    db = Database(settings.db_path)
    client = client or MockLambdaClient()
    orch = Orchestrator(settings, client, db, connect_fn=mock_connect_fn)
    return orch, db, client


async def stop_launch_tasks(orch) -> None:
    """Cancel every node pipeline, so a test drives the rows itself."""
    tasks = list(orch._launch_tasks.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def held_cluster(orch, node_count, **kwargs) -> dict:
    """A cluster whose node pipelines were stopped before they ran: every
    launch row stays 'launching' with no create sent, for the test to
    move through states by hand."""
    cluster = await orch.launch_cluster(**A10, node_count=node_count,
                                        **kwargs)
    await stop_launch_tasks(orch)
    return orch.db.get_cluster(cluster["id"])


def ago(seconds: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)
            ).isoformat(timespec="seconds")


class FakeConn:
    """What terminate() and the idle sweep ask of a connection."""

    def __init__(self, host="192.0.2.10",
                 state=ConnectionState.CONNECTED):
        self.host = host
        self.state = state
        self.closed = False

    async def close(self):
        self.closed = True


async def bring_up(orch, client, cluster, *, connect=True) -> dict[int, str]:
    """Give every node a real (mock) machine and an active launch row.
    Returns rank -> cloud instance id."""
    ids = {}
    for node in cluster["nodes"]:
        iid = await client.launch_instance(
            instance_type="gpu_1x_a10", region="us-east-1",
            ssh_key_names=["test-ssh-key"], filesystem_names=[],
            name=node["hostname"])
        client.instances[iid].status = "active"
        client.instances[iid].ip = f"192.0.2.{20 + node['node_index']}"
        orch.db.update_launch(
            node["instance_id"], status="active", lambda_instance_id=iid,
            launched_at=utcnow(), connected_at=utcnow(), active_at=utcnow())
        if connect:
            orch.connections[iid] = FakeConn(client.instances[iid].ip)
        ids[node["node_index"]] = iid
    return ids


def rescue_with(unsaved_by_iid: dict[str, list]):
    """A rescue that reports these files unsaved per instance id."""
    async def rescue(instance_id, files=None):
        return {"instance_id": instance_id, "attempted": True,
                "files_found": len(unsaved_by_iid.get(instance_id, [])),
                "synced_to": None, "sync_error": "", "downloaded": [],
                "downloaded_bytes": 0, "skipped": [],
                "unsaved": list(unsaved_by_iid.get(instance_id, [])),
                "local_dir": None, "cache_not_saved": []}
    return rescue


# == 1. shape checks, before any I/O ===========================================


@pytest.mark.parametrize("bad", [0, -1])
async def test_node_count_below_one_is_refused(tmp_path, bad):
    orch, db, client = make_orch(tmp_path)
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=bad)
    assert exc.value.status_code == 400
    assert db.list_clusters() == [] and db.list_launches() == []
    assert client.launch_calls == []


async def test_node_count_over_max_nodes_is_refused(tmp_path):
    orch, db, client = make_orch(
        tmp_path, clusters=ClusterSettings(max_nodes=3))
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=4)
    assert exc.value.reason_code == "multi_node_unsupported"
    assert "at most 3 nodes" in exc.value.detail
    assert db.list_clusters() == [] and db.list_launches() == []


async def test_unknown_mesh_mode_is_refused(tmp_path):
    orch, db, _ = make_orch(tmp_path)
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=2, mesh_mode="vpn")
    assert exc.value.reason_code == "multi_node_unsupported"
    assert "tailscale, wireguard" in exc.value.detail
    assert db.list_clusters() == []
    # One node records no mesh, but a typo is still a typo: refused, as
    # ClusterLaunchRequest's comment says (review round five).
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=1, mesh_mode="tailnet")
    assert "Unknown mesh_mode 'tailnet'" in exc.value.detail
    assert db.list_clusters() == []


async def test_tailscale_mesh_needs_the_auth_key(tmp_path):
    orch, db, _ = make_orch(tmp_path)          # no TAILSCALE_AUTHKEY
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=2, mesh_mode="tailscale")
    assert exc.value.reason_code == "multi_node_unsupported"
    assert "TAILSCALE_AUTHKEY" in exc.value.detail
    assert db.list_clusters() == []


async def test_a_bad_configured_mesh_mode_is_refused_naming_the_key(
        tmp_path):
    orch, db, _ = make_orch(
        tmp_path, clusters=ClusterSettings(max_nodes=8,
                                           mesh_mode="wirguard"))
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=2)
    assert "clusters.mesh_mode" in exc.value.detail
    assert db.list_clusters() == []


async def test_default_mesh_is_tailscale_only_with_the_key(tmp_path):
    orch, _, _ = make_orch(tmp_path)
    assert orch._cluster_mesh_mode(2, None) == "wireguard"
    (tmp_path / "k").mkdir()
    keyed, _, _ = make_orch(tmp_path / "k",
                            tailscale_authkey="tskey-test-not-real")
    assert keyed._cluster_mesh_mode(2, None) == "tailscale"
    # A request's own choice wins over the automatic one.
    assert keyed._cluster_mesh_mode(2, "wireguard") == "wireguard"
    # One node has no mesh, whichever valid mode was asked.
    assert keyed._cluster_mesh_mode(1, "tailscale") is None


async def test_gcp_volume_is_refused_for_several_nodes_before_any_io(
        tmp_path):
    """A Persistent Disk attaches read-write to one instance at a time,
    so a multi-node GCP cluster cannot share one. Refused before the GCP
    catalog, the disk lookup or any guard is asked anything."""
    class CountingGCP(MockGCPProvider):
        calls = 0

        async def list_instance_types(self):
            CountingGCP.calls += 1
            return await super().list_instance_types()

        async def list_instances(self, *, fresh=False):
            CountingGCP.calls += 1
            return await super().list_instances(fresh=fresh)

    registry = ProviderRegistry()
    registry.register("lambda", LambdaProvider(MockLambdaClient()))
    registry.register("gcp", CountingGCP())
    settings = make_settings(tmp_path, guardrails=ROOMY, clusters=MULTI_NODE)
    db = Database(settings.db_path)
    orch = Orchestrator(settings, registry, db, connect_fn=mock_connect_fn)
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(
            instance_type="g2-standard-4", region="us-central1-a",
            filesystem="manifold-vol-demo", node_count=2, provider="gcp")
    assert exc.value.reason_code == "multi_node_unsupported"
    assert "Persistent Disk" in exc.value.detail
    assert CountingGCP.calls == 0
    assert db.list_clusters() == [] and db.list_launches() == []


# == 2. atomic admission ========================================================


async def test_concurrency_guard_judges_the_whole_cluster(tmp_path):
    """Three slots, four nodes: refused as one request. Nothing written,
    nothing launched, no slot held."""
    orch, db, client = make_orch(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=500.0))
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=4)
    assert exc.value.reason_code == "concurrency"
    assert "launching 4 nodes" in exc.value.detail
    assert db.list_clusters() == [] and db.list_launches() == []
    assert db.pending_launch_count() == 0
    assert client.launch_calls == []
    # Three fit.
    cluster = await held_cluster(orch, 3)
    assert len(cluster["nodes"]) == 3


async def test_concurrency_guard_counts_what_is_already_pending(tmp_path):
    orch, db, client = make_orch(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=4, max_hourly_spend_usd=500.0))
    db.create_launch(requested_type="gpu_1x_a10", region="us-east-1",
                     filesystem="manifold-data", connection_mode="direct-ssh",
                     hourly_rate_cents=A10_CENTS)
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=4)
    assert exc.value.reason_code == "concurrency"
    assert db.list_clusters() == []
    assert len(db.list_launches()) == 1          # only the one that was there


async def test_budget_guard_judges_the_whole_cluster(tmp_path):
    """3 x $1.29 = $3.87 over a $3.00 budget: refused on budget, with the
    cluster's total in the reason. 2 x $1.29 fits."""
    orch, db, client = make_orch(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=10, max_hourly_spend_usd=3.00))
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=3)
    assert exc.value.reason_code == "budget"
    assert "3x gpu_1x_a10" in exc.value.detail
    assert "$3.87/hr total" in exc.value.detail
    assert db.list_clusters() == [] and db.list_launches() == []
    assert client.launch_calls == []
    cluster = await held_cluster(orch, 2)
    assert db.pending_launch_spend_cents() == 2 * A10_CENTS
    assert cluster["node_count"] == 2


async def test_concurrent_requests_cannot_split_a_cluster(tmp_path):
    """Two 2-node clusters and a single launch race for three slots. The
    old shape (one guard, then a launch per node) let a sibling be
    admitted between node 0 and node 1, failing node 1 after node 0 was
    in. Now admission and the writes have no await between them, so every
    cluster is either whole or absent, and the slots are never exceeded."""
    orch, db, client = make_orch(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=500.0))
    results = await asyncio.gather(
        orch.launch_cluster(**A10, node_count=2, name="a"),
        orch.request_launch(**A10),
        orch.launch_cluster(**A10, node_count=2, name="b"),
        return_exceptions=True)
    await stop_launch_tasks(orch)
    refused = [r for r in results if isinstance(r, LaunchRejected)]
    assert refused and all(r.reason_code == "concurrency" for r in refused)
    assert len(db.list_launches()) <= 3
    for cluster in db.list_clusters():
        assert len(cluster["nodes"]) == cluster["node_count"] == 2
    cluster_launches = {n["instance_id"] for c in db.list_clusters()
                        for n in c["nodes"]}
    # Every launch row is either a whole cluster's node or the single one.
    assert len(db.list_launches()) - len(cluster_launches) in (0, 1)


async def test_a_failure_inside_the_transaction_leaves_no_partial_rows(
        tmp_path, monkeypatch):
    """The third of four launch rows fails to write: the cluster row, the
    two launch rows and the node rows already written are rolled back,
    no task starts, and no guard slot is left held."""
    orch, db, client = make_orch(tmp_path)
    real = Database._launch_insert
    calls = {"n": 0}

    def flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise sqlite3.OperationalError("disk I/O error")
        return real(**kwargs)

    monkeypatch.setattr(Database, "_launch_insert", staticmethod(flaky))
    with pytest.raises(sqlite3.OperationalError):
        await orch.launch_cluster(**A10, node_count=4)
    assert calls["n"] == 3
    assert db.list_clusters() == []
    assert db.list_launches() == []
    assert db._execute("SELECT COUNT(*) FROM cluster_nodes").fetchone()[0] \
        == 0
    assert db.pending_launch_count() == 0
    assert orch._launch_tasks == {}
    assert client.launch_calls == []


async def test_policy_is_judged_once_for_the_cluster(tmp_path):
    """policy.yaml denies before the guard and before any row, and says
    it was a cluster that was denied."""
    from app.policy import load_policy
    orch, db, client = make_orch(tmp_path)
    policy_file = tmp_path / "policy.yaml"
    policy_file.write_text(
        "launch:\n  allowed_instance_types: ['gpu_8x_*']\n")
    orch.policy = load_policy(policy_file)
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=2)
    assert exc.value.reason_code == "policy"
    assert exc.value.detail.startswith("2-node cluster denied by policy")
    assert db.list_clusters() == [] and db.list_launches() == []


# == 3. what an admitted cluster is =============================================


async def test_admitted_cluster_rows(tmp_path):
    orch, db, client = make_orch(
        tmp_path,
        launch=LaunchPolicy(fallback_instance_types=("gpu_1x_a100_sxm4",),
                            boot_timeout_seconds=5, boot_poll_seconds=0,
                            backoff_base_seconds=0, backoff_max_seconds=0))
    cluster = await orch.launch_cluster(**A10, node_count=3,
                                        created_by="alice")
    plans = {}
    for launch_id, task in orch._launch_tasks.items():
        plans[launch_id] = task.get_coro().cr_frame.f_locals["plan"]
    await stop_launch_tasks(orch)
    cid = cluster["id"]
    assert cluster["status"] == "provisioning"
    assert cluster["provider"] == "lambda"
    assert cluster["created_by"] == "alice"
    assert cluster["connection_mode"] == "direct-ssh"
    assert cluster["mesh_mode"] == "wireguard"
    assert cluster["mesh_state"] == "pending"
    assert cluster["mesh_cidr"] is None          # allocated by the mesh stage
    nodes = cluster["nodes"]
    assert [n["node_rank"] for n in nodes] == [0, 1, 2]
    assert [n["node_index"] for n in nodes] == [0, 1, 2]
    assert [n["role"] for n in nodes] == ["head", "worker", "worker"]
    assert [n["hostname"] for n in nodes] == [
        f"manifold-c-{cid}-n{r}" for r in range(3)]
    assert all(n["status"] == "booting" and n["launch_status"] == "launching"
               for n in nodes)
    assert all(n["mesh_state"] == "pending" and n["mesh_ip"] is None
               for n in nodes)
    assert cluster["head_instance_id"] == nodes[0]["instance_id"]
    for node in nodes:
        launch = db.get_launch(node["instance_id"])
        assert launch["requested_type"] == "gpu_1x_a10"
        assert launch["created_by"] == "alice"
        plan = plans[node["instance_id"]]
        # The same type on every node: never config.yaml's fallbacks.
        assert plan.types_to_try == ["gpu_1x_a10"]
        assert plan.name == node["hostname"]


def test_cluster_hostname_is_a_dns_label():
    name = cluster_hostname("AbC_123def456", 7)
    assert name == "manifold-c-abc123def456-n7"
    assert len(cluster_hostname("f" * 200, 999)) <= 63
    import re
    assert re.fullmatch(r"[a-z0-9-]+", cluster_hostname("x.y/z", 0))


# == 4. schema migration from a database written before Phase 118 ================

MAIN_SCHEMA = """
CREATE TABLE launches (
    id                  TEXT PRIMARY KEY,
    provider            TEXT NOT NULL DEFAULT 'lambda',
    created_at          TEXT NOT NULL,
    requested_type      TEXT NOT NULL,
    launched_type       TEXT,
    region              TEXT NOT NULL,
    filesystem          TEXT,
    connection_mode     TEXT NOT NULL,
    hourly_rate_cents   INTEGER,
    status              TEXT NOT NULL,
    attempts            INTEGER NOT NULL DEFAULT 0,
    error               TEXT,
    lambda_instance_id  TEXT,
    launched_at         TEXT,
    active_at           TEXT,
    terminated_at       TEXT,
    last_seen_at        TEXT,
    resolved_at         TEXT,
    keep_alive          INTEGER NOT NULL DEFAULT 0,
    idle_timeout_seconds REAL
);
CREATE TABLE clusters (
    id                  TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    status              TEXT NOT NULL,
    gpu_type            TEXT NOT NULL,
    region              TEXT NOT NULL,
    filesystem          TEXT NOT NULL,
    node_count          INTEGER NOT NULL,
    head_instance_id    TEXT,
    head_ip             TEXT,
    cost_cents          INTEGER NOT NULL DEFAULT 0,
    terminated_at       TEXT
);
CREATE TABLE cluster_nodes (
    cluster_id          TEXT NOT NULL,
    instance_id         TEXT NOT NULL,
    role                TEXT NOT NULL,
    node_index          INTEGER NOT NULL,
    ip                  TEXT,
    status              TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    PRIMARY KEY (cluster_id, instance_id)
);
"""


def test_migration_from_a_pre_118_database(tmp_path):
    """The tables exactly as main created them, with a terminated two-node
    workspace whose node rows still say what they said when they were
    added ('launching', frozen, and hidden by the old read path)."""
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript(MAIN_SCHEMA)
    now = utcnow()
    for lid, iid in (("la-head", "i-head"), ("la-w1", "i-w1")):
        conn.execute(
            "INSERT INTO launches (id, created_at, requested_type, region, "
            "connection_mode, status, lambda_instance_id) "
            "VALUES (?, ?, 'gpu_1x_a10', 'us-east-1', 'direct-ssh', "
            "'terminated', ?)", (lid, now, iid))
    conn.execute(
        "INSERT INTO clusters (id, name, created_at, status, gpu_type, "
        "region, filesystem, node_count, head_instance_id) VALUES "
        "('cl-old', 'old', ?, 'terminated', 'gpu_1x_a10', 'us-east-1', "
        "'fs', 2, 'la-head')", (now,))
    for lid, rank in (("la-head", 0), ("la-w1", 1)):
        conn.execute(
            "INSERT INTO cluster_nodes VALUES (?, ?, ?, ?, NULL, "
            "'launching', ?)",
            ("cl-old", lid, "head" if rank == 0 else "worker", rank, now))
    conn.commit()
    conn.close()

    db = Database(str(path))
    cluster = db.get_cluster("cl-old")
    for column in ("provider", "created_by", "connection_mode", "mesh_mode",
                   "mesh_cidr", "mesh_state", "mesh_error", "status_detail",
                   "teardown_requested_at", "teardown_requested_by"):
        assert column in cluster and cluster[column] is None
    for node in cluster["nodes"]:
        for column in ("hostname", "mesh_ip", "mesh_state", "mesh_error",
                       "nccl_interface", "status_detail"):
            assert column in node and node[column] is None
        # The frozen 'launching' was replaced by what the launch says.
        assert node["status"] == "terminated"
        assert node["launch_status"] == "terminated"
        assert node["node_rank"] == node["node_index"]
    db.close()

    # Opening it again changes nothing and raises nothing.
    db = Database(str(path))
    db.update_cluster_node("cl-old", "la-w1", status="failed")
    db.close()
    db = Database(str(path))
    assert db.get_cluster("cl-old")["nodes"][1]["status"] == "failed"
    db.close()


def test_get_cluster_nodes_returns_both_statuses_named(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    lid = db.create_launch(requested_type="gpu_1x_a10", region="us-east-1",
                           filesystem="", connection_mode="direct-ssh",
                           hourly_rate_cents=A10_CENTS)
    db.create_cluster(cluster_id="c1", name="c", gpu_type="gpu_1x_a10",
                      region="us-east-1", filesystem="", node_count=1)
    db.add_cluster_node(cluster_id="c1", instance_id=lid, role="head",
                        node_index=0, status="provisioning")
    db.update_launch(lid, status="booting", lambda_instance_id="i-1")
    [node] = db.get_cluster("c1")["nodes"]
    assert node["status"] == "provisioning"      # the node's own
    assert node["launch_status"] == "booting"    # the launch row's
    assert node["lambda_instance_id"] == "i-1"


# == 5. the reconcile sweep =====================================================


async def test_sweep_one_node_happy_path(tmp_path):
    """booting -> provisioning -> active, from the launch row and the
    provisioning gate's connected_at; head_ip once the connection
    recorded it."""
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 1)
    cid, [node] = cluster["id"], cluster["nodes"]
    lid = node["instance_id"]
    assert orch.sweep_cluster_now(cid) == "provisioning"
    assert db.get_cluster(cid)["nodes"][0]["status"] == "booting"

    db.update_launch(lid, status="booting", lambda_instance_id="i-1",
                     launched_at=utcnow())
    orch.sweep_cluster_now(cid)
    assert db.get_cluster(cid)["nodes"][0]["status"] == "booting"

    db.update_launch(lid, connected_at=utcnow())
    assert orch.sweep_cluster_now(cid) == "provisioning"
    assert db.get_cluster(cid)["nodes"][0]["status"] == "provisioning"

    from app.lambda_api import InstanceInfo
    orch._note_cluster_node_ip(InstanceInfo(
        id="i-1", name=node["hostname"], status="active", ip="192.0.2.77",
        region="us-east-1", instance_type="gpu_1x_a10",
        hourly_rate_cents=A10_CENTS, gpu_description="", file_system_names=[]))
    db.update_launch(lid, status="active", active_at=utcnow())
    assert orch.sweep_cluster_now(cid) == "active"
    fresh = db.get_cluster(cid)
    assert fresh["status"] == "active" and fresh["status_detail"] is None
    assert fresh["head_ip"] == "192.0.2.77"
    assert fresh["mesh_state"] is None and fresh["mesh_mode"] is None
    assert fresh["nodes"][0]["status"] == "active"


async def test_one_node_cluster_becomes_active_through_the_real_pipeline(
        tmp_path):
    """No hand-driven rows: the mock cloud boots the node, the provisioning
    gate promotes it, and the dispatcher's sweep hook says active."""
    orch, db, client = make_orch(tmp_path)
    cluster = await orch.launch_cluster(**A10, node_count=1)
    lid = cluster["nodes"][0]["instance_id"]
    launch = await orch.wait_until_settled(lid, timeout=10, poll=0.01)
    assert launch["status"] == "active", launch
    templates, _ = load_templates(
        Path(__file__).resolve().parent.parent.parent / "templates")
    dispatcher = Dispatcher(orch.settings, orch, SQLiteTaskQueue(db),
                            templates, db, client)
    await dispatcher._sweep_clusters()
    fresh = db.get_cluster(cluster["id"])
    assert fresh["status"] == "active"
    assert fresh["head_ip"] == client.instances[
        launch["lambda_instance_id"]].ip
    await orch.shutdown()


async def test_sweep_multi_node_waits_for_the_mesh(tmp_path):
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 2)
    cid = cluster["id"]
    for node in cluster["nodes"]:
        db.update_launch(node["instance_id"], status="active",
                         lambda_instance_id=f"i-{node['node_index']}",
                         connected_at=utcnow(), active_at=utcnow())
    assert orch.sweep_cluster_now(cid) == "provisioning"
    fresh = db.get_cluster(cid)
    assert fresh["mesh_state"] == "pending"
    assert "waiting for the wireguard mesh" in fresh["status_detail"]
    assert [n["status"] for n in fresh["nodes"]] == ["active", "active"]
    # The mesh stage owns mesh_state; once it says ready, the cluster is.
    db.update_cluster(cid, mesh_state="ready")
    assert orch.sweep_cluster_now(cid) == "active"


async def test_a_worker_that_fails_to_boot_degrades_the_cluster(tmp_path):
    """The boot timeout fails the worker's launch row; the sweep marks the
    cluster degraded with that node's reason, and terminates NOTHING."""
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 3)
    cid = cluster["id"]
    ids = await bring_up(orch, client, cluster)
    worker = cluster["nodes"][1]
    reason = (f"instance {ids[1]} did not become active within 2400s; it "
              f"may still be running and billing")
    db.update_launch(worker["instance_id"], status="failed", error=reason,
                     active_at=None)
    terminated = []

    async def no_terminate(*a, **k):
        terminated.append(a)
        raise AssertionError("the sweep must never terminate")

    orch.terminate = no_terminate
    templates, _ = load_templates(
        Path(__file__).resolve().parent.parent.parent / "templates")
    dispatcher = Dispatcher(orch.settings, orch, SQLiteTaskQueue(db),
                            templates, db, client)
    await dispatcher._sweep_clusters()
    fresh = db.get_cluster(cid)
    assert fresh["status"] == "degraded"
    assert fresh["status_detail"] == f"n1: {reason}"
    assert fresh["nodes"][1]["status"] == "failed"
    assert fresh["nodes"][1]["status_detail"] == reason
    assert [fresh["nodes"][r]["status"] for r in (0, 2)] == ["active"] * 2
    assert terminated == []
    assert all(client.instances[i].status == "active" for i in ids.values())
    assert set(orch.connections) == set(ids.values())


async def test_every_node_failing_is_a_failed_cluster(tmp_path):
    orch, db, _ = make_orch(tmp_path)
    cluster = await held_cluster(orch, 2)
    for node in cluster["nodes"]:
        db.update_launch(node["instance_id"], status="failed",
                         error="No capacity after 5 attempts")
    assert orch.sweep_cluster_now(cluster["id"]) == "failed"
    assert cluster["id"] not in db.live_cluster_ids()


async def test_nodes_terminated_one_by_one_close_the_cluster(tmp_path):
    """Every node terminated outside a cluster teardown (DELETE
    /instances on each): the cluster is gone, and says how."""
    orch, db, _ = make_orch(tmp_path)
    cluster = await held_cluster(orch, 2)
    first = cluster["nodes"][0]["instance_id"]
    db.update_launch(first, status="terminated", terminated_at=utcnow())
    assert orch.sweep_cluster_now(cluster["id"]) == "degraded"
    assert "n0: terminated outside a cluster teardown" in db.get_cluster(
        cluster["id"])["status_detail"]
    db.update_launch(cluster["nodes"][1]["instance_id"], status="terminated",
                     terminated_at=utcnow())
    assert orch.sweep_cluster_now(cluster["id"]) == "terminated"
    assert db.get_cluster(cluster["id"])["terminated_at"]


def test_derive_never_calls_an_unknown_node_gone():
    """No launch row is "cannot tell", never "gone"."""
    cluster = {"id": "c", "node_count": 1, "teardown_requested_at": "t",
               "nodes": [{"instance_id": "la", "node_index": 0}]}
    state = derive_cluster_state(cluster, {"la": None})
    assert state["cluster"]["status"] != "terminated"
    assert "no launch row" in state["nodes"]["la"]["status_detail"]


async def test_teardown_of_a_pre_118_workspace_with_no_node_finishes(
        tmp_path):
    """Review finding (Phase 118). Before this phase a refused workspace
    launch left its cluster row 'failed' with NO node rows (the row was
    written first, the launch refused, the rollback marked it failed).
    Tearing one down from the dashboard or MCP used to flip it to
    'provisioning', a claim that machines were coming up, and put it back
    in the sweep for good: no teardown could ever finish it."""
    orch, db, _ = make_orch(tmp_path)
    db.create_cluster(cluster_id="abc123abc123", name="workspace-abc",
                      gpu_type="gpu_1x_a10", region="us-east-1",
                      filesystem="manifold-data", node_count=1)
    db.update_cluster_status("abc123abc123", "failed")
    assert "abc123abc123" not in db.live_cluster_ids()
    res = await orch.terminate_cluster("abc123abc123", caller="owner")
    assert res["terminated"] is True
    assert res["status"] == "terminated" and res["reports"] == []
    after = db.get_cluster("abc123abc123")
    assert after["status"] == "terminated" and after["terminated_at"]
    assert "no node was ever recorded" in after["status_detail"]
    assert "abc123abc123" not in db.live_cluster_ids()
    # Again: idempotent, still terminated.
    again = await orch.terminate_cluster("abc123abc123", caller="owner")
    assert again["terminated"] is True
    # Never torn down but swept (a pre-118 row left 'provisioning' by a
    # crash mid-launch): failed, never provisioning.
    db.create_cluster(cluster_id="def456def456", name="workspace-def",
                      gpu_type="gpu_1x_a10", region="us-east-1",
                      filesystem="manifold-data", node_count=1)
    assert orch.sweep_cluster_now("def456def456") == "failed"
    assert "no node is recorded" in db.get_cluster(
        "def456def456")["status_detail"]
    assert "def456def456" not in db.live_cluster_ids()


# == 6. teardown ===============================================================


async def test_teardown_reports_a_blocked_node_and_takes_the_rest_down(
        tmp_path):
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 3)
    cid = cluster["id"]
    ids = await bring_up(orch, client, cluster)
    stuck = [{"path": "outputs/model.pt", "size_bytes": 10}]
    orch.rescue = rescue_with({ids[1]: stuck})

    res = await orch.terminate_cluster(cid)
    assert res["terminated"] is False
    by_rank = {r["node_rank"]: r for r in res["reports"]}
    assert by_rank[1]["outcome"] == "blocked"
    assert by_rank[1]["unpersisted_files"] == stuck
    assert by_rank[1]["rescue"]["unsaved"] == stuck
    assert by_rank[1]["instance_id"] == ids[1]
    assert by_rank[1]["error"]                       # older clients read it
    for rank in (0, 2):
        assert by_rank[rank]["outcome"] == "terminated"
        assert by_rank[rank]["terminated"] is True
        assert client.instances[ids[rank]].status == "terminated"
    # The survivor is still tracked: running, connected, its launch row
    # active, its cluster open and degraded, and the teardown on record.
    assert client.instances[ids[1]].status == "active"
    assert ids[1] in orch.connections
    survivor = cluster["nodes"][1]["instance_id"]
    assert db.get_launch(survivor)["status"] == "active"
    fresh = db.get_cluster(cid)
    assert fresh["status"] == "degraded"
    assert fresh["teardown_requested_at"]
    assert "n1" in fresh["status_detail"]
    assert cid in db.live_cluster_ids()

    # The files get saved; the teardown run again finishes the job, and
    # the nodes already down are not touched again.
    orch.rescue = rescue_with({})
    calls = []
    real_terminate = orch.terminate

    async def counting(instance_id, **kw):
        calls.append(instance_id)
        return await real_terminate(instance_id, **kw)

    orch.terminate = counting
    again = await orch.terminate_cluster(cid)
    assert again["terminated"] is True
    assert calls == [ids[1]]
    outcomes = {r["node_rank"]: r["outcome"] for r in again["reports"]}
    assert outcomes == {0: "already_terminated", 1: "terminated",
                        2: "already_terminated"}
    fresh = db.get_cluster(cid)
    assert fresh["status"] == "terminated" and fresh["terminated_at"]
    assert all(n["status"] == "terminated" for n in fresh["nodes"])

    # And once more: idempotent, no provider call at all.
    calls.clear()
    third = await orch.terminate_cluster(cid)
    assert third["terminated"] is True and calls == []
    assert {r["outcome"] for r in third["reports"]} == {"already_terminated"}


async def test_teardown_runs_the_nodes_concurrently(tmp_path):
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 3)
    ids = await bring_up(orch, client, cluster)
    started, release = [], asyncio.Event()

    async def slow_rescue(instance_id, files=None):
        started.append(instance_id)
        await release.wait()
        return await rescue_with({})(instance_id)

    orch.rescue = slow_rescue
    teardown = asyncio.create_task(orch.terminate_cluster(cluster["id"]))
    for _ in range(50):
        await asyncio.sleep(0)
        if len(started) == 3:
            break
    assert sorted(started) == sorted(ids.values())   # all three at once
    release.set()
    assert (await teardown)["terminated"] is True


async def test_teardown_passes_the_caller_to_the_ownership_guard(tmp_path):
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 2, created_by="bob")
    ids = await bring_up(orch, client, cluster)
    orch.rescue = rescue_with({})
    with pytest.raises(TerminationRefused) as exc:
        await orch.terminate_cluster(cluster["id"], caller="alice")
    assert exc.value.owner == "bob"
    assert str(exc.value).startswith(f"Cluster {cluster['id']} was launched")
    # Refused before any node was touched.
    assert all(client.instances[i].status == "active" for i in ids.values())
    assert db.get_cluster(cluster["id"])["teardown_requested_at"] is None
    res = await orch.terminate_cluster(cluster["id"], caller="alice",
                                       confirm_owner="bob")
    assert res["terminated"] is True
    audits = [r for r in db.list_audit(limit=50)
              if r["action"] == "terminate_cluster"]
    assert audits and audits[0]["actor"] == "alice"


async def test_cluster_nodes_back_up_to_their_own_folder(tmp_path):
    """Two nodes of one cluster share a filesystem. Each node's rescue
    rsyncs into ephemeral-backup/<cluster>/n<rank>/, so the same file on
    two nodes survives twice. A single instance has its launch's folder."""
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 2)
    ids = await bring_up(orch, client, cluster, connect=False)
    commands = {}

    class RecordingConn(FakeConn):
        def __init__(self, iid):
            super().__init__()
            self.iid = iid

        async def run(self, command, timeout=None):
            commands[self.iid] = command
            return 0, "", ""

    for iid in ids.values():
        orch.connections[iid] = RecordingConn(iid)
    for rank, iid in ids.items():
        res = await orch.sync_ephemeral(iid)
        want = (f"/lambda/nfs/manifold-data/ephemeral-backup/"
                f"{cluster['id']}/n{rank}/")
        assert res["synced_to"] == want
        assert commands[iid].endswith(f" && mkdir -p {want} && {copy_command(want)}")

    lone = db.create_launch(requested_type="gpu_1x_a10", region="us-east-1",
                            filesystem="manifold-data",
                            connection_mode="direct-ssh",
                            hourly_rate_cents=A10_CENTS)
    db.update_launch(lone, status="active", lambda_instance_id="i-lone")
    orch.connections["i-lone"] = RecordingConn("i-lone")
    res = await orch.sync_ephemeral("i-lone")
    assert res["synced_to"] == (
        f"/lambda/nfs/manifold-data/ephemeral-backup/undated-{lone}/")


def test_backup_destination():
    launch = {"id": "ab12", "launched_at": "2026-12-23T18:00:00+00:00"}
    assert backup_destination("fs", launch) == \
        "/lambda/nfs/fs/ephemeral-backup/2026-12-23-ab12/"
    for bad in ({"id": "a/../b"}, {"id": "a b"}, {"id": "ab", "launched_at": "$(reboot) x"}):
        with pytest.raises(ValueError):
            backup_destination("fs", bad)
    with pytest.raises(ValueError):
        backup_destination("fs")
    assert backup_destination("fs", cluster_id="abc123", node_rank=2) == \
        "/lambda/nfs/fs/ephemeral-backup/abc123/n2/"
    for bad in ({"cluster_id": "a b", "node_rank": 0},
                {"cluster_id": "a;rm", "node_rank": 0},
                {"cluster_id": "abc", "node_rank": -1},
                {"cluster_id": "abc", "node_rank": None}):
        with pytest.raises(ValueError):
            backup_destination("fs", **bad)


# == 7. the idle sweep and the ceilings: one unit ===============================

TIMEOUT = 1800.0
NOW = 50_000.0


class IdleHarness:
    """A dispatcher over a real orchestrator whose terminate() records the
    call and closes the launch row, the way the real one ends."""

    def __init__(self, tmp_path):
        templates, _ = load_templates(
            Path(__file__).resolve().parent.parent.parent / "templates")
        self.orch, self.db, self.client = make_orch(
            tmp_path, idle=IdleSettings(timeout_seconds=TIMEOUT,
                                        poll_seconds=15.0))
        self.queue = SQLiteTaskQueue(self.db)
        self.dispatcher = Dispatcher(self.orch.settings, self.orch,
                                     self.queue, templates, self.db,
                                     self.client, clock=lambda: NOW)
        self.terminated: list[tuple[str, dict]] = []
        self.cluster_calls: list[tuple[str, dict]] = []

        async def terminate(instance_id, **kwargs):
            self.terminated.append((instance_id, kwargs))
            self.orch.connections.pop(instance_id, None)
            launch = self.db.find_launch_by_instance(instance_id)
            if launch:
                self.db.update_launch(launch["id"], status="terminated",
                                      terminated_at=utcnow())
            return {"instance_id": instance_id, "terminated": True}

        self.orch.terminate = terminate
        real_cluster = self.orch.terminate_cluster

        async def terminate_cluster(cluster_id, **kwargs):
            self.cluster_calls.append((cluster_id, kwargs))
            return await real_cluster(cluster_id, **kwargs)

        self.orch.terminate_cluster = terminate_cluster

    async def cluster(self, n, *, idle_for=TIMEOUT + 60, **launch_fields):
        cluster = await held_cluster(self.orch, n)
        ids = {}
        for node in cluster["nodes"]:
            iid = f"i-{cluster['id']}-{node['node_index']}"
            self.db.update_launch(node["instance_id"], status="active",
                                  lambda_instance_id=iid,
                                  launched_at=utcnow(), active_at=utcnow(),
                                  connected_at=utcnow(), **launch_fields)
            self.orch.connections[iid] = FakeConn()
            self.dispatcher.last_activity[iid] = NOW - idle_for
            ids[node["node_index"]] = iid
        return cluster, ids

    def single(self, iid, *, idle_for=TIMEOUT + 60):
        lid = self.db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", connection_mode="direct-ssh",
            hourly_rate_cents=A10_CENTS)
        self.db.update_launch(lid, status="active", lambda_instance_id=iid)
        self.orch.connections[iid] = FakeConn()
        self.dispatcher.last_activity[iid] = NOW - idle_for
        return lid

    def pre_118_cluster(self, n, *, idle_for=TIMEOUT + 60):
        """A cluster written the way launch_cluster wrote one before Phase
        113b: one ordinary launch per node, then the cluster row and a node
        row per launch. No mesh mode: the Phase 118 migration adds that
        column as NULL. Returns (cluster id, rank -> instance id)."""
        ids, launch_ids = {}, []
        for rank in range(n):
            ids[rank] = f"i-old-{rank}"
            launch_ids.append(self.single(ids[rank], idle_for=idle_for))
        cid = "pre118multi"
        self.db.create_cluster(cluster_id=cid, name="cluster-old",
                               gpu_type="gpu_1x_a10", region="us-east-1",
                               filesystem="manifold-data", node_count=n,
                               head_instance_id=launch_ids[0])
        for rank, lid in enumerate(launch_ids):
            self.db.add_cluster_node(
                cluster_id=cid, instance_id=lid, node_index=rank,
                role="head" if rank == 0 else "worker", status="booting")
        return cid, ids


@pytest.fixture
def idle(tmp_path):
    return IdleHarness(tmp_path)


async def test_head_traffic_keeps_the_workers_alive(idle):
    """The gateway only ever touches the head. A worker silent for longer
    than the timeout is not idle while its head is serving."""
    cluster, ids = await idle.cluster(3)
    idle.dispatcher.touch_activity(ids[0])         # a request to the head
    await idle.dispatcher._check_idle()
    assert idle.terminated == [] and idle.cluster_calls == []
    for rank in (1, 2):
        state = idle.dispatcher.activity_status(ids[rank])
        assert state["state"] == "idle_countdown"   # counting from the head


async def test_a_busy_node_protects_the_whole_cluster(idle):
    """A batch job on one worker pins its box; the head and the other
    worker, idle past the timeout, are held by it and say so."""
    cluster, ids = await idle.cluster(3)
    task_id = idle.queue.enqueue(template="whisper-batch", parameters={})
    idle.queue.mark_running(task_id, ids[2])
    await idle.dispatcher._check_idle()
    assert idle.terminated == [] and idle.cluster_calls == []
    head = idle.dispatcher.activity_status(ids[0])
    assert head["state"] == "cluster_active"
    assert "n2 is batch_running" in head["reason"]
    # busy is the head's OWN work, and it was judged idle: false, not a
    # true borrowed from the node that holds the cluster (review nit).
    assert head["busy"] is False
    assert idle.dispatcher.activity_status(ids[2])["busy"] is True


async def test_an_idle_cluster_goes_down_as_one(idle):
    cluster, ids = await idle.cluster(3)
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [cluster["id"]]
    assert idle.cluster_calls[0][1]["force"] is False
    assert sorted(i for i, _ in idle.terminated) == sorted(ids.values())
    assert all(kw["force"] is False for _, kw in idle.terminated)
    assert idle.db.get_cluster(cluster["id"])["status"] == "terminated"
    assert not any(i in idle.dispatcher.last_activity for i in ids.values())


async def test_an_unreachable_node_holds_an_idle_cluster(idle):
    cluster, ids = await idle.cluster(2)
    idle.orch.connections[ids[1]].state = ConnectionState.RECONNECTING
    await idle.dispatcher._check_idle()
    assert idle.terminated == [] and idle.cluster_calls == []


async def test_a_node_that_never_answered_does_not_hold_an_idle_cluster(idle):
    """One worker never took an SSH connection, so no mesh and no work: the
    whole cluster billed until somebody came (Phase 270). A node that did
    answer once still holds it, as above."""
    cluster, ids = await idle.cluster(2)
    idle.orch.connections[ids[1]].state = ConnectionState.RECONNECTING
    idle.orch.connections[ids[1]].last_error = "no answer"
    idle.orch._live_ids = set(ids.values())
    idle.db.update_launch(cluster["nodes"][1]["instance_id"],
                          connected_at=None, ssh_unanswered_at=utcnow())
    await idle.dispatcher._check_idle()
    assert idle.cluster_calls == []             # it has its idle timeout first
    assert "it ends with its cluster" in \
        idle.dispatcher.activity_status(ids[1])["reason"]
    clock = idle.dispatcher._clock
    idle.dispatcher._clock = lambda: clock() + 7200
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [cluster["id"]]
    assert idle.cluster_calls[0][1]["force"] is False
    assert sorted(i for i, _ in idle.terminated) == sorted(ids.values())


async def test_a_node_past_its_ceiling_takes_the_cluster_down(idle):
    """max_lifetime on one node: the whole cluster goes, through
    terminate_cluster(force=False), even while the head serves."""
    cluster, ids = await idle.cluster(2, idle_for=10)
    head_launch = cluster["nodes"][0]["instance_id"]
    idle.db.update_launch(head_launch, max_lifetime_seconds=3600,
                          launched_at=ago(3700))
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [cluster["id"]]
    assert idle.cluster_calls[0][1]["force"] is False
    assert sorted(i for i, _ in idle.terminated) == sorted(ids.values())


async def test_a_batch_job_on_a_worker_defers_the_cluster_ceiling(idle):
    cluster, ids = await idle.cluster(2, idle_for=10)
    idle.db.update_launch(cluster["nodes"][0]["instance_id"],
                          max_lifetime_seconds=3600, launched_at=ago(3700))
    task_id = idle.queue.enqueue(template="whisper-batch", parameters={})
    idle.queue.mark_running(task_id, ids[1])
    await idle.dispatcher._check_idle()
    assert idle.terminated == [] and idle.cluster_calls == []
    why = idle.dispatcher._ceiling_deferred[ids[0]]
    assert "a batch job is running on n1" in why
    # Noted once, not once per pass.
    await idle.dispatcher._check_idle()
    deferred = [r for r in idle.db.list_audit(limit=100)
                if r["action"] == "ceiling_deferred"]
    assert len(deferred) == 1


async def test_single_instances_beside_a_cluster_keep_their_behaviour(idle):
    cluster, ids = await idle.cluster(2)
    idle.dispatcher.touch_activity(ids[0])
    idle.single("i-lone")
    await idle.dispatcher._check_idle()
    assert [i for i, _ in idle.terminated] == ["i-lone"]
    assert idle.cluster_calls == []


async def test_a_blocked_cluster_teardown_backs_off(idle):
    cluster, ids = await idle.cluster(2)

    async def blocked(cluster_id, **kwargs):
        idle.cluster_calls.append((cluster_id, kwargs))
        return {"cluster_id": cluster_id, "terminated": False,
                "reports": [{"node_rank": 1, "outcome": "blocked"}]}

    idle.orch.terminate_cluster = blocked
    await idle.dispatcher._check_idle()
    for iid in ids.values():                      # still idle next pass
        idle.dispatcher.last_activity[iid] = NOW - TIMEOUT - 60
    await idle.dispatcher._check_idle()
    assert len(idle.cluster_calls) == 1           # backing off
    audits = [r["detail"] for r in idle.db.list_audit(limit=50)
              if r["action"] == "idle_termination_blocked"]
    assert audits and "n1 blocked" in audits[0]


# -- the idle verdict is read again before the teardown (review round three) ---
#
# A box on its own is judged and terminated at its turn in the pass. A
# cluster is torn down after the whole pass, which first awaited the rescue
# of every other box and cluster going down (minutes, with a long rsync).
# Traffic, a dropped connection or a batch job in that time was not seen.

def during_the_first_rescue(idle, first_ids, happen) -> None:
    """The first terminate() of any of `first_ids` takes a while (a rescue
    in progress); `happen` is what goes on meanwhile."""
    inner = idle.orch.terminate
    fired = []

    async def terminate(instance_id, **kwargs):
        if instance_id in first_ids and not fired:
            fired.append(instance_id)
            await asyncio.sleep(0)
            happen()
        return await inner(instance_id, **kwargs)

    idle.orch.terminate = terminate


async def test_traffic_during_another_teardown_keeps_a_cluster_up(idle):
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)
    during_the_first_rescue(idle, set(first_ids.values()),
                            lambda: idle.dispatcher.touch_activity(
                                second_ids[0]))   # a request to its head
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    assert not any(i in second_ids.values() for i, _ in idle.terminated)
    worker = idle.dispatcher.activity_status(second_ids[1])
    assert worker["state"] == "cluster_active"
    assert "n0 saw activity after it was judged idle" in worker["reason"]


async def test_a_node_that_drops_during_another_teardown_is_not_destroyed(
        idle):
    """The rescue of a node that cannot be reached reports nothing found,
    so a teardown then would destroy it with nothing saved."""
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)

    def drop():
        idle.orch.connections[second_ids[1]].state = \
            ConnectionState.RECONNECTING

    during_the_first_rescue(idle, set(first_ids.values()), drop)
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    assert not any(i in second_ids.values() for i, _ in idle.terminated)
    head = idle.dispatcher.activity_status(second_ids[0])
    assert "n1 is no longer reachable" in head["reason"]


async def test_a_lone_box_behind_a_cluster_does_not_hide_its_traffic(idle):
    """The cluster's verdicts come first in the pass; the box behind it is
    rescued and terminated inline before the cluster is judged."""
    cluster, ids = await idle.cluster(2)
    idle.single("i-lone")
    during_the_first_rescue(idle, {"i-lone"},
                            lambda: idle.dispatcher.touch_activity(ids[0]))
    await idle.dispatcher._check_idle()
    assert [i for i, _ in idle.terminated] == ["i-lone"]
    assert idle.cluster_calls == []


async def test_a_batch_job_started_during_another_teardown_holds_a_cluster(
        idle):
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)

    def start_job():
        task_id = idle.queue.enqueue(template="whisper-batch", parameters={})
        idle.queue.mark_running(task_id, second_ids[1])

    during_the_first_rescue(idle, set(first_ids.values()), start_job)
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    head = idle.dispatcher.activity_status(second_ids[0])
    assert "a batch job started on n1" in head["reason"]


# -- review round four: the holds that touch nothing are read again too -------
#
# set_keep_alive and a telemetry sample never call touch_activity, so the
# round-three "touched since the pass began" check could not see either.


async def test_keep_alive_switched_on_during_another_teardown_holds(idle):
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)
    during_the_first_rescue(
        idle, set(first_ids.values()),
        lambda: idle.dispatcher.set_keep_alive(second_ids[0], True))
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    assert not any(i in second_ids.values() for i, _ in idle.terminated)
    worker = idle.dispatcher.activity_status(second_ids[1])
    assert worker["state"] == "cluster_active"
    assert "n0 was switched to keep-alive" in worker["reason"]


async def test_two_one_node_workspaces_keep_alive_on_the_second(idle):
    """The configuration that ships (clusters.max_nodes: 1): every
    workspace is a one-node cluster. On main each box was judged at its
    own turn, so keep-alive switched on for the second during the first's
    rescue was honoured; it must still be."""
    w1, w1_ids = await idle.cluster(1)
    w2, w2_ids = await idle.cluster(1)
    during_the_first_rescue(
        idle, set(w1_ids.values()),
        lambda: idle.dispatcher.set_keep_alive(w2_ids[0], True))
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [w1["id"]]
    assert [i for i, _ in idle.terminated] == [w1_ids[0]]


async def test_gpu_work_seen_during_another_teardown_holds(idle):
    """The per-node LAST GATE spares a node whose GPU worked in its
    window. A sample that lands while the pass waits is asked too."""
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)
    during_the_first_rescue(
        idle, set(first_ids.values()),
        lambda: idle.db.record_telemetry_sample(
            second_ids[1], gpu_name="A10", vram_used_mib=20000,
            vram_total_mib=24000, util_pct=95))
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    head = idle.dispatcher.activity_status(second_ids[0])
    assert "n1 shows GPU work" in head["reason"]


async def test_a_quiet_gpu_sample_does_not_hold(idle):
    """Control: a sample under idle.busy_util_pct is no evidence of work,
    so the second cluster still goes down."""
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)
    during_the_first_rescue(
        idle, set(first_ids.values()),
        lambda: idle.db.record_telemetry_sample(
            second_ids[1], gpu_name="A10", vram_used_mib=20000,
            vram_total_mib=24000, util_pct=2))
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"], second["id"]]


# -- review round five: the node the re-check names keeps its own state --------
#
# The re-check above holds the cluster. It used to note every node judged
# idle as cluster_active with busy false, including the node whose GPU work,
# lost connection or new batch job it had just found. GET /instances (MCP
# list_instances) then said busy=false for a GPU at 95% until the next pass.


def _gpu_sample(idle, iid, util_pct):
    idle.db.record_telemetry_sample(iid, gpu_name="A10", vram_used_mib=20000,
                                    vram_total_mib=24000, util_pct=util_pct)


def _drop(idle, iid):
    idle.orch.connections[iid].state = ConnectionState.RECONNECTING


def _start_batch(idle, iid):
    # As the real dispatch does: the job is marked running and its start
    # touches the clock, so the re-check must name the job, not the touch.
    task_id = idle.queue.enqueue(template="whisper-batch", parameters={})
    idle.queue.mark_running(task_id, iid)
    idle.dispatcher.touch_activity(iid)


@pytest.mark.parametrize("happen, state, busy", [
    (lambda idle, iid: _gpu_sample(idle, iid, 95), "gpu_busy", True),
    (_drop, "unreachable", None),
    (_start_batch, "batch_running", True),
    (lambda idle, iid: idle.dispatcher.set_keep_alive(iid, True),
     "keep_alive", False),
    # A touch says the node was used, not whether work runs there now:
    # "could not tell", never false.
    (lambda idle, iid: idle.dispatcher.touch_activity(iid),
     "cluster_active", None),
], ids=["gpu-work", "dropped", "batch-job", "keep-alive", "touched"])
async def test_the_node_the_recheck_names_keeps_its_own_state(
        idle, happen, state, busy):
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)
    during_the_first_rescue(idle, set(first_ids.values()),
                            lambda: happen(idle, second_ids[1]))
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    named = idle.dispatcher.activity_status(second_ids[1])
    assert (named["state"], named["busy"]) == (state, busy), named
    assert named["reason"].startswith(f"part of cluster {second['id']}")
    # The head's own work was idle: false, and its reason names n1.
    head = idle.dispatcher.activity_status(second_ids[0])
    assert (head["state"], head["busy"]) == ("cluster_active", False)
    assert head["reason"] == named["reason"]       # one reason, naming n1
    assert "n1" in head["reason"]


async def test_two_one_node_workspaces_gpu_work_on_the_second_reads_busy(
        idle):
    """The configuration that ships: on main the second box was judged at
    its own turn, after the sample, and read gpu_busy with busy true."""
    w1, w1_ids = await idle.cluster(1)
    w2, w2_ids = await idle.cluster(1)
    during_the_first_rescue(idle, set(w1_ids.values()),
                            lambda: _gpu_sample(idle, w2_ids[0], 95))
    await idle.dispatcher._check_idle()
    assert [i for i, _ in idle.terminated] == [w1_ids[0]]
    status = idle.dispatcher.activity_status(w2_ids[0])
    assert (status["state"], status["busy"]) == ("gpu_busy", True)


# -- review round five: a worker that never connected does not hold a ceiling --


async def test_a_worker_that_never_booted_does_not_hold_the_ceiling(idle):
    """A boot timeout: the worker's machine id is recorded, its launch is
    'failed' with no connected_at, and it has no connection. Its machine
    may still bill, so it is still a member, but it never answered SSH: it
    ran nothing and holds nothing. The head's ceiling takes the cluster
    down, every node through force=False. It used to read "n1 is not
    reachable, so its files cannot be saved" and hold the head for good."""
    cluster, ids = await idle.cluster(2, idle_for=10)
    idle.db.update_launch(cluster["nodes"][0]["instance_id"],
                          max_lifetime_seconds=3600, launched_at=ago(3700))
    idle.db.update_launch(
        cluster["nodes"][1]["instance_id"], status="failed", connected_at=None,
        error=f"instance {ids[1]} did not become active within 1200s; it may "
              f"still be running and billing",
        ssh_unanswered_at=utcnow())      # as the boot timeout writes it
    idle.orch.connections.pop(ids[1])
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [cluster["id"]]
    assert idle.cluster_calls[0][1]["force"] is False
    assert sorted(i for i, _ in idle.terminated) == sorted(ids.values())
    assert all(kw["force"] is False for _, kw in idle.terminated)
    assert not [r for r in idle.db.list_audit(limit=50)
                if r["action"] == "ceiling_deferred"]


async def test_a_failed_worker_that_was_reached_still_holds_the_ceiling(idle):
    """Control: a worker that answered SSH once (connected_at is set) and
    failed provisioning later may hold files. Unreachable now, it defers
    the head's ceiling, as before."""
    cluster, ids = await idle.cluster(2, idle_for=10)
    idle.db.update_launch(cluster["nodes"][0]["instance_id"],
                          max_lifetime_seconds=3600, launched_at=ago(3700))
    idle.db.update_launch(
        cluster["nodes"][1]["instance_id"], status="failed",
        error=f"instance {ids[1]} answered SSH and then stopped answering")
    _drop(idle, ids[1])
    await idle.dispatcher._check_idle()
    assert idle.cluster_calls == [] and idle.terminated == []
    assert "n1 is not reachable" in idle.dispatcher._ceiling_deferred[ids[0]]


# -- review round six: every node the re-check finds keeps its own state -------
#
# Round five reported the FIRST node the re-check found with its own state.
# In multi-node serving one request touches the head and drives every
# node's GPU, so the head is found first and a worker at 95% read busy=false.


@pytest.mark.parametrize("happen, state, busy, why", [
    (lambda idle, iid: _gpu_sample(idle, iid, 95), "gpu_busy", True,
     "n1 shows GPU work"),
    (_drop, "unreachable", None, "n1 is no longer reachable"),
    (_start_batch, "batch_running", True, "a batch job started on n1"),
], ids=["gpu-work", "dropped", "batch-job"])
async def test_a_worker_changed_beside_a_touched_head_keeps_its_own_state(
        idle, happen, state, busy, why):
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)

    def both():
        idle.dispatcher.touch_activity(second_ids[0])   # a request to n0
        happen(idle, second_ids[1])                      # and n1 changes
    during_the_first_rescue(idle, set(first_ids.values()), both)
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    head = idle.dispatcher.activity_status(second_ids[0])
    worker = idle.dispatcher.activity_status(second_ids[1])
    assert (head["state"], head["busy"]) == ("cluster_active", None), head
    assert (worker["state"], worker["busy"]) == (state, busy), worker
    # One reason for the cluster, naming what changed on each node.
    assert head["reason"] == worker["reason"]
    assert "n0 saw activity after it was judged idle" in head["reason"]
    assert why in head["reason"]


async def test_gpu_work_on_both_nodes_reads_busy_on_both(idle):
    """Tensor parallel across two nodes: one request, both GPUs at 95%."""
    first, first_ids = await idle.cluster(2)
    second, second_ids = await idle.cluster(2)

    def both():
        _gpu_sample(idle, second_ids[0], 95)
        _gpu_sample(idle, second_ids[1], 95)
    during_the_first_rescue(idle, set(first_ids.values()), both)
    await idle.dispatcher._check_idle()
    for iid in second_ids.values():
        status = idle.dispatcher.activity_status(iid)
        assert (status["state"], status["busy"]) == ("gpu_busy", True)


# -- review round six: a drop the re-check finds is not idle time --------------
#
# The per-node pass drops the idle clock of a node it finds unreachable, so
# after a reconnect it starts a fresh window. The re-check noted the same
# state but kept the clock, so a node that dropped during another box's
# rescue and came back was reaped on the next pass. On main a one-node
# workspace was judged at its own turn and got the fresh window.


@pytest.mark.parametrize("nodes", [1, 2], ids=["one-node", "two-node"])
async def test_a_drop_the_recheck_finds_restarts_the_idle_window(idle, nodes):
    first, first_ids = await idle.cluster(nodes)
    second, second_ids = await idle.cluster(nodes)
    last = second_ids[nodes - 1]
    during_the_first_rescue(idle, set(first_ids.values()),
                            lambda: _drop(idle, last))
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    assert last not in idle.dispatcher.last_activity
    idle.orch.connections[last].state = ConnectionState.CONNECTED  # back
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    assert not any(i in second_ids.values() for i, _ in idle.terminated)
    status = idle.dispatcher.activity_status(last)
    assert status["state"] == "idle_countdown"
    assert "for 0s of a 1800s window" in status["reason"]


# -- review round six: "ever reached" survives the orphan repair ---------------
#
# A box whose SSH never answered is listed active by its provider, so the
# reconcile sweep's orphan repair makes its failed row 'active' within one
# tick. Round five took every active node as reached, so such a worker held
# the head's ceiling for good again. Since round seven the evidence is
# ssh_unanswered_at, written where Manifold closes a launch knowing its SSH
# never answered and cleared the first time it does.


class ListedConn(FakeConn):
    """A FakeConn with what instances_with_state reads off a connection."""
    last_error = ""
    tunnel_port = None
    target = ""
    restart_asked_at = None


async def test_a_worker_whose_ssh_never_answered_does_not_hold_the_ceiling(
        idle):
    orch, db, client = idle.orch, idle.db, idle.client
    cluster = await held_cluster(orch, 2)
    ids = await bring_up(orch, client, cluster, connect=False)
    head_lid = cluster["nodes"][0]["instance_id"]
    worker_lid = cluster["nodes"][1]["instance_id"]
    db.update_launch(head_lid, launched_at=ago(3700),
                     max_lifetime_seconds=3600)
    orch.connections[ids[0]] = ListedConn(client.instances[ids[0]].ip)
    idle.dispatcher.last_activity[ids[0]] = NOW - 10
    # The worker's box came up active, its connection was opened, and SSH
    # never answered: the provisioning gate closed the launch.
    db.update_launch(worker_lid, status="booting", connected_at=None,
                     active_at=None)
    orch.connections[ids[1]] = ListedConn(
        client.instances[ids[1]].ip, state=ConnectionState.CONNECTING)
    orch._fail_provisioning(worker_lid, f"instance {ids[1]} never accepted "
                                        f"an SSH connection within 1200s",
                            ssh_never_answered=True)
    await orch.instances_with_state()          # the adopt tick's reconcile
    worker = db.get_launch(worker_lid)
    assert worker["status"] == "active"        # orphan-repaired
    assert worker["connected_at"] is None
    assert worker["ssh_unanswered_at"]         # the evidence survives it
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [cluster["id"]]
    assert idle.cluster_calls[0][1]["force"] is False
    assert not [r for r in db.list_audit(limit=50)
                if r["action"] == "ceiling_deferred"]


async def test_a_repaired_worker_that_answers_ssh_loses_its_mark_and_holds(
        idle):
    """The other half: once the repaired worker's connection reaches
    CONNECTED, its "SSH never answered" mark is cleared, so when it drops
    it may hold files, and the head's ceiling waits for it as before. No
    connected_at is invented for it (review round seven): the row is not
    booting, so this is not known to be its first answer."""
    cluster, ids = await idle.cluster(2, idle_for=10)
    idle.db.update_launch(cluster["nodes"][0]["instance_id"],
                          max_lifetime_seconds=3600, launched_at=ago(3700))
    worker_lid = cluster["nodes"][1]["instance_id"]
    idle.db.update_launch(worker_lid, status="active", connected_at=None,
                          active_at=None,  # as the orphan repair leaves it
                          ssh_unanswered_at=utcnow())
    idle.orch.connections.pop(ids[1])
    idle.orch._open_connection("direct-ssh", InstanceInfo(
        id=ids[1], name="n1", status="active", ip="192.0.2.21",
        region="us-east-1", instance_type="gpu_1x_a10",
        hourly_rate_cents=A10_CENTS))
    conn = idle.orch.connections[ids[1]]
    for _ in range(200):
        if conn.state == ConnectionState.CONNECTED:
            break
        await asyncio.sleep(0.01)
    assert conn.state == ConnectionState.CONNECTED
    row = idle.db.get_launch(worker_lid)
    assert row["ssh_unanswered_at"] is None
    assert row["connected_at"] is None
    await conn.close()                         # and then it drops
    await idle.dispatcher._check_idle()
    assert idle.cluster_calls == [] and idle.terminated == []
    assert "n1 is not reachable" in idle.dispatcher._ceiling_deferred[ids[0]]


async def test_a_worker_first_reached_while_the_pass_waited_holds(idle):
    """connected_at is read when the ceiling is judged, not taken from the
    rows read when the pass began: a worker that first answered SSH while
    the pass waited on another teardown, and dropped again, may hold
    files."""
    first, first_ids = await idle.cluster(2)          # idle, torn down first
    second, second_ids = await idle.cluster(2, idle_for=10)
    head_lid, worker_lid = (n["instance_id"] for n in second["nodes"])
    idle.db.update_launch(head_lid, max_lifetime_seconds=3600,
                          launched_at=ago(3700))
    idle.db.update_launch(worker_lid, connected_at=None,   # not reached yet
                          ssh_unanswered_at=utcnow())
    idle.orch.connections[second_ids[1]].state = ConnectionState.CONNECTING

    def answers_then_drops():
        idle.orch._note_ssh_answered(second_ids[1])     # its first connect
        _drop(idle, second_ids[1])
    during_the_first_rescue(idle, set(first_ids.values()), answers_then_drops)
    await idle.dispatcher._check_idle()
    assert [c for c, _ in idle.cluster_calls] == [first["id"]]
    assert "n1 is not reachable" in \
        idle.dispatcher._ceiling_deferred[second_ids[0]]


# -- review round six: a worker's countdown is its cluster's -------------------


async def test_a_workers_idle_countdown_follows_its_cluster(idle):
    """The sweep keeps a worker up while its head serves; the card must
    not say "0m left" for it."""
    cluster, ids = await idle.cluster(2)
    idle.dispatcher.touch_activity(ids[0])         # a request to the head
    await idle.dispatcher._check_idle()
    assert idle.cluster_calls == []
    worker = idle.dispatcher.idle_status(ids[1])
    assert (worker["idle_seconds"], worker["timeout_seconds"]) == (0, 1800)


# -- review round four: a multi-node cluster from before Phase 118 -------------
#
# Until Phase 113b (2026-12-10) the dashboard launched two-node workspaces of
# separate machines with no mesh. main ran each node as an ordinary box.
# After the upgrade they must not be mistaken for a Phase 118 mesh cluster.


async def test_a_pre_118_multi_node_cluster_is_separate_machines(idle):
    cid, ids = idle.pre_118_cluster(2)
    assert idle.orch.sweep_cluster_now(cid) == "active"
    cluster = idle.db.get_cluster(cid)
    assert "2 separate machines with no mesh" in cluster["status_detail"]
    assert "waiting" not in cluster["status_detail"]   # no mesh is coming
    assert cluster["mesh_mode"] is None and cluster["mesh_state"] is None
    with pytest.raises(LaunchRejected) as exc:
        idle.orch.cluster_group_plan(cid)
    assert exc.value.status_code == 409
    assert "launched before Phase 118 as 2 separate machines" in \
        exc.value.detail
    assert "has one node and no mesh" not in exc.value.detail


async def test_untargeted_work_may_land_on_a_pre_118_node(idle):
    cid, ids = idle.pre_118_cluster(2, idle_for=0)
    mesh_cluster, mesh_ids = await idle.cluster(2, idle_for=0)
    # The mesh cluster's nodes take only work aimed at them; the old
    # cluster's nodes are ordinary boxes, as they were on main.
    assert set(idle.dispatcher.multi_node_cluster_of()) == \
        set(mesh_ids.values())
    task_id = idle.queue.enqueue(template="gpu-smoke", parameters={})
    picked = {t["id"]: iid
              for t, iid, _ in idle.dispatcher._pick_dispatchable()}
    assert picked[task_id] in ids.values()


async def test_a_pre_118_node_kept_alive_does_not_hold_its_idle_sibling(idle):
    """On main the idle sibling was reaped on its own; one node kept alive
    must not keep a separate machine billing."""
    cid, ids = idle.pre_118_cluster(2)
    idle.dispatcher.set_keep_alive(ids[0], True)
    await idle.dispatcher._check_idle()
    assert idle.cluster_calls == []
    assert [i for i, _ in idle.terminated] == [ids[1]]
    assert idle.terminated[0][1]["force"] is False
    assert idle.orch.sweep_cluster_now(cid) == "degraded"
    assert "n1: terminated outside a cluster teardown" in \
        idle.db.get_cluster(cid)["status_detail"]


# == 8. routes and the MCP tool =================================================


@pytest.fixture
def cluster_app(tmp_path, mock_client, mock_storage, mock_sidecar):
    settings = make_settings(tmp_path, guardrails=ROOMY, clusters=MULTI_NODE)
    return create_app(
        settings, lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar)


@pytest.fixture
async def mcp_wired(cluster_app):
    from asgi_lifespan import LifespanManager
    async with LifespanManager(cluster_app) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://manifold.test")
        yield manager.app
        await mcp_server._client.aclose()
        mcp_server._client = old


async def test_mcp_launch_cluster_forwards_node_count_and_mesh_mode(
        mcp_wired, cluster_app):
    launched = await mcp_server.launch_cluster(
        **A10, node_count=2, mesh_mode="wireguard", name="pair")
    assert launched["node_count"] == 2
    assert launched["mesh_mode"] == "wireguard"
    assert launched["mesh_state"] == "pending"
    assert [n["node_rank"] for n in launched["nodes"]] == [0, 1]
    refused = await mcp_server.launch_cluster(
        **A10, node_count=2, mesh_mode="tailscale")
    assert "TAILSCALE_AUTHKEY" in refused["error"]
    too_many = await mcp_server.launch_cluster(**A10, node_count=99)
    assert "clusters.max_nodes" in too_many["error"]
    details = await mcp_server.get_cluster_details(launched["id"])
    assert details["status"] in ("provisioning", "degraded")
    orch = cluster_app.state.orchestrator
    await stop_launch_tasks(orch)


async def test_mcp_terminate_cluster_reports_per_node(mcp_wired,
                                                     cluster_app):
    launched = await mcp_server.launch_cluster(**A10, node_count=2)
    orch = cluster_app.state.orchestrator
    await stop_launch_tasks(orch)
    res = await mcp_server.terminate_cluster(launched["id"])
    assert res["cluster_id"] == launched["id"]
    assert len(res["reports"]) == 2
    assert {r["node_rank"] for r in res["reports"]} == {0, 1}
    known = {"terminated", "already_terminated", "not_running", "blocked",
             "refused", "create_unconfirmed", "error"}
    assert all(r["outcome"] in known for r in res["reports"])
    gone = {"terminated", "already_terminated", "not_running"}
    assert res["terminated"] is all(r["outcome"] in gone
                                    for r in res["reports"])


OWNER = "owner-token-for-tests"


@pytest.fixture
def auth_app(tmp_path, mock_client, mock_storage, mock_sidecar):
    return create_app(
        make_settings(tmp_path, api_token=OWNER, guardrails=ROOMY,
                      clusters=MULTI_NODE),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        env_path=tmp_path / ".env",
        research_keys_path=tmp_path / "research-keys.env")


def _client_for(owner, name, role):
    resp = owner.post("/principals", json={"name": name, "role": role})
    assert resp.status_code == 201, resp.text
    c = TestClient(owner.app)
    c.headers.update({"Authorization": f"Bearer {resp.json()['token']}"})
    return c


def test_cluster_routes_keep_their_roles_and_the_owner_guard(auth_app):
    from app.auth import ROUTE_ROLES
    assert ROUTE_ROLES[("POST", "/clusters/launch")] == "operator"
    assert ROUTE_ROLES[("POST", "/clusters/{cluster_id}/terminate")] == \
        "operator"
    assert ROUTE_ROLES[("GET", "/clusters")] == "viewer"
    assert ROUTE_ROLES[("GET", "/clusters/{cluster_id}")] == "viewer"
    with TestClient(auth_app,
                    headers={"Authorization": f"Bearer {OWNER}"}) as owner:
        viewer = _client_for(owner, "watcher", "viewer")
        operator = _client_for(owner, "worker", "operator")
        body = {**A10, "node_count": 2, "mesh_mode": "wireguard",
                "provider": "lambda"}
        assert viewer.post("/clusters/launch", json=body).status_code == 403
        launched = owner.post("/clusters/launch", json=body)
        assert launched.status_code == 200, launched.text
        cid = launched.json()["id"]
        assert launched.json()["created_by"] == "owner"
        assert viewer.get(f"/clusters/{cid}").status_code == 200
        assert viewer.post(
            f"/clusters/{cid}/terminate").status_code == 403
        # An operator who did not launch it is refused, with the owner.
        refused = operator.post(f"/clusters/{cid}/terminate")
        assert refused.status_code == 409
        assert refused.json()["owner"] == "owner"
        assert refused.json()["refused"] is True
        # The id is named for what it is (review round four): a cluster id
        # under instance_id would send a retry to the wrong route.
        assert refused.json()["cluster_id"] == cid
        assert "instance_id" not in refused.json()
        done = operator.post(f"/clusters/{cid}/terminate",
                             params={"confirm_owner": "owner"})
        assert done.status_code == 200, done.text
        assert len(done.json()["reports"]) == 2


# -- review round seven: "never answered SSH" needs evidence --------------------
#
# Round six read a missing connected_at as "SSH never answered". A machine
# bound to its row AFTER its connection was already up never got the stamp:
# the backend restarted with a node's create in flight (Phase 117), startup
# adopted the machine before any reconcile, its SSH answered while it had no
# row, and the reconcile then bound it. Unreachable later, that node was
# taken as never reached and destroyed by the ceiling with nothing rescued.


async def _bound_after_connect(idle, nodes: int) -> tuple[dict, str]:
    """Drive the real startup path to a reached node whose row was bound
    after its connection came up, then drop its connection."""
    orch, db, client = idle.orch, idle.db, idle.client
    cluster = await held_cluster(orch, nodes)
    head = cluster["nodes"][0]
    late = cluster["nodes"][-1]
    if nodes > 1:
        head_iid = await client.launch_instance(
            instance_type="gpu_1x_a10", region="us-east-1",
            ssh_key_names=["test-ssh-key"], filesystem_names=[],
            name=head["hostname"])
        client.instances[head_iid].status = "active"
        client.instances[head_iid].ip = "192.0.2.20"
        db.update_launch(head["instance_id"], status="active",
                         lambda_instance_id=head_iid, connected_at=ago(3600),
                         active_at=ago(3500))
        orch.connections[head_iid] = ListedConn("192.0.2.20")
        idle.dispatcher.last_activity[head_iid] = NOW - 10
    db.update_launch(head["instance_id"], launched_at=ago(3700),
                     max_lifetime_seconds=3600)
    # Its create call was in flight when the backend stopped; the machine
    # exists and is up when the backend starts again.
    db.update_launch(late["instance_id"], status="launching",
                     create_unconfirmed_at=ago(900),
                     create_unconfirmed_name=late["hostname"])
    late_iid = await client.launch_instance(
        instance_type="gpu_1x_a10", region="us-east-1",
        ssh_key_names=["test-ssh-key"], filesystem_names=[],
        name=late["hostname"])
    client.instances[late_iid].status = "active"
    client.instances[late_iid].ip = "192.0.2.21"
    orch._launch_tasks.clear()                 # a new process
    await orch.adopt_running_instances()       # startup: adopt first
    conn = orch.connections[late_iid]
    for _ in range(200):
        if conn.state == ConnectionState.CONNECTED:
            break
        await asyncio.sleep(0.01)
    assert conn.state == ConnectionState.CONNECTED     # it WAS reached
    await orch.resume_pending_launches()
    await orch.instances_with_state()          # bind the machine to its row
    await orch.instances_with_state()          # orphan repair: active
    row = db.get_launch(late["instance_id"])
    assert (row["lambda_instance_id"], row["status"]) == (late_iid, "active")
    assert row["connected_at"] is None and row["ssh_unanswered_at"] is None
    idle.dispatcher.last_activity[late_iid] = NOW - 10
    await conn.close()                         # later its SSH drops
    return cluster, late_iid


@pytest.mark.parametrize("nodes", [2, 1])
async def test_a_node_bound_after_its_connect_still_holds_the_ceiling(
        idle, nodes):
    """Two nodes (multi-node, once max_nodes is raised) and one node (the
    shipped one-node workspace): the unreachable node may hold files, so
    the ceiling waits for it and nothing is torn down."""
    cluster, late_iid = await _bound_after_connect(idle, nodes)
    await idle.dispatcher._check_idle()
    assert idle.cluster_calls == [] and idle.terminated == []
    if nodes == 1:      # the per-node pass already holds it: unreachable
        status = idle.dispatcher.activity_status(late_iid)
        assert (status["state"], status["busy"]) == ("unreachable", None)
    else:
        assert any("n1 is not reachable" in why
                   for why in idle.dispatcher._ceiling_deferred.values())


async def test_a_one_node_workspace_bound_after_connect_that_drops_late(idle):
    """The shipped config: a one-node workspace bound after its connect,
    past its ceiling, drops while the pass waits on another workspace's
    rescue. The judge-time re-read must still take it as reached."""
    first, first_ids = await idle.cluster(1)          # idle, judged first
    orch, db, client = idle.orch, idle.db, idle.client
    for fid in first_ids.values():                    # listed by the cloud
        client.instances[fid] = InstanceInfo(
            id=fid, name="first", status="active", ip="192.0.2.30",
            region="us-east-1", instance_type="gpu_1x_a10",
            hourly_rate_cents=A10_CENTS)
        orch.connections[fid].last_error = ""
        orch.connections[fid].tunnel_port = None
        orch.connections[fid].target = ""
        orch.connections[fid].restart_asked_at = None
    ws = await held_cluster(orch, 1)
    node = ws["nodes"][0]
    lid = node["instance_id"]
    db.update_launch(lid, status="launching", create_unconfirmed_at=ago(900),
                     create_unconfirmed_name=node["hostname"])
    iid = await client.launch_instance(
        instance_type="gpu_1x_a10", region="us-east-1",
        ssh_key_names=["test-ssh-key"], filesystem_names=[],
        name=node["hostname"])
    client.instances[iid].status = "active"
    client.instances[iid].ip = "192.0.2.31"
    orch._launch_tasks.clear()
    await orch.adopt_running_instances()               # startup
    conn = orch.connections[iid]
    for _ in range(200):
        if conn.state == ConnectionState.CONNECTED:
            break
        await asyncio.sleep(0.01)
    assert conn.state == ConnectionState.CONNECTED
    await orch.resume_pending_launches()
    await orch.instances_with_state()
    await orch.instances_with_state()
    assert db.get_launch(lid)["status"] == "active"
    db.update_launch(lid, launched_at=ago(3700), max_lifetime_seconds=3600)
    idle.dispatcher.last_activity[iid] = NOW - 10

    def drop():
        conn.state = ConnectionState.RECONNECTING
    during_the_first_rescue(idle, set(first_ids.values()), drop)
    await idle.dispatcher._check_idle()
    assert iid not in [i for i, _ in idle.terminated]
    assert "n0 is not reachable" in idle.dispatcher._ceiling_deferred[iid]


async def test_an_ssh_answer_on_a_settled_row_invents_no_connected_at(idle):
    """connected_at means the first moment SSH answered. An active row
    without it (from before Phase 110, or one the orphan repair flipped)
    reconnecting after a restart is not that moment, so nothing is
    written; only a 'booting' row gets it at its first answer."""
    cluster, ids = await idle.cluster(1)
    lid = cluster["nodes"][0]["instance_id"]
    idle.db.update_launch(lid, connected_at=None)
    idle.orch._note_ssh_answered(ids[0])
    assert idle.db.get_launch(lid)["connected_at"] is None
    idle.db.update_launch(lid, status="booting")
    idle.orch._note_ssh_answered(ids[0])
    assert idle.db.get_launch(lid)["connected_at"] is not None


def test_never_answered_needs_evidence():
    """The rule the ceiling reads, case by case."""
    from app.dispatcher import _ssh_never_answered as never
    stamp = utcnow()
    assert never({"status": "launching"})
    assert never({"status": "retrying"})
    assert never({"status": "booting", "connected_at": None})
    assert not never({"status": "booting", "connected_at": stamp})
    assert never({"status": "failed", "ssh_unanswered_at": stamp})
    assert never({"status": "active", "ssh_unanswered_at": stamp})
    assert not never({"status": "active", "ssh_unanswered_at": stamp,
                      "connected_at": stamp})
    # Cannot tell: treated as reached, so the node's files win the doubt.
    assert not never({"status": "active"})
    assert not never({"status": "failed"})


# -- review round seven: a backend teardown that destroyed nothing is withdrawn --


async def _idle_workspace(tmp_path, now, nodes=1, *, stuck_on=(0,)):
    """A workspace idle past the timeout whose rescue cannot save a file
    on the given ranks, with the real terminate_cluster and terminate."""
    templates, _ = load_templates(Path(__file__).resolve().parents[2]
                                  / "templates")
    orch, db, client = make_orch(
        tmp_path, clusters=ClusterSettings(max_nodes=max(nodes, 1)),
        idle=IdleSettings(timeout_seconds=1800.0, poll_seconds=15.0))
    disp = Dispatcher(orch.settings, orch, SQLiteTaskQueue(db), templates,
                      db, client, clock=lambda: now[0])
    cluster = await held_cluster(orch, nodes)
    ids = await bring_up(orch, client, cluster)
    for iid in ids.values():
        disp.last_activity[iid] = now[0] - 1800 - 60
    stuck = [{"path": "outputs/model.pt", "size_bytes": 10}]
    orch.rescue = rescue_with({ids[r]: stuck for r in stuck_on})
    return orch, db, disp, cluster, ids


async def test_a_blocked_idle_teardown_of_a_workspace_is_withdrawn(tmp_path):
    """Shipped config: the one-node workspace's idle teardown is blocked
    by an unsaved file. Nothing was destroyed, so the request is taken
    back, as a single box's blocked idle termination leaves nothing
    behind: the workspace reads active with no "run the teardown again",
    and the sweep still retries on its backoff."""
    now = [50_000.0]
    orch, db, disp, cluster, ids = await _idle_workspace(tmp_path, now)
    cid = cluster["id"]
    await disp._check_idle()
    assert ids[0] in orch.connections              # kept: file unsaved
    fresh = db.get_cluster(cid)
    assert fresh["teardown_requested_at"] is None
    assert fresh["status"] == "active"
    assert "teardown" not in (fresh["status_detail"] or "")
    actions = [r["action"] for r in db.list_audit(limit=50)]
    assert "terminate_cluster_withdrawn" in actions
    assert "idle_termination_blocked" in actions
    assert f"cluster:{cid}" in disp._blocked_retry  # retried later


async def test_a_partly_done_idle_teardown_keeps_its_request(tmp_path):
    """Control: when the teardown took a node down, the cluster really is
    coming down, so the request stays on record."""
    now = [50_000.0]
    orch, db, disp, cluster, ids = await _idle_workspace(
        tmp_path, now, nodes=2, stuck_on=(1,))
    await disp._check_idle()
    fresh = db.get_cluster(cluster["id"])
    assert fresh["teardown_requested_at"]
    assert "terminate_cluster_withdrawn" not in [
        r["action"] for r in db.list_audit(limit=50)]


async def test_a_requested_teardown_is_never_withdrawn(tmp_path):
    """Control: a teardown a person or agent asked for stays on record even
    when every node was blocked, because they asked for it."""
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 1)
    ids = await bring_up(orch, client, cluster)
    orch.rescue = rescue_with(
        {ids[0]: [{"path": "outputs/model.pt", "size_bytes": 10}]})
    res = await orch.terminate_cluster(cluster["id"], caller="owner")
    assert res["terminated"] is False
    assert db.get_cluster(cluster["id"])["teardown_requested_at"]


# -- review round seven: the cluster routes read through the sweep ---------------


def test_cluster_routes_read_status_live(cluster_app):
    """The sweep writes node status on the telemetry tick. Before Phase 118
    a node's status was read live off its launch row, so the routes read
    through the sweep: once the launch says active, GET answers active at
    once, not up to a tick later."""
    with TestClient(cluster_app) as c:
        db = cluster_app.state.orchestrator.db
        cid = "c1"
        db.create_cluster(cluster_id=cid, name="c", gpu_type="gpu_1x_a10",
                          region="us-east-1", filesystem="", node_count=1)
        lid = db.create_launch(requested_type="gpu_1x_a10",
                               region="us-east-1", filesystem="",
                               connection_mode="direct-ssh",
                               hourly_rate_cents=A10_CENTS)
        db.add_cluster_node(cluster_id=cid, instance_id=lid, role="head",
                            node_index=0, status="booting")
        db.update_launch(lid, status="active", lambda_instance_id="i-1",
                         launched_at=utcnow(), connected_at=utcnow(),
                         active_at=utcnow())
        one = c.get(f"/clusters/{cid}").json()
        assert one["status"] == "active"
        assert one["nodes"][0]["status"] == "active"
        listed = next(x for x in c.get("/clusters").json()["clusters"]
                      if x["id"] == cid)
        assert listed["nodes"][0]["status"] == "active"
        assert c.get(f"/clusters/{cid}/mesh").json()["status"] == "active"
