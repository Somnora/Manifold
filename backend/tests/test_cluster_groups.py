"""Phase 118, stage 2b: distributed runs across a cluster's nodes.

What is pinned here:

- the template schema: `network: mesh` and the `cluster` block, through
  parse_template, the run capsule's frozen spec, the rendered preview and
  to_api, with the admin gate on saving one, and rank-aware ports (only
  rank 0 serves);
- the four cluster templates rendered for a head and a worker under mesh
  networking: host networking, no -p publish, the API on 127.0.0.1, every
  flag the research named (and none it ruled out: no --dp-size, no
  --enable-ep-moe), VLLM_HOST_IP/SGLANG_HOST_IP, NCCL/Gloo pinned to the
  mesh with NCCL_IB_DISABLE=1, the Ray token never on a command line;
- the mesh guard: public and foreign addresses refused at enqueue (with
  cluster_mesh.require_mesh_ip), a template on its own held to one
  machine, a cluster whose mesh is not ready refused;
- cluster groups: one transaction for every member and its capsule,
  dispatched whole, a failing member stopping its siblings, a lone member
  never replayed, untargeted jobs kept off cluster nodes, the pre-start
  mesh re-check, one shared Ray token per group, the image pinned to the
  digest every member runs;
- the serving compiler's node dimension (TP inside a node, PP across);
- POST /clusters/{id}/serve end to end over mocks, through to a
  /v1/chat/completions request that reaches the head; POST
  /clusters/{id}/jobs; their roles; the MCP tools.

Everything runs against mocks: no network, no spend.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import socket
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.mcp_server as mcp_server
from app import cluster_jobs
from app.config import (ClusterSettings, Guardrails, IdleSettings,
                        TaskSettings, TelemetrySettings)
from app.connections import ConnectionState
from app.db import Database, utcnow
from app.dispatcher import (GPU_PROBE_COMMAND, Dispatcher, SHM_SIZE,
                            ParameterError, coerce_parameters,
                            render_docker_command, secret_env_payload)
from app.hf_lookup import FixtureInspector
from app.image_checker import MockImageChecker
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.model_client import MockModelClient
from app.model_compiler import (HardwareOption, PlanRequest,
                                cluster_parallelism, compile_serving_plan,
                                compute_memory_budget)
from app.orchestrator import LaunchRejected, Orchestrator
from app.run_capsules import (GROUP_DIGEST_NOT_CAPTURED, template_spec_yaml)
from app.sidecar_client import MockSidecarClient
from app.storage import MockStorage
from app.task_queue import SQLiteTaskQueue
from app.templates import (TemplateError, load_templates, parse_template,
                           render_template, resolve_ports, served_port)
from tests.conftest import make_settings, mock_connect_fn
from tests.test_cancel import (LocalNode, container_started, exit_file_written,
                               fake_docker_env, needs_a_shell,
                               quick_docker_env, real_wrapper)

TEMPLATES_DIR = Path(__file__).resolve().parents[2] / "templates"
ROOMY = Guardrails(max_concurrent_instances=16, max_hourly_spend_usd=500.0)
# Multi-node ships switched off (clusters.max_nodes: 1); every test here
# that launches more than one node turns it on, said out loud.
MULTI = ClusterSettings(max_nodes=8)
A10 = dict(instance_type="gpu_1x_a10", region="us-east-1",
           filesystem="manifold-data")
H100 = dict(instance_type="gpu_8x_h100_sxm5", region="us-east-2",
            filesystem="")
WG_CIDR = "10.77.3.0/24"
DIGEST = "sha256:" + "ab" * 32


@pytest.fixture(scope="module")
def bundled():
    templates, errors = load_templates(TEMPLATES_DIR)
    assert errors == {}
    return templates


# == 1. the template schema ===================================================

MESH_YAML = """
name: my-mesh
description: d
image: alpine:3.20
network: mesh
cluster:
  rank: node_rank
  node_count: nnodes
  mesh_ip: mesh_ip
  head_mesh_ip: head_mesh_ip
command: run {{node_rank}} {{nnodes}} {{mesh_ip}} {{head_mesh_ip}} {{port}}
parameters:
  - {name: node_rank, type: integer, default: 0, description: r}
  - {name: nnodes, type: integer, default: 1, description: n}
  - {name: mesh_ip, type: string, default: "", description: m}
  - {name: head_mesh_ip, type: string, default: "", description: h}
  - {name: port, type: integer, default: 8080, description: p}
ports:
  - {host: "{{port}}", container: "{{port}}"}
role: server
"""


def test_mesh_is_only_for_an_admin_author():
    for author in ("operator", "viewer", "autopilot"):
        with pytest.raises(TemplateError, match="network: mesh"):
            parse_template(MESH_YAML, author_role=author)
    # A save by an admin, a file read from disk and a frozen capsule spec
    # (author None) all load.
    assert parse_template(MESH_YAML, author_role="admin").is_mesh
    assert parse_template(MESH_YAML).cluster.rank_parameter == "node_rank"


@pytest.mark.parametrize("change, message", [
    (lambda t: t.replace("cluster:\n  rank: node_rank\n  node_count: nnodes"
                         "\n  mesh_ip: mesh_ip\n  head_mesh_ip: "
                         "head_mesh_ip\n", ""), "needs a 'cluster' block"),
    (lambda t: t.replace("network: mesh\n", ""), "only means something"),
    (lambda t: t.replace("  rank: node_rank\n", ""), "rank parameter"),
    (lambda t: t.replace("  rank: node_rank", "  rank: mesh_ip"),
     "type integer"),
    (lambda t: t.replace("  rank: node_rank", "  rank: missing"),
     "declared parameter"),
    (lambda t: t.replace("cluster:\n", "cluster:\n  colour: blue\n"),
     "unknown cluster key"),
    (lambda t: t.replace("default: 1, description: n", "default: 2, "
                         "description: n"), "must default to 1"),
    (lambda t: t.replace("{name: mesh_ip, type: string, default: \"\", ",
                         "{name: mesh_ip, type: string, "), "needs a default"),
    (lambda t: t.replace("network: mesh", "network: bridge"),
     "network must be"),
])
def test_a_bad_cluster_block_never_loads(change, message):
    with pytest.raises(TemplateError, match=message):
        parse_template(change(MESH_YAML))


def test_host_networking_still_refuses_ports_but_mesh_keeps_them():
    with pytest.raises(TemplateError, match="mutually exclusive"):
        parse_template(MESH_YAML.replace("network: mesh", "network: host")
                       .replace("cluster:\n  rank: node_rank\n  node_count: "
                                "nnodes\n  mesh_ip: mesh_ip\n  head_mesh_ip: "
                                "head_mesh_ip\n", ""))
    t = parse_template(MESH_YAML)
    assert [(p.host, p.container) for p in t.ports] == [("{{port}}",
                                                        "{{port}}")]


def test_only_rank_zero_serves_the_ports():
    t = parse_template(MESH_YAML)
    head = coerce_parameters(t, {})
    worker = coerce_parameters(t, {"node_rank": 1, "nnodes": 2})
    assert resolve_ports(t, head) == [(8080, 8080)]
    assert resolve_ports(t, worker) == []
    assert served_port(t, {"node_rank": 0}) == 8080
    assert served_port(t, {"node_rank": 3}) is None
    # The capsule's preview says so too.
    assert "ports: []" in render_template(t, worker)["rendered"]


def test_the_frozen_spec_and_the_api_keep_the_mesh_fields(bundled):
    t = parse_template(MESH_YAML)
    spec = template_spec_yaml(t)
    again = parse_template(spec)
    assert again.network == "mesh"
    assert again.cluster == t.cluster
    rendered = render_template(t, coerce_parameters(t, {}))["rendered"]
    assert "network: mesh" in rendered and "cluster:" in rendered
    api = t.to_api()
    assert api["network"] == "mesh"
    assert api["cluster"]["rank"] == "node_rank"
    # Nothing changes for a template without them: no key, so no existing
    # capsule hash moves.
    serve = bundled["vllm-serve"]
    assert "cluster" not in template_spec_yaml(serve)
    assert "network" not in serve.to_api() and "cluster" not in \
        serve.to_api()
    assert "cluster" not in render_template(
        serve, coerce_parameters(serve, {"model_id": "m"}))["rendered"]


def test_the_four_cluster_templates_declare_mesh(bundled):
    for name in ("ray-cluster", "vllm-cluster", "sglang-cluster",
                 "deepspeed-cluster"):
        t = bundled[name]
        assert t.is_mesh and t.cluster is not None, name
        assert t.cluster.rank_parameter == "node_rank", name
    assert bundled["ray-cluster"].secret_env == ("RAY_AUTH_TOKEN",)
    assert bundled["sglang-cluster"].role == "server"
    assert bundled["deepspeed-cluster"].role == "batch"
    # Pinned where the research checked a version, so every node pulls the
    # same build.
    assert bundled["ray-cluster"].image == "rayproject/ray:2.61.0-gpu"
    assert bundled["vllm-cluster"].image == "vllm/vllm-openai:v0.36.0"
    from app.estimates import DEFAULT_MINUTES
    assert DEFAULT_MINUTES["sglang-cluster"] is None


# == 2. rendering under mesh networking =======================================

WG_MESH = {"mesh_ip": "10.77.3.2", "interface": "wg-manifold",
           "mode": "wireguard", "allow_rdma": False}
HEAD_MESH = {**WG_MESH, "mesh_ip": "10.77.3.1"}


def group_params(template, shared, *, rank, nodes=2, head="10.77.3.1",
                 mine=None):
    """What a member's parameters look like after the group fills in the
    facts (cluster_jobs.member_parameters is pinned separately)."""
    spec = template.cluster
    facts = {"rank": rank, "node_count": nodes,
             "mesh_ip": mine or f"10.77.3.{rank + 1}",
             "head_mesh_ip": head, "mesh_interface": "wg-manifold",
             "role": "head" if rank == 0 else "worker"}
    values = dict(shared)
    for fact, pname in spec.facts.items():
        values[pname] = facts[fact]
    return coerce_parameters(template, values)


def docker(template, params, mesh, task_id="t1"):
    cmd = render_docker_command(
        template, params, filesystem="manifold-data", task_id=task_id,
        env_file=f"/tmp/manifold-secret-{task_id}.env", mesh=mesh)
    return cmd, shlex.split(cmd)


def docker_env(tokens) -> dict:
    out = {}
    for i, tok in enumerate(tokens):
        if tok == "-e":
            key, _, value = tokens[i + 1].partition("=")
            out[key] = value
    return out


_REAL_BIND = socket.socket.bind


class _Closed:
    def close(self):
        pass


def run_bootstrap(template, tokens, monkeypatch, *, local_ips=(),
                  extra_env=None) -> dict:
    """Run a rendered bootstrap the way the container would: with the
    docker command's -e variables in its environment, its own argv, and
    os.execvp captured (args, and the environment the engine inherits).
    `local_ips` are the addresses this 'node' owns (the scripts bind-test
    their mesh address)."""
    rest = tokens[tokens.index(template.image) + 1:]
    if template.entrypoint:
        assert rest[0] == "-c"
        script, argv = rest[1], rest[2:]
    else:
        assert rest[:2] == ["python3", "-c"]
        script, argv = rest[2], rest[3:]
    env = {**docker_env(tokens), **(extra_env or {})}

    def bind(self, address):
        if address[0] in local_ips:
            return None
        return _REAL_BIND(self, address)

    monkeypatch.setattr(socket.socket, "bind", bind)
    monkeypatch.setattr(socket, "create_connection",
                        lambda *a, **k: _Closed())
    captured: dict = {}
    saved_env = dict(os.environ)
    real_argv, real_execvp = sys.argv, os.execvp
    os.environ.update(env)
    sys.argv = ["-c"] + argv

    def execvp(file, args):
        captured.update(file=file, args=list(args), env=dict(os.environ))

    os.execvp = execvp
    try:
        exec(compile(script, f"<{template.name}>", "exec"), {})
    finally:
        sys.argv, os.execvp = real_argv, real_execvp
        os.environ.clear()
        os.environ.update(saved_env)
    return captured


def flag(args, name):
    return args[args.index(name) + 1]


def assert_mesh_container(tokens, mesh_ip):
    assert "--network" in tokens and flag(tokens, "--network") == "host"
    assert flag(tokens, "--shm-size") == SHM_SIZE
    assert flag(tokens, "--ulimit") == "memlock=-1"
    assert "-p" not in tokens, "nothing is published under host networking"
    env = docker_env(tokens)
    assert env["MANIFOLD_NETWORK"] == "mesh"
    assert env["VLLM_HOST_IP"] == mesh_ip
    assert env["SGLANG_HOST_IP"] == mesh_ip
    assert env["NCCL_SOCKET_IFNAME"] == "=wg-manifold"   # exact match
    assert env["GLOO_SOCKET_IFNAME"] == "wg-manifold"    # plain name
    assert env["NCCL_IB_DISABLE"] == "1"
    assert env["NCCL_SOCKET_FAMILY"] == "AF_INET"


def test_vllm_cluster_head_and_worker(bundled, monkeypatch):
    t = bundled["vllm-cluster"]
    shared = {"model_id": "deepseek-ai/DeepSeek-V3", "tensor_parallel": 8,
              "pipeline_parallel": 2, "reasoning_parser": "deepseek_r1",
              "tool_call_parser": "deepseek_v3", "port": 8123}
    head = group_params(t, shared, rank=0)
    _, tokens = docker(t, head, HEAD_MESH)
    assert_mesh_container(tokens, "10.77.3.1")
    got = run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.1"})
    args = got["args"]
    assert args[:3] == ["vllm", "serve", "deepseek-ai/DeepSeek-V3"]
    assert flag(args, "--host") == "127.0.0.1"
    assert flag(args, "--port") == "8123"
    assert flag(args, "--tensor-parallel-size") == "8"
    assert flag(args, "--pipeline-parallel-size") == "2"
    assert flag(args, "--distributed-executor-backend") == "mp"
    assert flag(args, "--nnodes") == "2"
    assert flag(args, "--node-rank") == "0"
    assert flag(args, "--master-addr") == "10.77.3.1"
    assert flag(args, "--master-port") == "29501"
    assert flag(args, "--reasoning-parser") == "deepseek_r1"
    assert flag(args, "--tool-call-parser") == "deepseek_v3"
    assert "--enable-auto-tool-choice" in args
    assert "--enable-prefix-caching" in args
    assert "--headless" not in args
    assert got["env"]["VLLM_HOST_IP"] == "10.77.3.1"
    assert got["env"]["NCCL_IB_DISABLE"] == "1"

    worker = group_params(t, shared, rank=1)
    _, tokens = docker(t, worker, WG_MESH, task_id="t2")
    assert_mesh_container(tokens, "10.77.3.2")
    got = run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.2"})
    args = got["args"]
    assert "--headless" in args
    assert flag(args, "--node-rank") == "1"
    assert flag(args, "--master-addr") == "10.77.3.1"
    assert "--host" not in args and "--port" not in args
    assert got["env"]["VLLM_HOST_IP"] == "10.77.3.2"


def test_sglang_cluster_head_and_worker(bundled, monkeypatch):
    t = bundled["sglang-cluster"]
    shared = {"model_id": "Qwen/Qwen3-235B-A22B", "tensor_parallel": 8,
              "pipeline_parallel": 2, "attn_dp_size": 2, "ep_size": 8,
              "tool_call_parser": "qwen25", "reasoning_parser": "qwen3",
              "port": 8124}
    head = group_params(t, shared, rank=0)
    _, tokens = docker(t, head, HEAD_MESH)
    assert_mesh_container(tokens, "10.77.3.1")
    got = run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.1"})
    args = got["args"]
    assert args[:3] == ["python3", "-m", "sglang.launch_server"]
    assert flag(args, "--model-path") == "Qwen/Qwen3-235B-A22B"
    assert flag(args, "--nnodes") == "2"
    assert flag(args, "--node-rank") == "0"
    assert flag(args, "--dist-init-addr") == "10.77.3.1:29500"
    assert flag(args, "--tp-size") == "8"
    assert flag(args, "--pp-size") == "2"
    assert flag(args, "--attn-dp-size") == "2"
    assert flag(args, "--ep-size") == "8"
    assert flag(args, "--host") == "127.0.0.1"
    assert flag(args, "--port") == "8124"
    assert flag(args, "--tool-call-parser") == "qwen"
    assert flag(args, "--reasoning-parser") == "qwen3"
    # Ruled out by SGLang 1.0's own source: rejected across nodes, or not
    # a flag at all.
    assert "--dp-size" not in args and "--enable-ep-moe" not in args
    assert got["env"]["SGLANG_HOST_IP"] == "10.77.3.1"

    worker = group_params(t, shared, rank=1)
    _, tokens = docker(t, worker, WG_MESH, task_id="t2")
    got = run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.2"})
    args = got["args"]
    assert flag(args, "--node-rank") == "1"
    assert flag(args, "--dist-init-addr") == "10.77.3.1:29500"
    # A worker's own health server stays on loopback too.
    assert flag(args, "--host") == "127.0.0.1"
    assert "--enable-metrics" not in args
    assert got["env"]["SGLANG_HOST_IP"] == "10.77.3.2"


def test_ray_cluster_head_and_worker_token_never_in_argv(bundled,
                                                       monkeypatch):
    t = bundled["ray-cluster"]
    token = "f" * 64
    head = group_params(t, {}, rank=0)
    cmd, tokens = docker(t, head, HEAD_MESH)
    assert_mesh_container(tokens, "10.77.3.1")
    # The script asks for the token by name; no value is ever on the
    # command line, and docker is handed only the env-file's path.
    assert token not in cmd
    env = docker_env(tokens)
    assert "RAY_AUTH_TOKEN" not in env
    assert "--env-file" in tokens
    assert env["RAY_enable_metrics_collection"] == "false"
    got = run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.1"},
                        extra_env={"RAY_AUTH_TOKEN": token})
    args = got["args"]
    assert args[:3] == ["ray", "start", "--head"]
    assert "--node-ip-address=10.77.3.1" in args
    assert "--dashboard-host=127.0.0.1" in args
    assert "--block" in args
    assert not any(token in a for a in args)
    assert got["env"]["RAY_AUTH_TOKEN"] == token   # inherited, not argv

    worker = group_params(t, {}, rank=1)
    cmd, tokens = docker(t, worker, WG_MESH, task_id="t2")
    got = run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.2"},
                        extra_env={"RAY_AUTH_TOKEN": token})
    args = got["args"]
    assert args[:2] == ["ray", "start"] and "--head" not in args
    assert "--address=10.77.3.1:6379" in args
    assert "--node-ip-address=10.77.3.2" in args
    assert "--block" in args
    assert not any(token in a for a in args)
    # Without a delivered token the script refuses (Ray 2.61 would abort).
    with pytest.raises(SystemExit):
        run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.2"})


def test_deepspeed_cluster_ranks(bundled, monkeypatch):
    t = bundled["deepspeed-cluster"]
    shared = {"config_path": "/data/cfg.yaml", "nproc_per_node": 8}
    for rank, mesh in ((0, HEAD_MESH), (1, WG_MESH)):
        params = group_params(t, shared, rank=rank)
        assert params["master_addr"] == "10.77.3.1"
        _, tokens = docker(t, params, mesh, task_id=f"t{rank}")
        assert_mesh_container(tokens, mesh["mesh_ip"])
        args = run_bootstrap(t, tokens, monkeypatch)["args"]
        assert args[0] == "torchrun"
        assert "--nnodes=2" in args and f"--node_rank={rank}" in args
        assert "--master_addr=10.77.3.1" in args
        assert "--master_port=29500" in args
        assert "--rdzv_backend=static" in args
        assert args[-1] == "/data/cfg.yaml"


def test_a_fabric_is_used_only_when_the_run_allows_it(bundled):
    t = bundled["vllm-cluster"]
    params = group_params(t, {"model_id": "m", "allow_rdma_fabric": True},
                          rank=0)
    _, tokens = docker(t, params, {**HEAD_MESH, "allow_rdma": True})
    assert "NCCL_IB_DISABLE" not in docker_env(tokens)


def test_the_scripts_refuse_a_public_or_foreign_address(bundled,
                                                       monkeypatch):
    t = bundled["vllm-cluster"]
    public = group_params(t, {"model_id": "m"}, rank=1, mine="10.77.3.2")
    public["head_mesh_ip"] = "8.8.8.8"
    _, tokens = docker(t, public, WG_MESH)
    with pytest.raises(SystemExit):
        run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.2"})
    # A mesh address this node does not own (the bind test).
    ok = group_params(t, {"model_id": "m"}, rank=1)
    _, tokens = docker(t, ok, WG_MESH)
    with pytest.raises(SystemExit):
        run_bootstrap(t, tokens, monkeypatch, local_ips=set())
    # Across nodes, but not started on the mesh by Manifold.
    with pytest.raises(SystemExit):
        run_bootstrap(t, tokens, monkeypatch, local_ips={"10.77.3.2"},
                      extra_env={"MANIFOLD_NETWORK": "bridge"})


def test_on_one_machine_the_cluster_templates_run_bridged(bundled):
    """Without a group, nothing changes: bridged, published on 127.0.0.1,
    told it is bridged (so its server binds the container's 0.0.0.0, which
    only docker's loopback publish reaches)."""
    t = bundled["vllm-cluster"]
    params = coerce_parameters(t, {"model_id": "m", "port": 9001})
    tokens = shlex.split(render_docker_command(
        t, params, filesystem="manifold-data", task_id="t"))
    assert "--network" not in tokens
    assert flag(tokens, "-p") == "127.0.0.1:9001:9001"
    assert docker_env(tokens)["MANIFOLD_NETWORK"] == "bridge"
    # A non-mesh template is never handed mesh networking.
    with pytest.raises(ValueError, match="not a network: mesh"):
        render_docker_command(bundled["vllm-serve"],
                              coerce_parameters(bundled["vllm-serve"],
                                                {"model_id": "m"}),
                              filesystem="x", task_id="t", mesh=WG_MESH)


def test_the_ray_token_is_made_not_read(bundled):
    class S:
        hf_token = "hf_secret"
    t = bundled["ray-cluster"]
    payload, note = secret_env_payload(t, S(), {"RAY_AUTH_TOKEN": "a" * 64})
    assert payload == b"RAY_AUTH_TOKEN=" + b"a" * 64 + b"\n"
    assert "a" * 64 not in note and "RAY_AUTH_TOKEN" in note
    # .env is never consulted for it, and HF_TOKEN never rides along.
    payload, note = secret_env_payload(t, S())
    assert payload is None and "not made for this run" in note


# == 3. the mesh guard =========================================================


class Node:
    """A managed connection to one cluster node: connected, records every
    command (a group member's stop is a `docker rm -f`), answers 0."""

    def __init__(self, host: str):
        self.host = host
        self.state = ConnectionState.CONNECTED
        self.commands: list[str] = []
        self.files: dict[str, bytes] = {}

    async def run(self, command, timeout=None):
        self.commands.append(command)
        return 0, "", ""

    async def sftp_write_private(self, path, data):
        self.files[path] = data

    def ssh_connection(self):
        return None

    async def close(self):
        pass


async def stop_launch_tasks(orch) -> None:
    tasks = list(orch._launch_tasks.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def ready_cluster(orch, *, node_count=2, mode="wireguard",
                        launch=None, conns=None) -> dict:
    """A cluster whose nodes are active and connected and whose mesh the
    mesh stage proved ready (written as stage 2a writes it). The mesh
    stage itself is pinned in test_mesh_stage.py."""
    cluster = await orch.launch_cluster(**(launch or A10),
                                        node_count=node_count,
                                        mesh_mode=mode)
    await stop_launch_tasks(orch)
    cluster = orch.db.get_cluster(cluster["id"])
    iface = "wg-manifold" if mode == "wireguard" else "tailscale0"
    for node in cluster["nodes"]:
        rank = node["node_index"]
        iid = f"i-{cluster['id'][:6]}-{rank}"
        orch.db.update_launch(node["instance_id"], status="active",
                              lambda_instance_id=iid, launched_at=utcnow(),
                              connected_at=utcnow(), active_at=utcnow())
        mesh_ip = (f"10.77.3.{rank + 1}" if mode == "wireguard"
                   else f"100.101.0.{rank + 1}")
        orch.db.update_cluster_node(
            cluster["id"], node["instance_id"], ip=f"192.0.2.{20 + rank}",
            mesh_ip=mesh_ip, mesh_state="ready", nccl_interface=iface,
            status="active")
        orch.connections[iid] = (conns or {}).get(rank) or \
            Node(f"192.0.2.{20 + rank}")
    orch.db.update_cluster(cluster["id"], status="active",
                           mesh_state="ready",
                           mesh_cidr=WG_CIDR if mode == "wireguard"
                           else None)
    return orch.db.get_cluster(cluster["id"])


class Harness:
    """Orchestrator, queue and dispatcher on one database; nothing runs a
    container."""

    def __init__(self, tmp_path, *, image_checker=None, **settings):
        settings.setdefault("guardrails", ROOMY)
        settings.setdefault("clusters", MULTI)
        self.settings = make_settings(tmp_path, **settings)
        self.db = Database(self.settings.db_path)
        self.queue = SQLiteTaskQueue(self.db)
        self.orch = Orchestrator(self.settings, MockLambdaClient(), self.db,
                                 connect_fn=mock_connect_fn)
        self.templates, _ = load_templates(TEMPLATES_DIR)
        self.checker = image_checker or MockImageChecker()
        self.dispatcher = Dispatcher(
            self.settings, self.orch, self.queue, self.templates, self.db,
            MockLambdaClient(), image_checker=self.checker)

    async def submit(self, cluster_id, template="vllm-cluster", shared=None,
                     **kwargs):
        return await cluster_jobs.submit_group(
            orchestrator=self.orch, queue=self.queue, db=self.db,
            templates=self.templates, template=self.templates[template],
            shared_parameters=({"model_id": "org/big-model"}
                               if shared is None else shared),
            cluster_id=cluster_id, created_by="owner",
            image_checker=self.checker, **kwargs)


def member(h, cluster, rank, **overrides):
    """A vllm-cluster member's parameters as the group fills them in."""
    t = h.templates["vllm-cluster"]
    node = next(n for n in cluster["nodes"] if n["node_index"] == rank)
    head = next(n for n in cluster["nodes"] if n["node_index"] == 0)
    values = {"model_id": "m", "node_rank": rank, "nnodes": 2,
              "mesh_ip": node["mesh_ip"], "head_mesh_ip": head["mesh_ip"],
              **overrides}
    return t, coerce_parameters(t, values), node["lambda_instance_id"]


async def test_a_template_on_its_own_is_one_machine(tmp_path):
    h = Harness(tmp_path)
    t = h.templates["vllm-cluster"]
    ok = coerce_parameters(t, {"model_id": "m"})
    h.orch.guard_mesh_task(template=t, parameters=ok,
                           target_instance_id=None, group=None)
    # Loopback is refused where the template's one-machine value is empty:
    # its own script refuses any address there, after the image pull
    # (review nit, round two).
    for bad in ({"nnodes": 2}, {"node_rank": 1},
                {"mesh_ip": "10.77.3.1"}, {"head_mesh_ip": "8.8.8.8"},
                {"mesh_ip": "127.0.0.1"}, {"head_mesh_ip": "localhost"}):
        params = coerce_parameters(t, {"model_id": "m", **bad})
        with pytest.raises(LaunchRejected) as exc:
            h.orch.guard_mesh_task(template=t, parameters=params,
                                   target_instance_id=None, group=None)
        assert exc.value.status_code == 422
        assert "cluster group" in exc.value.detail
    # deepspeed's single-machine master_addr is loopback, which is fine;
    # empty is not (its script refuses it).
    ds = h.templates["deepspeed-cluster"]
    for good in ({}, {"master_addr": "localhost"}):
        h.orch.guard_mesh_task(template=ds,
                               parameters=coerce_parameters(ds, good),
                               target_instance_id=None, group=None)
    with pytest.raises(LaunchRejected) as exc:
        h.orch.guard_mesh_task(
            template=ds, parameters=coerce_parameters(ds, {"master_addr": ""}),
            target_instance_id=None, group=None)
    assert "'master_addr' is ''" in exc.value.detail
    assert "(one machine: '127.0.0.1')" in exc.value.detail
    audits = [r["action"] for r in h.db.list_audit(limit=50)]
    assert "mesh_task_refused" in audits


async def test_a_one_machine_refusal_never_names_the_refused_value(tmp_path):
    """Review nit (Phase 118, round three). A custom mesh template whose
    mesh_ip defaults to 0.0.0.0 is refused on one machine with its own
    default; the refusal said "(one machine: '0.0.0.0')", the very value
    it refused. It now says what one machine takes, and why the default
    is not it."""
    h = Harness(tmp_path)
    t = parse_template(MESH_YAML.replace(
        '{name: mesh_ip, type: string, default: ""',
        '{name: mesh_ip, type: string, default: "0.0.0.0"'))
    with pytest.raises(LaunchRejected) as exc:
        h.orch.guard_mesh_task(template=t,
                               parameters=coerce_parameters(t, {}),
                               target_instance_id=None, group=None)
    assert ("'mesh_ip' is '0.0.0.0' (one machine: empty; its default "
            "'0.0.0.0' is not a one-machine value)") in exc.value.detail
    assert "(one machine: '0.0.0.0')" not in exc.value.detail
    await h.orch.shutdown()


async def test_member_addresses_are_checked_against_the_proven_mesh(
        tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    cid = cluster["id"]
    t, params, iid = member(h, cluster, 1)
    h.orch.guard_mesh_task(template=t, parameters=params,
                           target_instance_id=iid,
                           group={"cluster_id": cid, "rank": 1})
    cases = [
        ({"mesh_ip": "8.8.8.8"}, "public"),
        ({"mesh_ip": "10.77.3.1"}, "not rank 1's mesh address"),
        ({"head_mesh_ip": "10.77.9.1"}, "outside this cluster's mesh"),
        ({"head_mesh_ip": "100.101.0.1"}, "outside this cluster's mesh"),
        ({"nnodes": 3}, "expected 2"),
    ]
    for overrides, why in cases:
        _, bad, _ = member(h, cluster, 1, **overrides)
        with pytest.raises(LaunchRejected) as exc:
            h.orch.guard_mesh_task(template=t, parameters=bad,
                                   target_instance_id=iid,
                                   group={"cluster_id": cid, "rank": 1})
        assert exc.value.status_code == 422, overrides
        assert why in exc.value.detail, (overrides, exc.value.detail)
    # The right values on the wrong machine.
    head_iid = cluster["nodes"][0]["lambda_instance_id"]
    with pytest.raises(LaunchRejected, match="runs on"):
        h.orch.guard_mesh_task(template=t, parameters=params,
                               target_instance_id=head_iid,
                               group={"cluster_id": cid, "rank": 1})
    await h.orch.shutdown()


async def test_tailnet_addresses_must_be_the_ones_the_nodes_reported(
        tmp_path):
    h = Harness(tmp_path, tailscale_authkey="tskey-auth-test")
    cluster = await ready_cluster(h.orch, mode="tailscale")
    cid = cluster["id"]
    t = h.templates["vllm-cluster"]
    iid = cluster["nodes"][1]["lambda_instance_id"]

    def params(mesh_ip, head):
        return coerce_parameters(t, {
            "model_id": "m", "node_rank": 1, "nnodes": 2,
            "mesh_ip": mesh_ip, "head_mesh_ip": head})

    h.orch.guard_mesh_task(
        template=t, parameters=params("100.101.0.2", "100.101.0.1"),
        target_instance_id=iid, group={"cluster_id": cid, "rank": 1})
    # 100.0.0.1 starts with "100." and is a public address; 100.101.0.9 is
    # a tailnet address that no node reported.
    for mine, head, why in (("100.0.0.1", "100.101.0.1", "public"),
                            ("100.101.0.9", "100.101.0.1", "reported"),
                            ("100.101.0.2", "8.8.8.8", "public")):
        with pytest.raises(LaunchRejected) as exc:
            h.orch.guard_mesh_task(
                template=t, parameters=params(mine, head),
                target_instance_id=iid, group={"cluster_id": cid, "rank": 1})
        assert why in exc.value.detail, exc.value.detail
    await h.orch.shutdown()


async def test_a_cluster_whose_mesh_is_not_ready_takes_no_group(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    cid = cluster["id"]
    for state in ("configuring", "degraded", "pending"):
        h.db.update_cluster(cid, mesh_state=state)
        with pytest.raises(LaunchRejected) as exc:
            await h.submit(cid)
        assert exc.value.status_code == 409
        assert f"mesh is {state}" in exc.value.detail
    h.db.update_cluster(cid, mesh_state="ready")
    one = await h.orch.launch_cluster(**A10, node_count=1)
    await stop_launch_tasks(h.orch)
    with pytest.raises(LaunchRejected, match="one node and no mesh"):
        await h.submit(one["id"])
    assert h.queue.list() == []
    await h.orch.shutdown()


# == 4. the group: created whole, linked, pinned ==============================


async def test_a_group_is_every_member_and_its_capsule(tmp_path):
    h = Harness(tmp_path, image_checker=MockImageChecker(
        digests={"vllm/vllm-openai:v0.36.0": DIGEST}))
    cluster = await ready_cluster(h.orch, node_count=3)
    result = await h.submit(cluster["id"], shared={
        "model_id": "org/big-model", "tensor_parallel": 1,
        "pipeline_parallel": 3})
    group_id = result["group_id"]
    tasks = h.db.group_tasks(group_id)
    assert [t["group_rank"] for t in tasks] == [0, 1, 2]
    assert [t["group_role"] for t in tasks] == ["head", "worker", "worker"]
    assert [t["target_instance_id"] for t in tasks] == [
        n["lambda_instance_id"] for n in cluster["nodes"]]
    capsules = [h.db.get_run_capsule_for_task(t["id"]) for t in tasks]
    roster = [(m["rank"], m["task_id"], m["capsule_id"])
              for m in capsules[0]["snapshot"]["group"]["members"]]
    assert roster == [(t["group_rank"], t["id"], t["capsule_id"])
                      for t in tasks]
    for rank, (task, cap) in enumerate(zip(tasks, capsules)):
        assert cap["integrity_verified"]
        group = cap["snapshot"]["group"]
        assert group["group_id"] == group_id and group["rank"] == rank
        assert group["cluster_id"] == cluster["id"]
        assert group["size"] == 3
        # Every member runs the SAME image, pinned to the digest the
        # registry reported at submission.
        pinned = f"vllm/vllm-openai@{DIGEST}"
        assert group["image_ref"] == pinned
        assert group["image_digest"] == DIGEST
        assert cap["snapshot"]["template"]["image_ref"] == pinned
        assert cap["snapshot"]["template"]["image_digest"] == DIGEST
        params = cap["snapshot"]["parameters"]
        assert params["node_rank"] == rank and params["nnodes"] == 3
        assert params["head_mesh_ip"] == "10.77.3.1"
        assert params["mesh_ip"] == f"10.77.3.{rank + 1}"
    listed = h.db.list_run_capsules(group_id=group_id)
    assert {c["task_id"] for c in listed} == {t["id"] for t in tasks}
    assert all(c["group"]["group_id"] == group_id for c in listed)
    assert h.db.list_run_capsules(group_id="grp_nothing") == []
    assert h.db.count_run_capsules(group_id) == len(tasks) <= h.db.count_run_capsules()
    assert h.db.count_run_capsules("grp_nothing") == 0
    await h.orch.shutdown()


async def test_an_image_whose_digest_is_unknown_says_so(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    result = await h.submit(cluster["id"])
    assert result["image"]["digest"] == GROUP_DIGEST_NOT_CAPTURED
    cap = h.db.get_run_capsule_for_task(result["tasks"][0]["id"])
    assert cap["snapshot"]["group"]["image_ref"] == "vllm/vllm-openai:v0.36.0"
    assert cap["snapshot"]["template"]["image_digest"] is None
    (tmp_path / "m").mkdir()
    missing = Harness(tmp_path / "m", image_checker=MockImageChecker(
        missing={"vllm/vllm-openai:v0.36.0"}))
    other = await ready_cluster(missing.orch)
    with pytest.raises(LaunchRejected, match="cannot be pulled"):
        await missing.submit(other["id"])
    assert missing.queue.list() == []
    await h.orch.shutdown()
    await missing.orch.shutdown()


async def test_the_facts_are_not_the_callers(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    for key in ("mesh_ip", "head_mesh_ip", "node_rank", "nnodes"):
        with pytest.raises(LaunchRejected) as exc:
            await h.submit(cluster["id"], shared={"model_id": "m",
                                                  key: "10.77.3.1"})
        assert exc.value.status_code == 422
        assert "filled in by Manifold" in exc.value.detail
    with pytest.raises(LaunchRejected, match="network: mesh"):
        await h.submit(cluster["id"], template="vllm-serve")
    assert h.queue.list() == []
    await h.orch.shutdown()


async def test_one_distributed_workload_per_cluster(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    await h.submit(cluster["id"])
    with pytest.raises(LaunchRejected) as exc:
        await h.submit(cluster["id"])
    assert exc.value.status_code == 409
    assert "one distributed workload at a time" in exc.value.detail
    await h.orch.shutdown()


def test_creating_a_group_is_all_or_nothing(tmp_path):
    """A failure on the last member's insert leaves no task and no capsule
    behind: a head with no workers could never run."""
    db = Database(str(tmp_path / "g.db"))
    templates, _ = load_templates(TEMPLATES_DIR)
    t = templates["deepspeed-cluster"]
    from app.run_capsules import build_capsule_snapshot
    ids = db.new_task_ids(2)

    def entry(rank, task_id, capsule_id):
        params = coerce_parameters(t, {})
        return {"task_id": task_id, "capsule_id": capsule_id,
                "template": t.name, "parameters": params,
                "target_instance_id": f"i-{rank}", "created_by": "owner",
                "capsule_snapshot": build_capsule_snapshot(
                    template=t, parameters=params, filesystem="fs",
                    auto_manage=False, gpu_type=None, provider=None,
                    region=None, target_instance_id=f"i-{rank}",
                    dependency_graph=[], created_by="owner",
                    code_revision=None, input_artifacts=[]),
                "group_id": "grp_x", "group_rank": rank,
                "group_role": "head" if rank == 0 else "worker"}

    members = [entry(0, *ids[0]), entry(1, ids[0][0], ids[1][1])]
    with pytest.raises(Exception):
        db.create_task_group(members)
    assert db.list_tasks() == [] and db.list_run_capsules() == []
    created = db.create_task_group([entry(0, *ids[0]), entry(1, *ids[1])])
    assert len(created) == 2 and len(db.group_tasks("grp_x")) == 2


# == 5. dispatch: together, kept apart, stopped together ======================


async def test_the_group_is_picked_whole_and_only_on_a_ready_mesh(
        tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    result = await h.submit(cluster["id"])
    ids = {t["id"] for t in result["tasks"]}
    picked = {t["id"]: iid for t, iid, _ in h.dispatcher._pick_dispatchable()}
    assert set(picked) == ids
    assert sorted(picked.values()) == sorted(
        n["lambda_instance_id"] for n in cluster["nodes"])
    # One node's connection drops: nobody starts.
    worker_iid = cluster["nodes"][1]["lambda_instance_id"]
    h.orch.connections[worker_iid].state = ConnectionState.RECONNECTING
    assert h.dispatcher._pick_dispatchable() == []

    def reasons():
        return {h.dispatcher.waiting_reason(h.queue.get(i)) for i in ids}
    assert reasons() == {f"the connection to {h.db.machine_name(worker_iid)} is reconnecting"}
    h.orch.connections[worker_iid].state = ConnectionState.CONNECTED
    # The mesh is no longer ready: nobody starts.
    h.db.update_cluster(cluster["id"], mesh_state="degraded")
    assert h.dispatcher._pick_dispatchable() == []
    assert reasons() == {f"cluster {cluster['id']} is active and its mesh is degraded"}
    h.db.update_cluster(cluster["id"], mesh_state="ready")
    # A member that already settled: the group is being stopped.
    h.queue.mark_finished(result["tasks"][1]["id"], exit_code=1,
                          output_paths=[], error="x")
    assert h.dispatcher._pick_dispatchable() == []
    await h.orch.shutdown()


async def test_untargeted_jobs_stay_off_cluster_nodes(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    loose = h.queue.enqueue(template="gpu-smoke", parameters={})
    assert h.dispatcher._pick_dispatchable() == []
    # It waited there for ever, and nothing said why (Phase 191).
    why = h.dispatcher.waiting_reason(h.queue.get(loose))
    assert why.startswith("no machine takes jobs that name none: ") and \
        f"is a node of cluster {cluster['id']}" in why
    # Aimed at a node by id, it runs there: that was asked for by name.
    node = cluster["nodes"][0]["lambda_instance_id"]
    aimed = h.queue.enqueue(template="gpu-smoke", parameters={},
                            target_instance_id=node)
    picked = {t["id"]: iid for t, iid, _ in h.dispatcher._pick_dispatchable()}
    assert picked == {aimed: node}
    # An ordinary box still takes the untargeted one.
    h.orch.connections["i-plain"] = Node("192.0.2.99")
    picked = {t["id"]: iid for t, iid, _ in h.dispatcher._pick_dispatchable()}
    assert picked[loose] == "i-plain"
    await h.orch.shutdown()


async def test_a_member_failing_before_it_starts_settles_its_siblings(
        tmp_path):
    checker = MockImageChecker()
    h = Harness(tmp_path, image_checker=checker)
    cluster = await ready_cluster(h.orch)
    result = await h.submit(cluster["id"])
    head, worker = result["tasks"]

    async def no_recheck(cluster_id):
        return []
    h.orch.recheck_mesh = no_recheck
    # The image disappears between submission and dispatch.
    checker.missing.add("vllm/vllm-openai:v0.36.0")
    h.dispatcher._dispatch_once()
    await asyncio.gather(*h.dispatcher._dispatching.values(),
                         return_exceptions=True)
    head_row, worker_row = (h.queue.get(head["id"]),
                            h.queue.get(worker["id"]))
    assert head_row["status"] == "failed"
    assert worker_row["status"] == "failed"
    stopped = [r for r in (head_row, worker_row)
               if r["error"].startswith("not started: cluster group")]
    assert len(stopped) == 1, (head_row["error"], worker_row["error"])
    audits = [r["action"] for r in h.db.list_audit(limit=50)]
    assert "cluster_group_stopped" in audits
    await h.orch.shutdown()


async def test_a_running_member_that_fails_stops_its_siblings(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch, node_count=3)
    result = await h.submit(cluster["id"], shared={
        "model_id": "org/big-model", "tensor_parallel": 1,
        "pipeline_parallel": 3})
    tasks = result["tasks"]
    for task in tasks:
        h.queue.mark_running(task["id"], task["target_instance_id"])
    # Rank 2's container exits non-zero.
    h.dispatcher._finish_task(tasks[2]["id"], exit_code=1, output_paths=[],
                              error="container exited 1")
    await asyncio.gather(*list(h.dispatcher._background))
    for task in tasks[:2]:
        conn = h.orch.connections[task["target_instance_id"]]
        assert any(c.startswith(f"docker rm -f manifold-task-{task['id']}")
                   for c in conn.commands), conn.commands
    # When each stopped member's stream ends, it settles with the reason.
    h.dispatcher._finish_task(tasks[0]["id"], exit_code=137,
                              output_paths=[], error="container exited 137")
    row = h.queue.get(tasks[0]["id"])
    assert row["status"] == "failed"
    assert row["exit_code"] == 137      # the container's own, never replaced
    assert row["error"].startswith("stopped: cluster group")
    assert f"member {tasks[2]['id']} (rank 2) failed" in row["error"]
    # The cascade ran once: rank 0 settling did not stop anything again.
    rank1 = h.orch.connections[tasks[1]["target_instance_id"]]
    assert sum(c.startswith("docker rm -f") for c in rank1.commands) == 1
    await h.orch.shutdown()


async def test_a_server_member_that_exits_cleanly_still_ends_the_group(
        tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    tasks = (await h.submit(cluster["id"]))["tasks"]
    for task in tasks:
        h.queue.mark_running(task["id"], task["target_instance_id"])
    h.dispatcher._finish_task(tasks[1]["id"], exit_code=0, output_paths=[])
    await asyncio.gather(*list(h.dispatcher._background))
    head_conn = h.orch.connections[tasks[0]["target_instance_id"]]
    assert any(c.startswith("docker rm -f") for c in head_conn.commands)
    await h.orch.shutdown()


async def test_a_batch_rank_that_succeeds_leaves_the_others_alone(
        tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    tasks = (await h.submit(cluster["id"], template="deepspeed-cluster",
                            shared={}))["tasks"]
    for task in tasks:
        h.queue.mark_running(task["id"], task["target_instance_id"])
    h.dispatcher._finish_task(tasks[1]["id"], exit_code=0, output_paths=[])
    assert h.queue.get(tasks[1]["id"])["status"] == "succeeded"
    assert h.queue.get(tasks[0]["id"])["status"] == "running"
    head_conn = h.orch.connections[tasks[0]["target_instance_id"]]
    assert not any(c.startswith("docker rm -f") for c in head_conn.commands)
    await h.orch.shutdown()


async def test_cancelling_one_member_cancels_the_group(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    tasks = (await h.submit(cluster["id"]))["tasks"]
    await h.dispatcher.cancel_task(tasks[0]["id"])
    assert h.queue.get(tasks[0]["id"])["error"] == "cancelled by user"
    worker = h.queue.get(tasks[1]["id"])
    assert worker["status"] == "failed"
    assert "was cancelled" in worker["error"]
    await h.orch.shutdown()


async def test_a_member_cancelled_while_it_waits_never_starts(tmp_path):
    """The pre-start re-check is still running when the user cancels one
    member: that member settles, its sibling is stopped with it, and
    neither goes on to start a container once the check comes back. (A
    queued task's in-flight dispatch used to carry on after a cancel and
    mark it running.)"""
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    tasks = (await h.submit(cluster["id"]))["tasks"]
    release = asyncio.Event()

    async def slow_recheck(cluster_id):
        await release.wait()
        return []
    h.orch.recheck_mesh = slow_recheck
    h.dispatcher._dispatch_once()
    await asyncio.sleep(0)
    assert set(h.dispatcher._dispatching) == {t["id"] for t in tasks}
    await h.dispatcher.cancel_task(tasks[1]["id"])
    release.set()
    await asyncio.gather(*h.dispatcher._dispatching.values(),
                         return_exceptions=True)
    rows = [h.queue.get(t["id"]) for t in tasks]
    assert [r["status"] for r in rows] == ["failed", "failed"]
    assert rows[1]["error"] == "cancelled by user"
    assert "was cancelled" in rows[0]["error"]
    assert all(r["started_at"] is None for r in rows)
    await h.orch.shutdown()


async def test_a_task_settled_while_it_was_prepared_is_never_started(
        tmp_path):
    """The backstop under the cancel above: whatever settled a task while
    its dispatch was still in its pre-start checks, the dispatch does not
    go on to mark it running and start a container."""
    h = Harness(tmp_path)
    launch_id = h.db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", connection_mode="direct-ssh",
        hourly_rate_cents=129)
    h.db.update_launch(launch_id, status="active", lambda_instance_id="i-1")
    h.orch.connections["i-1"] = node = Node("192.0.2.1")
    h.dispatcher._gpu_ready.add("i-1")

    async def ran(conn, command, task_id):
        node.commands.append(command)
        return 0, "", ""
    h.dispatcher._stream_run = ran
    task_id = h.queue.enqueue(template="gpu-smoke", parameters={},
                              target_instance_id="i-1")
    (task, iid, conn), = h.dispatcher._pick_dispatchable()
    h.queue.mark_finished(task_id, exit_code=-1, output_paths=[],
                          error="settled elsewhere")
    await h.dispatcher._run_task(task, iid, conn)
    row = h.queue.get(task_id)
    assert row["status"] == "failed" and row["started_at"] is None
    assert not any("docker run" in c for c in node.commands)
    await h.orch.shutdown()


class SlowProbeNode(Node):
    """A fresh node: its first-job GPU probe answers only once released,
    the way an SXM box's fabric manager holds the probe for minutes."""

    def __init__(self, host, *, ready: bool = True):
        super().__init__(host)
        self.release = asyncio.Event()
        self.waiting = asyncio.Event()
        self.ready = ready

    async def run(self, command, timeout=None):
        self.commands.append(command)
        if command == GPU_PROBE_COMMAND:
            self.waiting.set()
            if self.ready:
                await self.release.wait()
                return 0, "", ""
            await asyncio.sleep(0)
            return 1, "", "driver still loading"
        return 0, "", ""


def stop_sent(conn, task_id) -> list[int]:
    return [i for i, c in enumerate(conn.commands)
            if c.startswith(f"docker rm -f manifold-task-{task_id}")]


async def settle_dispatches(dispatcher, timeout=5.0) -> None:
    """Wait for every in-flight dispatch, bounded: a member that wrongly
    started a container streams forever here, and the test must then fail
    on its assertions rather than hang."""
    futs = set(dispatcher._dispatching.values())
    if not futs:
        return
    _, pending = await asyncio.wait(futs, timeout=timeout)
    for fut in pending:
        fut.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


@pytest.mark.parametrize("template,shared", [("vllm-cluster", None),
                                             ("deepspeed-cluster", {})])
async def test_a_member_stopped_before_its_container_starts_never_starts(
        tmp_path, template, shared):
    """Review finding (Phase 118): a member already marked running but
    still in its first-job GPU probe when its group is stopped. The stop's
    `docker rm -f` finds no container yet; the member used to go on and
    start one anyway, after its group was gone (a deepspeed rank then
    pinned its node against the idle sweep). It must settle instead, and
    never start. Entered the way a person does it: cancelling the head."""
    worker_node = SlowProbeNode("192.0.2.21")
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch, conns={1: worker_node})
    head, worker = (await h.submit(cluster["id"], template=template,
                                   shared=shared))["tasks"]

    async def no_recheck(cluster_id):
        return []
    h.orch.recheck_mesh = no_recheck
    starts: dict[str, int] = {}

    async def stream(conn, command, task_id):
        # The container starts now; only a stop sent AFTER this ends it.
        starts[task_id] = len(conn.commands)
        while not [i for i in stop_sent(conn, task_id)
                   if i >= starts[task_id]]:
            await asyncio.sleep(0.01)
        return 137, "", ""
    h.dispatcher._stream_run = stream

    h.dispatcher._dispatch_once()
    for _ in range(500):
        await asyncio.sleep(0.01)
        if worker_node.waiting.is_set() and head["id"] in starts:
            break
    assert h.queue.get(head["id"])["status"] == "running"
    assert h.queue.get(worker["id"])["status"] == "running"
    assert worker["id"] not in starts

    await h.dispatcher.cancel_task(head["id"])
    for _ in range(300):
        await asyncio.sleep(0.01)
        if h.queue.get(head["id"])["status"] != "running":
            break
    await asyncio.gather(*list(h.dispatcher._background))
    assert h.queue.get(head["id"])["error"] == "cancelled by user"
    assert len(stop_sent(worker_node, worker["id"])) == 1

    worker_node.release.set()        # the worker's GPU probe answers
    await settle_dispatches(h.dispatcher)
    assert worker["id"] not in starts, "started after its group stopped"
    row = h.queue.get(worker["id"])
    assert row["status"] == "failed"
    assert row["error"].startswith("stopped: cluster group")
    assert "was cancelled" in row["error"]
    logs = [r["line"] for r in h.queue.get_logs(worker["id"])]
    assert any("not started on" in line for line in logs)
    assert not any(line.startswith("[manifold] $ docker") for line in logs)
    # Nothing of the group is left running, so nothing pins a node.
    assert h.db.running_tasks() == []
    assert worker["id"] not in h.dispatcher._group_cancel
    await h.orch.shutdown()


async def test_a_sibling_that_fails_while_a_member_probes_its_gpu(tmp_path):
    """The same window, entered by the head's container failing at once
    (a gated model, say) while the worker is still in its GPU probe."""
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    head, worker = (await h.submit(cluster["id"]))["tasks"]
    worker_iid = worker["target_instance_id"]

    async def no_recheck(cluster_id):
        return []
    h.orch.recheck_mesh = no_recheck
    h.dispatcher._gpu_ready.add(head["target_instance_id"])
    release, waiting = asyncio.Event(), asyncio.Event()

    async def gpu_ready(conn, instance_id, task_id):
        if instance_id == worker_iid:
            waiting.set()
            await release.wait()
    h.dispatcher._ensure_gpu_ready = gpu_ready
    started: list[str] = []

    async def stream(conn, command, task_id):
        started.append(task_id)
        await waiting.wait()
        return 1, "", "boom"            # the head fails at once
    h.dispatcher._stream_run = stream

    h.dispatcher._dispatch_once()
    for _ in range(300):
        await asyncio.sleep(0.01)
        if h.queue.get(head["id"])["status"] == "failed":
            break
    await asyncio.gather(*list(h.dispatcher._background))
    assert h.queue.get(worker["id"])["status"] == "running"
    assert stop_sent(h.orch.connections[worker_iid], worker["id"])
    release.set()
    await settle_dispatches(h.dispatcher)
    assert started == [head["id"]]
    row = h.queue.get(worker["id"])
    assert row["status"] == "failed"
    assert row["error"].startswith("stopped: cluster group")
    assert f"member {head['id']} (rank 0) failed" in row["error"]
    await h.orch.shutdown()


@needs_a_shell
async def test_a_group_stop_ends_a_real_wrappers_stream(tmp_path):
    """Review finding (Phase 118, round two). Rank 1 of a deepspeed group
    fails; the cascade sends rank 0 the stop. On a real node that stop
    also SIGTERMed rank 0's wrapper shell, whose `tail -F` then kept the
    session's stdout open: the stream never ended, rank 0 stayed
    'running' (a batch rank, pinning its node against the idle sweep and
    the cluster ceiling) and the group never left `_group_stopping`. The
    mock hid it (it ends a stream on `docker rm -f` by fiat). Here rank
    0's REAL wrapper runs in a local bash with a stand-in docker, and the
    REAL stop reaches it (see tests/test_cancel.py)."""
    env, state = fake_docker_env(tmp_path)
    head_node = LocalNode(env)
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch, conns={0: head_node})
    head, worker = (await h.submit(cluster["id"], template="deepspeed-cluster",
                                   shared={}))["tasks"]
    head_iid = head["target_instance_id"]
    for task in (head, worker):
        h.queue.mark_running(task["id"], task["target_instance_id"])
    wrapped, log = real_wrapper(tmp_path, head["id"])
    attempt = asyncio.create_task(h.dispatcher._run_attempts(
        h.queue.get(head["id"]), head["id"], head_iid, head_node, wrapped,
        None, log, []))
    try:
        await container_started(state, head["id"])
        h.dispatcher._finish_task(worker["id"], exit_code=1, output_paths=[],
                                  error="container exited 1")
        await asyncio.gather(*list(h.dispatcher._background))
        done, _ = await asyncio.wait({attempt}, timeout=15)
        assert done, "rank 0's stream never ended after its group's stop"
        row = h.queue.get(head["id"])
        assert row["status"] == "failed"
        assert row["error"].startswith("stopped: cluster group")
        assert f"member {worker['id']} (rank 1) failed" in row["error"]
        assert h.db.running_tasks() == []         # nothing pins a node
        assert h.dispatcher._group_stopping == set()
    finally:
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)
        head_node.cleanup()
        await h.orch.shutdown()


@needs_a_shell
async def test_a_member_that_ended_on_its_own_keeps_its_code_when_stopped(
        tmp_path):
    """Review finding (Phase 118, round three). Rank 0 crashes on its own
    with exit 3, the real cause; rank 1 fails a moment later and its
    stream ends first, so the cascade stops rank 0 inside the seconds its
    wrapper still waits after the exit file appears. The wrapper's TERM
    trap exited 143 without reading the file, so rank 0's own code was
    gone from the task row, the capsule and the worklog. It now stands."""
    head_node = LocalNode(quick_docker_env(tmp_path, 3))
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch, conns={0: head_node})
    head, worker = (await h.submit(cluster["id"], template="deepspeed-cluster",
                                   shared={}))["tasks"]
    for task in (head, worker):
        h.queue.mark_running(task["id"], task["target_instance_id"])
    wrapped, log = real_wrapper(tmp_path, head["id"])
    attempt = asyncio.create_task(h.dispatcher._run_attempts(
        h.queue.get(head["id"]), head["id"], head["target_instance_id"],
        head_node, wrapped, None, log, []))
    try:
        assert await exit_file_written(log) == "3"
        h.dispatcher._finish_task(worker["id"], exit_code=1, output_paths=[],
                                  error="container exited 1")
        await asyncio.gather(*list(h.dispatcher._background))
        done, _ = await asyncio.wait({attempt}, timeout=15)
        assert done, "rank 0's stream never ended after its group's stop"
        row = h.queue.get(head["id"])
        assert row["exit_code"] == 3            # its own, not 143
        assert row["status"] == "failed"
        assert row["error"].startswith("stopped: cluster group")
        assert h.db.running_tasks() == []
    finally:
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)
        head_node.cleanup()
        await h.orch.shutdown()


async def test_a_group_a_restart_cut_in_half_is_stopped(tmp_path):
    """Review nit (Phase 118): the backend stopped after one member was
    marked running (its container started) and before another was. After
    the restart the queued member was never picked (the pick wants every
    member queued) and nothing stopped the running one (no member had
    settled): a deepspeed rank 0 waited for a rank 1 that never came,
    pinning its node against the idle sweep. The new dispatcher stops the
    group, once the running member's node is connected again."""
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    head, worker = (await h.submit(cluster["id"], template="deepspeed-cluster",
                                   shared={}))["tasks"]
    head_iid = head["target_instance_id"]
    h.queue.mark_running(head["id"], head_iid)
    # The restart: a fresh dispatcher over the same database.
    d2 = Dispatcher(h.settings, h.orch, h.queue, h.templates, h.db,
                    MockLambdaClient(), image_checker=h.checker)
    head_conn = h.orch.connections[head_iid]
    head_conn.state = ConnectionState.RECONNECTING     # not back yet
    d2._dispatch_once()
    assert h.queue.get(worker["id"])["status"] == "queued"
    assert not stop_sent(head_conn, head["id"])
    head_conn.state = ConnectionState.CONNECTED
    d2._dispatch_once()
    await asyncio.gather(*list(d2._background))
    row = h.queue.get(worker["id"])
    assert row["status"] == "failed"
    assert row["error"].startswith("not started: cluster group")
    assert "was left running without the rest of its group" in row["error"]
    assert len(stop_sent(head_conn, head["id"])) == 1
    assert d2._dispatching == {}                  # nothing was started
    # The head's container ends (the stop); it settles with the reason.
    d2._finish_task(head["id"], exit_code=137, output_paths=[],
                    error="container exited 137")
    head_row = h.queue.get(head["id"])
    assert head_row["error"].startswith("stopped: cluster group")
    assert h.db.running_tasks() == []
    assert d2._group_stopping == set()
    audits = [r["action"] for r in h.db.list_audit(limit=50)]
    assert "cluster_group_stopped" in audits
    await h.orch.shutdown()


async def test_a_group_mid_dispatch_is_not_stranded(tmp_path):
    """A healthy group in a running dispatcher is never mistaken for one:
    every member holds a dispatch until it settles."""
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    head, worker = (await h.submit(cluster["id"]))["tasks"]
    h.queue.mark_running(head["id"], head["target_instance_id"])
    members = h.db.group_tasks(head["group_id"])
    connected = dict(h.orch.connections)
    never = asyncio.get_running_loop().create_future()
    h.dispatcher._dispatching[worker["id"]] = never  # still in pre-start
    assert h.dispatcher._stranded_group(head["group_id"], members,
                                        connected) is False
    assert h.queue.get(worker["id"])["status"] == "queued"
    never.cancel()
    h.dispatcher._dispatching.clear()
    await h.orch.shutdown()


async def test_a_stop_between_boot_race_attempts_is_honoured(tmp_path,
                                                             monkeypatch):
    """The other window: the first attempt's container died of the CUDA
    boot race, and the stop lands while the retry waits. No container
    exists then, so the stop's `docker rm -f` finds nothing; the second
    attempt must not start one."""
    import app.dispatcher as disp_mod
    h = Harness(tmp_path)
    h.orch.connections["i-1"] = node = Node("192.0.2.1")
    task_id = h.queue.enqueue(template="gpu-smoke", parameters={},
                              target_instance_id="i-1")
    h.queue.mark_running(task_id, "i-1")
    runs: list[str] = []

    async def stream(conn, command, tid):
        runs.append(tid)
        return 1, "", "RuntimeError: No CUDA GPUs are available"

    async def gpu_ready(conn, instance_id, tid):
        # The user cancels while the retry waits for the GPU.
        await h.dispatcher.cancel_task(task_id)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(disp_mod.asyncio, "sleep", lambda s: real_sleep(0))
    h.dispatcher._stream_run = stream
    h.dispatcher._ensure_gpu_ready = gpu_ready
    await h.dispatcher._run_attempts(h.queue.get(task_id), task_id, "i-1",
                                     node, "wrapped", None, "/x.log", [])
    assert runs == [task_id]                  # never a second container
    row = h.queue.get(task_id)
    assert row["status"] == "failed" and row["error"] == "cancelled by user"
    logs = [r["line"] for r in h.queue.get_logs(task_id)]
    assert any("No CUDA GPUs are available" in line for line in logs)
    assert any("not started on i-1" in line for line in logs)
    await h.orch.shutdown()


async def test_a_task_cancelled_during_its_gpu_probe_stops_waiting(
        tmp_path):
    """Any task, not only a group member: cancelling a job still in its
    first-job GPU probe stops the wait (not the whole 180 s window) and it
    never starts a container. It used to start one after the cancel, then
    be labelled 'cancelled by user' whenever that container ended."""
    h = Harness(tmp_path, tasks=TaskSettings(
        gpu_ready_timeout_seconds=600.0, gpu_ready_poll_seconds=0.01))
    launch_id = h.db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", connection_mode="direct-ssh",
        hourly_rate_cents=129)
    h.db.update_launch(launch_id, status="active", lambda_instance_id="i-1")
    node = SlowProbeNode("192.0.2.1", ready=False)    # never ready
    h.orch.connections["i-1"] = node
    started: list[str] = []

    async def stream(conn, command, task_id):
        started.append(task_id)
        return 0, "", ""
    h.dispatcher._stream_run = stream
    task_id = h.queue.enqueue(template="gpu-smoke", parameters={},
                              target_instance_id="i-1")
    h.dispatcher._dispatch_once()
    for _ in range(300):
        await asyncio.sleep(0.01)
        if node.waiting.is_set() and \
                h.queue.get(task_id)["status"] == "running":
            break
    assert h.queue.get(task_id)["status"] == "running"
    await h.dispatcher.cancel_task(task_id)
    await settle_dispatches(h.dispatcher)
    row = h.queue.get(task_id)
    assert row["status"] == "failed" and row["error"] == "cancelled by user"
    assert started == []
    assert "i-1" not in h.dispatcher._gpu_ready   # it never became ready
    assert task_id not in h.dispatcher._cancel_requested
    await h.orch.shutdown()


async def test_every_member_shares_one_ray_token_and_groups_do_not(
        tmp_path):
    h = Harness(tmp_path)
    a = h.dispatcher._group_token("grp_a")
    b = h.dispatcher._group_token("grp_b")
    assert a != b and len(a) == 64
    int(a, 16)    # hex
    # Each member of a two-member group gets the same one; after both have
    # it, nothing in memory still holds it.
    h.db.create_task_group  # noqa: B018 - the size comes from the rows
    cluster = await ready_cluster(h.orch)
    result = await h.submit(cluster["id"], template="ray-cluster",
                            shared={})
    gid = result["group_id"]
    first = h.dispatcher._group_token(gid)
    assert gid in h.dispatcher._group_tokens
    second = h.dispatcher._group_token(gid)
    assert first == second and gid not in h.dispatcher._group_tokens
    await h.orch.shutdown()


# == 6. the pre-start re-check ================================================


async def test_the_mesh_is_rechecked_before_a_group_starts(tmp_path):
    from tests.test_mesh_stage import (Net, cluster_with_nodes, make_orch,
                                       mesh_pass)
    orch, db, _ = make_orch(tmp_path)
    net = Net()
    cluster, nodes = await cluster_with_nodes(orch, net)
    cluster = await mesh_pass(orch, cluster["id"])
    assert cluster["mesh_state"] == "ready", cluster.get("mesh_error")
    assert await orch.recheck_mesh(cluster["id"]) == []
    assert db.get_cluster(cluster["id"])["mesh_state"] == "ready"

    # A node rebooted and came back without its firewall table.
    nodes[1].firewall_loaded = False
    reasons = await orch.recheck_mesh(cluster["id"])
    assert reasons and any("rank 1: host firewall" in r for r in reasons)
    after = db.get_cluster(cluster["id"])
    assert after["mesh_state"] == "degraded"
    assert "re-checked before a cluster run" in after["mesh_error"]
    node1 = next(n for n in after["nodes"] if n["node_index"] == 1)
    assert node1["mesh_state"] == "degraded"
    assert "firewall" in node1["mesh_error"]
    # The mesh route says what the re-check read, not what the last full
    # check read (review nit, round two: it said firewall_ok true here).
    status = orch.cluster_mesh_status(cluster["id"])
    assert status["firewall_ok"] is False
    by_rank = {n["node_rank"]: n for n in status["nodes"]}
    assert by_rank[1]["firewall"]["state"] == "failed"
    assert by_rank[0]["firewall"]["state"] == "ok"
    assert status["firewall_rechecked_at"]
    # Nothing was terminated, and the mesh stage proves it again.
    nodes[1].firewall_loaded = True
    again = await mesh_pass(orch, cluster["id"])
    assert again["mesh_state"] == "ready"
    await orch.shutdown()


async def test_a_held_group_stays_queued_with_the_reason(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    tasks = (await h.submit(cluster["id"]))["tasks"]

    async def failing(cluster_id):
        h.db.update_cluster(cluster_id, mesh_state="degraded")
        return ["rank 1: no reply from 10.77.3.1 over the mesh"]
    h.orch.recheck_mesh = failing
    h.dispatcher._dispatch_once()
    await asyncio.gather(*h.dispatcher._dispatching.values())
    for task in tasks:
        row = h.queue.get(task["id"])
        assert row["status"] == "queued"
        lines = [l["line"] for l in h.queue.get_logs(task["id"])]
        assert any("re-checked first and no longer holds" in l
                   for l in lines), lines
    h.dispatcher._dispatch_once()      # the degraded mesh is not picked
    assert h.dispatcher._dispatching == {}
    await h.orch.shutdown()


# -- a queued group whose cluster can never run it (review round three) -------
#
# The pick passed such a group over in silence every tick, so its members
# stayed 'queued' for good, and an agent polling the head task (as /serve's
# `next` says) waited forever. While a teardown was blocked, the gate also
# re-ran every 30 s and logged that the mesh "is marked degraded until the
# mesh stage proves it again", which never happened.

async def ticks(h, now, n):
    """n dispatch ticks, each past the group hold of the one before."""
    for _ in range(n):
        h.dispatcher._dispatch_once()
        await asyncio.gather(*h.dispatcher._dispatching.values(),
                             return_exceptions=True)
        now[0] += 31.0


def audits(h, action) -> list[dict]:
    return [r for r in h.db.list_audit(limit=500) if r["action"] == action]


async def queued_group_on_a_clock(tmp_path):
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    tasks = (await h.submit(cluster["id"]))["tasks"]
    now = [1000.0]
    h.dispatcher._clock = lambda: now[0]
    return h, cluster["id"], tasks, now


async def test_a_queued_group_on_a_cluster_being_torn_down_is_settled(
        tmp_path):
    from app.orchestrator import TerminationBlocked
    h, cid, tasks, now = await queued_group_on_a_clock(tmp_path)

    async def blocked(instance_id, **kwargs):
        raise TerminationBlocked(instance_id, [{"path": "/x", "size": 1}], {})

    h.orch.terminate = blocked
    await h.orch.terminate_cluster(cid, caller="owner")
    # Blocked on every node: the cluster still reads active, mesh ready.
    assert h.db.get_cluster(cid)["mesh_state"] == "ready"
    await ticks(h, now, 3)
    for task in tasks:
        row = h.queue.get(task["id"])
        assert row["status"] == "failed"
        assert row["error"] == (f"not started: its cluster {cid} is being "
                                f"torn down")
    assert audits(h, "cluster_group_held") == []     # no 30 s loop
    assert len(audits(h, "cluster_group_stopped")) == 1
    assert h.dispatcher._group_stopping == set()
    await h.orch.shutdown()


async def test_a_queued_group_whose_cluster_was_torn_down_is_settled(
        tmp_path):
    h, cid, tasks, now = await queued_group_on_a_clock(tmp_path)

    async def gone(instance_id, **kwargs):
        h.orch.connections.pop(instance_id, None)
        launch = h.db.find_launch_by_instance(instance_id)
        h.db.update_launch(launch["id"], status="terminated",
                           terminated_at=utcnow())
        return {"instance_id": instance_id, "terminated": True}

    h.orch.terminate = gone
    assert (await h.orch.terminate_cluster(cid, caller="owner"))["terminated"]
    await ticks(h, now, 2)
    for task in tasks:
        row = h.queue.get(task["id"])
        assert row["status"] == "failed"
        assert row["error"] == f"not started: its cluster {cid} is terminated"
    await h.orch.shutdown()


async def test_a_queued_group_whose_cluster_lost_a_node_is_settled(tmp_path):
    h, cid, tasks, now = await queued_group_on_a_clock(tmp_path)
    worker = next(n for n in h.db.get_cluster(cid)["nodes"]
                  if n["node_index"] == 1)
    h.db.update_launch(worker["instance_id"], status="terminated",
                       terminated_at=utcnow())     # outside any teardown
    await ticks(h, now, 2)
    for task in tasks:
        row = h.queue.get(task["id"])
        assert row["status"] == "failed"
        assert row["error"].startswith(
            f"not started: its cluster {cid} lost rank 1 (the machine is "
            f"gone)")
    await h.orch.shutdown()


async def test_a_group_waiting_on_a_degraded_mesh_still_waits(tmp_path):
    """The designed wait is unchanged: every node is still there."""
    h, cid, tasks, now = await queued_group_on_a_clock(tmp_path)
    h.db.update_cluster(cid, mesh_state="degraded", status="degraded")
    await ticks(h, now, 3)
    assert {h.queue.get(t["id"])["status"] for t in tasks} == {"queued"}
    await h.orch.shutdown()


async def test_the_gate_says_what_the_recheck_did(tmp_path):
    """A teardown asked for while the group was in its pre-start gate: the
    re-check probed nothing and marked nothing, and the note says so."""
    h, cid, tasks, now = await queued_group_on_a_clock(tmp_path)
    h.dispatcher._dispatch_once()               # picked; the gate is next
    assert h.dispatcher._dispatching
    h.db.request_cluster_teardown(cid, "owner")
    await asyncio.gather(*h.dispatcher._dispatching.values())
    for task in tasks:
        assert h.queue.get(task["id"])["status"] == "queued"
        lines = [l["line"] for l in h.queue.get_logs(task["id"])]
        assert f"[manifold] not started yet: cluster {cid} is being torn " \
               f"down" in lines, lines
        assert not any("marked degraded" in line for line in lines)
    assert h.db.get_cluster(cid)["mesh_state"] == "ready"   # nothing marked
    now[0] += 31.0
    await ticks(h, now, 1)                      # and then it is settled
    assert {h.queue.get(t["id"])["status"] for t in tasks} == {"failed"}
    await h.orch.shutdown()


# -- review round six: a group with a member missing never starts --------------
#
# The pick compared the rows that exist, so a group whose member's row was
# removed (DELETE /tasks, before it refused) looked whole, and the rest
# started alone: a head waiting for a worker that no longer exists.


async def test_a_group_whose_member_row_is_gone_never_starts(tmp_path):
    h, cid, tasks, now = await queued_group_on_a_clock(tmp_path)
    head, worker = tasks
    h.db.delete_task(worker["id"])              # whatever removed it
    await ticks(h, now, 2)
    row = h.queue.get(head["id"])
    assert row["status"] == "failed"
    assert row["error"] == ("not started: its group's rank 1 no longer exists "
                            "(its task row was removed), and a group runs "
                            "only whole")
    assert row["started_at"] is None
    head_node = h.orch.connections[head["target_instance_id"]]
    assert not any("docker run" in c for c in head_node.commands)
    assert len(audits(h, "cluster_group_stopped")) == 1
    await h.orch.shutdown()


async def test_a_group_settled_while_held_leaves_no_hold_behind(tmp_path):
    """Review nit: a hold that has run out is dropped, or one entry per
    held group stays for the life of the process."""
    h, cid, tasks, now = await queued_group_on_a_clock(tmp_path)
    answers = [["the mesh no longer holds"]]

    async def recheck(cluster_id):
        return answers.pop(0) if answers else []
    h.orch.recheck_mesh = recheck
    group_id = h.queue.get(tasks[0]["id"])["group_id"]
    await ticks(h, now, 1)                      # held for 30 s
    assert group_id in h.dispatcher._group_hold
    await h.dispatcher.cancel_task(tasks[0]["id"])   # settled while held
    await ticks(h, now, 1)
    assert group_id not in h.dispatcher._group_hold
    await h.orch.shutdown()


async def test_a_member_cancelled_and_group_stopped_leaves_no_stop_behind(
        tmp_path):
    """Review nit: the user cancelled a running member and its group asked
    for the same stop; the cancel's label wins, and the group's request
    must not outlive the task."""
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    worker = (await h.submit(cluster["id"]))["tasks"][1]
    h.queue.mark_running(worker["id"], worker["target_instance_id"])
    h.dispatcher._cancel_requested.add(worker["id"])
    h.dispatcher._group_cancel[worker["id"]] = "cluster group: rank 0 failed"
    h.dispatcher._finish_task(worker["id"], exit_code=137, output_paths=[])
    assert h.queue.get(worker["id"])["error"] == "cancelled by user"
    assert worker["id"] not in h.dispatcher._group_cancel
    await h.orch.shutdown()


# == 7. the serving compiler's node dimension =================================


def h100_cluster(nodes, **kwargs):
    return HardwareOption(
        kind="existing", provider="lambda", instance_type="gpu_8x_h100_sxm5",
        gpus=8, vram_per_gpu_gb=80.0, gpu_arch="hopper",
        price_usd_per_hour=31.92, capacity="available",
        instance_id="i-head", nodes=nodes, **kwargs)


async def test_a_cluster_plan_is_tp_inside_a_node_and_pp_across():
    model = await FixtureInspector().inspect("deepseek-ai/DeepSeek-V3", "")
    request = PlanRequest(model_id="deepseek-ai/DeepSeek-V3")
    one = compile_serving_plan(model, request, [h100_cluster(1)],
                               require_fit=False)
    assert one["verdict"] == "no"
    two = compile_serving_plan(model, request, [h100_cluster(2)],
                               require_fit=False)
    assert two["deployable"] and two["verdict"] == "fits"
    assert two["template"] == "vllm-cluster"
    hw = two["hardware"]
    assert (hw["tensor_parallel"], hw["pipeline_parallel"], hw["nodes"]) \
        == (8, 2, 2)
    # Memory across every GPU of the cluster, and the cluster's price.
    assert two["memory"]["capacity_gb"] == pytest.approx(16 * 80 * 0.90)
    assert two["memory"]["pipeline_parallel"] == 2
    assert two["hourly_cost_usd"] == pytest.approx(2 * 31.92)
    assert hw["price_per_node_usd_per_hour"] == pytest.approx(31.92)
    params = two["parameters"]
    assert params["tensor_parallel"] == 8 and params["pipeline_parallel"] == 2
    # The per-node facts are the group's, never the plan's.
    for fact in ("node_rank", "nnodes", "mesh_ip", "head_mesh_ip"):
        assert fact not in params
    sglang = compile_serving_plan(
        model, PlanRequest(model_id="deepseek-ai/DeepSeek-V3",
                           engine_preference="sglang"),
        [h100_cluster(2)], require_fit=False)
    assert sglang["template"] == "sglang-cluster"
    templates, _ = load_templates(TEMPLATES_DIR)
    for plan in (two, sglang):
        coerce_parameters(templates[plan["template"]], plan["parameters"])


async def test_a_gguf_model_is_not_served_across_nodes():
    model = await FixtureInspector().inspect(
        "bartowski/Qwen_Qwen3-8B-GGUF", "")
    plan = compile_serving_plan(
        model, PlanRequest(model_id="bartowski/Qwen_Qwen3-8B-GGUF"),
        [h100_cluster(2)], require_fit=False)
    assert not plan["deployable"]
    assert any("llama.cpp serves one machine" in w for w in plan["warnings"])


async def test_a_model_too_big_for_the_cluster_gets_cluster_advice():
    """Review nit (Phase 118): a cluster is always planned as the machine
    it is (require_fit=False), and the refusal used to say "plan without
    instance_id / instance_type", which a cluster caller cannot do."""
    model = await FixtureInspector().inspect("deepseek-ai/DeepSeek-V3", "")
    a10s = HardwareOption(
        kind="existing", provider="lambda", instance_type="gpu_1x_a10",
        gpus=1, vram_per_gpu_gb=24.0, gpu_arch="ampere",
        price_usd_per_hour=0.75, capacity="available",
        instance_id="i-head", nodes=2)
    plan = compile_serving_plan(
        model, PlanRequest(model_id="deepseek-ai/DeepSeek-V3"), [a10s],
        require_fit=False)
    assert not plan["deployable"] and plan["verdict"] == "no"
    assert any("does not fit across the cluster's 2 nodes" in w
               for w in plan["warnings"]), plan["warnings"]
    assert not any("plan without instance_id" in w for w in plan["warnings"])


def test_heads_that_do_not_split_over_a_node_become_more_stages():
    assert cluster_parallelism(8, 2, 64, 8)[:2] == (8, 2)
    # 12 heads do not split over 8 GPUs; 4 does, so each node holds two
    # pipeline stages and every GPU is still used.
    tp, pp, basis = cluster_parallelism(8, 2, 12, 12)
    assert (tp, pp) == (4, 4) and tp * pp == 16
    assert "pipeline stages" in basis
    tp, pp, basis = cluster_parallelism(8, 3, None, None)
    assert (tp, pp) == (8, 3) and "could not be checked" in basis
    # Pipeline parallelism is counted in the memory, the KV is not copied.
    one = compute_memory_budget(weights_gb=10, model={}, target_context=1,
                                tensor_parallel=8, gpu_vram_gb=80)
    two = compute_memory_budget(weights_gb=10, model={}, target_context=1,
                                tensor_parallel=8, gpu_vram_gb=80,
                                pipeline_parallel=2)
    assert two["capacity_gb"] == pytest.approx(2 * one["capacity_gb"])
    assert two["overhead_gb"] == pytest.approx(2 * one["overhead_gb"])
    assert "pipeline_parallel" not in one


# == 8. the routes, end to end over mocks =====================================


class AppHarness:
    def __init__(self, app, asgi, client, model, checker):
        self.app, self.asgi, self.client = app, asgi, client
        self.model, self.checker = model, checker
        self.orch = app.state.orchestrator
        self.db = self.orch.db
        self.queue = app.state.queue
        self.dispatcher = app.state.dispatcher


@pytest.fixture
async def stack(tmp_path):
    from asgi_lifespan import LifespanManager
    settings = make_settings(
        tmp_path, guardrails=ROOMY, clusters=MULTI,
        tasks=TaskSettings(poll_seconds=0.02),
        telemetry=TelemetrySettings(sample_seconds=3600))
    model = MockModelClient()
    checker = MockImageChecker(digests={"vllm/vllm-openai:v0.36.0": DIGEST})
    app = create_app(
        settings, lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(),
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: MockSidecarClient(unpersisted=[]),
        model_client_factory=lambda conn: model,
        image_checker=checker,
        notification_sender=lambda title, body: None,
        custom_templates_dir=tmp_path / "custom-templates",
        research_keys_path=tmp_path / "research-keys.env",
        env_path=tmp_path / ".env",
        hf_inspect_fn=FixtureInspector().inspect)
    async with LifespanManager(app) as manager:
        client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://manifold.test")
        yield AppHarness(app, manager.app, client, model, checker)
        await client.aclose()


async def mesh_ready_cluster(h: AppHarness, *, launch=H100, node_count=2):
    """Launch a cluster through the real (mock) pipeline, wait for every
    node to be active and connected, then record the mesh as the mesh
    stage records a proven one (that stage is pinned in
    test_mesh_stage.py; the mock SSH connection never reads as ready)."""
    cluster = await h.orch.launch_cluster(**launch, node_count=node_count,
                                          mesh_mode="wireguard",
                                          created_by="owner")
    cid = cluster["id"]
    for _ in range(500):
        nodes = h.db.get_cluster(cid)["nodes"]
        conns = [h.orch.connections.get(n["lambda_instance_id"] or "")
                 for n in nodes]
        if all(n["launch_status"] == "active" for n in nodes) and all(
                c is not None and c.state == ConnectionState.CONNECTED
                for c in conns):
            break
        await asyncio.sleep(0.02)
    else:
        raise AssertionError(f"nodes never came up: {nodes}")
    for node in nodes:
        rank = node["node_index"]
        h.db.update_cluster_node(
            cid, node["instance_id"], mesh_ip=f"10.77.3.{rank + 1}",
            mesh_state="ready", nccl_interface="wg-manifold",
            status="active")
    h.db.update_cluster(cid, status="active", mesh_state="ready",
                        mesh_cidr=WG_CIDR)

    # The pre-start re-check runs against the nodes over SSH; it is pinned
    # with scriptable nodes in section 6. The mock SSH connection here
    # answers every command with "mock output", which never reads as a
    # firewall, so the re-check is answered "still holds".
    async def still_holds(cluster_id):
        return []
    h.orch.recheck_mesh = still_holds
    return h.db.get_cluster(cid)


async def wait_status(h, task_id, statuses, timeout=10.0):
    for _ in range(int(timeout / 0.02)):
        task = h.queue.get(task_id)
        if task["status"] in statuses:
            return task
        await asyncio.sleep(0.02)
    raise AssertionError(f"{task_id} stuck at {task['status']}")


async def wait_log(h, task_id, prefix, timeout=10.0) -> str:
    for _ in range(int(timeout / 0.02)):
        for row in h.queue.get_logs(task_id):
            if row["line"].startswith(prefix):
                return row["line"]
        await asyncio.sleep(0.02)
    raise AssertionError(
        f"no {prefix!r} in {[r['line'] for r in h.queue.get_logs(task_id)]}")


async def test_serve_on_a_cluster_reaches_the_head_through_the_gateway(
        stack):
    h = stack
    cluster = await mesh_ready_cluster(h)
    resp = await h.client.post(f"/clusters/{cluster['id']}/serve", json={
        "model_id": "deepseek-ai/DeepSeek-V3",
        "purpose": "a 671B model across two nodes"})
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert body["template"] == "vllm-cluster"
    assert body["served_model"] == "deepseek-ai/DeepSeek-V3"
    assert body["plan"]["hardware"]["pipeline_parallel"] == 2
    assert body["image"]["digest"] == DIGEST
    head_id, worker_id = (t["id"] for t in body["tasks"])
    head_iid = cluster["nodes"][0]["lambda_instance_id"]
    assert body["head"] == {"task_id": head_id, "instance_id": head_iid,
                            "port": 8080}

    head = await wait_status(h, head_id, ("running",))
    worker = await wait_status(h, worker_id, ("running",))
    assert head["instance_id"] == head_iid
    # Both ran with host networking, nothing published, the mesh env set.
    for task, rank in ((head, 0), (worker, 1)):
        cmd = await wait_log(h, task["id"], "[manifold] $ docker")
        assert "--network host" in cmd and "-p 127.0.0.1" not in cmd
        assert f"VLLM_HOST_IP=10.77.3.{rank + 1}" in cmd
        assert "NCCL_IB_DISABLE=1" in cmd
        assert f"vllm/vllm-openai@{DIGEST}" in cmd

    # The gateway serves the head (and only the head: workers are
    # portless), through the managed SSH forward to 127.0.0.1:8080.
    models = (await h.client.get("/v1/models")).json()
    assert [m["id"] for m in models["data"]] == ["deepseek-ai/DeepSeek-V3"]
    chat = await h.client.post("/v1/chat/completions", json={
        "model": "deepseek-ai/DeepSeek-V3",
        "messages": [{"role": "user", "content": "hello cluster"}]})
    assert chat.status_code == 200, chat.text
    assert chat.json()["choices"][0]["message"]["content"]
    sent = h.model.requests[-1]
    assert sent["payload"]["model"] == "deepseek-ai/DeepSeek-V3"
    row = (await h.client.get("/gateway/metrics")).json()["requests"][0]
    assert row["instance_id"] == head_iid
    for path, payload in (
            ("/v1/messages", {"model": "deepseek-ai/DeepSeek-V3",
                              "max_tokens": 16, "messages": [
                                  {"role": "user", "content": "hi"}]}),
            ("/v1/responses", {"model": "deepseek-ai/DeepSeek-V3",
                               "input": "hi"})):
        reply = await h.client.post(path, json=payload)
        assert reply.status_code == 200, (path, reply.text)

    # The capsules are linked, listed by group, and never replayed alone.
    caps = (await h.client.get("/run-capsules", params={
        "group_id": body["group_id"]})).json()
    assert caps["total"] == 2
    caps = caps["capsules"]
    assert {c["task_id"] for c in caps} == {head_id, worker_id}
    replay = await h.client.post(
        f"/run-capsules/{caps[0]['id']}/replay")
    assert replay.status_code == 409
    assert "never replayed on its own" in replay.json()["detail"]
    audits = [r["action"] for r in h.db.list_audit(limit=100)]
    assert "cluster_serve" in audits

    # Stopping the head stops the worker too.
    stop = await h.client.post(f"/tasks/{head_id}/cancel")
    assert stop.status_code == 200, stop.text
    await wait_status(h, worker_id, ("failed",))
    assert "cluster group" in h.queue.get(worker_id)["error"]


async def test_a_model_of_ones_own_is_looked_for_on_the_clusters_filesystem(stack):
    """Phase 626: it can only be read from the one that all the nodes have."""
    h = stack
    cluster = await mesh_ready_cluster(h, launch=A10)
    resp = await h.client.post(f"/clusters/{cluster['id']}/serve", json={
        "model_id": "/data/models/typo", "purpose": "a model of my own"})
    assert resp.status_code == 409, resp.text
    assert (f"Lambda's storage shows no models/typo on {cluster['filesystem']}."
            in resp.json()["detail"])
    assert not h.db.list_tasks()


async def test_a_queued_group_member_cannot_be_removed_alone(stack):
    """Review round six: Remove on one queued member (the Jobs page shows
    it for anything not running) used to delete its row, and the rest of
    the group started without it. It is refused, pointing at cancel, and
    the group still starts whole; once settled, members can be removed."""
    h = stack
    cluster = await mesh_ready_cluster(h)
    release = asyncio.Event()

    async def slow_recheck(cluster_id):
        await release.wait()
        return []
    h.orch.recheck_mesh = slow_recheck
    resp = await h.client.post(f"/clusters/{cluster['id']}/serve", json={
        "model_id": "deepseek-ai/DeepSeek-V3", "purpose": "p"})
    assert resp.status_code == 202, resp.text
    head_id, worker_id = (t["id"] for t in resp.json()["tasks"])
    for _ in range(250):            # both in their pre-start gate, queued
        if {head_id, worker_id} <= set(h.dispatcher._dispatching):
            break
        await asyncio.sleep(0.02)
    for task_id in (worker_id, head_id):
        assert h.queue.get(task_id)["status"] == "queued"
        refused = await h.client.delete(f"/tasks/{task_id}")
        assert refused.status_code == 409, refused.text
        detail = refused.json()["detail"]
        assert "runs only whole" in detail
        assert f"POST /tasks/{task_id}/cancel" in detail
    release.set()
    await wait_status(h, head_id, ("running",))
    await wait_status(h, worker_id, ("running",))
    stop = await h.client.post(f"/tasks/{head_id}/cancel")
    assert stop.status_code == 200, stop.text
    await wait_status(h, head_id, ("failed",))
    await wait_status(h, worker_id, ("failed",))
    removed = await h.client.delete(f"/tasks/{worker_id}")
    assert removed.status_code == 200, removed.text


async def test_serve_refuses_a_cluster_that_cannot_take_it(stack):
    h = stack
    cluster = await mesh_ready_cluster(h)
    cid = cluster["id"]
    h.db.update_cluster(cid, mesh_state="configuring", status="provisioning")
    resp = await h.client.post(f"/clusters/{cid}/serve", json={
        "model_id": "deepseek-ai/DeepSeek-V3", "purpose": "p"})
    assert resp.status_code == 409
    assert "mesh is configuring" in resp.json()["detail"]
    h.db.update_cluster(cid, mesh_state="ready", status="active")
    gguf = await h.client.post(f"/clusters/{cid}/serve", json={
        "model_id": "bartowski/Qwen_Qwen3-8B-GGUF", "purpose": "p"})
    assert gguf.status_code == 409
    assert "llama.cpp serves one machine" in gguf.json()["detail"]
    missing = await h.client.post("/clusters/nope/serve", json={
        "model_id": "m", "purpose": "p"})
    assert missing.status_code == 404
    assert h.queue.list() == []


async def test_an_untargeted_deploy_never_picks_a_cluster_node(stack):
    """Review finding (Phase 118, round two). /models/plan and
    /models/deploy with no instance named chose a connected node of an
    idle multi-node cluster (an existing box that fits ranks first), queued
    a single-machine server there, and the cluster's own /serve was then
    refused as busy. Nobody named the node: the planner did. Untargeted
    work stays off such a node, as it does in the dispatcher's pick."""
    h = stack
    cluster = await mesh_ready_cluster(h)
    nodes = {n["lambda_instance_id"] for n in cluster["nodes"]}
    plan = await h.client.post("/models/plan", json={
        "model_id": "Qwen/Qwen3-8B"})
    assert plan.status_code == 200, plan.text
    assert (plan.json()["hardware"] or {}).get("instance_id") not in nodes
    skipped = {row["instance_id"]: row["reason"]
               for row in plan.json()["skipped_instances"]}
    assert set(skipped) == nodes
    assert all(f"multi-node cluster {cluster['id']}" in reason
               for reason in skipped.values())
    deploy = await h.client.post("/models/deploy", json={
        "model_id": "Qwen/Qwen3-8B", "purpose": "a small model"})
    assert deploy.status_code == 409, deploy.text
    assert "no connected instance fits" in deploy.json()["detail"]
    assert h.queue.list() == []
    serve = await h.client.post(f"/clusters/{cluster['id']}/serve", json={
        "model_id": "deepseek-ai/DeepSeek-V3", "purpose": "a big model"})
    assert serve.status_code == 202, serve.text


async def test_a_deploy_aimed_at_a_cluster_node_still_runs_there(stack):
    """Asked for by name, it runs there: that rule is unchanged."""
    h = stack
    cluster = await mesh_ready_cluster(h)
    head = cluster["nodes"][0]["lambda_instance_id"]
    plan = await h.client.post("/models/plan", json={
        "model_id": "Qwen/Qwen3-8B", "instance_id": head})
    assert plan.json()["hardware"]["instance_id"] == head
    assert plan.json()["skipped_instances"] == []
    deploy = await h.client.post("/models/deploy", json={
        "model_id": "Qwen/Qwen3-8B", "purpose": "on the head, on purpose",
        "target_instance_id": head})
    assert deploy.status_code == 202, deploy.text
    assert deploy.json()["task"]["target_instance_id"] == head


@pytest.mark.parametrize("occupant", ["endpoint", "detached"])
async def test_serve_refuses_a_cluster_with_tracked_work_on_a_node(
        stack, occupant):
    """Review finding (Phase 118, round two). /serve planned the cluster
    as idle ("fits", every GPU's memory counted) beside a server someone
    registered on a node, or a detached run still going there. Both hold
    GPUs, so the cluster is not free; the group is refused, as it is for
    a task."""
    h = stack
    cluster = await mesh_ready_cluster(h)
    worker = cluster["nodes"][1]["lambda_instance_id"]
    if occupant == "endpoint":
        reg = await h.client.post(f"/instances/{worker}/endpoints", json={
            "port": 8090, "model_id": "hand-started"})
        assert reg.status_code == 201, reg.text
        expect = "registered endpoint 'hand-started' (port 8090)"
    else:
        h.db.create_detached(handle="d0123456789a", instance_id=worker,
                             command="python train.py", note="by hand",
                             created_by="owner", pid=4242)
        expect = "detached run d0123456789a"
    for route, body in (
            ("serve", {"model_id": "deepseek-ai/DeepSeek-V3",
                       "purpose": "a big model"}),
            ("jobs", {"template": "deepspeed-cluster", "parameters": {},
                      "purpose": "training"})):
        resp = await h.client.post(f"/clusters/{cluster['id']}/{route}",
                                   json=body)
        assert resp.status_code == 409, (route, resp.text)
        detail = resp.json()["detail"]
        assert "already has work on its nodes" in detail
        assert f"{expect} on {worker}" in detail
    assert h.queue.list() == []


async def test_serve_refuses_gpu_memory_a_node_shows_in_use(stack):
    """Review finding (Phase 118, round two). A fresh sample showed 70 of
    80 GiB held on a node's busiest GPU, by nothing Manifold tracks; /serve
    still said "fits" with every GPU's memory counted, and the ranks would
    have failed at load. A cluster plan sets no lower memory share, as a
    single box's does, so the cluster is refused."""
    h = stack
    cluster = await mesh_ready_cluster(h)
    worker = cluster["nodes"][1]["lambda_instance_id"]
    h.db.record_telemetry_sample(worker, gpu_name="NVIDIA H100 80GB HBM3",
                                 vram_used_mib=70000, vram_total_mib=81559,
                                 util_pct=95, gpu_count=8)
    resp = await h.client.post(f"/clusters/{cluster['id']}/serve", json={
        "model_id": "deepseek-ai/DeepSeek-V3", "purpose": "a big model"})
    assert resp.status_code == 409, resp.text
    detail = resp.json()["detail"]
    assert "GPU memory in use" in detail
    assert f"rank 1 ({worker}): 70000 of 81559 MiB" in detail
    assert h.queue.list() == []
    # An idle sample (a later one, once the memory was freed) is no reason
    # to refuse.
    from datetime import datetime, timedelta, timezone
    later = (datetime.now(timezone.utc) + timedelta(seconds=2)).isoformat(
        timespec="seconds")
    h.db.record_telemetry_sample(worker, gpu_name="NVIDIA H100 80GB HBM3",
                                 vram_used_mib=3, vram_total_mib=81559,
                                 util_pct=0, gpu_count=8, at=later)
    resp = await h.client.post(f"/clusters/{cluster['id']}/serve", json={
        "model_id": "deepseek-ai/DeepSeek-V3", "purpose": "a big model"})
    assert resp.status_code == 202, resp.text


async def test_serve_refuses_when_a_nodes_gpu_count_is_unknown(
        stack, monkeypatch):
    """Review nit (Phase 118, round two). With no telemetry from the head
    and no catalog, the plan guessed one GPU per node (TP 1 x PP 2) on two
    8-GPU nodes. TP x PP must be every GPU: unknown is refused, not
    guessed."""
    h = stack
    cluster = await mesh_ready_cluster(h)

    async def unreadable():
        raise RuntimeError("catalog unavailable")
    monkeypatch.setattr(h.orch.providers.get_provider("lambda"),
                        "list_instance_types", unreadable)
    resp = await h.client.post(f"/clusters/{cluster['id']}/serve", json={
        "model_id": "deepseek-ai/DeepSeek-V3", "purpose": "a big model"})
    assert resp.status_code == 409, resp.text
    detail = resp.json()["detail"]
    assert "how many GPUs each node" in detail
    assert "catalog unavailable" in detail
    assert h.queue.list() == []


async def test_a_ray_cluster_group_shares_one_token_kept_out_of_records(
        stack):
    h = stack
    cluster = await mesh_ready_cluster(h, launch=A10)
    resp = await h.client.post(f"/clusters/{cluster['id']}/jobs", json={
        "template": "ray-cluster", "parameters": {"include_dashboard": False},
        "purpose": "a Ray cluster"})
    assert resp.status_code == 202, resp.text
    ids = [t["id"] for t in resp.json()["tasks"]]
    for task_id in ids:
        await wait_status(h, task_id, ("running",))
    tokens = []
    for task_id, node in zip(ids, cluster["nodes"]):
        conn = h.orch.connections[node["lambda_instance_id"]]
        files = conn.ssh_connection().sftp_files
        data = files.get(f"/tmp/manifold-secret-{task_id}.env")
        assert data is not None and data.startswith(b"RAY_AUTH_TOKEN=")
        tokens.append(data.split(b"=", 1)[1].strip().decode())
    assert tokens[0] == tokens[1] and len(tokens[0]) == 64
    token = tokens[0]
    # Nowhere else: not the task rows, the capsules, the logs, the audit
    # log, the database file, or any reply.
    for task_id in ids:
        assert token not in json.dumps(h.queue.get(task_id))
        assert token not in json.dumps(h.db.get_run_capsule_for_task(task_id))
        assert token not in json.dumps(h.queue.get_logs(task_id))
    assert token not in json.dumps(h.db.list_audit(limit=500))
    # The main file AND its -wal/-shm: the database runs in WAL mode, so a
    # recent write sits in the -wal file, not the main one (review nit).
    db_path = Path(h.db.open_path())
    db_files = list(db_path.parent.glob(db_path.name + "*"))
    assert db_path in db_files
    for f in db_files:
        assert token.encode() not in f.read_bytes(), f
    assert token not in resp.text
    assert h.dispatcher._group_tokens == {}


async def test_jobs_route_fills_the_facts_and_refuses_the_callers(stack):
    h = stack
    cluster = await mesh_ready_cluster(h, launch=A10)
    cid = cluster["id"]
    bad = await h.client.post(f"/clusters/{cid}/jobs", json={
        "template": "deepspeed-cluster",
        "parameters": {"master_addr": "8.8.8.8"}})
    assert bad.status_code == 422
    assert "filled in by Manifold" in bad.json()["detail"]
    plain = await h.client.post(f"/clusters/{cid}/jobs", json={
        "template": "gpu-smoke", "parameters": {}})
    assert plain.status_code == 422
    assert "network: mesh" in plain.json()["detail"]
    ok = await h.client.post(f"/clusters/{cid}/jobs", json={
        "template": "deepspeed-cluster",
        "parameters": {"nproc_per_node": 1}})
    assert ok.status_code == 202, ok.text
    tasks = ok.json()["tasks"]
    assert [t["parameters"]["master_addr"] for t in tasks] == [
        "10.77.3.1", "10.77.3.1"]
    assert [t["parameters"]["node_rank"] for t in tasks] == [0, 1]
    # POST /tasks will not run the same template across nodes on its own.
    alone = await h.client.post("/tasks", json={
        "template": "deepspeed-cluster",
        "parameters": {"nnodes": 2, "master_addr": "10.77.3.1"}})
    assert alone.status_code == 422
    assert "cluster group" in alone.json()["detail"]


async def test_mesh_templates_are_an_admins_to_save(stack):
    """In open mode the one user is the admin, so the save goes through;
    the operator refusal is pinned at the loader (section 1) and over HTTP
    with real roles below."""
    resp = await stack.client.post("/templates/custom", json={
        "yaml": MESH_YAML})
    assert resp.status_code == 201, resp.text
    assert resp.json()["template"]["network"] == "mesh"


# == 9. roles and the MCP tools ===============================================

OWNER = "owner-token-for-tests"


@pytest.fixture
def auth_app(tmp_path):
    return create_app(
        make_settings(tmp_path, api_token=OWNER, guardrails=ROOMY,
                      clusters=MULTI),
        lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(),
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: MockSidecarClient(unpersisted=[]),
        image_checker=MockImageChecker(),
        hf_inspect_fn=FixtureInspector().inspect,
        custom_templates_dir=tmp_path / "custom-templates",
        env_path=tmp_path / ".env",
        research_keys_path=tmp_path / "research-keys.env")


def _client_for(owner, name, role):
    resp = owner.post("/principals", json={"name": name, "role": role})
    assert resp.status_code == 201, resp.text
    c = TestClient(owner.app)
    c.headers.update({"Authorization": f"Bearer {resp.json()['token']}"})
    return c


def test_the_cluster_routes_are_operator_routes(auth_app):
    from app.auth import ROUTE_ROLES
    assert ROUTE_ROLES[("POST", "/clusters/{cluster_id}/serve")] == \
        "operator"
    assert ROUTE_ROLES[("POST", "/clusters/{cluster_id}/jobs")] == \
        "operator"
    assert ROUTE_ROLES[("GET", "/run-capsules")] == "viewer"
    with TestClient(auth_app,
                    headers={"Authorization": f"Bearer {OWNER}"}) as owner:
        viewer = _client_for(owner, "watcher", "viewer")
        operator = _client_for(owner, "worker", "operator")
        serve = {"model_id": "m", "purpose": "p"}
        job = {"template": "ray-cluster", "parameters": {}}
        assert viewer.post("/clusters/c1/serve", json=serve).status_code \
            == 403
        assert viewer.post("/clusters/c1/jobs", json=job).status_code == 403
        # An operator gets past the role check to the cluster's own answer.
        assert operator.post("/clusters/c1/serve",
                             json=serve).status_code == 404
        assert operator.post("/clusters/c1/jobs", json=job).status_code \
            == 404
        assert viewer.get("/run-capsules",
                          params={"group_id": "g"}).status_code == 200
        # Saving a mesh template takes the admin role; the owner has it.
        refused = operator.post("/templates/custom", json={"yaml": MESH_YAML})
        assert refused.status_code == 422
        assert "network: mesh" in refused.json()["detail"]
        assert owner.post("/templates/custom",
                          json={"yaml": MESH_YAML}).status_code == 201


@pytest.fixture
async def mcp_wired(stack):
    old = mcp_server._client
    mcp_server._client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=stack.asgi),
        base_url="http://manifold.test")
    yield stack
    await mcp_server._client.aclose()
    mcp_server._client = old


async def test_the_mcp_tools_call_the_cluster_routes(mcp_wired):
    h = mcp_wired
    cluster = await mesh_ready_cluster(h)
    served = await mcp_server.serve_on_cluster(
        cluster["id"], "deepseek-ai/DeepSeek-V3", "agents need a big model",
        engine_preference="vllm", note="test")
    assert served.get("error") is None, served
    assert served["served_model"] == "deepseek-ai/DeepSeek-V3"
    assert len(served["tasks"]) == 2
    # The group's capsules, by group (review nit, round two: the tool had
    # no group filter).
    caps = await mcp_server.list_run_capsules(group_id=served["group_id"])
    assert {c["task_id"] for c in caps["capsules"]} == {
        t["id"] for t in served["tasks"]}
    other_group = await mcp_server.list_run_capsules(group_id="grp_none")
    assert other_group["capsules"] == []
    busy = await mcp_server.run_on_cluster(cluster["id"], "ray-cluster")
    assert "one distributed workload at a time" in busy["error"]
    other = await mcp_server.run_on_cluster("nope", "ray-cluster")
    assert "not found" in other["error"]
    tools = await mcp_server.mcp.list_tools()
    names = {t.name for t in tools}
    assert {"serve_on_cluster", "run_on_cluster"} <= names
