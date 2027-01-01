"""Phase 114: serving, multi-cloud and endpoint-registry foundations.

Every item here is a bug that was reachable before the phase:
- a `port` parameter the template ignored (vLLM listened on 9000, docker
  published 8080) and one server per instance no matter the port;
- ray-cluster judged a BATCH job, so a Ray head pinned its box forever;
- serve templates refused outright on a scratch-only instance;
- no way to hand HF_TOKEN to a gated-model download;
- registered (hand-started) endpoints invisible to chat, brains, the idle
  sweep and the subagent registry;
- a model-reading chat tool that followed symlinks out of its roots.

Everything runs against mocks; nothing here spends money.
"""

import asyncio
import os
import shlex
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import serving
from app import subagent_engine as subagent_module
from app.dispatcher import (
    ParameterError, coerce_parameters, render_docker_command,
    secret_env_path, secret_env_payload, storage_plan, wrap_remote_command,
)
from app.sidecar_client import MockSidecarClient
from app.templates import (
    TemplateError, load_templates, parse_template, resolve_ports,
)
from tests.conftest import make_settings, wait_for_launch_status
from tests.test_auto_manage import _fast
from tests.test_parallel_dispatch import launch_connected_on, wait_task

BUNDLED = Path(__file__).resolve().parents[2] / "templates"

# A value that can only have come from Settings.hf_token. Found anywhere it
# should not be, the test names where.
SENTINEL = "hf_PHASE114sentinelVALUEdoNotLeak0123456789"


@pytest.fixture(scope="module")
def templates():
    loaded, errors = load_templates(BUNDLED)
    assert not errors, errors
    return loaded


def _tmpl(extra: str, *, params: str = "", name: str = "t114") -> object:
    return parse_template(f"""
name: {name}
description: d
image: img:1
command: run
{params}
{extra}
""")


PORT_PARAM = """parameters:
  - {name: port, type: integer, description: p, default: 8000}
  - {name: model_id, type: string, description: m, default: "m"}"""


def ssh_of(client, instance_id):
    """The MockSSHConnection behind an instance's managed connection."""
    conn = client.app.state.orchestrator.connections.get(instance_id)
    return conn.ssh_connection()


def scratch_instance(client, timeout=5.0) -> str:
    """Launch a box with NO persistent filesystem and wait for SSH."""
    resp = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": ""})
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "active", launch
    iid = launch["lambda_instance_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if ssh_of(client, iid) is not None:
            return iid
        time.sleep(0.02)
    raise AssertionError("scratch instance never connected")


def app_client(tmp_path, **overrides):
    """The real app over mocks, every loop fast, two instance slots, and
    every writable path (custom templates, research keys, .env) inside
    tmp_path - never the developer's data dir. One MockModelClient serves
    every instance, exposed as client.model, so a test can see which PORT
    a chat reached."""
    from app.config import Guardrails
    from app.image_checker import MockImageChecker
    from app.lambda_api import MockLambdaClient
    from app.main import create_app
    from app.model_client import MockModelClient
    from app.storage import MockStorage
    from tests.conftest import mock_connect_fn

    settings = _fast(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=2, max_hourly_spend_usd=10.0), **overrides)
    model = MockModelClient()
    app = create_app(
        settings,
        lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(),
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: MockSidecarClient(unpersisted=[]),
        model_client_factory=lambda conn: model,
        image_checker=MockImageChecker(),
        notification_sender=lambda title, body: None,
        custom_templates_dir=tmp_path / "custom-templates",
        research_keys_path=tmp_path / "research-keys.env",
        env_path=tmp_path / ".env",
    )
    client = TestClient(app)
    client.model = model
    return client


def log_text(client, task_id) -> str:
    body = client.get(f"/tasks/{task_id}/logs").json()
    return "\n".join(r["line"] for r in body["lines"])


# =============================================================================
# 2. Dynamic ports
# =============================================================================


def test_port_placeholder_must_name_a_declared_integer_parameter():
    ok = _tmpl('ports:\n  - {host: "{{port}}", container: "{{port}}"}',
               params=PORT_PARAM)
    assert ok.ports[0].host == "{{port}}"
    with pytest.raises(TemplateError, match="type integer"):
        _tmpl('ports:\n  - {host: "{{model_id}}", container: 8000}',
              params=PORT_PARAM)
    with pytest.raises(TemplateError, match="type integer"):
        _tmpl('ports:\n  - {host: "{{nope}}", container: 8000}',
              params=PORT_PARAM)
    with pytest.raises(TemplateError, match="placeholder"):
        _tmpl('ports:\n  - {host: "80{{port}}", container: 8000}',
              params=PORT_PARAM)
    with pytest.raises(TemplateError, match="outside"):
        _tmpl("ports:\n  - {host: 70000, container: 8000}")
    with pytest.raises(TemplateError, match="not a number"):
        _tmpl("ports:\n  - {host: true, container: 8000}")


def test_resolved_ports_are_integers_in_1024_to_65535():
    t = _tmpl('ports:\n  - {host: "{{port}}", container: "{{port}}"}',
              params=PORT_PARAM)
    assert resolve_ports(t, {"port": 9001}) == [(9001, 9001)]
    for bad in (80, 1023, 65536, 0, -1):
        with pytest.raises(ValueError, match="outside the allowed port range"):
            resolve_ports(t, {"port": bad})
    for bad in ("9001", 9001.0, True, None):
        with pytest.raises(ValueError, match="must be an integer port"):
            resolve_ports(t, {"port": bad})
    # A static template port below the floor LOADS (pre-114 custom
    # templates stay listed) but can never be dispatched.
    low = _tmpl("ports:\n  - {host: 80, container: 80}")
    with pytest.raises(ValueError, match="outside the allowed port range"):
        resolve_ports(low, {})


def test_enqueue_refuses_a_privileged_or_out_of_range_port(client):
    for bad in (80, 70000):
        resp = client.post("/tasks", json={
            "template": "vllm-serve",
            "parameters": {"model_id": "m", "port": bad}})
        assert resp.status_code in (400, 422), resp.text
        assert "port" in resp.text
    with pytest.raises(ParameterError, match="port"):
        coerce_parameters(_tmpl(
            'ports:\n  - {host: "{{port}}", container: "{{port}}"}',
            params=PORT_PARAM), {"port": 443})


def test_published_port_is_always_loopback_and_follows_the_parameter(
        templates):
    for name in ("vllm-serve", "sglang-serve", "vllm-cluster"):
        t = templates[name]
        params = coerce_parameters(t, {"model_id": "m", "port": 9123})
        tokens = shlex.split(render_docker_command(
            t, params, filesystem="manifold-data", task_id="x"))
        published = [tokens[i + 1] for i, tok in enumerate(tokens)
                     if tok == "-p"]
        # The ONLY publish is on the instance's loopback. (The server may
        # bind 0.0.0.0 INSIDE its container - that is what lets docker's
        # loopback publish reach it; nothing outside the box can.)
        assert published == ["127.0.0.1:9123:9123"], name
        assert "--network" not in tokens, name


def test_two_servers_coexist_on_one_instance_on_distinct_ports(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        a = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/a", "port": 8100}}).json()["task"]
        b = client.post("/tasks", json={
            "template": "sglang-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/b", "port": 8200}}).json()["task"]
        assert wait_task(client, a["id"], ("running",))["instance_id"] == iid
        assert wait_task(client, b["id"], ("running",))["instance_id"] == iid

        model = client.get(f"/instances/{iid}/model").json()
        assert {(e["model_id"], e["port"]) for e in model["endpoints"]} == {
            ("org/a", 8100), ("org/b", 8200)}
        by_port = client.get(f"/instances/{iid}/model",
                             params={"port": 8200}).json()
        assert by_port["model_id"] == "org/b" and by_port["port"] == 8200
        by_model = client.get(f"/instances/{iid}/model",
                              params={"model_id": "org/a"}).json()
        assert by_model["port"] == 8100


def test_a_targeted_server_on_a_taken_port_is_refused_at_enqueue(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        first = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/a", "port": 8100}}).json()["task"]
        wait_task(client, first["id"], ("running",))
        resp = client.post("/tasks", json={
            "template": "sglang-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/b", "port": 8100}})
        assert resp.status_code == 409, resp.text
        assert "port 8100" in resp.json()["detail"]
        assert first["id"] in resp.json()["detail"]


def test_an_untargeted_server_on_a_taken_port_waits_instead_of_colliding(
        tmp_path):
    """Untargeted, the dispatcher may not put it where the port is taken:
    it stays queued (one box, port busy) rather than dying at docker bind."""
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        first = client.post("/tasks", json={
            "template": "vllm-serve",
            "parameters": {"model_id": "org/a", "port": 8100}}).json()["task"]
        wait_task(client, first["id"], ("running",))
        second = client.post("/tasks", json={
            "template": "sglang-serve",
            "parameters": {"model_id": "org/b", "port": 8100}}).json()["task"]
        time.sleep(0.4)     # many dispatch polls at 0.02s
        assert client.get(f"/tasks/{second['id']}").json()[
            "status"] == "queued"
        # A different port on the same box is fine.
        third = client.post("/tasks", json={
            "template": "sglang-serve",
            "parameters": {"model_id": "org/c", "port": 8300}}).json()["task"]
        assert wait_task(client, third["id"], ("running",))[
            "instance_id"] == iid


def test_a_registered_endpoint_holds_its_port_against_template_servers(
        tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        reg = client.post(f"/instances/{iid}/endpoints", json={
            "port": 11434, "model_id": "hand/started"})
        assert reg.status_code == 201, reg.text
        resp = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/a", "port": 11434}})
        assert resp.status_code == 409, resp.text
        assert "registered endpoint 'hand/started'" in resp.json()["detail"]


def test_registering_a_port_a_template_server_holds_is_refused(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/a", "port": 8100}}).json()["task"]
        wait_task(client, task["id"], ("running",))
        resp = client.post(f"/instances/{iid}/endpoints", json={
            "port": 8100, "model_id": "dup"})
        assert resp.status_code == 409, resp.text
        assert task["id"] in resp.json()["detail"]


def _picked(h) -> dict[str, str]:
    return {task["id"]: iid
            for task, iid, _ in h.dispatcher._pick_dispatchable()}


def test_batch_jobs_are_still_one_at_a_time_per_instance(tmp_path, db):
    """Servers coexist by port; the batch cap is unchanged, and a server
    still runs beside a batch job (the serve+synthesize pipeline)."""
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-1")
    h.pin_task("i-1", "gpu-smoke")
    second_batch = h.queue.enqueue(template="gpu-smoke", parameters={})
    server = h.queue.enqueue(template="vllm-serve",
                             parameters={"model_id": "m", "port": 8100})
    picked = _picked(h)
    assert second_batch not in picked
    assert picked.get(server) == "i-1"


def test_the_pick_keys_servers_on_their_ports(tmp_path, db):
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-1")
    running = h.queue.enqueue(template="vllm-serve",
                              parameters={"model_id": "a", "port": 8100})
    h.queue.mark_running(running, "i-1")
    same = h.queue.enqueue(template="sglang-serve",
                           parameters={"model_id": "b", "port": 8100})
    other = h.queue.enqueue(template="sglang-serve",
                            parameters={"model_id": "c", "port": 8200})
    picked = _picked(h)
    assert same not in picked
    assert picked.get(other) == "i-1"


def test_two_queued_servers_on_one_port_are_not_both_picked(tmp_path, db):
    """Within ONE pass too: the first pick takes the port."""
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-1")
    a = h.queue.enqueue(template="vllm-serve",
                        parameters={"model_id": "a", "port": 8100})
    b = h.queue.enqueue(template="sglang-serve",
                        parameters={"model_id": "b", "port": 8100})
    picked = _picked(h)
    assert (a in picked) != (b in picked)


def test_a_portless_server_is_one_per_instance(tmp_path, db):
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-1")
    head = h.queue.enqueue(template="ray-cluster", parameters={})
    h.queue.mark_running(head, "i-1")
    second = h.queue.enqueue(template="ray-cluster", parameters={})
    model = h.queue.enqueue(template="vllm-serve",
                            parameters={"model_id": "m", "port": 8100})
    picked = _picked(h)
    assert second not in picked
    assert picked.get(model) == "i-1"


def test_a_registered_port_is_skipped_by_the_pick(tmp_path, db):
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-1")
    db.register_endpoint(instance_id="i-1", port=8100, model_id="hand",
                         note="", created_by=None)
    blocked = h.queue.enqueue(template="vllm-serve",
                              parameters={"model_id": "m", "port": 8100})
    assert blocked not in _picked(h)


def test_server_slots_key_on_port_and_portless_servers_take_one_slot(
        templates, tmp_path, db):
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    d = h.dispatcher
    assert d._server_slots({"template": "vllm-serve",
                            "parameters": {"model_id": "m",
                                           "port": 8100}}) == {"port:8100"}
    # The declared default fills a port the caller left out.
    assert d._server_slots({"template": "vllm-serve",
                            "parameters": {"model_id": "m"}}) == {"port:8080"}
    # Ray publishes nothing: one portless server per instance.
    assert d._server_slots({"template": "ray-cluster",
                            "parameters": {}}) == {"portless"}
    # Unresolvable -> no slot claimed (dispatch then fails it with reason).
    assert d._server_slots({"template": "vllm-serve",
                            "parameters": {"port": 80}}) == set()


# =============================================================================
# 3. Explicit role
# =============================================================================


def test_role_defaults_from_ports_and_is_declared_on_the_servers(templates):
    assert _tmpl("").role == "batch"
    assert _tmpl('ports:\n  - {host: "{{port}}", container: "{{port}}"}',
                 params=PORT_PARAM).role == "server"
    assert _tmpl("role: server").is_server
    with pytest.raises(TemplateError, match="role"):
        _tmpl("role: daemon")
    for name in ("ray-cluster", "vllm-serve", "sglang-serve", "vllm-cluster"):
        assert templates[name].role == "server", name
    for name in ("gpu-smoke", "whisper-batch", "deepspeed-cluster",
                 "axolotl-finetune"):
        assert templates[name].role == "batch", name


async def test_a_silent_ray_head_is_idle_not_a_pinning_batch_job(tmp_path,
                                                                 db):
    """THE ray bug: as a 'batch' job a Ray head (which never exits) pinned
    its instance against the idle sweep forever."""
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-ray")
    h.pin_task("i-ray", "ray-cluster")
    await h.dispatcher._check_idle()
    assert [i for i, _ in h.terminated] == ["i-ray"]


async def test_the_ceiling_fires_through_a_ray_head(tmp_path, db):
    """...and deferred the max-lifetime ceiling forever too."""
    from tests.test_ceiling import CEILING, Harness
    h = Harness(tmp_path, db)
    h.add("i-ray", launched_seconds_ago=CEILING + 60, max_lifetime=CEILING)
    h.pin("i-ray", "ray-cluster")
    await h.dispatcher._check_idle()
    assert [i for i, _ in h.calls] == ["i-ray"]


def test_a_server_can_never_be_a_dependency_parent(client):
    """role (not ports) is what the depends_on check asks, so a Ray head is
    refused as a parent just like vllm-serve."""
    parent = client.post("/tasks", json={
        "template": "ray-cluster", "parameters": {}}).json()["task"]
    resp = client.post("/tasks", json={
        "template": "gpu-smoke", "parameters": {},
        "depends_on": [parent["id"]]})
    assert resp.status_code in (400, 409, 422), resp.text


# =============================================================================
# 4. Scratch-instance serving
# =============================================================================


def test_scratch_behaviors_are_validated_at_load():
    with pytest.raises(TemplateError, match="only for cache mounts"):
        _tmpl('volumes:\n  - {host: "{persistent}/models", '
              'container: /m, fallback_ephemeral: true}')
    with pytest.raises(TemplateError, match="requires read_only"):
        _tmpl('volumes:\n  - {host: "{persistent}/outputs", '
              'container: /o, optional_persistent: true}')
    with pytest.raises(TemplateError, match="cannot be both"):
        _tmpl('volumes:\n  - {host: "{persistent}/cache/x", container: /c, '
              'read_only: true, fallback_ephemeral: true, '
              'optional_persistent: true}')
    with pytest.raises(TemplateError, match="not a {persistent} mount"):
        _tmpl('volumes:\n  - {host: /workspace/ephemeral/x, container: /c, '
              'fallback_ephemeral: true}')


def test_storage_plan(templates):
    vllm = templates["vllm-serve"]
    assert storage_plan(vllm, "manifold-data") == ("persistent", None)
    assert storage_plan(vllm, None) == ("ephemeral_cache", None)
    assert storage_plan(_tmpl(""), None) == ("scratch", None)
    assert storage_plan(_tmpl(
        "volumes:\n  - {host: /workspace/ephemeral/x, container: /x}"),
        None) == ("scratch", None)
    mode, refusal = storage_plan(templates["axolotl-finetune"], None)
    assert mode == "scratch" and "launched without a filesystem" in refusal


def test_scratch_render_falls_back_and_omits(templates):
    vllm = templates["vllm-serve"]
    params = coerce_parameters(vllm, {"model_id": "m"})
    cmd = render_docker_command(vllm, params, filesystem=None, task_id="s")
    assert ("-v /workspace/ephemeral/cache/huggingface:"
            "/root/.cache/huggingface") in cmd
    assert "/data/models" not in cmd and "/data/outputs" not in cmd
    assert "/lambda/nfs" not in cmd
    # A mount with no scratch behavior is a caller bug, never a guess.
    with pytest.raises(ValueError, match="needs a persistent filesystem"):
        render_docker_command(templates["axolotl-finetune"], coerce_parameters(
            templates["axolotl-finetune"], {"config_path": "x.yaml"}),
            filesystem=None, task_id="s")


def test_the_mount_guard_still_runs_whenever_a_filesystem_is_attached(
        templates):
    """The hard constraint: scratch serving must not weaken the guard on a
    box that HAS a filesystem."""
    from app import volumes
    vllm = templates["vllm-serve"]
    params = coerce_parameters(vllm, {"model_id": "m"})
    docker = render_docker_command(vllm, params, filesystem="manifold-data",
                                   task_id="g")
    wrapped = wrap_remote_command(
        docker, "/lambda/nfs/manifold-data/task-logs/g.log",
        ensure_dirs=["/lambda/nfs/manifold-data/task-logs"],
        require_mount="manifold-data")
    assert wrapped.startswith(volumes.mount_guard("manifold-data") + ";")
    assert "mountpoint -q" in volumes.mount_guard("manifold-data")


def test_vllm_serves_on_a_scratch_only_instance_and_says_so(tmp_path):
    with app_client(tmp_path) as client:
        iid = scratch_instance(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "Qwen/Qwen3-0.6B"}}).json()["task"]
        running = wait_task(client, task["id"], ("running", "failed"))
        assert running["status"] == "running", running
        assert running["storage_mode"] == "ephemeral_cache"
        logs = log_text(client, task["id"])
        assert "storage_mode=ephemeral_cache" in logs
        assert "die with the instance" in logs
        # No mount guard: there is no mount to prove. Log on scratch.
        cmds = " ".join(ssh_of(client, iid).commands)
        docker_line = next(c for c in ssh_of(client, iid).commands
                           if "manifold-task-" in c)
        assert "mountpoint -q" not in docker_line
        assert "/workspace/ephemeral/task-logs/" in docker_line
        assert "/lambda/nfs" not in cmds


def test_a_persistent_template_is_still_refused_on_scratch(tmp_path):
    with app_client(tmp_path) as client:
        iid = scratch_instance(client)
        job = {"template": "whisper-batch", "parameters": {}}
        named = client.post("/tasks", json={**job, "target_instance_id": iid})
        assert (named.status_code == 409
                and "launched without a filesystem" in named.json()["detail"])
        task = client.post("/tasks", json=job).json()["task"]
        failed = wait_task(client, task["id"], ("failed", "succeeded"))
        assert failed["status"] == "failed"
        assert "launched without a filesystem" in failed["error"]


def test_with_a_filesystem_the_task_is_persistent_and_guarded(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "m"}}).json()["task"]
        running = wait_task(client, task["id"], ("running",))
        assert running["storage_mode"] == "persistent"
        docker_line = next(c for c in ssh_of(client, iid).commands
                           if "manifold-task-" in c)
        assert "mountpoint -q" in docker_line
        assert "/lambda/nfs/manifold-data/cache/huggingface" in docker_line


# =============================================================================
# 5. Secret-safe HF_TOKEN
# =============================================================================


def test_secret_env_is_an_allowlist_of_one():
    assert _tmpl("secret_env: [HF_TOKEN]").secret_env == ("HF_TOKEN",)
    for key in ("OPENAI_API_KEY", "LAMBDA_API_KEY", "MANIFOLD_API_TOKEN"):
        with pytest.raises(TemplateError, match="not allowed"):
            _tmpl(f"secret_env: [{key}]")
    with pytest.raises(TemplateError, match="may not be set in env"):
        _tmpl("env: {HF_TOKEN: hf_plaintext}")
    with pytest.raises(TemplateError, match="list of names"):
        _tmpl("secret_env: HF_TOKEN")


def test_secret_payload_names_keys_never_values(templates, tmp_path):
    vllm = templates["vllm-serve"]
    payload, note = secret_env_payload(
        vllm, make_settings(tmp_path, hf_token=SENTINEL))
    assert payload == f"HF_TOKEN={SENTINEL}\n".encode()
    assert SENTINEL not in note and "HF_TOKEN" in note
    payload, note = secret_env_payload(vllm, make_settings(tmp_path))
    assert payload is None
    assert "not configured" in note
    for forged in (SENTINEL + "\nLD_PRELOAD=/x", SENTINEL + " x",
                   SENTINEL + "\x00"):
        with pytest.raises(ValueError) as exc:
            secret_env_payload(vllm, make_settings(tmp_path,
                                                   hf_token=forged))
        assert SENTINEL not in str(exc.value)
    assert secret_env_payload(templates["gpu-smoke"], make_settings(
        tmp_path, hf_token=SENTINEL)) == (None, "")


def _every_text_in_the_database(db_path: str) -> str:
    import sqlite3
    con = sqlite3.connect(db_path)
    try:
        return "\n".join(con.iterdump())
    finally:
        con.close()


def test_hf_token_reaches_the_container_and_nothing_else(tmp_path):
    """THE security regression. The value may exist in exactly one place
    outside the backend: a 0600 file in the instance's /tmp, for the
    seconds between upload and `docker run` reading it."""
    with app_client(tmp_path, hf_token=SENTINEL) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "meta-llama/Llama-3.1-8B-Instruct",
                           "port": 8100}}).json()["task"]
        wait_task(client, task["id"], ("running",))
        ssh = ssh_of(client, iid)
        path = secret_env_path(task["id"])

        # Delivered: exactly the token, owner-only, at the path docker reads.
        assert ssh.sftp_files[path] == f"HF_TOKEN={SENTINEL}\n".encode()
        assert ssh.sftp_modes[path] == 0o600
        docker_line = next(c for c in ssh.commands if "manifold-task-" in c)
        assert f"--env-file {path}" in docker_line
        # ...and its cleanup is in the remote command itself (inside the
        # nohup'd `bash -c` runner, so unquote one level to read it).
        tokens = shlex.split(docker_line)
        runner = tokens[tokens.index("bash") + 2]
        assert runner.startswith(f"trap 'rm -f {path}' EXIT;")
        assert "docker inspect manifold-task-" in runner

        # Nowhere else. Every SSH command, the task's API record, its logs,
        # its run capsule, the rendered template, the audit log, and every
        # byte of SQLite.
        assert not any(SENTINEL in c for c in ssh.commands)
        body = client.get(f"/tasks/{task['id']}").text
        assert SENTINEL not in body
        logs = log_text(client, task["id"])
        assert SENTINEL not in client.get(f"/tasks/{task['id']}/logs").text
        assert "injected HF_TOKEN via a private env-file" in logs
        rendered = client.post("/templates/vllm-serve/render",
                               json={"model_id": "m"})
        assert rendered.status_code == 200, rendered.text
        assert "HF_TOKEN" in rendered.text     # the name, declared
        assert SENTINEL not in rendered.text
        assert SENTINEL not in client.get("/audit").text
        assert SENTINEL not in client.get("/templates").text
        db_text = _every_text_in_the_database(
            client.app.state.settings.db_path)
        assert SENTINEL not in db_text
        assert "HF_TOKEN" in db_text   # the NAME is fine (capsule spec)


def test_a_finished_job_leaves_no_secret_file_behind(tmp_path):
    """A batch template that declares secret_env: the backend's finally
    removes the file once the run settles."""
    with app_client(tmp_path, hf_token=SENTINEL) as client:
        resp = client.post("/templates/custom", json={"yaml": """
name: gated-download
description: download a gated model
image: python:3.12-slim
command: python3 -c 'print(1)'
secret_env: [HF_TOKEN]
"""})
        assert resp.status_code == 201, resp.text
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "gated-download", "target_instance_id": iid,
            "parameters": {}}).json()["task"]
        done = wait_task(client, task["id"], ("succeeded", "failed"))
        assert done["status"] == "succeeded", done
        ssh = ssh_of(client, iid)
        path = secret_env_path(task["id"])
        assert path not in ssh.sftp_files
        assert f"rm -f {path}" in ssh.commands
        assert SENTINEL not in _every_text_in_the_database(
            client.app.state.settings.db_path)
        assert SENTINEL not in (tmp_path / "custom-templates"
                                / "gated-download.yaml").read_text()


def test_a_shutdown_during_secret_delivery_removes_the_file(tmp_path,
                                                            monkeypatch):
    """Phase 117 review, round four. The backend shuts down (uvicorn
    --reload on a save, the desktop app quitting) while the secret
    env-file is being DELIVERED: the exclusive create and the write are
    done, the last SFTP round trip (chmod) is pending. Dispatcher.stop()
    cancels the dispatch there. The delivery used to sit outside the
    try/finally that removes the file, guarded by `except Exception`,
    which does not catch a cancel: no `rm` was sent, and the remote trap
    never ran because the job's command had not started. The 0600 file
    holding the token stayed on the box until the box died."""
    from app import connections
    real_chmod = connections.MockSFTP.chmod

    async def slow_chmod(self, path, mode):
        await asyncio.sleep(5.0)      # cut short by the cancel
        return await real_chmod(self, path, mode)

    monkeypatch.setattr(connections.MockSFTP, "chmod", slow_chmod)
    with app_client(tmp_path, hf_token=SENTINEL) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "m", "port": 8100}}).json()["task"]
        path = secret_env_path(task["id"])
        ssh = ssh_of(client, iid)
        deadline = time.monotonic() + 10
        while path not in ssh.sftp_files and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ssh.sftp_files.get(path) == f"HF_TOKEN={SENTINEL}\n".encode()
        # Leaving the block runs the lifespan shutdown, and with it
        # Dispatcher.stop(), while the delivery is still in flight.
    assert f"rm -f {path}" in ssh.commands
    assert path not in ssh.sftp_files
    # The job's command never started, so nothing else could have removed
    # it: the remote trap lives inside that command.
    assert not any("manifold-task-" in c for c in ssh.commands)


def test_a_malformed_token_fails_the_job_without_echoing_it(tmp_path):
    with app_client(tmp_path, hf_token=SENTINEL + "\nINJECTED=1") as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "m"}}).json()["task"]
        failed = wait_task(client, task["id"], ("failed",))
        assert "whitespace or control characters" in failed["error"]
        assert SENTINEL not in failed["error"]
        ssh = ssh_of(client, iid)
        assert not any("manifold-task-" in c for c in ssh.commands)
        assert not ssh.sftp_files


def test_no_token_configured_runs_and_says_so(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "m"}}).json()["task"]
        wait_task(client, task["id"], ("running",))
        assert "HF_TOKEN not configured" in log_text(client, task["id"])
        docker_line = next(c for c in ssh_of(client, iid).commands
                           if "manifold-task-" in c)
        assert "--env-file" not in docker_line


def _fake_docker(bin_dir: Path, *, create: bool, exit_code: int) -> Path:
    """A `docker` that records whether the env-file was readable when `run`
    parsed its flags, then (optionally) 'creates' the container."""
    state = bin_dir / "state"
    script = bin_dir / "docker"
    script.write_text(f"""#!/bin/bash
if [ "$1" = "inspect" ]; then
  [ -f {shlex.quote(str(state))}/created ] && exit 0 || exit 1
fi
if [ "$1" = "run" ]; then
  shift
  while [ $# -gt 0 ]; do
    if [ "$1" = "--env-file" ]; then
      if [ -r "$2" ]; then echo saw > {shlex.quote(str(state))}/saw; fi
      ls -l "$2" | cut -c1-10 > {shlex.quote(str(state))}/mode
    fi
    shift
  done
  {'touch ' + shlex.quote(str(state)) + '/created; sleep 2' if create else ''}
  exit {exit_code}
fi
""")
    script.chmod(0o755)
    state.mkdir()
    return state


@pytest.mark.parametrize("create,exit_code", [(True, 0), (False, 125)])
def test_the_remote_wrapper_deletes_the_secret_file_in_a_real_shell(
        tmp_path, create, exit_code):
    """Executed, not string-matched: the env-file is readable when docker
    parses its flags and gone after - both when the container starts (the
    watcher) and when docker dies first (the EXIT trap)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    state = _fake_docker(bin_dir, create=create, exit_code=exit_code)
    secret = tmp_path / "manifold-secret-x.env"
    secret.write_text(f"HF_TOKEN={SENTINEL}\n")
    secret.chmod(0o600)
    logs = tmp_path / "logs"
    wrapped = wrap_remote_command(
        f"docker run --rm --name manifold-task-x --env-file "
        f"{shlex.quote(str(secret))} img:1 cmd",
        str(logs / "x.log"), ensure_dirs=[str(logs)], require_mount=None,
        secret_file=str(secret), container_name="manifold-task-x")
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    proc = subprocess.run(["bash", "-c", wrapped], env=env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == exit_code, proc.stderr
    assert (state / "saw").exists(), "docker could not read the env-file"
    assert (state / "mode").read_text().startswith("-rw-------")
    deadline = time.monotonic() + 5
    while secret.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not secret.exists()
    assert SENTINEL not in (logs / "x.log").read_text()


async def test_the_boot_race_retry_redelivers_the_secret(tmp_path, db,
                                                        monkeypatch):
    """The instance-side watcher deleted the file once the first container
    existed, so a retry without a fresh copy would fail at --env-file."""
    import app.dispatcher as disp_mod
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    d = h.dispatcher
    task_id = h.pin_task("i-x", "gpu-smoke")
    results = iter([(1, "", "RuntimeError: No CUDA GPUs are available"),
                    (0, "", "")])
    calls, finished = [], {}

    async def stream_run(conn, wrapped, tid):
        return next(results)

    async def gpu_ready(conn, iid, tid):
        return None

    async def redeliver():
        calls.append("redeliver")

    real_sleep = asyncio.sleep
    monkeypatch.setattr(disp_mod.asyncio, "sleep", lambda s: real_sleep(0))
    monkeypatch.setattr(d, "_stream_run", stream_run)
    monkeypatch.setattr(d, "_ensure_gpu_ready", gpu_ready)
    monkeypatch.setattr(d, "_finish_task",
                        lambda tid, **kw: finished.update(kw))
    await d._run_attempts(h.queue.get(task_id), task_id, "i-x", None,
                          "wrapped", "fs", "/x.log", [],
                          redeliver=redeliver)
    assert calls == ["redeliver"]
    assert finished["exit_code"] == 0


async def test_a_failed_redelivery_does_not_retry(tmp_path, db, monkeypatch):
    import app.dispatcher as disp_mod
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    d = h.dispatcher
    task_id = h.pin_task("i-x", "gpu-smoke")
    runs, finished = [], {}

    async def stream_run(conn, wrapped, tid):
        runs.append(1)
        return (1, "", "No CUDA GPUs are available")

    async def gpu_ready(conn, iid, tid):
        return None

    async def redeliver():
        raise OSError("sftp gone")

    real_sleep = asyncio.sleep
    monkeypatch.setattr(disp_mod.asyncio, "sleep", lambda s: real_sleep(0))
    monkeypatch.setattr(d, "_stream_run", stream_run)
    monkeypatch.setattr(d, "_ensure_gpu_ready", gpu_ready)
    monkeypatch.setattr(d, "_finish_task",
                        lambda tid, **kw: finished.update(kw))
    await d._run_attempts(h.queue.get(task_id), task_id, "i-x", None,
                          "wrapped", "fs", "/x.log", [],
                          redeliver=redeliver)
    assert runs == [1]
    assert finished["exit_code"] == 1
    assert "could not re-deliver" in "\n".join(
        r["line"] for r in h.queue.get_logs(task_id))


# =============================================================================
# 6. One endpoint registry
# =============================================================================


def test_a_registered_endpoint_is_served_everywhere(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        assert client.post(f"/instances/{iid}/endpoints", json={
            "port": 11434, "model_id": "hand/llama"}).status_code == 201

        model = client.get(f"/instances/{iid}/model").json()
        assert model["serving"] is True and model["registered"] is True
        assert model["model_id"] == "hand/llama" and model["port"] == 11434
        assert model["task_id"] == serving.registered_task_id(iid, 11434)

        # Chat reaches it, on its port.
        mock_model = client.model
        resp = client.post(f"/instances/{iid}/chat", json={
            "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200, resp.text
        assert mock_model.requests[-1]["port"] == 11434

        # Brains list it.
        refs = {b["ref"]: b for b in client.get("/brains").json()["brains"]
                if b["ref"].startswith("instance:")}
        assert f"instance:{iid}" in refs

        # The subagent registry has it, on this instance's connection.
        key = f"{iid}:11434"
        reg = subagent_module.engine.endpoints.get("hand/llama", [])
        assert any(e.key == key and e.remote_port == 11434 for e in reg)

        # Deregistered -> gone from all of them.
        assert client.delete(
            f"/instances/{iid}/endpoints/11434").status_code == 200
        assert client.get(f"/instances/{iid}/model").json()["serving"] is False
        assert not any(e.key == key for e in
                       subagent_module.engine.endpoints.get("hand/llama", []))


def test_chat_picks_the_endpoint_it_names(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/a", "port": 8100}}).json()["task"]
        wait_task(client, task["id"], ("running",))
        client.post(f"/instances/{iid}/endpoints", json={
            "port": 11434, "model_id": "hand/llama"})
        mock_model = client.model
        msgs = {"messages": [{"role": "user", "content": "hi"}]}

        client.post(f"/instances/{iid}/chat", json=msgs)
        assert mock_model.requests[-1]["port"] == 8100      # first up
        client.post(f"/instances/{iid}/chat",
                    json={**msgs, "model_id": "hand/llama"})
        assert mock_model.requests[-1]["port"] == 11434
        client.post(f"/instances/{iid}/chat", json={**msgs, "port": 8100})
        assert mock_model.requests[-1]["port"] == 8100
        miss = client.post(f"/instances/{iid}/chat",
                           json={**msgs, "model_id": "nope"})
        assert miss.status_code == 409

        # Two endpoints -> two brains, the second addressed by port.
        refs = [b["ref"] for b in client.get("/brains").json()["brains"]
                if b["ref"].startswith(f"instance:{iid}")]
        assert refs == [f"instance:{iid}", f"instance:{iid}:11434"]


def test_brain_refs_resolve_to_the_right_endpoint(tmp_path):
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/a", "port": 8100}}).json()["task"]
        wait_task(client, task["id"], ("running",))
        client.post(f"/instances/{iid}/endpoints", json={
            "port": 11434, "model_id": "hand/llama"})
        brains = client.app.state.brains
        assert brains.resolve(f"instance:{iid}")[1:] == ("org/a", 8100)
        assert brains.resolve(f"instance:{iid}:11434")[1:] == (
            "hand/llama", 11434)
        with pytest.raises(ValueError, match="port 9999"):
            brains.resolve(f"instance:{iid}:9999")
        with pytest.raises(ValueError, match="bad port"):
            brains.resolve(f"instance:{iid}:abc")


def test_restart_reregisters_endpoints_into_the_subagent_registry(tmp_path):
    """The registry is in memory; servers outlive the backend. A restart
    must put both kinds back, on the instance's NEW connection."""
    with app_client(tmp_path) as client:
        iid = launch_connected_on(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "org/a", "port": 8100}}).json()["task"]
        wait_task(client, task["id"], ("running",))
        client.post(f"/instances/{iid}/endpoints", json={
            "port": 11434, "model_id": "hand/llama"})
        d = client.app.state.dispatcher

        # Simulate the fresh process: an empty in-memory registry.
        subagent_module.engine.endpoints.clear()
        d.sync_subagent_endpoints()
        conn = client.app.state.orchestrator.connections.get(iid)
        got = {e.key: e for eps in subagent_module.engine.endpoints.values()
               for e in eps}
        assert got[f"{iid}:8100"].connection is conn
        assert got[f"{iid}:11434"].connection is conn

        # A reconnect hands the instance a new connection object; the
        # sweep's resync replaces the stale entry rather than keeping a
        # forward over a dead session.
        class NewConn:
            def ssh_connection(self):
                return object()
        fresh = NewConn()
        client.app.state.orchestrator.connections[iid] = fresh
        d.sync_subagent_endpoints()
        got = {e.key: e for eps in subagent_module.engine.endpoints.values()
               for e in eps}
        assert got[f"{iid}:11434"].connection is fresh
        client.app.state.orchestrator.connections[iid] = conn


async def test_readopt_resyncs_before_adopting(tmp_path, db, monkeypatch):
    from tests.test_idle_matrix import Harness
    h = Harness(tmp_path, db)
    calls = []
    monkeypatch.setattr(h.dispatcher, "sync_subagent_endpoints",
                        lambda: calls.append("sync"))
    await h.dispatcher._readopt_running_tasks()
    assert calls == ["sync"]


async def test_a_registered_endpoint_that_is_loading_protects_its_box(
        tmp_path, db):
    from tests.test_idle_matrix import NOW, Harness
    from tests.test_idle_serves import ready
    h = Harness(tmp_path, db)
    h.add_instance("i-reg")
    db.register_endpoint(instance_id="i-reg", port=11434, model_id="hand/x",
                         note="", created_by=None)
    ready(h, False)
    await h.dispatcher._check_idle()
    assert h.terminated == []
    assert h.dispatcher.last_activity["i-reg"] == NOW


async def test_a_dead_registration_stops_protecting_after_the_grace(tmp_path,
                                                                    db):
    """A crashed hand-started server leaves its row behind; past the grace
    it no longer reads as 'loading' and the quiet box is reaped."""
    from tests.test_idle_matrix import Harness
    from tests.test_idle_serves import ready
    h = Harness(tmp_path, db)
    h.add_instance("i-dead")
    db.register_endpoint(instance_id="i-dead", port=11434, model_id="hand/x",
                         note="", created_by=None)
    old = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    db._execute("UPDATE registered_endpoints SET created_at = ?", (old,))
    ready(h, False)
    await h.dispatcher._check_idle()
    assert [i for i, _ in h.terminated] == ["i-dead"]


async def test_a_ready_silent_registered_endpoint_is_idle(tmp_path, db):
    from tests.test_idle_matrix import Harness
    from tests.test_idle_serves import ready
    h = Harness(tmp_path, db)
    h.add_instance("i-quiet")
    db.register_endpoint(instance_id="i-quiet", port=11434,
                         model_id="hand/x", note="", created_by=None)
    ready(h, True)
    await h.dispatcher._check_idle()
    assert [i for i, _ in h.terminated] == ["i-quiet"]


def test_reregistering_restarts_the_loading_grace(db):
    db.register_endpoint(instance_id="i", port=1234, model_id="a", note="",
                         created_by=None)
    old = "2020-01-01T00:00:00+00:00"
    db._execute("UPDATE registered_endpoints SET created_at = ?", (old,))
    db.register_endpoint(instance_id="i", port=1234, model_id="b", note="",
                         created_by=None)
    row = db.list_registered_endpoints("i")[0]
    assert row["model_id"] == "b" and row["created_at"] != old


def test_occupied_ports_and_collisions_name_the_holder(tmp_path, db,
                                                       templates):
    from app.task_queue import SQLiteTaskQueue
    queue = SQLiteTaskQueue(db)
    tid = queue.enqueue(template="vllm-serve",
                        parameters={"model_id": "m", "port": 8100})
    queue.mark_running(tid, "i-1")
    db.register_endpoint(instance_id="i-1", port=11434, model_id="hand",
                         note="", created_by=None)
    taken = serving.occupied_ports(templates, db, "i-1")
    assert set(taken) == {8100, 11434}
    assert serving.occupied_ports(templates, db, "i-2") == {}
    vllm = templates["vllm-serve"]
    probs = serving.port_collisions(
        vllm, coerce_parameters(vllm, {"model_id": "x", "port": 8100}),
        templates, db, "i-1")
    assert probs[0].startswith(f"port 8100 on {db.machine_name('i-1')} is already in use by job {tid} "
                               f"(vllm-serve). Stop that first. Another `port` only helps when")
    assert serving.port_collisions(
        vllm, coerce_parameters(vllm, {"model_id": "x", "port": 8200}),
        templates, db, "i-1") == []


# =============================================================================
# 7. Chat tools, CLI brain
# =============================================================================


def _confined(path, roots, cap=64):
    from app.chat_tools import confined_read_command
    return subprocess.run(["bash", "-c",
                           confined_read_command(str(path), roots, cap)],
                          capture_output=True, text=True, timeout=10)


def test_the_chat_read_tool_refuses_a_symlink_out_of_its_roots(tmp_path):
    """Executed in a real shell: the lexical check cannot see a link; the
    remote command resolves the REAL path before reading a byte."""
    from app.chat_tools import ESCAPE_EXIT
    real = tmp_path.resolve()       # macOS: /var -> /private/var
    root = real / "nfs"
    (root / "fs").mkdir(parents=True)
    (root / "fs" / "notes.txt").write_text("inside")
    outside = real / "secret.txt"
    outside.write_text("outside-the-roots")
    (root / "fs" / "link").symlink_to(outside)
    (root / "fs" / "dirlink").symlink_to(real)
    roots = (f"{root}/",)

    ok = _confined(root / "fs" / "notes.txt", roots)
    assert ok.returncode == 0 and ok.stdout == "inside"
    escaped = _confined(root / "fs" / "link", roots)
    assert escaped.returncode == ESCAPE_EXIT
    assert "outside-the-roots" not in escaped.stdout
    via_dir = _confined(root / "fs" / "dirlink" / "secret.txt", roots)
    assert via_dir.returncode == ESCAPE_EXIT
    missing = _confined(root / "fs" / "nope", roots)
    assert missing.returncode != 0 and missing.stdout == ""
    # A sibling whose name merely STARTS with the root is not inside it.
    sib = real / "nfs-evil"
    sib.mkdir()
    (sib / "x").write_text("evil")
    assert _confined(sib / "x", roots).returncode == ESCAPE_EXIT
    # The cap holds.
    assert _confined(root / "fs" / "notes.txt", roots, cap=3).stdout == "ins"


def test_the_quoting_survives_hostile_paths():
    from app.chat_tools import confined_read_command
    cmd = confined_read_command("/lambda/nfs/fs/$(reboot)'; rm -rf /",
                                ("/lambda/nfs/",), 10)
    assert "$(reboot)'" not in cmd.replace("'\"'\"'", "")
    assert shlex.split(cmd)   # well-formed


def test_chat_run_job_targets_this_instance_and_names_who_asked(tmp_path):
    from tests.test_chat_tools import chat, tooled_client
    client, _ = tooled_client(tmp_path, [
        '{"action": "run_job", "args": {"template": "gpu-smoke", '
        '"parameters": {}}}',
        "Queued.",
    ])
    with client:
        events = chat(client, "i", "run a gpu smoke test")
        assert events[0]["tool"]["ok"] is True
        smoke = [t for t in client.get("/tasks").json()["tasks"]
                 if t["template"] == "gpu-smoke"]
        assert smoke
        iid = smoke[0]["target_instance_id"]
        assert iid, "chat's run_job must pin the job to its own instance"
        assert smoke[0]["created_by"]


async def test_chat_run_job_refuses_a_port_this_box_serves(tmp_path, db,
                                                           templates,
                                                           orchestrator):
    from app.chat_tools import ChatToolExecutor
    from app.task_queue import SQLiteTaskQueue
    queue = SQLiteTaskQueue(db)
    tid = queue.enqueue(template="vllm-serve",
                        parameters={"model_id": "m", "port": 8100})
    queue.mark_running(tid, "i-chat")
    # A real orchestrator: run_job asks it about remote code (Phase 115).
    ex = ChatToolExecutor(orchestrator, queue, templates, db, "i-chat")
    out = await ex.execute("run_job", {
        "template": "sglang-serve",
        "parameters": {"model_id": "x", "port": 8100}})
    assert "error" in out and "port 8100" in out["error"]
    ok = await ex.execute("run_job", {
        "template": "sglang-serve",
        "parameters": {"model_id": "x", "port": 8200}})
    assert ok["task"]["instance_id"] == "i-chat"
    row = queue.get(ok["task"]["id"])
    assert row["target_instance_id"] == "i-chat"


async def test_a_timed_out_cli_brain_is_reaped_not_left_a_zombie(
        tmp_path, monkeypatch):
    """kill() without wait() leaves the child a zombie for the life of the
    backend; one per timed-out Autopilot step adds up."""
    from app import brains
    from app.model_client import ModelClientError

    class FakeProc:
        asked = killed = waited = False

        async def communicate(self, input=None):
            await asyncio.sleep(3600)

        def terminate(self):            # which it does not listen to
            self.asked = True

        def kill(self):
            self.killed = True

        async def wait(self):
            if not self.killed:
                await asyncio.sleep(3600)
            self.waited = True
            return -9

    proc = FakeProc()

    async def fake_exec(*args, **kwargs):
        return proc

    monkeypatch.setattr(brains.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(brains, "CLI_END_SECONDS", 0.01)
    cli = brains.CliBrainClient("fake", "fake-cli", timeout=0.01)
    cli._workdir = tmp_path / "hub-scratch"     # never the real data dir
    with pytest.raises(ModelClientError, match="aborted"):
        await cli._run(["fake-cli"], "ping")
    assert proc.asked and proc.killed and proc.waited
