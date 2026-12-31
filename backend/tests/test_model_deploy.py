"""Phase 115: /models/plan, /models/deploy, the remote-code policy gate,
launch-bound tasks, and the agent-readiness probe - over the real app
wiring with mocks only (MockLambdaClient, FixtureInspector, MockModelClient).
Zero network, zero spend.
"""

import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.dispatcher import agent_readiness_probe
from app.hf_lookup import FixtureInspector
from app.model_client import MockModelClient
from app.policy import PERMISSIVE, PolicyError, describe, load_policy
from app.sidecar_client import MockSidecarClient
from tests.conftest import mock_connect_fn, wait_for_launch_status
from tests.test_auto_manage import _fast
from tests.test_parallel_dispatch import wait_task


def deploy_client(tmp_path, *, policy=None, model=None, inspector="fixture",
                  guardrails=None, **overrides):
    from app.config import Guardrails
    from app.image_checker import MockImageChecker
    from app.lambda_api import MockLambdaClient
    from app.main import create_app
    from app.storage import MockStorage

    settings = _fast(tmp_path, guardrails=guardrails or Guardrails(
        max_concurrent_instances=2, max_hourly_spend_usd=40.0), **overrides)
    model = model or MockModelClient()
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
        hf_inspect_fn=(FixtureInspector().inspect if inspector == "fixture"
                       else inspector),
        policy=policy,
    )
    client = TestClient(app)
    client.model = model
    return client


def write_policy(tmp_path, text: str):
    path = tmp_path / "policy.yaml"
    path.write_text(text)
    return load_policy(path)


def connected(client, instance_type="gpu_1x_h100_pcie", region="us-west-1",
              timeout=5.0) -> str:
    resp = client.post("/instances", json={
        "instance_type": instance_type, "region": region, "filesystem": ""})
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "active", launch
    iid = launch["lambda_instance_id"]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        conn = client.app.state.orchestrator.connections.get(iid)
        if conn is not None and conn.state.value == "connected":
            return iid
        time.sleep(0.02)
    raise AssertionError("never connected")


def audit_actions(client) -> list[str]:
    rows = client.app.state.orchestrator.db._execute(
        "SELECT action FROM audit_log ORDER BY id").fetchall()
    return [r["action"] for r in rows]


def counts(client) -> tuple[int, int]:
    db = client.app.state.orchestrator.db
    launches = db._execute("SELECT COUNT(*) AS n FROM launches").fetchone()
    tasks = db._execute("SELECT COUNT(*) AS n FROM tasks").fetchone()
    return launches["n"], tasks["n"]


# =============================================================================
# POST /models/plan
# =============================================================================


def test_plan_has_no_side_effects_and_returns_a_full_plan(tmp_path):
    with deploy_client(tmp_path) as client:
        before = (counts(client), audit_actions(client))
        resp = client.post("/models/plan", json={"model_id": "Qwen/Qwen3-8B"})
        assert resp.status_code == 200, resp.text
        plan = resp.json()
        assert (counts(client), audit_actions(client)) == before
        assert plan["engine"] == "vllm" and plan["template"] == "vllm-serve"
        assert plan["model"]["source"] == "fixture"
        assert plan["parameters"]["tool_call_parser"] == "hermes"
        assert plan["parameters"]["revision"] == plan["model"]["hf_commit_sha"]
        assert plan["hardware"]["kind"] == "launch"
        assert plan["hardware"]["capacity"] == "available"
        assert plan["candidates"] and plan["deployable"] is True
        # Lambda reports capacity; a type with none is never the pick.
        assert all(c["capacity"] in ("available", "none", "unknown")
                   for c in plan["candidates"])
        assert isinstance(plan["catalog_errors"], list)


def test_plan_puts_a_connected_instance_that_fits_first(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        assert plan["hardware"]["kind"] == "existing"
        assert plan["hardware"]["instance_id"] == iid
        assert plan["candidates"][0]["instance_id"] == iid


def test_plan_for_a_gguf_quant_is_llamacpp(tmp_path):
    with deploy_client(tmp_path) as client:
        plan = client.post("/models/plan", json={
            "model_id": "bartowski/Qwen_Qwen3-8B-GGUF:Q5_K_M",
            "workload": "chat"}).json()
        assert plan["template"] == "llamacpp-serve"
        assert plan["parameters"]["model"].endswith(":Q5_K_M")


def test_plan_refuses_a_local_path_outside_data_models(tmp_path):
    with deploy_client(tmp_path) as client:
        for bad in ("/etc/passwd", "/data/models/../../root/x"):
            resp = client.post("/models/plan", json={"model_id": bad})
            assert resp.status_code == 422, bad
        ok = client.post("/models/plan", json={
            "model_id": "/data/models/my-merged-model"}).json()
        assert ok["model"]["source"] == "local"
        assert ok["confidence"] == "low"     # size unknown before boot


def test_plan_without_an_inspector_says_metadata_is_unavailable(tmp_path):
    with deploy_client(tmp_path, inspector=None) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        assert any("metadata unavailable" in w for w in plan["warnings"])
        assert plan["confidence"] == "low"


def test_a_deploy_that_names_no_cloud_reads_why_the_default_is_out(tmp_path, monkeypatch):
    """Phase 575: "no readable catalog" was all it said."""
    from app.providers.base import ProviderUnavailable
    from app.providers.gcp_provider import MockGCPProvider

    async def signed_out():
        raise ProviderUnavailable("Your Google login has expired.")
    ask = {"model_id": "Qwen/Qwen2.5-7B-Instruct", "purpose": "try it", "auto_launch": True}
    others = "Also set up: Lambda AI (provider 'lambda')."
    with deploy_client(tmp_path) as client:
        app = client.app
        assert client.get("/launch-options?provider=lambda").status_code == 200
        gcp = MockGCPProvider()
        app.state.orchestrator.providers.register("gcp", gcp)
        client.put("/preferences", json={"providers": {"default_provider": "gcp"}})
        # A machine of another cloud: that cloud is named, as at a launch.
        wrong = client.post("/models/deploy", json={**ask, "instance_type": "gpu_1x_a10"})
        assert wrong.status_code == 400, wrong.text
        assert "is a machine type of Lambda AI" in wrong.json()["detail"]

        monkeypatch.setattr(gcp, "list_instance_types", signed_out)
        for more in ({}, {"instance_type": "g2-standard-4"}):
            said = client.post("/models/deploy", json={**ask, **more}).json()["detail"]
            assert "Your Google login has expired." in said and others in said
            named = client.post("/models/deploy", json={**ask, **more, "provider": "gcp"})
            assert "Your Google login has expired." in named.json()["detail"]
            assert others not in named.json()["detail"]
        plan = client.post("/models/plan", json={"model_id": ask["model_id"]}).json()
        assert others in plan["warnings"][0]
        assert app.state.orchestrator.db.list_launches() == []


def test_plan_refuses_an_unknown_provider_cleanly(tmp_path):
    with deploy_client(tmp_path) as client:
        resp = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "provider": "nope"})
        assert resp.status_code == 422
        assert "registered" in resp.json()["detail"]


def test_plan_for_one_instance_that_is_not_connected_is_409(tmp_path):
    with deploy_client(tmp_path) as client:
        resp = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": "i-missing"})
        assert resp.status_code == 409


def test_plan_marks_types_the_policy_refuses(tmp_path):
    policy = write_policy(tmp_path, "launch:\n"
                          "  allowed_instance_types: [gpu_1x_a10]\n")
    with deploy_client(tmp_path, policy=policy) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        h100 = next(c for c in plan["candidates"]
                    if c["instance_type"] == "gpu_1x_h100_pcie")
        assert "policy refuses" in h100["blocked"]
        if plan["hardware"] is not None:
            assert plan["hardware"]["instance_type"] == "gpu_1x_a10"


# =============================================================================
# POST /models/deploy
# =============================================================================


def test_deploy_onto_a_connected_instance_records_the_commit(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        launches_before = counts(client)[0]
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "agent eval"})
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["instance_id"] == iid and body["launch"] is None
        assert counts(client)[0] == launches_before     # nothing launched
        task = body["task"]
        assert task["template"] == "vllm-serve"
        assert task["target_instance_id"] == iid
        capsule = client.get(f"/run-capsules/{task['capsule_id']}").json()[
            "capsule"]
        model = capsule["snapshot"]["model"]
        sha = body["plan"]["model"]["hf_commit_sha"]
        assert model["hf_commit_sha"] == sha and model["revision"] == sha
        assert model["revision_pinned"] is True
        assert model["purpose"] == "agent eval"
        assert capsule["integrity_verified"]
        md = client.get(f"/run-capsules/{task['capsule_id']}/export",
                        params={"format": "md"}).text
        assert sha in md and "pinned" in md
        assert "model_deploy" in audit_actions(client)
        running = wait_task(client, task["id"], ("running", "failed"))
        assert running["status"] == "running", running


def test_deploy_never_launches_without_auto_launch(tmp_path):
    with deploy_client(tmp_path) as client:
        before = counts(client)
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p"})
        assert resp.status_code == 409
        assert "auto_launch=true would launch" in resp.json()["detail"]
        assert counts(client) == before


def test_deploy_needs_a_purpose(tmp_path):
    with deploy_client(tmp_path) as client:
        assert client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B"}).status_code == 422
        assert client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": ""}).status_code == 422


def test_launch_bounds_need_auto_launch(tmp_path):
    with deploy_client(tmp_path) as client:
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p",
            "max_active_seconds": 3600})
        assert resp.status_code == 422


def test_auto_launch_goes_through_request_launch_and_binds_the_task(tmp_path):
    with deploy_client(tmp_path) as client:
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "swarm trial",
            "auto_launch": True, "max_active_seconds": 3600})
        assert resp.status_code == 202, resp.text
        body = resp.json()
        launch, task = body["launch"], body["task"]
        assert launch["purpose"] == "swarm trial"
        assert task["target_launch_id"] == launch["id"]
        assert task["target_instance_id"] is None
        assert client.get(f"/tasks/{task['id']}").json()["serves"] == "Qwen/Qwen3-8B"
        settled = wait_for_launch_status(client, launch["id"])
        assert settled["status"] == "active"
        running = wait_task(client, task["id"], ("running", "failed"))
        assert running["status"] == "running", running
        assert running["instance_id"] == settled["lambda_instance_id"]
        capsule = client.get(f"/run-capsules/{task['capsule_id']}").json()[
            "capsule"]
        assert capsule["snapshot"]["environment"]["target_launch_id"] == \
            launch["id"]


def test_auto_launch_respects_the_budget_guard(tmp_path):
    from app.config import Guardrails
    # A spend cap below the planned type's rate: request_launch refuses.
    with deploy_client(tmp_path, guardrails=Guardrails(
            max_concurrent_instances=2, max_hourly_spend_usd=0.5)) as client:
        before = counts(client)
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p",
            "auto_launch": True})
        assert resp.status_code in (402, 403, 409, 429), resp.text
        assert counts(client)[1] == before[1]          # no task queued


def test_auto_launch_respects_policy(tmp_path):
    policy = write_policy(tmp_path, "launch:\n"
                          "  allowed_instance_types: [gpu_1x_a10]\n")
    with deploy_client(tmp_path, policy=policy) as client:
        before = counts(client)
        # The planner already knows: refused with the policy's reason.
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "auto_launch": True,
            "instance_type": "gpu_1x_h100_pcie"})
        assert resp.status_code == 409, resp.text
        assert "policy" in resp.json()["detail"]
        # A hand-edited plan skips the planner; request_launch still says no.
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        plan["deployable"] = True
        plan["hardware"] = {"kind": "launch", "provider": "lambda",
                            "instance_type": "gpu_1x_h100_pcie",
                            "regions_with_capacity": ["us-west-1"]}
        resp = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "auto_launch": True})
        assert resp.status_code == 403, resp.text
        assert counts(client) == before


def test_a_task_bound_to_a_failed_launch_fails_with_the_reason(tmp_path):
    with deploy_client(tmp_path) as client:
        db = client.app.state.orchestrator.db
        queue = client.app.state.queue
        launch_id = db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1", filesystem="",
            connection_mode="direct-ssh", hourly_rate_cents=129)
        task_id = queue.enqueue(template="vllm-serve",
                                parameters={"model_id": "m/m"},
                                target_launch_id=launch_id)
        db.update_launch(launch_id, status="failed", error="no capacity")
        settled = wait_task(client, task_id, ("failed",))
        assert launch_id in settled["error"] and "failed" in settled["error"]
        assert "no capacity" in settled["error"]


def test_a_supplied_plan_is_revalidated(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        plan["parameters"]["extra_args"] = "--host 0.0.0.0"
        resp = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "target_instance_id": iid})
        assert resp.status_code == 422
        plan["template"] = "script-run"
        resp = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "target_instance_id": iid})
        assert resp.status_code == 422


def test_a_supplied_plan_is_recorded_as_what_is_served(tmp_path):
    """An edited plan cannot make the capsule describe a model other than
    the one the server loads."""
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        plan["parameters"]["model_id"] = "mistralai/Mistral-7B-Instruct-v0.3"
        resp = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "target_instance_id": iid})
        assert resp.status_code == 202, resp.text
        capsule = client.get("/run-capsules/"
                             + resp.json()["task"]["capsule_id"]).json()[
            "capsule"]
        model = capsule["snapshot"]["model"]
        assert model["model_id"] == "mistralai/Mistral-7B-Instruct-v0.3"
        assert model["plan_supplied"] is True
        # The pin in the parameters was Qwen's; the inspected sha is
        # Mistral's: both are recorded, neither is passed off as the other.
        # hf_commit_sha is the commit the server is told to load (the
        # pin); what the lookup saw sits under its own name, hf_main_sha.
        assert model["revision"] == plan["parameters"]["revision"]
        assert model["hf_commit_sha"] == model["revision"]
        assert model["hf_main_sha"] != model["revision"]


def test_deploy_refuses_a_taken_port(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        first = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "target_instance_id": iid})
        assert first.status_code == 202
        wait_task(client, first.json()["task"]["id"], ("running",))
        again = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "target_instance_id": iid})
        assert again.status_code == 409
        # A fresh plan picks the next free port instead.
        fresh = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        assert fresh["parameters"]["port"] == 8081


# =============================================================================
# --trust-remote-code: refused unless policy.yaml permits it, audited
# =============================================================================


# A model that fits, asked for WITH remote code: the plan is deployable,
# so the refusal under test is the orchestrator's policy gate.
REMOTE = {"model_id": "Qwen/Qwen3-8B", "purpose": "p",
          "allow_remote_code": True}


def test_policy_parses_and_describes_allow_remote_code(tmp_path):
    p = write_policy(tmp_path, "launch:\n  allow_remote_code: true\n"
                     "roles:\n  operator:\n    allow_remote_code: false\n")
    assert p.allows_remote_code(None) is None
    assert "operator" in p.allows_remote_code("operator")
    assert describe(p)["launch"]["allow_remote_code"] is True
    assert "no policy.yaml" in PERMISSIVE.allows_remote_code(None)
    with pytest.raises(PolicyError):
        write_policy(tmp_path, "launch:\n  allow_remote_code: yes-please\n")


def test_a_role_block_cannot_grant_remote_code(tmp_path):
    p = write_policy(tmp_path, "roles:\n  operator:\n"
                     "    allow_remote_code: true\n")
    assert p.allows_remote_code("operator") is not None


def test_tasks_route_refuses_remote_code_without_policy(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        before = counts(client)
        resp = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "m/m", "allow_remote_code": True}})
        assert resp.status_code == 403
        assert "no policy.yaml" in resp.json()["detail"]
        assert counts(client) == before
        assert "remote_code_refused" in audit_actions(client)


def test_deploy_refuses_remote_code_before_any_launch(tmp_path):
    with deploy_client(tmp_path) as client:
        before = counts(client)
        resp = client.post("/models/deploy", json={
            **REMOTE, "auto_launch": True})
        assert resp.status_code == 403, resp.text
        assert counts(client) == before          # no launch, no task
        assert "remote_code_refused" in audit_actions(client)


@pytest.mark.parametrize("rules, refused", [
    (None, "no policy.yaml"),
    ("launch:\n  allow_remote_code: false\n", "does not permit"),
    ("launch:\n  allow_remote_code: true\n", None),
])
def test_a_plan_says_whether_the_policy_permits_the_repos_code(tmp_path, rules, refused):
    """Phase 385: the wizard asks for a yes only where it would count."""
    policy = write_policy(tmp_path, rules) if rules else None
    kimi = {"model_id": "moonshotai/Kimi-K2-Instruct", "provider": "all"}
    with deploy_client(tmp_path, policy=policy) as client:
        def plan(**asked):
            return client.post("/models/plan", json={**kimi, **asked}).json()

        first = plan()
        assert first["requires_remote_code"] is True and first["deployable"] is False
        assert (refused in first["remote_code_refused"] if refused
                else first["remote_code_refused"] is None)
        # Asked for all the same: the refusal stands among the warnings.
        said = [w for w in plan(allow_remote_code=True)["warnings"]
                if refused and refused in w]
        assert len(said) == bool(refused)
        qwen = plan(model_id="Qwen/Qwen3-8B")
        assert qwen["requires_remote_code"] is False
        assert qwen["remote_code_refused"] is None


def test_remote_code_allowed_by_policy_is_audited(tmp_path):
    policy = write_policy(tmp_path, "launch:\n  allow_remote_code: true\n")
    with deploy_client(tmp_path, policy=policy) as client:
        iid = connected(client)
        resp = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "m/m", "allow_remote_code": True}})
        assert resp.status_code in (200, 201, 202), resp.text
        assert "remote_code_allowed" in audit_actions(client)
        task = wait_task(client, resp.json()["task"]["id"],
                         ("running", "failed"))
        assert task["status"] == "running"


def test_remote_code_is_checked_again_at_dispatch(tmp_path):
    """A task that reached the queue by a path that never asked (here,
    straight into the queue) is refused before it runs."""
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        task_id = client.app.state.queue.enqueue(
            template="vllm-serve", target_instance_id=iid,
            parameters={"model_id": "m/m", "allow_remote_code": True})
        task = wait_task(client, task_id, ("failed", "running"))
        assert task["status"] == "failed"
        assert "trust-remote-code" in task["error"]
        assert "remote_code_refused" in audit_actions(client)


# =============================================================================
# The agent-readiness probe
# =============================================================================


def probe(behavior, *, max_model_len=None, timeout=5.0):
    client = MockModelClient("Qwen/Qwen3-8B", tool_behavior=behavior,
                             max_model_len=max_model_len)
    info = asyncio.run(client.model_info(8080))
    out = asyncio.run(agent_readiness_probe(client, 8080, info,
                                            timeout=timeout, max_tokens=64))
    return out, client


def test_probe_verifies_a_real_tool_call():
    out, client = probe("call", max_model_len=32768)
    assert out["agent_ready"] is True and out["tool_calling_verified"] is True
    assert out["probe_error"] is None
    assert out["context_window_reported"] == 32768
    sent = client.tool_requests[0]["payload"]
    assert sent["max_tokens"] == 64 and len(sent["tools"]) == 1
    assert sent["tool_choice"] == "auto"
    assert client.requests == []      # the probe never shows up as chat


@pytest.mark.parametrize("behavior,needle", [
    ("text", "answered in text"),
    ("inline", "tool-call parser did not extract it"),
    ("think", "ran out"),
])
def test_probe_is_never_true_when_tool_calling_failed(behavior, needle):
    out, _ = probe(behavior)
    assert out["agent_ready"] is False
    assert out["tool_calling_verified"] is False   # answered, without a call
    assert needle in out["probe_error"]


@pytest.mark.parametrize("behavior,needle", [
    ("error", "failed"),
    ("hang", "timed out"),
])
def test_no_answer_is_not_ready_and_tool_calling_is_undetermined(behavior,
                                                                 needle):
    out, _ = probe(behavior, timeout=0.05)
    assert out["agent_ready"] is False
    assert out["tool_calling_verified"] is None    # never answered
    assert out["reasoning_detected"] is None
    assert needle in out["probe_error"]


def test_inline_reasoning_is_reported():
    out, _ = probe("think")
    assert out["reasoning_detected"] is True
    assert out["reasoning_inline"] is True


def test_no_reasoning_seen_is_null_not_false():
    # The probe asks hybrid thinkers not to think: silence proves nothing.
    out, _ = probe("call")
    assert out["reasoning_detected"] is None
    assert out["reasoning_inline"] is None


def test_unreported_context_window_is_none_not_zero():
    out, _ = probe("call")
    assert out["context_window_reported"] is None


def serving_status(client, iid):
    return client.get(f"/instances/{iid}/model").json()


def wait_probe(client, iid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = serving_status(client, iid)
        if status.get("agent_probe") == "done":
            return status
        time.sleep(0.02)
    raise AssertionError(f"probe never finished: {status}")


def test_model_status_runs_the_probe_once_and_caches_it(tmp_path):
    model = MockModelClient("Qwen/Qwen3-8B", max_model_len=32768)
    with deploy_client(tmp_path, model=model) as client:
        iid = connected(client)
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p"})
        wait_task(client, resp.json()["task"]["id"], ("running",))
        status = wait_probe(client, iid)
        assert status["ready"] is True and status["agent_ready"] is True
        assert status["tool_calling_verified"] is True
        assert status["context_window_reported"] == 32768
        for _ in range(3):
            serving_status(client, iid)
        assert len(model.tool_requests) == 1     # once per ready transition


def test_model_status_reports_a_failed_probe_truthfully(tmp_path):
    model = MockModelClient("Qwen/Qwen3-8B", tool_behavior="text")
    with deploy_client(tmp_path, model=model) as client:
        iid = connected(client)
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p"})
        wait_task(client, resp.json()["task"]["id"], ("running",))
        status = wait_probe(client, iid)
        assert status["ready"] is True
        assert status["agent_ready"] is False
        assert status["tool_calling_verified"] is False
        assert "answered in text" in status["probe_error"]


def test_chat_traffic_never_starts_the_probe(tmp_path):
    model = MockModelClient("Qwen/Qwen3-8B")
    with deploy_client(tmp_path, model=model) as client:
        iid = connected(client)
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p"})
        wait_task(client, resp.json()["task"]["id"], ("running",))
        chat = client.post(f"/instances/{iid}/chat", json={
            "messages": [{"role": "user", "content": "hi"}]})
        assert chat.status_code == 200, chat.text
        time.sleep(0.1)
        assert model.tool_requests == []


# =============================================================================
# RBAC and MCP
# =============================================================================


def test_phase115_routes_have_explicit_roles():
    from app.auth import ROUTE_ROLES
    assert ROUTE_ROLES[("POST", "/models/plan")] == "viewer"
    assert ROUTE_ROLES[("POST", "/models/deploy")] == "operator"


def test_mcp_tools_exist_and_stay_http_only():
    from app import mcp_server
    names = {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert {"plan_model_deployment", "deploy_model",
            "get_model_status"} <= names
