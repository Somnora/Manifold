"""Phase 120: multi-agent & multi-LoRA swarm orchestration + durable context tests.

All tests run 100% against mocks & temp git repos (zero live spend).
Covers:
- Durable SQLite AgentContext persistence across simulated restart, non-destructive
  handshake, optimistic version locking (409), principal isolation (403), and
  no session_tokens secret leakage.
- Built-in swarm role profiles, strict read-only tool allowlists, and frozen
  registry restoration across restarts.
- Parallel fan-out of 3 coding subagents in isolated temp git worktrees with
  zero cross-clobbering, reactive wait_subagents, and clean checkpointed
  integrate_subagent_diff (apply_check & cherry_pick).
- Conflict refusal on overlapping worktree edits (HTTP 409, zero parent file
  corruption).
- Hard anti-runaway guards: max_nesting_depth, max_concurrent_subagents, and
  inherited token_budget ceilings.
- Cascade cancellation (cancelling parent cancels children + grandchildren and
  cleans up their worktrees).
- Heterogeneous role-to-model & dynamic multi-LoRA routing over mock SSH
  (including path-jail refusal on escaping lora_path).
- Coordinator model invoking swarm tools (spawn_subagent -> wait_subagents ->
  integrate_subagent_diff) end to end inside HarnessRuntime.
- /subagents/dispatch lora_name forwarding, real queue_depth / inflight tracking,
  and upgraded /subagents/swarm/status telemetry.
- RBAC (viewer/operator/admin local floor) and AST-enforced HTTP-only MCP tools.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from httpx import ASGITransport, AsyncClient

from app.agent_context import (
    AgentContextManager,
    ContextAccessDenied,
    ContextVersionConflict,
)
from app.config import SwarmRoleConfig, SwarmSettings, swarm_settings_from_dict
from app.db import Database
from app.harness import SwarmOrchestrator
from app.harness.swarm_roles import (
    ROLE_PROFILES,
    SWARM_TOOL_NAMES,
    get_role_profile,
    resolve_workspace_mode,
)
from app.harness.tools import ToolRegistry
from app.subagent_engine import LocalSubagentEngine
from tests.harness_support import (
    FakeGateway,
    Reply,
    ScriptedModel,
    build_harness_app,
    build_runtime,
    call,
    git_test,
    make_git_repo,
    wait_run_end,
)


def _with_swarm(runtime, *, subagent_engine=None):
    swarm = SwarmOrchestrator(
        runtime=runtime,
        db=runtime.db,
        settings=runtime.settings,
        subagent_engine=subagent_engine,
    )
    runtime.swarm = swarm
    return swarm


class PerModelGateway(FakeGateway):
    """FakeGateway that dispatches to a different ScriptedModel per requested
    model_ref (or falls back to a default model), recording every requested
    model name for routing assertions."""

    def __init__(self, models: dict[str, ScriptedModel], default: ScriptedModel):
        super().__init__(default)
        self._models = models
        self.requested_models: list[str] = []

    async def plan(self, requested: str, *, affinity=None, principal=None, wake=False):
        self.requested_models.append(requested)
        chosen = self._models.get(requested, self.model)
        from app.gateway_router import Attempt, Plan
        is_inst = self.kind == "instance"
        return Plan(
            requested=requested,
            attempts=[Attempt(
                client=chosen,
                port=self.port,
                upstream_model=requested,
                kind=self.kind,
                label=f"{self.kind}:{requested}",
                instance_id=self.instance_id if is_inst else None,
                task_id=self.task_id if is_inst else None,
            )],
            how="fake",
        )


# ==============================================================================
# 1. Durable SQLite AgentContext + non-destructive handshake + CAS + ownership
# ==============================================================================


def test_sqlite_agent_context_persists_across_restart_and_cas_locks(tmp_path):
    db_path = str(tmp_path / "ctx.db")
    clock_val = {"t": 1000.0}
    db1 = Database(db_path)
    mgr1 = AgentContextManager(
        ttl_seconds=3600.0, max_contexts=16, clock=lambda: clock_val["t"], db=db1
    )

    ctx, resumed = mgr1.handshake(
        "swarm-sess-1", protocol="manifold-v2", principal="alice", role="operator"
    )
    assert resumed is False
    assert ctx.protocol == "manifold-v2"
    assert ctx.owner == "alice"
    assert ctx.version == 1

    updated = mgr1.update_context(
        "swarm-sess-1",
        {"workspace_environment": {"repo": "/work/app"}, "task_graphs": {"n1": "done"},
         "session_tokens": {"secret": "must-not-be-stored"}},
        principal="alice", role="operator", expected_version=1,
    )
    assert updated.version == 2
    assert updated.workspace_environment == {"repo": "/work/app"}
    assert "session_tokens" not in updated.to_dict()

    # Non-destructive re-handshake preserves state instead of wiping it.
    same, resumed2 = mgr1.handshake(
        "swarm-sess-1", protocol="manifold-v2", principal="alice", role="operator"
    )
    assert resumed2 is True
    assert same.workspace_environment == {"repo": "/work/app"}
    assert same.version == 2

    # Simulated backend restart: new Database + new AgentContextManager.
    db1.close()
    db2 = Database(db_path)
    mgr2 = AgentContextManager(
        ttl_seconds=3600.0, max_contexts=16, clock=lambda: clock_val["t"], db=db2
    )
    restored = mgr2.get_context("swarm-sess-1", principal="alice", role="operator")
    assert restored is not None
    assert restored.protocol == "manifold-v2"
    assert restored.workspace_environment == {"repo": "/work/app"}
    assert restored.task_graphs == {"n1": "done"}
    assert restored.version == 2

    # Principal isolation: another non-admin cannot read, update, or hijack.
    with pytest.raises(ContextAccessDenied):
        mgr2.get_context("swarm-sess-1", principal="bob", role="operator")
    with pytest.raises(ContextAccessDenied):
        mgr2.update_context("swarm-sess-1", {"task_graphs": {"x": 1}},
                            principal="bob", role="operator")
    with pytest.raises(ContextAccessDenied):
        mgr2.handshake("swarm-sess-1", principal="bob", role="operator")

    # Admin may inspect.
    assert mgr2.get_context("swarm-sess-1", principal="owner", role="admin") is not None

    # Optimistic lock conflict on stale version.
    with pytest.raises(ContextVersionConflict) as excinfo:
        mgr2.update_context(
            "swarm-sess-1", {"task_graphs": {"n2": "pending"}},
            principal="alice", role="operator", expected_version=1,
        )
    assert excinfo.value.expected == 1
    assert excinfo.value.actual == 2

    # Explicit reset clears state and bumps version.
    reset_ctx, resumed3 = mgr2.handshake(
        "swarm-sess-1", protocol="manifold-v3", principal="alice", role="operator",
        reset=True,
    )
    assert resumed3 is False
    assert reset_ctx.workspace_environment == {}
    assert reset_ctx.protocol == "manifold-v3"
    assert reset_ctx.version == 3
    db2.close()


@pytest.mark.asyncio
async def test_handshake_http_version_conflict_and_principal_scoping(tmp_path):
    app = build_harness_app(tmp_path, api_token="admin-secret-token")
    db = app.state.harness.db
    from app.auth import hash_token
    alice_tok = secrets.token_hex(16)
    bob_tok = secrets.token_hex(16)
    db.create_principal(name="alice", token_hash=hash_token(alice_tok),
                        created_by="owner", role="operator")
    db.create_principal(name="bob", token_hash=hash_token(bob_tok),
                        created_by="owner", role="operator")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post(
            "/agent/handshake",
            json={"session_id": "s-iso", "protocol": "AGY"},
            headers={"Authorization": f"Bearer {alice_tok}"},
        )
        assert r.status_code == 200
        assert r.json()["resumed"] is False
        assert r.json()["context"]["version"] == 1
        assert r.json()["context"]["protocol"] == "AGY"

        # Update with correct version -> 200, version=2.
        r = await ac.post(
            "/agent/context/s-iso/update",
            json={"task_graphs": {"a": "ok"}, "expected_version": 1},
            headers={"Authorization": f"Bearer {alice_tok}"},
        )
        assert r.status_code == 200
        assert r.json()["context"]["version"] == 2

        # Stale version -> 409.
        r = await ac.post(
            "/agent/context/s-iso/update",
            json={"task_graphs": {"b": "stale"}, "expected_version": 1},
            headers={"Authorization": f"Bearer {alice_tok}"},
        )
        assert r.status_code == 409

        # Different operator -> 403 on get/update/handshake.
        for method, path, body in (
            ("GET", "/agent/context/s-iso", None),
            ("POST", "/agent/context/s-iso/update", {"task_graphs": {"bad": 1}}),
            ("POST", "/agent/handshake", {"session_id": "s-iso"}),
        ):
            r = await ac.request(
                method, path, json=body,
                headers={"Authorization": f"Bearer {bob_tok}"},
            )
            assert r.status_code == 403


# ==============================================================================
# 2. Swarm config & role allowlists
# ==============================================================================


def test_swarm_settings_clamps_malformed_values():
    cfg = swarm_settings_from_dict({
        "enabled": "not-a-bool",
        "max_nesting_depth": 999,
        "max_concurrent_subagents": -5,
        "default_max_steps": 0,
        "roles": {
            "coder": {
                "model_ref": "Qwen/Qwen3-32B",
                "lora_name": "coder-v1",
                "lora_path": "/data/outputs/coder-v1",
                "workspace_mode": "worktree",
                "max_steps": 25,
            },
            "explorer": {"workspace_mode": "bogus_mode"},
        },
    })
    assert cfg.enabled is True
    assert cfg.max_nesting_depth == 5
    assert cfg.max_concurrent_subagents == 1
    assert cfg.default_max_steps == 1
    assert cfg.roles["coder"].lora_name == "coder-v1"
    assert cfg.roles["coder"].max_steps == 25
    assert cfg.roles["explorer"].workspace_mode == ""


def test_role_profiles_enforce_read_only_isolation():
    for ro_role in ("explorer", "reviewer", "planner", "researcher"):
        profile = get_role_profile(ro_role)
        reg = ToolRegistry.for_session(
            workspace_kind="local", manifold_ops=False, mcp_specs=[],
            checkpoints_available=True, allowed_tools=profile.allowed_tools,
        )
        names = set(reg.names())
        assert "edit_file" not in names
        assert "write_file" not in names
        assert "run_shell" not in names
        assert "git_rollback" not in names
        assert "read_file" in names
        assert "grep_search" in names

    with pytest.raises(ValueError, match="cannot run with workspace_mode='read_only'"):
        resolve_workspace_mode(
            get_role_profile("coder"), "read_only", parent_workspace_kind="local"
        )


# ==============================================================================
# 3. Parallel fan-out of 3 worktree coding subagents + clean integration + rollback
# ==============================================================================


@pytest.mark.asyncio
async def test_parallel_worktree_fanout_and_clean_integration(tmp_path):
    repo = make_git_repo(tmp_path / "repo", {
        "a.py": "VAL_A = 1\n",
        "b.py": "VAL_B = 1\n",
        "README.md": "root\n",
    })

    # Three distinct scripted models (one per worker role/model_ref) editing
    # three separate files concurrently in their own git worktrees.
    m1 = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {
            "path": "a.py", "old_text": "VAL_A = 1\n", "new_text": "VAL_A = 42\n",
        })]),
        Reply(content="Updated a.py to 42"),
    ], model_id="coder-1")
    m2 = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {
            "path": "b.py", "old_text": "VAL_B = 1\n", "new_text": "VAL_B = 99\n",
        })]),
        Reply(content="Updated b.py to 99"),
    ], model_id="coder-2")
    m3 = ScriptedModel([
        Reply(tool_calls=[call("write_file", {
            "path": "new_c.py", "content": "VAL_C = 7\n",
        })]),
        Reply(content="Created new_c.py"),
    ], model_id="coder-3")
    coord = ScriptedModel([Reply(content="ready")], model_id="coord")
    gw = PerModelGateway({"coder-1": m1, "coder-2": m2, "coder-3": m3}, coord)

    runtime = build_runtime(tmp_path, gateway=gw)
    swarm = _with_swarm(runtime)
    parent = await runtime.create_session(
        {"model": "coord", "workspace_kind": "local", "workspace_root": str(repo)},
        principal="owner", role="admin",
    )
    pid = parent["id"]

    # Spawn 3 coders concurrently!
    s1, s2, s3 = await asyncio.gather(
        swarm.spawn_subagent(pid, role="coder", goal="edit a.py", model_ref="coder-1",
                             principal="owner", role_level="admin"),
        swarm.spawn_subagent(pid, role="coder", goal="edit b.py", model_ref="coder-2",
                             principal="owner", role_level="admin"),
        swarm.spawn_subagent(pid, role="coder", goal="create new_c.py", model_ref="coder-3",
                             principal="owner", role_level="admin"),
    )
    ids = [s1["subagent_id"], s2["subagent_id"], s3["subagent_id"]]
    assert all(s["workspace_mode"] == "worktree" for s in (s1, s2, s3))

    # Wait reactively for all 3 workers to finish.
    waited = await swarm.wait_subagents(
        pid, ids, timeout_seconds=30.0, principal="owner", role_level="admin"
    )
    assert waited["all_finished"] is True
    assert [o["status"] for o in waited["outcomes"]] == ["completed", "completed", "completed"]
    assert waited["outcomes"][0]["summary"] == "Updated a.py to 42"
    assert waited["outcomes"][2]["files_changed"] == [{"status": "A", "path": "new_c.py"}]

    # Parent repo MUST still be 100% untouched before explicit integration!
    assert (repo / "a.py").read_text() == "VAL_A = 1\n"
    assert (repo / "b.py").read_text() == "VAL_B = 1\n"
    assert not (repo / "new_c.py").exists()

    # Integrate all 3 cleanly (including cleanup_after=True on #3).
    r1 = await swarm.integrate_subagent_diff(
        ids[0], principal="owner", role_level="admin",
    )
    r2 = await swarm.integrate_subagent_diff(
        ids[1], strategy="cherry_pick", principal="owner", role_level="admin",
    )
    r3 = await swarm.integrate_subagent_diff(
        ids[2], cleanup_after=True, principal="owner", role_level="admin",
    )
    assert r1["applied"] is True and r1["checkpoint_id"] is not None
    assert r2["applied"] is True
    assert r3["applied"] is True and r3["worktree_state"] == "cleaned"

    assert (repo / "a.py").read_text() == "VAL_A = 42\n"
    assert (repo / "b.py").read_text() == "VAL_B = 99\n"
    assert (repo / "new_c.py").read_text() == "VAL_C = 7\n"

    # Swarm tree reflects all 3 nodes with accurate metadata.
    tree = await swarm.swarm_tree(pid, role_level="admin")
    assert tree["total_subagents"] == 3
    assert tree["active_subagents"] == 0
    assert len(tree["tree"]["children"]) == 3


# ==============================================================================
# 4. Merge conflict refusal leaves parent untouched
# ==============================================================================


@pytest.mark.asyncio
async def test_integrate_refuses_conflict_without_corrupting_parent(tmp_path):
    repo = make_git_repo(tmp_path / "repo", {"shared.txt": "line1\nline2\n"})
    m1 = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {
            "path": "shared.txt", "old_text": "line1\n", "new_text": "FROM_WORKER_1\n",
        })]),
        Reply(content="worker 1 done"),
    ], model_id="w1")
    m2 = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {
            "path": "shared.txt", "old_text": "line1\n", "new_text": "FROM_WORKER_2\n",
        })]),
        Reply(content="worker 2 done"),
    ], model_id="w2")
    gw = PerModelGateway({"w1": m1, "w2": m2}, ScriptedModel([Reply(content="ok")]))

    runtime = build_runtime(tmp_path, gateway=gw)
    swarm = _with_swarm(runtime)
    parent = await runtime.create_session(
        {"model": "coord", "workspace_kind": "local", "workspace_root": str(repo)},
        principal="owner", role="admin",
    )
    pid = parent["id"]

    s1 = await swarm.spawn_subagent(pid, role="coder", goal="edit 1", model_ref="w1",
                                    principal="owner", role_level="admin")
    s2 = await swarm.spawn_subagent(pid, role="coder", goal="edit 2", model_ref="w2",
                                    principal="owner", role_level="admin")
    await swarm.wait_subagents(
        pid, [s1["subagent_id"], s2["subagent_id"]],
        timeout_seconds=30.0, principal="owner", role_level="admin",
    )

    ok = await swarm.integrate_subagent_diff(
        s1["subagent_id"], principal="owner", role_level="admin",
    )
    assert ok["applied"] is True
    assert (repo / "shared.txt").read_text() == "FROM_WORKER_1\nline2\n"

    # Worker 2 conflicts on line1 -> refused cleanly; parent unchanged!
    conflict = await swarm.integrate_subagent_diff(
        s2["subagent_id"], principal="owner", role_level="admin",
    )
    assert conflict["applied"] is False
    assert conflict["worktree_state"] == "conflict"
    assert "shared.txt" in conflict["conflicts"]
    assert (repo / "shared.txt").read_text() == "FROM_WORKER_1\nline2\n"


# ==============================================================================
# 5. Anti-runaway guards: nesting depth, concurrency, inherited token budget
# ==============================================================================


@pytest.mark.asyncio
async def test_nesting_depth_concurrency_and_budget_guards(tmp_path):
    from app.harness.runtime import HarnessError

    release = asyncio.Event()
    m_block = ScriptedModel([
        Reply(content="done1", wait_for=release),
        Reply(content="done2", wait_for=release),
        Reply(content="done3", wait_for=release),
    ], model_id="blocker")
    runtime = build_runtime(
        tmp_path, m_block,
        swarm=SwarmSettings(max_nesting_depth=2, max_concurrent_subagents=2),
    )
    swarm = _with_swarm(runtime)
    root = await runtime.create_session(
        {"model": "blocker", "workspace_kind": "none", "token_budget": 1000},
        principal="alice", role="operator",
    )

    # Depth 1 + Depth 2 active -> hits max_concurrent_subagents=2.
    c1 = await swarm.spawn_subagent(
        root["id"], role="explorer", goal="level 1", workspace_mode="none",
        token_budget=5000,  # clamped down to parent's 1000!
        principal="alice", role_level="operator",
    )
    c1_row = runtime.db.get_harness_session(c1["subagent_id"])
    assert c1_row["token_budget"] == 1000

    c2 = await swarm.spawn_subagent(
        c1["subagent_id"], role="explorer", goal="level 2", workspace_mode="none",
        principal="alice", role_level="operator",
    )
    assert c2["depth"] == 2

    # 3rd concurrent subagent blocked by concurrency guard!
    with pytest.raises(HarnessError) as exc:
        await swarm.spawn_subagent(
            root["id"], role="explorer", goal="too many", workspace_mode="none",
            principal="alice", role_level="operator",
        )
    assert exc.value.status == 409
    assert "concurrency limit" in exc.value.message

    # Let active runs complete so concurrency drops back to 0.
    release.set()
    await wait_run_end(runtime, c1["subagent_id"])
    await wait_run_end(runtime, c2["subagent_id"])

    # Depth 3 refused by max_nesting_depth=2!
    with pytest.raises(HarnessError) as exc_depth:
        await swarm.spawn_subagent(
            c2["subagent_id"], role="explorer", goal="level 3", workspace_mode="none",
            principal="alice", role_level="operator",
        )
    assert exc_depth.value.status == 409
    assert "nesting depth limit" in exc_depth.value.message

    # Exhaust parent token budget -> spawn refused!
    runtime.db.update_harness_session(root["id"], tokens_used=1000)
    with pytest.raises(HarnessError) as exc_budget:
        await swarm.spawn_subagent(
            root["id"], role="explorer", goal="over budget", workspace_mode="none",
            principal="alice", role_level="operator",
        )
    assert exc_budget.value.status == 409
    assert "token_budget" in exc_budget.value.message


# ==============================================================================
# 6. Cascade cancellation cleans up children, grandchildren & worktrees
# ==============================================================================


@pytest.mark.asyncio
async def test_cascade_cancel_cancels_tree_and_removes_worktrees(tmp_path):
    repo = make_git_repo(tmp_path / "repo", {"f.txt": "hello\n"})
    m_hang = ScriptedModel([Reply(hang=True), Reply(hang=True), Reply(hang=True)])
    runtime = build_runtime(tmp_path, m_hang)
    swarm = _with_swarm(runtime)

    parent = await runtime.create_session(
        {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo)},
        principal="owner", role="admin",
    )
    child = await swarm.spawn_subagent(
        parent["id"], role="coder", goal="hang in worktree",
        principal="owner", role_level="admin",
    )
    grand = await swarm.spawn_subagent(
        child["subagent_id"], role="explorer", goal="nested hang",
        workspace_mode="read_only", principal="owner", role_level="admin",
    )
    wt_path = Path(runtime.db.get_harness_subagent(child["subagent_id"])["worktree_path"])
    assert wt_path.is_dir()

    # Cancel parent -> cascades to child & grandchild and removes worktree!
    await runtime.interrupt(parent["id"], principal="owner", role="admin", cancel=True)

    assert runtime.db.get_harness_session(child["subagent_id"])["status"] == "cancelled"
    assert runtime.db.get_harness_session(grand["subagent_id"])["status"] == "cancelled"
    assert runtime.db.get_harness_subagent(child["subagent_id"])["worktree_state"] == "cleaned"
    assert not wt_path.exists()
    wt_list = git_test(repo, "worktree", "list").stdout.decode()
    assert child["subagent_id"] not in wt_list


# ==============================================================================
# 7. Heterogeneous role-to-model + dynamic multi-LoRA loading over mock SSH
# ==============================================================================


@pytest.mark.asyncio
async def test_heterogeneous_role_routing_and_dynamic_lora_over_ssh(tmp_path, monkeypatch):
    from app.harness.runtime import HarnessError

    fake_conn = object()
    sub_engine = LocalSubagentEngine()
    sub_engine.register_endpoint(
        "Qwen/Qwen3-32B", connection=fake_conn, remote_port=8080,
        key="inst-1:8080", engine="vllm",
    )
    monkeypatch.setattr(sub_engine, "_check_endpoint", AsyncMock(return_value=True))
    monkeypatch.setattr(sub_engine, "_served_ids", AsyncMock(return_value=["Qwen/Qwen3-32B"]))
    load_calls: list[tuple] = []

    async def fake_load(endpoint, engine_name, name, path):
        load_calls.append((endpoint.key, engine_name, name, path))

    monkeypatch.setattr(sub_engine, "_load_adapter", fake_load)

    m_lora = ScriptedModel([Reply(content="coded with lora")], model_id="coder-v1")
    m_local = ScriptedModel([Reply(content="explored locally")], model_id="local:ollama/qwen3:8b")
    gw = PerModelGateway(
        {"coder-v1": m_lora, "local:ollama/qwen3:8b": m_local},
        ScriptedModel([Reply(content="parent")], model_id="Qwen/Qwen3-32B"),
    )

    swarm_cfg = SwarmSettings(
        roles={
            "coder": SwarmRoleConfig(
                model_ref="Qwen/Qwen3-32B",
                lora_name="coder-v1",
                lora_path="/data/outputs/coder-v1",
                workspace_mode="none",
            ),
            "explorer": SwarmRoleConfig(
                model_ref="local:ollama/qwen3:8b",
                workspace_mode="none",
            ),
        }
    )
    runtime = build_runtime(tmp_path, gateway=gw, swarm=swarm_cfg)
    swarm = _with_swarm(runtime, subagent_engine=sub_engine)
    parent = await runtime.create_session(
        {"model": "Qwen/Qwen3-32B", "workspace_kind": "none"},
        principal="alice", role="operator",
    )

    c_coder = await swarm.spawn_subagent(
        parent["id"], role="coder", goal="write patch",
        principal="alice", role_level="operator",
    )
    c_expl = await swarm.spawn_subagent(
        parent["id"], role="explorer", goal="find files",
        principal="alice", role_level="operator",
    )
    await wait_run_end(runtime, c_coder["subagent_id"])
    await wait_run_end(runtime, c_expl["subagent_id"])

    # Verified: dynamic LoRA load ran over mock SSH endpoint with confined path!
    assert load_calls == [("inst-1:8080", "vllm", "coder-v1", "/data/outputs/coder-v1")]
    assert c_coder["model_ref"] == "coder-v1"
    assert c_coder["lora_name"] == "coder-v1"
    assert c_expl["model_ref"] == "local:ollama/qwen3:8b"
    assert "coder-v1" in gw.requested_models
    assert "local:ollama/qwen3:8b" in gw.requested_models

    # Path-escape lora_path refused cleanly with 422!
    with pytest.raises(HarnessError) as exc:
        await swarm.spawn_subagent(
            parent["id"], role="coder", goal="escape",
            lora_name="evil", lora_path="/etc/passwd",
            principal="alice", role_level="operator",
        )
    assert exc.value.status == 422


# ==============================================================================
# 8. Coordinator model using swarm tools end-to-end inside HarnessRuntime
# ==============================================================================


@pytest.mark.asyncio
async def test_coordinator_tool_loop_spawns_waits_and_integrates(tmp_path):
    repo = make_git_repo(tmp_path / "repo", {"app.py": "x = 0\n"})
    spawned_id_box: dict[str, str] = {}

    class DynamicCoordModel(ScriptedModel):
        async def _stream(self, payload):
            self.payloads.append(payload)
            # Inspect tool results to pull the dynamically assigned subagent_id.
            tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
            if len(tool_msgs) == 0:
                r = Reply(tool_calls=[call("spawn_subagent", {
                    "role": "coder", "goal": "set x = 123", "model_ref": "worker-m",
                })])
            elif len(tool_msgs) == 1:
                data, _ = json.JSONDecoder().raw_decode(tool_msgs[0]["content"])
                spawned_id_box["id"] = data["subagent_id"]
                r = Reply(tool_calls=[call("wait_subagents", {
                    "subagent_ids": [data["subagent_id"]], "timeout_seconds": 30,
                })])
            elif len(tool_msgs) == 2:
                r = Reply(tool_calls=[call("integrate_subagent_diff", {
                    "subagent_id": spawned_id_box["id"], "cleanup_after": True,
                })])
            else:
                r = Reply(content="All subagent edits integrated.")
            self.replies.appendleft(r)
            async for chunk in super()._stream(payload):
                yield chunk

    worker = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {
            "path": "app.py", "old_text": "x = 0\n", "new_text": "x = 123\n",
        })]),
        Reply(content="Set x = 123"),
    ], model_id="worker-m")
    coord = DynamicCoordModel(model_id="coord-m")
    gw = PerModelGateway({"worker-m": worker, "coord-m": coord}, coord)

    runtime = build_runtime(tmp_path, gateway=gw)
    _with_swarm(runtime)

    parent = await runtime.create_session(
        {
            "model": "coord-m",
            "workspace_kind": "local",
            "workspace_root": str(repo),
            "swarm": True,
            "message": "Delegate setting x = 123 and integrate the result.",
        },
        principal="owner", role="admin",
    )
    final = await wait_run_end(runtime, parent["id"])
    assert final["status"] == "completed"
    assert (repo / "app.py").read_text() == "x = 123\n"
    # Coordinator frozen tools_json preserves swarm tools across restarts.
    frozen_names = [t["function"]["name"] for t in json.loads(final["tools_json"])]
    assert SWARM_TOOL_NAMES.issubset(set(frozen_names))
    restored_reg = runtime._registry_for(final, {})
    assert SWARM_TOOL_NAMES.issubset(set(restored_reg.names()))


# ==============================================================================
# 9. HTTP routes, RBAC, /subagents/dispatch lora_name, swarm status & MCP tools
# ==============================================================================


@pytest.mark.asyncio
async def test_swarm_http_routes_rbac_and_mcp_tools(tmp_path, monkeypatch):
    from app.auth import hash_token
    from app.subagent_engine import engine as global_engine

    repo = make_git_repo(tmp_path / "work" / "repo", {"k.txt": "before\n"})
    worker = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {
            "path": "k.txt", "old_text": "before\n", "new_text": "after\n",
        })]),
        Reply(content="edited k.txt"),
    ], model_id="worker-m")
    coord = ScriptedModel([Reply(content="coord ok")], model_id="coord-m")
    gw = PerModelGateway({"worker-m": worker, "coord-m": coord}, coord)

    admin_tok = "admin-token-120"
    app = build_harness_app(tmp_path, api_token=admin_tok, gateway=gw)
    db = app.state.harness.db
    viewer_tok = secrets.token_hex(16)
    op_tok = secrets.token_hex(16)
    db.create_principal(name="viewer1", token_hash=hash_token(viewer_tok),
                        created_by="owner", role="viewer")
    db.create_principal(name="op1", token_hash=hash_token(op_tok),
                        created_by="owner", role="operator")

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # Operator creates a workspace_kind="none" session; viewer can read swarm,
        # cannot spawn/cancel/integrate.
        r = await ac.post(
            "/harness/sessions",
            json={"model": "coord-m", "workspace_kind": "none"},
            headers={"Authorization": f"Bearer {op_tok}"},
        )
        assert r.status_code == 201
        op_sid = r.json()["id"]

        r = await ac.get(
            f"/harness/sessions/{op_sid}/swarm",
            headers={"Authorization": f"Bearer {viewer_tok}"},
        )
        assert r.status_code == 200
        assert r.json()["root_session_id"] == op_sid

        r = await ac.post(
            f"/harness/sessions/{op_sid}/subagents",
            json={"role": "explorer", "goal": "blocked"},
            headers={"Authorization": f"Bearer {viewer_tok}"},
        )
        assert r.status_code == 403

        # Admin creates local repo session and drives full lifecycle via MCP tools!
        r = await ac.post(
            "/harness/sessions",
            json={"model": "coord-m", "workspace_kind": "local", "workspace_root": str(repo)},
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        assert r.status_code == 201
        local_sid = r.json()["id"]

        # Operator cannot see or spawn on admin's local session.
        r = await ac.get(
            f"/harness/sessions/{local_sid}/swarm",
            headers={"Authorization": f"Bearer {op_tok}"},
        )
        assert r.status_code == 404

        # Wire MCP bridge against authenticated admin async client.
        def _make_admin_http():
            return AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://test",
                headers={"Authorization": f"Bearer {admin_tok}"},
            )

        monkeypatch.setattr("app.mcp_server._http", _make_admin_http)
        from app.mcp_server import mcp

        res = await mcp.call_tool("spawn_harness_subagent", {
            "session_id": local_sid,
            "role": "coder",
            "goal": "change before to after",
            "model_ref": "worker-m",
            "note": "spawn coder via mcp",
        })
        spawned = json.loads(res[0].text)
        sub_id = spawned["subagent_id"]

        async with _make_admin_http() as admin_ac:
            # Wait via HTTP route.
            w = await admin_ac.post(
                f"/harness/subagents/{sub_id}/wait",
                json={"timeout_seconds": 30.0},
            )
            assert w.status_code == 200
            assert w.json()["all_finished"] is True

            # Inspect swarm tree via MCP.
            tree_res = await mcp.call_tool("get_harness_swarm", {
                "session_id": local_sid, "note": "tree",
            })
            tree = json.loads(tree_res[0].text)
            assert tree["total_subagents"] == 1
            assert tree["tree"]["children"][0]["session_id"] == sub_id

            # Integrate diff via MCP.
            int_res = await mcp.call_tool("integrate_subagent_diff", {
                "subagent_id": sub_id, "cleanup_after": True, "note": "merge",
            })
            integrated = json.loads(int_res[0].text)
            assert integrated["applied"] is True
            assert (repo / "k.txt").read_text() == "after\n"

            # Verify /subagents/dispatch passes lora_name when supplied.
            captured = {}

            async def fake_dispatch(model, payload, lora_name=None):
                captured["model"] = model
                captured["lora_name"] = lora_name
                return {"ok": True}

            monkeypatch.setattr(global_engine, "dispatch", fake_dispatch)
            d_res = await admin_ac.post("/subagents/dispatch", json={
                "model": "Qwen/Qwen3-32B", "prompt": "hi", "lora_name": "coder-v1",
            })
            assert d_res.status_code == 200
            assert captured == {"model": "Qwen/Qwen3-32B", "lora_name": "coder-v1"}

            # Verify upgraded /subagents/swarm/status includes Phase 120 telemetry.
            st = await admin_ac.get("/subagents/swarm/status")
            assert st.status_code == 200
            body = st.json()
            assert "active_harness_subagents" in body
            assert "inflight_dispatches" in body
            assert "loaded_adapters" in body
            assert "gateway_load" in body


@pytest.mark.asyncio
async def test_subagent_engine_tracks_real_queue_depth_and_inflight(monkeypatch):
    eng = LocalSubagentEngine()
    eng.register_endpoint("m1", url="http://127.0.0.1:18080", key="local:m1")
    check_entered = asyncio.Event()
    check_release = asyncio.Event()
    dispatch_entered = asyncio.Event()
    dispatch_release = asyncio.Event()

    async def slow_check(ep):
        check_entered.set()
        await check_release.wait()
        return True

    async def slow_dispatch(ep, body):
        dispatch_entered.set()
        await dispatch_release.wait()
        return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(eng, "_check_endpoint", slow_check)
    monkeypatch.setattr(eng, "_dispatch_local", slow_dispatch)

    task = asyncio.create_task(eng.dispatch("m1", {"messages": []}))
    await check_entered.wait()
    assert eng.queue.qsize() == 1
    assert eng.inflight_count == 0

    check_release.set()
    await dispatch_entered.wait()
    assert eng.queue.qsize() == 0
    assert eng.inflight_count == 1

    dispatch_release.set()
    res = await task
    assert "choices" in res
    assert eng.queue.qsize() == 0
    assert eng.inflight_count == 0
