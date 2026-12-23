"""Phase 123: Immutable Agent Run Capsules, Automated Model Shootout Evals &
Secret-Redacting Self-Distillation Dataset Bridge.

All tests run 100% offline against mocks (zero live spend, zero network).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.mcp_server as mcp_server
from app.agent_capsules import (
    compute_agent_capsule_sha256,
    export_capsule_markdown,
    verify_agent_capsule_integrity,
)
from app.harness.distill_export import redact_secrets
from app.harness.eval_runner import compute_scorecard
from tests.harness_support import (
    FakeGateway,
    Reply,
    ScriptedModel,
    build_harness_app,
    call,
    isolate_home,
    make_git_repo,
)
from tests.test_reconcile import launch_connected

OWNER = "owner-token-phase-123"


def _wait_session(client: TestClient, sid: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        view = client.get(f"/harness/sessions/{sid}").json()
        if view["status"] in ("completed", "failed", "paused", "cancelled") and not view["running"]:
            return view
        time.sleep(0.02)
    raise AssertionError(f"session {sid} never settled")


def _wait_eval(client: TestClient, eval_id: str, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ev = client.get(f"/harness/evals/{eval_id}").json()
        if ev["status"] in ("completed", "failed", "cancelled") and not ev["running"]:
            return ev
        time.sleep(0.03)
    raise AssertionError(f"eval {eval_id} never settled")


class MultiModelGateway(FakeGateway):
    """Routes each requested model_ref to its own ScriptedModel so a shootout
    can pit a passing model against a failing model head-to-head."""

    def __init__(self, models_by_ref: dict[str, ScriptedModel]):
        first = next(iter(models_by_ref.values()))
        super().__init__(first)
        self._models = models_by_ref

    async def plan(self, requested, *, affinity=None, principal=None, wake=False):
        from app.gateway_router import Attempt, Plan
        self.plan_calls.append({"requested": requested, "affinity": affinity,
                                "principal": principal})
        chosen = self._models.get(requested, self.model)
        att = Attempt(
            client=chosen,
            port=self.port,
            upstream_model=requested,
            kind=self.kind,
            label=f"instance:{requested}",
            instance_id=self.instance_id,
            task_id=self.task_id,
        )
        return Plan(requested=requested, attempts=[att], how="multi-fake")


# ==============================================================================
# 1. Immutable Agent Run Capsules, truthful nulls, export & SHA-256 tamper check
# ==============================================================================


def test_agent_capsule_auto_seal_explicit_seal_export_and_tamper_detection(
    tmp_path, monkeypatch
):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([Reply(content="All set without running tests.")])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        # 1) Normal session auto-seals a capsule on completion.
        created = client.post("/harness/sessions", json={
            "model": "qwen3-8b",
            "message": "Summarize this architecture.",
        })
        assert created.status_code == 201, created.text
        sid = created.json()["id"]
        view = _wait_session(client, sid)
        assert view["status"] == "completed"

        listed = client.get("/agent-capsules", params={"session_id": sid})
        assert listed.status_code == 200
        caps = listed.json()["capsules"]
        assert len(caps) == 1
        cap = caps[0]
        assert cap["integrity_ok"] is True
        assert cap["session_id"] == sid
        assert cap["goal_prompt"] == "Summarize this architecture."
        # Hard rule: verification never ran -> MUST be None, never False!
        assert cap["verification_passed"] is None
        assert cap["hf_commit_sha"] is None
        assert cap["metrics"]["turns"] == 1
        assert cap["metrics"]["tool_call_error_rate"] is None

        # 2) Explicit seal-capsule + JSON & Markdown export.
        sealed = client.post(
            f"/harness/sessions/{sid}/seal-capsule",
            json={"verification_command": "pytest -q", "verification_passed": True},
        )
        assert sealed.status_code == 201, sealed.text
        cap2 = sealed.json()["capsule"]
        assert cap2["id"] != cap["id"]
        assert cap2["verification_passed"] is True
        assert cap2["integrity_ok"] is True

        exp_json = client.get(f"/agent-capsules/{cap2['id']}/export", params={"format": "json"})
        assert exp_json.status_code == 200
        assert exp_json.json()["integrity_ok"] is True

        exp_md = client.get(f"/agent-capsules/{cap2['id']}/export", params={"format": "markdown"})
        assert exp_md.status_code == 200
        assert "VERIFIED" in exp_md.text
        assert "PASSED" in exp_md.text
        assert cap2["capsule_sha256"] in exp_md.text

        # 3) Tamper directly in SQLite -> SHA-256 verification detects it immediately!
        db_path = application.state.settings.db_path
        con = sqlite3.connect(db_path)
        try:
            con.execute(
                "UPDATE agent_capsules SET goal_prompt = ? WHERE id = ?",
                ("TAMPERED PROMPT", cap2["id"]),
            )
            con.commit()
        finally:
            con.close()

        tampered = client.get(f"/agent-capsules/{cap2['id']}").json()["capsule"]
        assert tampered["integrity_ok"] is False
        assert "integrity check failed" in tampered["integrity_error"]

        # Exporting a tampered capsule to a training dataset is REFUSED (409)!
        refused = client.post("/agent-capsules/export-dataset", json={
            "capsule_ids": [cap2["id"]],
            "format": "sharegpt_tools",
            "dataset_name": "tampered.jsonl",
        })
        assert refused.status_code == 409
        assert "tampered" in refused.json()["detail"].lower()


def test_local_capsules_are_admin_only_visible(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo", {"a.py": "1\n"})
    model = ScriptedModel([Reply(content="ok"), Reply(content="ok")])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        viewer_tok = client.post("/principals", json={"name": "viewer1", "role": "viewer"}).json()["token"]
        # Local workspace session -> admin-only capsule.
        s_local = client.post("/harness/sessions", json={
            "model": "m", "workspace_kind": "local",
            "workspace_root": str(repo), "message": "hi",
        }).json()["id"]
        _wait_session(client, s_local)
        # No-workspace session -> visible to viewer.
        s_none = client.post("/harness/sessions", json={
            "model": "m", "message": "hello",
        }).json()["id"]
        _wait_session(client, s_none)

        admin_caps = client.get("/agent-capsules").json()["capsules"]
        local_cap_id = next(c["id"] for c in admin_caps if c["session_id"] == s_local)
        none_cap_id = next(c["id"] for c in admin_caps if c["session_id"] == s_none)

        vh = {"Authorization": f"Bearer {viewer_tok}"}
        viewer_caps = client.get("/agent-capsules", headers=vh).json()["capsules"]
        viewer_ids = {c["id"] for c in viewer_caps}
        assert none_cap_id in viewer_ids
        assert local_cap_id not in viewer_ids
        assert client.get(f"/agent-capsules/{local_cap_id}", headers=vh).status_code == 404


# ==============================================================================
# 2. Automated 2-Model Shootout on a real git repo + truthful scorecard + DPO
# ==============================================================================


def test_shootout_two_models_isolated_worktrees_scorecard_and_dpo_export(
    tmp_path, monkeypatch
):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(
        tmp_path / "work" / "shootout-repo",
        {"calc.py": "def add(a, b):\n    return a - b\n"},
    )
    # Candidate A fixes the bug cleanly; Candidate B introduces a wrong edit.
    model_a = ScriptedModel([
        Reply(
            reasoning="The add function subtracts instead of adding.",
            tool_calls=[call("write_file", {
                "path": "calc.py",
                "content": "def add(a, b):\n    return a + b\n",
            }, id="a1")],
        ),
        Reply(content="Fixed calc.add to return a + b."),
    ])
    model_b = ScriptedModel([
        Reply(
            reasoning="Maybe multiply them?",
            tool_calls=[call("write_file", {
                "path": "calc.py",
                "content": "def add(a, b):\n    return a * b\n",
            }, id="b1")],
        ),
        Reply(content="Changed calc.add to multiply."),
    ])
    application = build_harness_app(tmp_path, model_a, api_token=OWNER)
    # The adapter answers to its own name; the bare base model must never be
    # asked in its place (phase 134: it was).
    gateway = application.state.harness.gateway = MultiModelGateway({
        "model-smart": model_a,
        "coder-v1": model_b,
        "model-weak": ScriptedModel([]),
    })
    application.state.datasets_root = tmp_path / "data"
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        # Both are served on an instance with a price, so the runs have a cost.
        gateway.instance_id = launch_connected(client)[1]
        resp = client.post("/harness/evals", json={
            "name": "calc-fix-shootout",
            "workspace_root": str(repo),
            "tasks": [{
                "task_id": "fix_add",
                "goal": "Fix calc.add(a, b) in calc.py so add(2, 3) returns 5.",
                "verification_command": "python3 -c 'import calc; assert calc.add(2, 3) == 5'",
            }],
            "candidates": [
                {"label": "smart-32b", "model_ref": "model-smart"},
                {"label": "weak-8b", "model_ref": "model-weak", "lora_name": "coder-v1"},
            ],
            "max_steps_per_task": 6,
            "budget_usd_cap": 5.0,
        })
        assert resp.status_code == 201, resp.text
        eval_id = resp.json()["id"]

        done = _wait_eval(client, eval_id)
        assert done["status"] == "completed"
        assert len(done["runs"]) == 2

        # Parent git repo was NEVER mutated, and all temporary worktrees were cleaned!
        assert (repo / "calc.py").read_text() == "def add(a, b):\n    return a - b\n"
        wt_dir = application.state.harness.scratch_root / "worktrees"
        assert not wt_dir.exists() or list(wt_dir.iterdir()) == []

        # Truthful comparative scorecard:
        by_label = {row["label"]: row for row in done["scorecard"]}
        smart = by_label["smart-32b"]
        weak = by_label["weak-8b"]
        assert smart["verified_count"] == 1
        assert smart["pass_rate"] == 1.0
        assert smart["tool_validity_rate"] == 1.0
        assert smart["total_cost_usd"] > 0
        assert smart["cost_per_solved_task"] == smart["total_cost_usd"]

        assert weak["verified_count"] == 0
        assert weak["failed_count"] == 1
        assert weak["pass_rate"] == 0.0
        assert weak["total_cost_usd"] > 0
        # Hard rule: 0 solved -> cost_per_solved_task MUST be None, never $0 or ZeroDivisionError!
        assert weak["cost_per_solved_task"] is None

        # Both child capsules exist, are SHA-256 verified, and hold their final git patches!
        caps = client.get("/agent-capsules", params={"eval_id": eval_id}).json()["capsules"]
        assert len(caps) == 2
        assert all(c["integrity_ok"] for c in caps)
        cap_smart = next(c for c in caps if c["candidate_label"] == "smart-32b")
        cap_weak = next(c for c in caps if c["candidate_label"] == "weak-8b")
        assert cap_smart["verification_passed"] is True
        assert cap_weak["verification_passed"] is False
        # The list says how long a patch is; one capsule read by id has it.
        for listed, line in ((cap_smart, "+    return a + b"), (cap_weak, "+    return a * b")):
            whole = client.get(f"/agent-capsules/{listed['id']}").json()["capsule"]
            assert line in whole["final_git_patch"]
            assert listed["final_git_patch_chars"] == len(whole["final_git_patch"])
            assert listed["trajectory_turns"] == len(whole["trajectory"]) > 0
            assert not {"trajectory", "final_git_patch"} & set(listed)

        # Export DPO pairs from the shootout capsules -> pairs smart (chosen) vs weak (rejected)!
        dpo = client.post("/agent-capsules/export-dataset", json={
            "capsule_ids": [cap_smart["id"], cap_weak["id"]],
            "format": "dpo_pairs",
            "include_reasoning": True,
            "destination": "local",
            "dataset_name": "calc-dpo.jsonl",
        })
        assert dpo.status_code == 200, dpo.text
        dpo_body = dpo.json()
        assert dpo_body["stats"]["exported_rows"] == 1
        assert dpo_body["recipe"]["auto_enqueued"] is False
        assert len(dpo_body["recipe"]["stages"]) == 4
        assert "rl: dpo" in dpo_body["recipe"]["stages"][0]["axolotl_config_yaml"]

        lines = Path(dpo_body["path"]).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        pair = json.loads(lines[0])
        assert pair["metadata"]["chosen_capsule_id"] == cap_smart["id"]
        assert pair["metadata"]["rejected_capsule_id"] == cap_weak["id"]
        assert "<think>" in pair["chosen"][1]["content"]


def test_shootout_budget_cap_stops_a_run_and_skips_the_rest(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo-cap", {"x.py": "1\n"})
    model = ScriptedModel([Reply(hang=True), Reply(content="second")])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    gateway = application.state.harness.gateway = FakeGateway(model, kind="instance")
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        gateway.instance_id = launch_connected(client)[1]
        resp = client.post("/harness/evals", json={
            "name": "budget-cap-test",
            "workspace_root": str(repo),
            "tasks": [{"goal": "noop"}],
            "candidates": [
                {"label": "c1", "model_ref": "m1"},
                {"label": "c2", "model_ref": "m2"},
            ],
            "budget_usd_cap": 0.0001,          # half a second of this instance
        })
        assert resp.status_code == 201, resp.text
        done = _wait_eval(client, resp.json()["id"])
        first, second = done["runs"]
        assert (first["status"], second["status"]) == ("failed", "skipped_budget")
        assert first["error"] == "stopped: the cap of $0.0001 was reached"
        assert first["estimated_cost_usd"] >= 0.0001
        assert client.get(f"/harness/sessions/{first['session_id']}").json()["status"] == "cancelled"


def test_shootout_replay_from_source_capsule_and_cancel(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "repo-replay", {"v.txt": "0\n"})
    model = ScriptedModel([
        Reply(content="original run"),
        Reply(content="replay cand A"),
        Reply(content="replay cand B"),
        Reply(hang=True),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        # 1) Create & seal a source capsule.
        sid = client.post("/harness/sessions", json={
            "model": "m0", "workspace_kind": "local",
            "workspace_root": str(repo), "message": "Check v.txt",
        }).json()["id"]
        _wait_session(client, sid)
        src_cap = client.post(
            f"/harness/sessions/{sid}/seal-capsule",
            json={"verification_command": "test -f v.txt", "verification_passed": True},
        ).json()["capsule"]

        # 2) Replay that source capsule across 2 candidates!
        rep = client.post("/harness/evals", json={
            "name": "capsule-replay",
            "workspace_root": str(repo),
            "source_capsule_ids": [src_cap["id"]],
            "candidates": [
                {"label": "cand-a", "model_ref": "m1"},
                {"label": "cand-b", "model_ref": "m2"},
            ],
        })
        assert rep.status_code == 201, rep.text
        done = _wait_eval(client, rep.json()["id"])
        assert done["status"] == "completed"
        child_caps = client.get(
            "/agent-capsules", params={"eval_id": done["id"]}
        ).json()["capsules"]
        assert len(child_caps) == 2
        assert all(c["parent_capsule_id"] == src_cap["id"] for c in child_caps)
        assert all(c["verification_passed"] is True for c in child_caps)

        # 3) Start a hanging shootout and cancel it cleanly via POST /harness/evals/{id}/cancel!
        hanging = client.post("/harness/evals", json={
            "name": "cancel-me",
            "workspace_root": str(repo),
            "tasks": [{"goal": "hang forever"}],
            "candidates": [
                {"label": "h1", "model_ref": "m1"},
                {"label": "h2", "model_ref": "m2"},
            ],
        })
        assert hanging.status_code == 201
        hid = hanging.json()["id"]
        time.sleep(0.1)
        cancelled = client.post(f"/harness/evals/{hid}/cancel")
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["status"] == "cancelled"


# ==============================================================================
# 3. Secret-Redacting Dataset Export & `mountpoint -q` Remote Persistent Guard
# ==============================================================================


def test_secret_redaction_regression_and_remote_mountpoint_guard(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    secret_bearer = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9_fake_jwt_token"
    secret_anth = "sk-ant-api03-SECRETANTHROPICKEY123456"
    secret_openai = "sk-proj-SECRETOPENAIKEY1234567890ABCD"
    secret_hf = "hf_SecretHuggingFaceToken12345"
    secret_env = "lmb_secret_lambda_key_98765"
    monkeypatch.setenv("HF_TOKEN", secret_hf)

    leaky_reply = (
        f"Used Authorization: Bearer {secret_bearer}\n"
        f"Anthropic: {secret_anth}\n"
        f"OpenAI: {secret_openai}\n"
        f"HF: {secret_hf}\n"
        f"LAMBDA_API_KEY={secret_env}\n"
        f"Owner token: {OWNER}\n"
    )
    model = ScriptedModel([Reply(content=leaky_reply)])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    application.state.datasets_root = tmp_path / "data"
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        sid = client.post("/harness/sessions", json={
            "model": "qwen3-8b",
            "message": "Inspect auth config.",
        }).json()["id"]
        _wait_session(client, sid)

        sealed = client.post(
            f"/harness/sessions/{sid}/seal-capsule",
            json={"verification_command": "true", "verification_passed": True},
        ).json()["capsule"]

        # 1) Local ShareGPT export redacts EVERY single secret before writing!
        exp = client.post("/agent-capsules/export-dataset", json={
            "capsule_ids": [sealed["id"]],
            "format": "sharegpt_tools",
            "only_verified_passing": True,
            "destination": "local",
            "dataset_name": "redacted-sft.jsonl",
        })
        assert exp.status_code == 200, exp.text
        body = exp.json()
        assert body["redactions"] >= 6
        written_text = Path(body["path"]).read_text(encoding="utf-8")
        for secret in (secret_bearer, secret_anth, secret_openai, secret_hf, secret_env, OWNER):
            assert secret not in written_text, f"SECRET LEAKED INTO DATASET: {secret}"
        assert "[REDACTED]" in written_text

        # 2) Remote persistent export enforces `mountpoint -q`!
        _, iid = launch_connected(client)
        conn = client.app.state.orchestrator.connections[iid]
        mount_commands: list[str] = []
        mounted_flag = {"ok": False}

        class _FakeRes:
            def __init__(self, code: int):
                self.exit_status = code
                self.stdout = ""
                self.stderr = ""

        async def fake_run(cmd: str, **kwargs):
            mount_commands.append(cmd)
            if "mountpoint -q" in cmd:
                return _FakeRes(0 if mounted_flag["ok"] else 1)
            return _FakeRes(0)

        conn.run = fake_run

        # Unmounted persistent filesystem -> REFUSED (409), ZERO bytes written!
        unmounted = client.post("/agent-capsules/export-dataset", json={
            "capsule_ids": [sealed["id"]],
            "format": "openai_messages",
            "destination": "remote",
            "instance_id": iid,
            "dataset_name": "remote-sft.jsonl",
        })
        assert unmounted.status_code == 409
        assert "mountpoint -q" in unmounted.json()["detail"]
        assert any("mountpoint -q /lambda/nfs/manifold-data" in c for c in mount_commands)
        assert "/lambda/nfs/manifold-data/datasets/remote-sft.jsonl" not in conn.ssh_connection().sftp_files

        # Mounted persistent filesystem -> succeeds & writes secret-free JSONL over SFTP!
        mounted_flag["ok"] = True
        uploaded = client.post("/agent-capsules/export-dataset", json={
            "capsule_ids": [sealed["id"]],
            "format": "openai_messages",
            "destination": "remote",
            "instance_id": iid,
            "dataset_name": "remote-sft.jsonl",
        })
        assert uploaded.status_code == 200, uploaded.text
        assert uploaded.json()["path"] == "/lambda/nfs/manifold-data/datasets/remote-sft.jsonl"
        remote_bytes = conn.ssh_connection().sftp_files[
            "/lambda/nfs/manifold-data/datasets/remote-sft.jsonl"
        ].decode("utf-8")
        for secret in (secret_bearer, secret_anth, secret_openai, secret_hf, secret_env, OWNER):
            assert secret not in remote_bytes


# ==============================================================================
# 4. RBAC & Phase 123 HTTP-only MCP tools
# ==============================================================================


def test_phase_123_rbac_and_mcp_tools(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "mcp-repo", {"f.txt": "hi\n"})
    model = ScriptedModel([Reply(content="done"), Reply(content="a"), Reply(content="b")])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    application.state.datasets_root = tmp_path / "data"
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        viewer_tok = client.post("/principals", json={"name": "viewer1", "role": "viewer"}).json()["token"]
        vh = {"Authorization": f"Bearer {viewer_tok}"}
        sid = client.post("/harness/sessions", json={"model": "m", "message": "go"}).json()["id"]
        _wait_session(client, sid)

        # Viewer can list capsules/evals, refused seal/shootout/export (403).
        assert client.get("/agent-capsules", headers=vh).status_code == 200
        assert client.get("/harness/evals", headers=vh).status_code == 200
        assert client.post(f"/harness/sessions/{sid}/seal-capsule", json={}, headers=vh).status_code == 403
        assert client.post("/harness/evals", json={
            "name": "x", "workspace_root": str(repo),
            "tasks": [{"goal": "g"}],
            "candidates": [{"label": "a", "model_ref": "m"}, {"label": "b", "model_ref": "m"}],
        }, headers=vh).status_code == 403
        assert client.post("/agent-capsules/export-dataset", json={
            "capsule_ids": ["ac_1"], "dataset_name": "x.jsonl",
        }, headers=vh).status_code == 403

        # Exercise all 5 Phase 123 MCP tools strictly over ASGI HTTP transport.
        transport = httpx.ASGITransport(app=application)
        mcp_http = httpx.AsyncClient(
            transport=transport, base_url="http://test", headers=headers
        )
        monkeypatch.setattr(mcp_server, "_http", lambda: mcp_http)

        async def _exercise():
            try:
                sealed = await mcp_server.seal_agent_capsule(
                    sid, verification_command="true", verification_passed=True, note="seal via mcp"
                )
                cid = sealed["capsule"]["id"]
                listed = await mcp_server.list_agent_capsules(session_id=sid, note="list via mcp")
                assert any(c["id"] == cid for c in listed["capsules"])
                exp = await mcp_server.export_capsules_to_dataset(
                    [cid], "mcp-export.jsonl", format="openai_messages", note="export via mcp"
                )
                assert exp["stats"]["exported_rows"] == 1
                ev = await mcp_server.run_model_shootout(
                    name="mcp-shootout",
                    workspace_root=str(repo),
                    tasks=[{"goal": "say hi"}],
                    candidates=[
                        {"label": "a", "model_ref": "m1"},
                        {"label": "b", "model_ref": "m2"},
                    ],
                    note="shootout via mcp",
                )
                for _ in range(200):
                    got = await mcp_server.get_model_shootout(ev["id"], note="get shootout")
                    if got["status"] == "completed" and not got["running"]:
                        break
                    await asyncio.sleep(0.03)
                assert got["id"] == ev["id"]
                assert got["status"] == "completed"
            finally:
                await mcp_http.aclose()

        asyncio.run(_exercise())
