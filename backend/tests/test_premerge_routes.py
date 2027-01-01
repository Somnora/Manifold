"""Pre-merge fix pass, routes group: one regression test per defect an
independent review confirmed in phases 113b, 114 and 115.

Everything here runs against mocks (MockLambdaClient, MockGCPProvider,
FixtureInspector). Zero network, zero spend. The finding ids in the
section headers are the review's.
"""

import ast
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Guardrails
from app.run_capsules import (build_capsule_snapshot, capsule_markdown,
                              model_pin)
from tests.conftest import make_settings, wait_for_launch_status
from tests.test_model_deploy import (connected, counts, deploy_client,
                                     write_policy)
from tests.test_parallel_dispatch import wait_task

H100_CARD_MIB = 81559           # what nvidia-smi reports for one 80 GB H100
GIB = 1024                      # MiB


def capsule_of(client, capsule_id: str) -> dict:
    return client.get(f"/run-capsules/{capsule_id}").json()["capsule"]


def export_md(client, capsule_id: str) -> str:
    return client.get(f"/run-capsules/{capsule_id}/export",
                      params={"format": "md"}).text


def candidate_for(plan: dict, instance_id: str) -> dict:
    return next(c for c in plan["candidates"]
                if c["instance_id"] == instance_id)


def sample(client, instance_id: str, *, used_mib: int, total_mib: int,
           gpu_count: int = 1, gpu_name: str = "NVIDIA H100 PCIe") -> None:
    """One fresh whole-box telemetry row, as the dispatcher writes it: the
    VRAM columns are the MAX across the box's cards."""
    client.app.state.orchestrator.db.record_telemetry_sample(
        instance_id, gpu_name=gpu_name, vram_used_mib=used_mib,
        vram_total_mib=total_mib, util_pct=0, gpu_count=gpu_count)


# =============================================================================
# guards-rbac#1: a supplied plan was validated AFTER the launch it paid for
# =============================================================================


def test_a_supplied_plan_with_a_bad_model_path_is_refused_before_any_launch(
        tmp_path):
    with deploy_client(tmp_path) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        assert plan["hardware"]["kind"] == "launch"
        for bad in ("/workspace/ephemeral/models/x",
                    "/data/models/../../root/x"):
            plan["parameters"]["model_id"] = bad
            before = counts(client)
            resp = client.post("/models/deploy", json={
                "plan": plan, "purpose": "p", "auto_launch": True})
            assert resp.status_code == 422, resp.text
            # No launch row: nothing boots, nothing bills, no slot is held.
            assert counts(client) == before, bad


def test_a_supplied_plan_with_unusable_regions_is_refused_not_crashed(
        tmp_path):
    """A supplied plan is data the caller may have edited. Region and price
    fields that are not what /models/plan returns are ignored, so the
    request ends in a refusal and nothing is launched."""
    with deploy_client(tmp_path) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        plan["hardware"]["regions_with_capacity"] = "us-west-1"
        plan["hardware"]["regions_offered"] = [None, 7, ""]
        plan["hardware"]["price_usd_per_hour"] = "cheap"
        before = counts(client)
        resp = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "auto_launch": True})
        assert resp.status_code == 422, resp.text
        assert "region" in resp.json()["detail"]
        assert counts(client) == before


# =============================================================================
# truthfulness#4: the capsule called a commit "the pin" that was not the pin
# =============================================================================


def test_model_pin_keeps_what_is_served_apart_from_what_was_inspected():
    served, moved = "a" * 40, "b" * 40
    # A commit revision IS what the server loads, whatever main is now.
    pin = model_pin(revision=served, inspected_sha=moved)
    assert pin == {"hf_commit_sha": served, "hf_main_sha": moved,
                   "revision": served, "revision_pinned": True}
    # ... and still is when the lookup did not answer at deploy time.
    assert model_pin(revision=served, inspected_sha=None)[
        "hf_commit_sha"] == served
    # A branch or tag can move: not a pin, and its commit is not known.
    for moving in ("main", "v1.0"):
        pin = model_pin(revision=moving, inspected_sha=moved)
        assert pin["revision_pinned"] is False
        assert pin["hf_commit_sha"] is None
        assert pin["revision"] == moving
    # No revision: the server downloads main; that is what main was.
    pin = model_pin(revision=None, inspected_sha=moved)
    assert pin["hf_commit_sha"] == moved and pin["revision_pinned"] is False
    # A local path has no commit at all.
    pin = model_pin(revision=served, inspected_sha=None, local=True)
    assert pin["hf_commit_sha"] is None and pin["revision_pinned"] is False


def test_a_supplied_plan_never_exports_another_commit_as_the_pin(tmp_path):
    """The plan pins Qwen's commit; the model id was then edited, so the
    fresh lookup returns a different sha. The export must name the commit
    the server is told to load, not the one the lookup saw."""
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        pinned = plan["parameters"]["revision"]
        plan["parameters"]["model_id"] = "mistralai/Mistral-7B-Instruct-v0.3"
        resp = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "target_instance_id": iid})
        assert resp.status_code == 202, resp.text
        capsule_id = resp.json()["task"]["capsule_id"]
        model = capsule_of(client, capsule_id)["snapshot"]["model"]
        assert model["revision"] == pinned
        assert model["hf_commit_sha"] == pinned
        assert model["revision_pinned"] is True
        inspected = model["hf_main_sha"]
        assert inspected and inspected != pinned
        md = export_md(client, capsule_id)
        assert f"`{pinned}` (the server is pinned to it)" in md
        assert inspected not in md


def test_a_branch_revision_is_not_recorded_or_exported_as_a_pin(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        plan["parameters"]["revision"] = "main"
        resp = client.post("/models/deploy", json={
            "plan": plan, "purpose": "p", "target_instance_id": iid})
        assert resp.status_code == 202, resp.text
        capsule_id = resp.json()["task"]["capsule_id"]
        model = capsule_of(client, capsule_id)["snapshot"]["model"]
        assert model["revision"] == "main"
        assert model["revision_pinned"] is False
        assert model["hf_commit_sha"] is None
        md = export_md(client, capsule_id)
        assert "pinned to it" not in md
        assert "`main` (a branch or tag, not a commit" in md


def test_an_export_judges_the_pin_from_the_revision_not_a_stored_flag():
    """Capsules are append-only, so one written before this fix keeps its
    wrong flag forever. The export must still not repeat the claim."""
    lines = capsule_markdown({
        "id": "cap_x", "task_id": "t", "created_at": "now",
        "parent_capsule_id": None, "capsule_sha256": "0" * 64,
        "integrity_verified": True, "result": None,
        "snapshot": {
            "template": {"name": "vllm-serve", "rendered_sha256": "0" * 64,
                         "image_ref": "img", "image_digest": None,
                         "rendered_yaml": "name: vllm-serve\n"},
            "environment": {}, "parameters": {},
            "model": {"model_id": "m/m", "source": "huggingface",
                      "hf_commit_sha": "c" * 40, "revision": "main",
                      "revision_pinned": True},
        },
    })
    assert "pinned to it" not in lines
    assert "c" * 40 not in lines


# =============================================================================
# guards-rbac#2, data-integrity#0: replay dropped a deploy's launch binding
# guards-rbac#6, data-integrity#4: replay skipped the port-collision refusal
# =============================================================================


def _launch_bound_capsule(client, launch_id: str) -> dict:
    """A deploy-shaped task and capsule bound to `launch_id`, queued the
    way /models/deploy queues one with auto_launch."""
    state = client.app.state
    template = state.dispatcher.templates["vllm-serve"]
    from app.dispatcher import coerce_parameters
    parameters = coerce_parameters(template, {"model_id": "Qwen/Qwen3-8B"})
    model = {"model_id": "Qwen/Qwen3-8B", "served_ref": "Qwen/Qwen3-8B",
             "source": "fixture", "purpose": "p",
             **model_pin(revision=None, inspected_sha="d" * 40)}
    snapshot = build_capsule_snapshot(
        template=template, parameters=parameters, filesystem="<filesystem>",
        auto_manage=False, gpu_type=None, provider="lambda",
        region="us-east-1", target_instance_id=None, dependency_graph=[],
        created_by=None, code_revision=None, input_artifacts=[],
        model_source=model, target_launch_id=launch_id)
    task_id = state.queue.enqueue(
        template="vllm-serve", parameters=parameters,
        target_launch_id=launch_id, capsule_snapshot=snapshot)
    return state.queue.get(task_id)


def test_replay_of_a_launch_bound_deploy_keeps_the_launch_binding(tmp_path):
    with deploy_client(tmp_path) as client:
        db = client.app.state.orchestrator.db
        # A launch that is still coming up: its task waits for it.
        launch_id = db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1", filesystem="",
            connection_mode="direct-ssh", hourly_rate_cents=129)
        source = _launch_bound_capsule(client, launch_id)
        # A box connected by hand, free, with the port open: exactly where
        # an unbound replay would land.
        other = connected(client)

        replay = client.post(f"/run-capsules/{source['capsule_id']}/replay")
        assert replay.status_code == 202, replay.text
        task, child = replay.json()["task"], replay.json()["capsule"]
        assert task["target_launch_id"] == launch_id
        assert task["target_instance_id"] is None
        env = child["snapshot"]["environment"]
        assert env["target_launch_id"] == launch_id
        # The model provenance block rides along instead of being dropped.
        assert child["snapshot"]["model"] == capsule_of(
            client, source["capsule_id"])["snapshot"]["model"]

        # Many dispatcher ticks later it is still waiting for ITS launch.
        time.sleep(0.4)
        waiting = client.get(f"/tasks/{task['id']}").json()
        assert waiting["status"] == "queued", waiting
        assert waiting["instance_id"] != other

        # Once the launch has ended there is nothing to pin to: refused,
        # never moved to another machine.
        db.update_launch(launch_id, status="terminated")
        refused = client.post(f"/run-capsules/{source['capsule_id']}/replay")
        assert refused.status_code == 409, refused.text
        assert launch_id in refused.json()["detail"]
        assert "terminated" in refused.json()["detail"]


def test_replay_onto_a_pinned_instance_refuses_a_port_already_served(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        first = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "Qwen/Qwen3-8B"}})
        assert first.status_code == 202, first.text
        task = first.json()["task"]
        wait_task(client, task["id"], ("running",))
        before = counts(client)
        replay = client.post(f"/run-capsules/{task['capsule_id']}/replay")
        assert replay.status_code == 409, replay.text
        assert "port 8080" in replay.json()["detail"]
        assert counts(client) == before


# =============================================================================
# guards-rbac#4, dispatcher-state#7, data-integrity#2: Autopilot and chat-tool
# jobs were queued without a run capsule
# =============================================================================


def test_an_autopilot_job_gets_a_run_capsule(tmp_path, mock_client,
                                             mock_storage, mock_sidecar):
    from tests.test_autopilot import (ScriptedBrain, build_app,
                                      make_brain_instance, wait_run)
    brain = ScriptedBrain([
        '{"action": "run_job", "args": {"template": "gpu-smoke", '
        '"parameters": {"note": "from autopilot"}}}',
        '{"action": "done", "args": {"summary": "queued"}}',
    ])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        resp = client.post("/autopilot/runs", json={
            "goal": "run a smoke test", "brain_instance_id": brain_id,
            "approve_actions": []})
        assert resp.status_code == 202, resp.text
        run = wait_run(client, resp.json()["run"]["id"])
        assert run["status"] == "succeeded", run
        smoke = next(t for t in client.get("/tasks").json()["tasks"]
                     if t["template"] == "gpu-smoke")
        assert smoke["capsule_id"], "Autopilot queued a job with no capsule"
        capsule = capsule_of(client, smoke["capsule_id"])
        assert capsule["integrity_verified"] is True
        assert capsule["snapshot"]["parameters"]["note"] == "from autopilot"
        assert capsule["snapshot"]["environment"]["auto_manage"] is False
        assert capsule["snapshot"]["environment"]["target_instance_id"] is None
        # The frozen spec, not the live template file, is what dispatch runs.
        dispatcher = client.app.state.dispatcher
        live = dispatcher.templates.pop("gpu-smoke")
        try:
            assert dispatcher._template_for_task(smoke).command == live.command
        finally:
            dispatcher.templates["gpu-smoke"] = live


def test_a_chat_tool_job_gets_a_run_capsule(tmp_path):
    from tests.test_chat_tools import chat, tooled_client
    client, _ = tooled_client(tmp_path, [
        '{"action": "run_job", "args": {"template": "gpu-smoke", '
        '"parameters": {"note": "from chat"}}}',
        "Queued the smoke test for you.",
    ])
    with client:
        events = chat(client, "i", "run a gpu smoke test")
        assert events[0]["tool"]["ok"] is True, events[0]
        smoke = next(t for t in client.get("/tasks").json()["tasks"]
                     if t["template"] == "gpu-smoke")
        assert smoke["capsule_id"], "the chat tool queued a job with no capsule"
        env = capsule_of(client, smoke["capsule_id"])["snapshot"]["environment"]
        # Pinned to the box the chat is on, with that box's launch facts.
        assert env["target_instance_id"] == smoke["target_instance_id"]
        assert env["gpu_type"] == "gpu_1x_a10"
        assert env["region"] == "us-east-1"


def test_every_enqueue_call_in_the_backend_passes_a_capsule():
    """The invariant is "every newly submitted job gets a run capsule". A
    capsule is built by the caller, so a new caller can forget one. This
    reads the source: any `.enqueue(...)` call in app/ must pass
    capsule_snapshot."""
    missing = []
    for path in sorted((Path(__file__).parent.parent / "app").glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "enqueue"
                    and "template" in {k.arg for k in node.keywords}
                    and "capsule_snapshot" not in {k.arg
                                                   for k in node.keywords}):
                missing.append(f"{path.name}:{node.lineno}")
    assert missing == [], f"enqueue without capsule_snapshot: {missing}"


# =============================================================================
# truthfulness#11, data-integrity#3: a removed queued job left its capsule
# "pending" forever
# =============================================================================


def test_removing_a_queued_job_settles_its_capsule(client):
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"}})
    assert resp.status_code == 202, resp.text
    task = resp.json()["task"]
    assert task["status"] == "queued"
    assert client.delete(f"/tasks/{task['id']}").status_code == 200

    listed = next(c for c in client.get("/run-capsules").json()["capsules"]
                  if c["id"] == task["capsule_id"])
    assert listed["status"] == "skipped"
    assert listed["task_present"] is False
    capsule = capsule_of(client, task["capsule_id"])
    assert capsule["result"]["status"] == "skipped"
    assert capsule["result"]["error"] == "removed from the queue before it ran"
    assert capsule["result"]["started_at"] is None
    assert capsule["result_integrity_verified"] is True
    md = export_md(client, task["capsule_id"])
    assert "removed from the queue before it ran" in md
    assert "The run has not ended" not in md


def test_a_capsule_with_no_task_and_no_result_is_never_pending(client):
    """A row left behind before this fix (task deleted, nothing recorded)
    has no task and no result. Nothing can settle it, so it is not
    "pending" and the export does not say "yet"."""
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"}})
    task = resp.json()["task"]
    db = client.app.state.orchestrator.db
    db._execute("DELETE FROM tasks WHERE id = ?", (task["id"],))

    listed = next(c for c in client.get("/run-capsules").json()["capsules"]
                  if c["id"] == task["capsule_id"])
    assert listed["status"] == "removed"
    assert capsule_of(client, task["capsule_id"])["task_present"] is False
    md = export_md(client, task["capsule_id"])
    assert "removed before its result was written down" in md
    assert "there is no result yet" not in md


def test_a_capsule_whose_job_is_still_queued_reads_as_queued(client):
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"}})
    task = resp.json()["task"]
    listed = next(c for c in client.get("/run-capsules").json()["capsules"]
                  if c["id"] == task["capsule_id"])
    assert listed["status"] == "queued" and listed["task_present"] is True
    assert capsule_of(client, task["capsule_id"])["task_present"] is True
    assert "The run has not ended" in export_md(client, task["capsule_id"])


# =============================================================================
# data-integrity#5: the capsule list said nothing about result integrity and
# read its status from a column outside the result hash
#
# Rewritten in the second round (capsule-hot-path-cost#0). The first round
# answered this by hashing every result inside the list, which is polled
# every 5 s and paid for every run's whole log each time. The verdict now
# lives where the record is read anyway: the detail view. The list shows
# the summary taken at settlement, and the detail view says if that
# summary still agrees with the record (tests/test_premerge_bridge.py).
# =============================================================================


def test_result_integrity_is_reported_by_the_capsule_detail(client):
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"}})
    task = resp.json()["task"]

    def listed() -> dict:
        return next(c for c in client.get("/run-capsules").json()["capsules"]
                    if c["id"] == task["capsule_id"])

    def detail() -> dict:
        return capsule_of(client, task["capsule_id"])

    # No result yet: nothing to verify, so null rather than true or false.
    assert detail()["result_integrity_verified"] is None
    assert client.delete(f"/tasks/{task['id']}").status_code == 200
    assert detail()["result_integrity_verified"] is True
    assert listed()["status"] == "skipped"

    db = client.app.state.orchestrator.db
    # The result table's own status column is outside the hash, and no
    # reader is shown it: not the list, not the detail.
    db._execute("UPDATE run_capsule_results SET status = 'succeeded' "
                "WHERE capsule_id = ?", (task["capsule_id"],))
    assert listed()["status"] == "skipped"
    assert detail()["result"]["status"] == "skipped"
    assert detail()["result_integrity_verified"] is True
    # Editing the record itself is caught where the record is read.
    db._execute("UPDATE run_capsule_results SET result_json = "
                "replace(result_json, 'skipped', 'succeeded') "
                "WHERE capsule_id = ?", (task["capsule_id"],))
    assert detail()["result_integrity_verified"] is False
    # ... and the list's summary no longer agrees with it, which is said.
    assert detail()["summary_matches_result"] is False
    # The submission record was not touched.
    assert listed()["integrity_verified"] is True
    assert detail()["integrity_verified"] is True


# =============================================================================
# data-integrity#6: a lone surrogate in a submission crashed the enqueue
# =============================================================================


def test_text_that_cannot_be_stored_is_refused_not_crashed(client, tmp_path):
    """JSON can carry half a surrogate pair as an escape. It has no UTF-8
    encoding, so the capsule could not be hashed or stored and the request
    died with an unhandled error."""
    ok = {"input_dir": "inbox", "model_size": "small"}
    for body in (
            {"template": "whisper-batch",
             "parameters": {**ok, "input_dir": "\ud800"}},
            {"template": "whisper-batch", "parameters": ok,
             "code_revision": "\ud800"},
            {"template": "whisper-batch", "parameters": ok,
             "input_artifacts": [{"path": "\ud800", "sha256": "0" * 64}]}):
        resp = client.post("/tasks", content=json.dumps(body),
                           headers={"content-type": "application/json"})
        assert resp.status_code == 422, resp.text
        assert "cannot be stored" in resp.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []
    assert client.get("/run-capsules").json() == {"capsules": [], "total": 0}

    with deploy_client(tmp_path) as deploy:
        iid = connected(deploy)
        plan = deploy.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        plan["parameters"]["served_model_name"] = "\ud800"
        before = counts(deploy)
        resp = deploy.post("/models/deploy", content=json.dumps({
            "plan": plan, "purpose": "p", "target_instance_id": iid}),
            headers={"content-type": "application/json"})
        assert resp.status_code == 422, resp.text
        assert counts(deploy) == before


# =============================================================================
# truthfulness#0, compiler-math#0: a multi-GPU box was planned with one
# card's VRAM divided by the GPU count
# =============================================================================


def test_a_connected_multi_gpu_box_is_planned_with_each_cards_real_vram(
        tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client, "gpu_8x_a100_80gb_sxm4", "us-east-1")
        # 8 cards of 81920 MiB each. The row holds the MAX across cards.
        sample(client, iid, used_mib=4, total_mib=81920, gpu_count=8,
               gpu_name="NVIDIA A100-SXM4-80GB")
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-30B-A3B", "instance_id": iid}).json()
        box = candidate_for(plan, iid)
        assert box["gpus"] == 8
        assert box["vram_per_gpu_gb"] == 85.9        # not 85.9 / 8 = 10.74
        assert box["verdict"] != "no", box["memory"]
        assert plan["hardware"]["instance_id"] == iid
        assert plan["deployable"] is True


def test_a_busy_multi_gpu_box_is_not_capped_at_one_cards_free_memory(
        tmp_path):
    """Second half of truthfulness#0 / compiler-math#0. The route passes
    free memory per card (on the busiest card) and the compiler sizes a
    tensor-parallel replica per card. This was an expected failure while
    the two halves sat on separate branches; with both merged it is an
    ordinary test, and it failing means one half was lost."""
    with deploy_client(tmp_path) as client:
        iid = connected(client, "gpu_8x_a100_80gb_sxm4", "us-east-1")
        # 8 cards of 81920 MiB. The busiest holds 20 GiB, so every card
        # has at least 60 GiB free: about 8 x 64 GB across the box.
        sample(client, iid, used_mib=20 * GIB, total_mib=81920, gpu_count=8,
               gpu_name="NVIDIA A100-SXM4-80GB")
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-30B-A3B", "instance_id": iid}).json()
        box = candidate_for(plan, iid)
        # 61 GB of weights fit several cards with 64 GB free on each.
        assert box["verdict"] != "no", box["memory"]
        assert plan["deployable"] is True
        assert not [w for w in plan["warnings"]
                    if "no single machine in the catalog fits" in w]


# =============================================================================
# truthfulness#1: a box counted as empty unless a Manifold TASK ran on it
# =============================================================================


# The busy note for memory nothing tracked explains. It says what the
# sample showed; it does not say who is using the memory.
UNACCOUNTED = ("GPU memory is in use that no task, endpoint or detached run "
               "Manifold tracks accounts for")


def _notes(candidate: dict) -> str:
    return " | ".join(candidate["notes"]
                      + list((candidate["memory"] or {}).get("notes") or []))


def test_a_registered_endpoint_holding_the_gpu_is_not_planned_as_empty(
        tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        assert client.post(f"/instances/{iid}/endpoints", json={
            "port": 9000, "model_id": "hand-started",
            "note": "started over ssh"}).status_code == 201
        sample(client, iid, used_mib=72 * GIB, total_mib=H100_CARD_MIB)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        box = candidate_for(plan, iid)
        assert box["verdict"] != "fits", box["memory"]
        assert "registered endpoint 'hand-started' (port 9000)" in _notes(box)
        # An unpinned plan does not pick the full box either.
        free_pick = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        assert (free_pick["hardware"] or {}).get("instance_id") != iid


def test_a_detached_run_without_telemetry_makes_the_verdict_unknown(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        client.app.state.orchestrator.db.create_detached(
            handle="det_train1", instance_id=iid, command="python train.py",
            note="fine-tune", created_by=None, pid=4242)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        box = candidate_for(plan, iid)
        assert box["verdict"] == "unknown", box["memory"]
        assert "detached run det_train1" in _notes(box)


def test_gpu_memory_nobody_registered_still_counts(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        sample(client, iid, used_mib=72 * GIB, total_mib=H100_CARD_MIB)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        box = candidate_for(plan, iid)
        assert box["verdict"] != "fits", box["memory"]
        assert UNACCOUNTED in _notes(box)


def test_unaccounted_gpu_memory_is_never_blamed_on_outside_work(tmp_path):
    """Verifier follow-up. The note used to say the memory was "held by
    work Manifold did not start". Manifold cannot know that: here the
    memory was held by Manifold's own job, which settled after the sample
    was taken. The sample stays fresh for two minutes."""
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        client.app.state.orchestrator.db._execute(
            "UPDATE launches SET filesystem = 'manifold-data'")
        resp = client.post("/tasks", json={
            "template": "whisper-batch", "target_instance_id": iid,
            "parameters": {"input_dir": "inbox", "model_size": "small"}})
        assert resp.status_code == 202, resp.text
        # The sample the dispatcher would have written mid-run.
        sample(client, iid, used_mib=20 * GIB, total_mib=H100_CARD_MIB)
        wait_task(client, resp.json()["task"]["id"], ("succeeded", "failed"))
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        notes = _notes(candidate_for(plan, iid))
        # Still counted: the memory was seen, and nothing tracked explains
        # it now. But the note states what was seen, not who did it.
        assert UNACCOUNTED in notes
        assert "did not start" not in notes


def mock_mode_client(tmp_path, monkeypatch) -> TestClient:
    """The app as MANIFOLD_MOCK=1 builds it: nothing injected, so every
    box shares the stock demo sidecar and its sine-wave GPU memory."""
    from app.main import create_app
    monkeypatch.delenv("MANIFOLD_MOCK_FORCE", raising=False)
    monkeypatch.delenv("MANIFOLD_MOCK_CAPACITY_FAILURES", raising=False)
    settings = make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=2, max_hourly_spend_usd=40.0))
    return TestClient(create_app(settings, mock=True))


def test_an_idle_mock_mode_box_is_not_planned_as_busy(tmp_path, monkeypatch):
    """Verifier follow-up. Mock mode's sidecar reports 4 to 18 GiB "used"
    on every box, a sine wave for the dashboard chart. Read as a
    measurement it made every idle mock box busy after the first
    telemetry sample, and a plain deploy onto it went from 202 to 409."""
    with mock_mode_client(tmp_path, monkeypatch) as client:
        iid = connected(client)
        db = client.app.state.orchestrator.db
        dispatcher = client.app.state.dispatcher
        # Several samples, so more than one point of the wave is planned.
        for _ in range(4):
            client.portal.call(dispatcher._sample_telemetry_once)
            row = db.latest_telemetry([iid])[iid]
            # The fixture really is above the threshold: the test bites.
            assert row["vram_used_mib"] >= 4096
            plan = client.post("/models/plan", json={
                "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
            box = candidate_for(plan, iid)
            assert UNACCOUNTED not in _notes(box)
            assert "other work holds GPU memory" not in _notes(box)
            assert box["verdict"] in ("fits", "tight"), box["memory"]
            assert plan["deployable"] is True
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p"})
        assert resp.status_code == 202, resp.text
        assert resp.json()["instance_id"] == iid


def test_only_the_stock_mock_sidecar_is_treated_as_a_demo_fixture(tmp_path):
    """The exception is narrow. An app handed its own sidecar (every test
    harness, and real mode) has its telemetry read as a measurement, so
    the same sampler and the same figures still count there."""
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        client.portal.call(
            client.app.state.dispatcher._sample_telemetry_once)
        row = client.app.state.orchestrator.db.latest_telemetry([iid])[iid]
        assert row["vram_used_mib"] >= 4096
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        assert UNACCOUNTED in _notes(candidate_for(plan, iid))


def test_an_idle_box_with_fresh_telemetry_is_still_planned_as_free(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        # A driver's idle baseline, far below a loaded model.
        sample(client, iid, used_mib=300, total_mib=H100_CARD_MIB)
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid}).json()
        box = candidate_for(plan, iid)
        assert box["verdict"] == "fits", box["memory"]
        assert "already running" not in _notes(box)
        assert UNACCOUNTED not in _notes(box)
        assert plan["hardware"]["instance_id"] == iid


# =============================================================================
# truthfulness#2: policy judged a launch type by its FIRST region only
# =============================================================================

WEST2_ONLY = "launch:\n  allowed_regions: [us-west-2]\n"
PCIE = "gpu_1x_h100_pcie"        # offered in us-west-1 and us-west-2


def test_a_type_allowed_in_another_region_is_not_marked_refused(tmp_path):
    policy = write_policy(tmp_path, WEST2_ONLY)
    with deploy_client(tmp_path, policy=policy) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        pcie = next(c for c in plan["candidates"]
                    if c["instance_type"] == PCIE)
        assert pcie["regions_with_capacity"] == ["us-west-1", "us-west-2"]
        assert pcie["blocked"] == ""
        # A type with nowhere to launch is "no capacity", never a policy
        # refusal about a region named ''.
        assert not [c["blocked"] for c in plan["candidates"]
                    if "region ''" in c["blocked"]]


def test_auto_launch_picks_the_region_policy_allows(tmp_path):
    policy = write_policy(tmp_path, WEST2_ONLY)
    with deploy_client(tmp_path, policy=policy) as client:
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "auto_launch": True,
            "instance_type": PCIE})
        assert resp.status_code == 202, resp.text
        assert resp.json()["launch"]["region"] == "us-west-2"


def test_a_named_region_is_the_one_policy_is_judged_in(tmp_path):
    policy = write_policy(tmp_path, WEST2_ONLY)
    with deploy_client(tmp_path, policy=policy) as client:
        before = counts(client)
        refused = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "auto_launch": True,
            "instance_type": PCIE, "region": "us-west-1"})
        assert refused.status_code == 409, refused.text
        assert "us-west-1" in refused.json()["detail"]
        assert counts(client) == before
        allowed = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "auto_launch": True,
            "instance_type": PCIE, "region": "us-west-2"})
        assert allowed.status_code == 202, allowed.text
        assert allowed.json()["launch"]["region"] == "us-west-2"


def test_a_type_with_no_capacity_still_shows_a_type_refusal(tmp_path):
    """With no region to judge, the rules that do not depend on a region
    still apply."""
    policy = write_policy(tmp_path, "launch:\n"
                          "  allowed_instance_types: [gpu_1x_a10]\n"
                          "  allowed_regions: [us-west-2]\n")
    with deploy_client(tmp_path, policy=policy) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B"}).json()
        empty = [c for c in plan["candidates"] if c["capacity"] == "none"]
        assert empty, "the mock catalog has types with no capacity"
        for c in empty:
            assert "does not allow instance type" in c["blocked"], c


# =============================================================================
# truthfulness#9: GCP prices lost their price_basis label, and auto_launch
# took the alphabetically first zone
# =============================================================================

# Real GCP zones arrive sorted (gcp_catalog.zones_for), so asia comes first.
SORTED_ZONES = ["asia-east1-a", "europe-west4-a", "us-central1-a",
                "us-central1-b", "us-east1-c"]


def gcp_client(tmp_path):
    """deploy_client with the mock GCP shelf registered, offered in zones
    ordered the way the real provider orders them."""
    from app.providers import gcp_catalog
    from app.providers.gcp_provider import MockGCPProvider, shelf_spec
    client = deploy_client(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=2, max_hourly_spend_usd=200.0))
    gcp = MockGCPProvider()
    gcp._types = {entry.name: shelf_spec(entry, list(SORTED_ZONES))
                  for entry in gcp_catalog.SHELF}
    client.app.state.orchestrator.providers.register("gcp", gcp)
    return client


def test_a_gcp_plan_carries_the_price_basis_next_to_every_price(tmp_path):
    from app.providers import gcp_catalog
    with gcp_client(tmp_path) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "provider": "gcp"}).json()
        assert plan["hardware"]["provider"] == "gcp"
        priced = [c for c in plan["candidates"]
                  if c["price_usd_per_hour"] is not None]
        assert priced
        for row in priced + [plan["hardware"]]:
            assert row["price_basis"] == gcp_catalog.PRICE_BASIS
            assert row["price_basis_region"] == "us-central1"
        assert plan["hourly_cost_usd"] is not None
        assert plan["price_basis"] == gcp_catalog.PRICE_BASIS
        assert plan["price_basis_region"] == "us-central1"
        # Lambda's price is a live catalog price: no label, not an empty one.
        live = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "provider": "lambda"}).json()
        assert "price_basis" not in live
        assert all("price_basis" not in c for c in live["candidates"])


def test_gcp_auto_launch_lands_where_the_price_is_quoted(tmp_path):
    with gcp_client(tmp_path) as client:
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "auto_launch": True,
            "provider": "gcp"})
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["plan"]["hardware"]["regions_offered"][0] == "asia-east1-a"
        assert body["launch"]["region"] == "us-central1-a"
        assert not [w for w in body["plan"]["warnings"]
                    if "priced separately" in w]
        wait_for_launch_status(client, body["launch"]["id"])


def test_a_gcp_launch_in_a_named_region_has_its_price(tmp_path):
    with gcp_client(tmp_path) as client:
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "auto_launch": True,
            "provider": "gcp", "region": "asia-east1-a"})
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["launch"]["region"] == "asia-east1-a"
        from app.providers import gcp_catalog
        there = body["plan"]["hardware"]
        assert there["price_basis_region"] == "asia-east1"
        assert round(there["price_usd_per_hour"] * 100) == gcp_catalog.price_in(
            gcp_catalog.BY_NAME[there["instance_type"]], "asia-east1")
        assert not [w for w in body["plan"]["warnings"] if "list price" in w]
        wait_for_launch_status(client, body["launch"]["id"])


def test_a_gcp_price_in_the_deploy_refusal_says_it_is_a_list_price(tmp_path):
    """Verifier follow-up. The 409 that suggests auto_launch quotes a
    price inside a sentence, where no price_basis field can ride along."""
    with gcp_client(tmp_path) as client:
        resp = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "provider": "gcp"})
        assert resp.status_code == 409, resp.text
        detail = resp.json()["detail"]
        assert "auto_launch=true would launch" in detail and "(gcp, $" in detail
        assert "/hr list price for us-central1, not a live rate)" in detail
        # Lambda's price is the live catalog price: quoted bare.
        live = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p",
            "provider": "lambda"})
        assert live.status_code == 409, live.text
        detail = live.json()["detail"]
        assert "(lambda, $" in detail and detail.endswith("/hr)")
        assert "list price" not in detail
