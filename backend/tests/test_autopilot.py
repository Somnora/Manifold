"""Autopilot: a model served on one instance drives Manifold's guarded ops.

A ScriptedBrain stands in for the vllm-served model: it replays canned
JSON-action replies through the same ModelClient seam production uses, so
the loop, the action surface, the guards, and the persistence are all the
real code paths.
"""

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.agent import parse_action
from app.config import Guardrails
from app.model_client import ModelClient
from app.main import create_app
from tests.conftest import launch_calls, make_settings, mock_connect_fn
from tests.test_chat import make_serving_task
from tests.test_safety_hook import launch_and_wait, wait_connected
from tests.test_uploads import until


class ScriptedBrain(ModelClient):
    """Replays canned replies as OpenAI-style SSE, recording every call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    async def model_info(self, port):
        return {"data": [{"id": "scripted"}]}

    async def chat_completion(self, port, payload):
        raise NotImplementedError("autopilot always streams")

    async def chat_stream(self, port, payload):
        # Snapshot: the loop keeps mutating its live messages list after
        # this call returns (real httpx serializes immediately, so only the
        # mock needs the copy).
        self.calls.append({**payload, "messages": [dict(m) for m in payload["messages"]]})
        reply = (self.replies.pop(0) if self.replies
                 else '{"action": "done", "args": {"summary": "script exhausted"}}')
        chunk = {"choices": [{"delta": {"content": reply}}]}
        yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"


def build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain,
              **settings_overrides):
    settings = make_settings(tmp_path, **settings_overrides)
    return create_app(
        settings,
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: brain,
    )


def make_brain_instance(client):
    """Launch an instance and mark a vllm-serve task running on it — the
    state the dispatcher produces when a model server is up."""
    instance_id = launch_and_wait(client)
    wait_connected(client, instance_id)
    make_serving_task(client, instance_id, "Qwen/Qwen2.5-7B-Instruct")
    return instance_id


def wait_run(client, run_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = client.get(f"/autopilot/runs/{run_id}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.02)
    raise AssertionError(f"run stuck: {run}")


# -- parse_action unit tests --------------------------------------------------------


def test_parse_action_plain():
    parsed, err = parse_action(
        '{"thought": "x", "action": "wait", "args": {"seconds": 1}}'
    )
    assert err is None
    assert parsed["action"] == "wait"
    assert parsed["args"] == {"seconds": 1}


def test_parse_action_fenced_with_prose():
    text = 'Sure! Here is my move:\n```json\n{"action": "list_instances"}\n```'
    parsed, err = parse_action(text)
    assert err is None
    assert parsed["action"] == "list_instances"
    assert parsed["args"] == {}          # args defaulted


def test_parse_action_rejects_no_json():
    parsed, err = parse_action("I think we should launch a GPU!")
    assert parsed is None
    assert "JSON" in err


def test_parse_action_skips_non_action_json():
    text = 'data: {"foo": 1} then {"action": "done", "args": {"summary": "s"}}'
    parsed, err = parse_action(text)
    assert parsed["action"] == "done"


# -- full runs over HTTP ---------------------------------------------------------------


def test_golden_run_brain_manages_second_gpu(tmp_path, mock_client,
                                             mock_storage, mock_sidecar):
    """GPU A (brain) launches GPU B, verifies it, and finishes."""
    class PatientBrain(ScriptedBrain):
        """Looks at the list once GPU B is there. The 0.2 s that it waits are
        not always enough on a busy computer."""

        async def chat_stream(self, port, payload):
            if len(self.calls) == 3:
                await until(lambda: len(mock_client.instances) == 2)
            async for event in super().chat_stream(port, payload):
                yield event

    brain = PatientBrain([
        '{"thought": "see what is available", "action": "list_instance_types", "args": {}}',
        '{"thought": "a10 is cheapest with capacity", "action": "launch_gpu",'
        ' "args": {"instance_type": "gpu_1x_a10", "region": "us-east-1",'
        ' "filesystem": "manifold-data"}}',
        '{"thought": "give it a moment", "action": "wait", "args": {"seconds": 0.2}}',
        '{"thought": "confirm both instances", "action": "list_instances", "args": {}}',
        '{"thought": "goal met", "action": "done",'
        ' "args": {"summary": "Launched a second A10 and verified it."}}',
    ])
    app = build_app(
        tmp_path, mock_client, mock_storage, mock_sidecar, brain,
        guardrails=Guardrails(max_concurrent_instances=2,
                              max_hourly_spend_usd=4.00),
    )
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        resp = client.post("/autopilot/runs", json={
            "goal": "Launch a second A10 in us-east-1 and confirm it is up.",
            "brain_instance_id": brain_id,
            # This test is about the agent loop, not the approval gate. An
            # explicit empty policy opts out; omitting it would inherit the
            # Settings default (gate launches) and park at step 2.
            "approve_actions": [],
        })
        assert resp.status_code == 202
        run_id = resp.json()["run"]["id"]

        run = wait_run(client, run_id)
        assert run["status"] == "succeeded"
        assert run["summary"] == "Launched a second A10 and verified it."
        assert run["steps_taken"] == 5
        assert run["brain_model"] == "Qwen/Qwen2.5-7B-Instruct"

        # The second GPU really launched through the guarded pipeline.
        assert len(launch_calls(mock_client, 2)) == 2

        # Steps persisted in order with observations.
        actions = [s["action"] for s in run["steps"]]
        assert actions == ["list_instance_types", "launch_gpu", "wait",
                           "list_instances", "done"]
        launch_step = run["steps"][1]
        # What the cloud said, not only that it was asked (Phase 594).
        assert launch_step["result"]["launch"]["status"] in ("booting", "active")
        instances_step = run["steps"][3]
        assert len(instances_step["result"]["instances"]) == 2

        # The observation loop actually fed results back to the brain.
        second_turn_user = brain.calls[1]["messages"][-1]
        assert "gpu_1x_a10" in second_turn_user["content"]

        # Audited under its own actor.
        audit = client.get("/audit").json()["entries"]
        autopilot_actions = [e["action"] for e in audit
                             if e["actor"] == "autopilot"]
        assert "run_start" in autopilot_actions
        assert "launch_gpu" in autopilot_actions
        assert "run_succeeded" in autopilot_actions


def test_guards_bind_the_autopilot(tmp_path, mock_client, mock_storage,
                                   mock_sidecar):
    """An over-budget launch is refused; the refusal is fed back as data
    and the brain adapts. The guard's message reaches the model verbatim."""
    brain = ScriptedBrain([
        '{"action": "launch_gpu", "args": {"instance_type":'
        ' "gpu_8x_a100_80gb_sxm4", "region": "us-east-1",'
        ' "filesystem": "manifold-data"}}',
        '{"action": "done", "args": {"summary": "Cannot afford that GPU;'
        ' budget guard refused."}}',
    ])
    app = build_app(
        tmp_path, mock_client, mock_storage, mock_sidecar, brain,
        guardrails=Guardrails(max_concurrent_instances=2,
                              max_hourly_spend_usd=4.00),
    )
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Launch the biggest GPU you can.",
            "brain_instance_id": brain_id,
            "approve_actions": [],      # testing the guard, not the gate
        }).json()["run"]["id"]

        run = wait_run(client, run_id)
        assert run["status"] == "succeeded"     # agent ended gracefully
        refusal = run["steps"][0]["result"]["error"]
        assert "Budget guard" in refusal
        # The refusal text reached the brain's next turn.
        assert "Budget guard" in brain.calls[1]["messages"][-1]["content"]
        # Only the brain instance exists; nothing else launched.
        assert len(mock_client.launch_calls) == 1


OWN_MACHINE = ('{"action": "run_job", "args": {"template": "gpu-smoke", "auto_manage": true,'
               ' "instance_type": "gpu_1x_a10", "region": "us-east-1",'
               ' "filesystem": "manifold-data"%s}}')
DONE = '{"action": "done", "args": {"summary": "queued"}}'


def test_a_job_with_its_own_machine_is_gated_as_a_launch(tmp_path, mock_client,
                                                         mock_storage, mock_sidecar):
    """It starts a GPU, so whoever wants to be asked before a launch is asked,
    even when jobs need no approval (Phase 325)."""
    brain = ScriptedBrain([
        OWN_MACHINE % ', "instance_id": "i-1"',
        (OWN_MACHINE % "").replace('"us-east-1"', '"us-west-1"'),
        OWN_MACHINE % "", DONE])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain,
                    guardrails=Guardrails(max_concurrent_instances=2,
                                          max_hourly_spend_usd=4.00))
    with TestClient(app) as client:
        run_id = client.post("/autopilot/runs", json={
            "goal": "Check a GPU.", "brain_instance_id": make_brain_instance(client),
            "approve_actions": ["launch_gpu"]}).json()["run"]["id"]
        deadline = time.monotonic() + 10
        cards = []
        while not cards and time.monotonic() < deadline:
            cards = client.get("/approvals/pending").json()["approvals"]
            time.sleep(0.02)
        [card] = cards
        assert card["action"] == "run_job" and card["args"] == {
            "template": "gpu-smoke", "auto_manage": True, "instance_type": "gpu_1x_a10",
            "region": "us-east-1", "filesystem": "manifold-data", "provider": "lambda",
            "machine": "launched only for this job, and terminated when the job ends",
            "hourly_rate_usd": 1.29}
        before = {t["id"] for t in client.get("/tasks").json()["tasks"]}
        client.post(f"/approvals/{card['id']}", json={"approve": True})
        run = wait_run(client, run_id)
        contradicts, elsewhere, queued = (step["result"] for step in run["steps"][:3])
        # No card for what cannot run.
        assert "instance_id cannot count" in contradicts["error"]
        assert "Region mismatch" in elsewhere["error"]
        [task] = [t for t in client.get("/tasks").json()["tasks"] if t["id"] not in before]
        assert task["id"] == queued["task"]["id"] and task["gpu_type"] == "gpu_1x_a10"
        assert task["auto_manage"] and task["for_session"] is None and task["exact_type"]


def test_who_approves_an_end_reads_what_it_stops(tmp_path, mock_client, mock_storage,
                                                 mock_sidecar):
    """The card had the machine's id and nothing else, and the list of machines
    did not say that a job runs there (Phase 646)."""
    brain = ScriptedBrain(['{"action": "list_instances", "args": {}}'])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        iid = make_brain_instance(client)
        db = app.state.orchestrator.db
        db.set_instance_name(iid, "trainer")
        db.create_task(template="lora-merge", parameters={}, target_instance_id=iid)
        brain.replies += ['{"action": "terminate_instance", "args": {"instance_id": "%s"}}' % iid, DONE]
        run_id = client.post("/autopilot/runs", json={
            "goal": "End what is not needed.", "brain_instance_id": iid,
            "approve_actions": ["terminate_instance"]}).json()["run"]["id"]
        deadline = time.monotonic() + 10
        cards = []
        while not cards and time.monotonic() < deadline:
            cards = client.get("/approvals/pending").json()["approvals"]
            time.sleep(0.02)
        [card] = cards
        assert card["args"] == {"instance_id": iid, "name": "trainer", "stops_jobs": ["vllm-serve"]}
        client.post(f"/approvals/{card['id']}", json={"approve": False})
        listed = wait_run(client, run_id)["steps"][0]["result"]["instances"][0]
        assert [job["template"] for job in listed["jobs"]] == ["vllm-serve", "lora-merge"]


def test_step_limit_exhausts_run(tmp_path, mock_client, mock_storage,
                                 mock_sidecar):
    brain = ScriptedBrain(
        ['{"action": "wait", "args": {"seconds": 0}}'] * 10
    )
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Loop forever.",
            "brain_instance_id": brain_id,
            "max_steps": 3,
        }).json()["run"]["id"]
        run = wait_run(client, run_id)
        assert run["status"] == "exhausted"
        assert run["steps_taken"] == 3
        assert "step limit" in run["error"]


def test_malformed_output_bounced_then_recovers(tmp_path, mock_client,
                                                mock_storage, mock_sidecar):
    brain = ScriptedBrain([
        "I should probably list the instances first!",     # no JSON
        '{"action": "done", "args": {"summary": "recovered"}}',
    ])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Anything.", "brain_instance_id": brain_id,
        }).json()["run"]["id"]
        run = wait_run(client, run_id)
        assert run["status"] == "succeeded"
        assert run["steps"][0]["action"] == "__invalid__"
        # The correction hint went back to the model.
        assert "JSON" in brain.calls[1]["messages"][-1]["content"]


def test_persistent_garbage_fails_run(tmp_path, mock_client, mock_storage,
                                      mock_sidecar):
    brain = ScriptedBrain(["nonsense"] * 5)
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Anything.", "brain_instance_id": brain_id,
        }).json()["run"]["id"]
        run = wait_run(client, run_id)
        assert run["status"] == "failed"
        assert "without an action that can be read" in run["error"]
        assert run["steps_taken"] == 3          # MAX_CONSECUTIVE_FAILURES


def test_cancel_mid_run(tmp_path, mock_client, mock_storage, mock_sidecar):
    brain = ScriptedBrain(
        ['{"action": "wait", "args": {"seconds": 30}}'] * 5
    )
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Wait around.", "brain_instance_id": brain_id,
        }).json()["run"]["id"]
        time.sleep(0.3)          # let it enter the long wait
        resp = client.post(f"/autopilot/runs/{run_id}/cancel")
        assert resp.status_code == 200
        run = wait_run(client, run_id, timeout=5.0)
        assert run["status"] == "cancelled"
        # Cancelled runs land in the worklog too: the outcomes the next
        # agent session most needs to know about are the ones that did NOT
        # finish cleanly.
        entries = client.get("/worklog").json()["entries"]
        assert any("autopilot run cancelled" in e for e in entries)


def test_run_requires_a_served_brain(client):
    resp = client.post("/autopilot/runs", json={
        "goal": "Do something.", "brain_instance_id": "i-nothing",
    })
    assert resp.status_code == 409
    assert "vllm-serve" in resp.json()["detail"]


def test_unknown_action_becomes_observation(tmp_path, mock_client,
                                            mock_storage, mock_sidecar):
    brain = ScriptedBrain([
        '{"action": "rm_rf_slash", "args": {}}',
        '{"action": "done", "args": {"summary": "ok, no such tool"}}',
    ])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain)
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Anything.", "brain_instance_id": brain_id,
        }).json()["run"]["id"]
        run = wait_run(client, run_id)
        assert run["status"] == "succeeded"
        assert "unknown action" in run["steps"][0]["result"]["error"]


def test_orphaned_runs_marked_failed_on_restart(tmp_path, mock_client,
                                                mock_storage, mock_sidecar):
    """A run left 'running' by a dead process is failed at next startup."""
    brain = ScriptedBrain([])
    settings = make_settings(tmp_path)

    def fresh_app():
        return create_app(
            settings,
            lambda_client=mock_client,
            storage_factory=lambda fs: mock_storage,
            connect_fn=mock_connect_fn,
            sidecar_factory=lambda conn: mock_sidecar,
            model_client_factory=lambda conn: brain,
        )

    app1 = fresh_app()
    with TestClient(app1) as client:
        # Simulate a run that a previous process never finished.
        app1.state.orchestrator.db.create_agent_run(
            goal="ghost", brain_instance_id="i-dead",
            brain_model="m", max_steps=5,
        )
    with TestClient(fresh_app()) as client:
        runs = client.get("/autopilot/runs").json()["runs"]
        ghost = next(r for r in runs if r["goal"] == "ghost")
        assert ghost["status"] == "failed"
        assert "closed while it ran" in ghost["error"]
