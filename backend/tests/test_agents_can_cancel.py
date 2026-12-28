"""Phase 252: an agent can stop what it can start.

It had run_job and launch_gpu, and no tool that took either back. A job with a
mistake in it ran on, and so did a launch that nobody needed any more. Phase
253: the same for Autopilot (here) and for agent sessions
(test_harness_tools.py).
"""

from __future__ import annotations

from app import mcp_server
from app.agent import Autopilot
from app.templates import load_templates
from tests.harness_support import REPO_TEMPLATES_DIR
from tests.test_cancel import rig  # noqa: F401 - a fixture
from tests.test_mcp import mcp_wired, wired_app  # noqa: F401 - fixtures


async def test_a_job_is_cancelled(mcp_wired):
    started = await mcp_server.run_job("gpu-smoke", {})
    task_id = started["task"]["id"]
    assert await mcp_server.cancel_job(task_id, note="wrong dataset") == {
        "cancelled": task_id}
    assert "cancelled by user" in str(await mcp_server.get_job_status(task_id))
    again = await mcp_server.cancel_job(task_id)
    assert "already failed" in again["error"]
    assert "not found" in (await mcp_server.cancel_job("nope"))["error"]


async def test_a_launch_that_waits_for_a_gpu_is_cancelled(mcp_wired):
    db = mcp_wired.state.orchestrator.db
    launch_id = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch(launch_id, status="retrying")
    assert await mcp_server.cancel_launch(launch_id) == {"cancelled": launch_id}
    assert db.get_launch(launch_id)["status"] == "terminated"


async def test_a_launch_with_its_machine_is_ended_another_way(mcp_wired):
    db = mcp_wired.state.orchestrator.db
    launch_id = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch(launch_id, status="active", lambda_instance_id="i-1")
    answer = await mcp_server.cancel_launch(launch_id)
    assert "i-1" in answer["error"] and "terminate" in answer["error"]
    assert db.get_launch(launch_id)["status"] == "active"


async def test_the_owner_is_named_when_it_is_somebody_elses(mcp_wired):
    db = mcp_wired.state.orchestrator.db
    started = await mcp_server.run_job("gpu-smoke", {})
    task_id = started["task"]["id"]
    with db._lock:
        db._conn.execute("UPDATE tasks SET created_by='tally' WHERE id=?", (task_id,))
        db._conn.commit()
    answer = await mcp_server.cancel_job(task_id)
    assert "tally" in answer["error"] and "confirm_owner" in answer["error"]
    assert await mcp_server.cancel_job(task_id, confirm_owner="tally") == {
        "cancelled": task_id}


# == Autopilot (Phase 253) ======================================================


async def test_autopilot_cancels_a_job_and_a_launch(rig):
    dispatcher, orch, queue = rig
    pilot = Autopilot(orch.settings, orch, queue, load_templates(REPO_TEMPLATES_DIR)[0],
                      orch.db,
                      cancel_task=dispatcher.cancel_task)

    async def act(action, **args):
        return await pilot._execute("run", 0, action, args, frozenset())
    own, others, auto = (
        queue.enqueue(template="gpu-smoke", parameters={}, **more) for more in (
            {"created_by": "api"}, {"created_by": "alice"},
            {"created_by": "api", "auto_manage": True, "gpu_type": "gpu_1x_a10",
             "region": "us-east-1", "filesystem": "manifold-data"}))
    assert await act("cancel_job", task_id=own) == {"cancelled": own}
    assert "started by 'alice'" in (await act("cancel_job", task_id=others))["error"]
    # Its machine would end too, also where that needs a person's yes.
    assert "machine of its own" in (await act("cancel_job", task_id=auto))["error"]
    # The one that this run queued itself is its own to stop (Phase 325).
    mine = (await act("run_job", template="gpu-smoke", auto_manage=True,
                      instance_type="gpu_1x_a10", region="us-east-1",
                      filesystem="manifold-data"))["task"]["id"]
    assert (await act("get_job_status", task_id=mine))["lifecycle"]
    assert "error" not in await act("cancel_job", task_id=mine)
    assert [queue.get(i)["status"] for i in (own, others, auto)] == [
        "failed", "queued", "queued"]
    assert "not found" in (await act("cancel_job", task_id="nope"))["error"]

    launch_id = orch.db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=129, created_by="api")
    orch.db.update_launch(launch_id, status="retrying")
    assert await act("cancel_launch", launch_id=launch_id) == {"cancelled": launch_id}
