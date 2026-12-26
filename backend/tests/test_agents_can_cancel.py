"""Phase 252: an agent can stop what it can start.

It had run_job and launch_gpu, and no tool that took either back. A job with a
mistake in it ran on, and so did a launch that nobody needed any more.
"""

from __future__ import annotations

from app import mcp_server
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
