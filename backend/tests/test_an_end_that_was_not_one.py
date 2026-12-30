"""Phase 457: two ends that Manifold wrote down and that were none.

A job that is followed by asking its machine, after a restart of Manifold or a
break, could be looked at in the moment between its container's end and the
removal of it. The container was asked for its exit code when it was gone, and
a job that had succeeded was failed with -1.

A mistake of Manifold's own during a launch closed the launch as failed. That
its machine may run on, and costs money, was said nowhere, and one that was
ready already was called failed.
"""

import pytest

from app.connections import ConnectionState
from tests.test_provisioning_gate import Bell
from tests.test_readopt import plant_running_task, rig  # noqa: F401


class Machine:
    """What docker says about the job's container, one look after the other."""

    def __init__(self, *states, codes=()):
        self.state = ConnectionState.CONNECTED
        self.states, self.codes = list(states), list(codes)

    def ssh_connection(self):
        return None                      # it has no log to read

    async def run(self, command, **_more):
        if ".State.ExitCode" in command:
            code = self.codes.pop(0) if self.codes else ""
            if isinstance(code, Exception):
                raise code
            return (0 if code else 1), code, ""
        return 0, self.states.pop(0) if len(self.states) > 1 else self.states[0], ""


async def ended(rig, machine):           # noqa: F811
    d, orch, queue, db = rig
    task_id = plant_running_task(queue, db)
    orch.connections["i-test"] = machine
    await d._readopt_running_tasks()
    task = queue.get(task_id)
    return task["status"], task["exit_code"], task["error"]


@pytest.mark.parametrize("code,status", [(0, "succeeded"), (3, "failed")])
async def test_a_container_that_is_just_being_removed(rig, code, status):   # noqa: F811
    machine = Machine("running\n", "exited\n", f"{code}\n")
    assert (await ended(rig, machine))[:2] == (status, code)


@pytest.mark.parametrize("nothing", ["", ConnectionError("the link is gone")])
async def test_no_answer_is_no_exit_code(rig, nothing):   # noqa: F811
    machine = Machine("exited\n", codes=[nothing, "4\n"])
    status, code, error = await ended(rig, machine)
    assert (status, code) == ("failed", 4) and error.startswith("container exited 4")


async def test_a_container_that_stays_has_the_code(rig):   # noqa: F811
    assert await ended(rig, Machine("exited\n", codes=["0\n"])) == ("succeeded", 0, None)


@pytest.fixture
def bell(orchestrator):
    orchestrator.notifier = Bell()
    return orchestrator.notifier.rung


async def launched(orchestrator):
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")
    return await orchestrator.wait_for_launch(launch["id"])


def breaks(orchestrator, monkeypatch, name, error="a bug."):
    async def broken(*_args, **_more):
        raise RuntimeError(error)
    monkeypatch.setattr(orchestrator, name, broken)


async def test_a_launch_that_broke_says_that_its_machine_may_run(
        orchestrator, monkeypatch, bell):
    breaks(orchestrator, monkeypatch, "_wait_until_active")
    launch = await launched(orchestrator)
    machine = launch["lambda_instance_id"]
    assert launch["status"] == "failed" and machine
    assert launch["error"] == (
        "internal error: a bug; its machine may still be running and cost money: "
        "terminate it if you do not want it.")
    [(kind, title, body)] = bell
    assert (kind, title) == ("setup_incomplete", "gpu_1x_a10 is not ready to use")
    assert body == "Internal error: a bug. It costs money until it is ended."


async def test_one_that_broke_before_there_was_a_machine_does_not(
        orchestrator, monkeypatch, bell):
    breaks(orchestrator, monkeypatch, "_launch_with_retry")
    launch = await launched(orchestrator)
    assert (launch["status"], launch["error"], bell) == ("failed", "internal error: a bug.", [])


@pytest.mark.parametrize("name", ["_record_boot_times", "_record_silent_sidecar"])
async def test_a_machine_that_is_ready_stays_ready(orchestrator, monkeypatch, bell, name):
    breaks(orchestrator, monkeypatch, name)
    launch = await launched(orchestrator)
    await orchestrator._launch_tasks[launch["id"]]
    launch = orchestrator.db.get_launch(launch["id"])
    assert (launch["status"], launch["error"], bell) == ("active", None, [])


async def test_one_that_was_ended_meanwhile_stays_ended(orchestrator, monkeypatch, bell):
    async def ended_and_broken(plan, instance_id):
        orchestrator.db.update_launch(plan.launch_id, status="terminated")
        raise RuntimeError("a bug")
    monkeypatch.setattr(orchestrator, "_wait_until_active", ended_and_broken)
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data")
    await orchestrator._launch_tasks[launch["id"]]
    assert orchestrator.db.get_launch(launch["id"])["status"] == "terminated" and not bell
