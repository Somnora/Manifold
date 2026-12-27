"""Phase 297: a session whose machine does not answer waits for it.

After a change of network a machine is back in a minute or two. The session went
on without it: every tool said "not connected", and the model gave up."""

import asyncio
import os
from pathlib import Path

import pytest

from app.patience import MACHINE_LOOK_SECONDS, PATIENCE_SECONDS
from tests.harness_support import (
    EventLog, LocalBashConnection, Reply, ScriptedModel, build_runtime, call,
    make_git_repo, wait_run_end, wait_until)
from tests.test_harness_runtime import turns_of

WHO = {"principal": "op1", "role": "operator"}


class Machine(LocalBashConnection):
    """Does not answer for the next `away` looks at it."""

    away = 0
    last_error = "connection dropped"

    def ssh_connection(self):
        return None if self.away else super().ssh_connection()


@pytest.fixture
async def session(tmp_path):
    class Dispatcher:
        def touch_activity(self, instance_id):
            pass
    root = Path(os.path.realpath(make_git_repo(tmp_path / "there", {"a.txt": "x\n"})))
    it = type("Session", (), {})()
    it.machine, it.slept, it.root = Machine(tmp_path / "box"), [], root
    it.connections = {"i-1": it.machine}
    it.model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "b.txt", "content": "hi\n"})]),
        Reply(content="done")])
    it.runtime = build_runtime(
        tmp_path, it.model, connection_for=lambda iid: it.connections.get(iid),
        remote_allowed_roots=(os.path.realpath(tmp_path),), dispatcher=Dispatcher())

    async def sleep(seconds):
        it.slept.append(seconds)
        it.machine.away = max(0, it.machine.away - 1)
        await asyncio.sleep(0)
    it.runtime._sleep = sleep
    it.log = EventLog(it.runtime.db)
    view = await it.runtime.create_session(
        {"model": "scripted", "workspace_kind": "remote_gpu", "instance_id": "i-1",
         "workspace_root": str(root)}, **WHO)
    it.id = view["id"]
    yield it
    await it.runtime.stop()
    it.runtime.db.close()


def tools(session) -> list[str]:
    return [t["content"] for t in turns_of(session.runtime, session.id) if t["role"] == "tool"]


async def test_it_goes_on_when_the_machine_answers_again(session):
    session.machine.away = 5
    await session.runtime.send_message(session.id, "go", **WHO)
    assert (await wait_run_end(session.runtime, session.id))["status"] == "completed"
    assert session.slept == [MACHINE_LOOK_SECONDS] * 5
    assert session.log.of("machine_waiting", session.id) == [
        {"instance_id": "i-1", "message": "connection dropped"}]
    assert (session.root / "b.txt").read_text() == "hi\n" and len(tools(session)) == 1


@pytest.mark.parametrize("commands_later", [0, 3, 7])
async def test_a_link_that_breaks_before_the_next_change(session, commands_later):
    """While Manifold looks at the file, or makes the checkpoint. Nobody has to
    approve the change for that, and it is made once."""
    real, left = session.machine.create_process, [None] * commands_later

    async def breaks(command, **kwargs):
        if not (session.root / "b.txt").exists() or session.slept:
            return await real(command, **kwargs)
        if left:
            left.pop()
            return await real(command, **kwargs)
        session.machine.away = 4
        raise ConnectionError("the network is gone")
    session.machine.create_process = breaks
    session.model.replies.insert(1, Reply(tool_calls=[
        call("write_file", {"path": "c.txt", "content": "c\n"})]))
    await session.runtime.send_message(session.id, "go", **WHO)
    assert (await wait_run_end(session.runtime, session.id))["status"] == "completed"
    assert session.slept == [MACHINE_LOOK_SECONDS] * 4
    assert (session.root / "c.txt").read_text() == "c\n", tools(session)
    assert not session.log.of("approval_requested", session.id)


async def test_after_ten_minutes_the_model_is_told(session):
    """Once: not ten more minutes before each of its next requests."""
    session.machine.away = 10_000
    await session.runtime.send_message(session.id, "go", **WHO)
    assert (await wait_run_end(session.runtime, session.id))["status"] == "completed"
    assert sum(session.slept) == PATIENCE_SECONDS
    assert len(session.log.of("machine_waiting", session.id)) == 1
    assert "i-1 is not connected" in tools(session)[0]


async def test_a_machine_that_was_ended_is_not_waited_for(session):
    del session.connections["i-1"]
    await session.runtime.send_message(session.id, "go", **WHO)
    assert (await wait_run_end(session.runtime, session.id))["status"] == "completed"
    assert not session.slept and "i-1 is not connected" in tools(session)[0]


async def test_the_wait_ends_when_a_person_stops_it(session):
    async def long(_seconds):
        await asyncio.sleep(60)
    session.runtime._sleep = long
    session.machine.away = 1
    await session.runtime.send_message(session.id, "go", **WHO)
    await wait_until(lambda: session.log.of("machine_waiting", session.id))
    await session.runtime.interrupt(session.id, **WHO)
    row = await wait_run_end(session.runtime, session.id, timeout=10)
    assert (row["status"], row["status_reason"]) == ("paused", "interrupted_by_user")
    assert not (session.root / "b.txt").exists()
