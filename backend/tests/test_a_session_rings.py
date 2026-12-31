"""Phase 591: whoever gave an agent work and went away hears when it is over.

Autopilot's runs and jobs rang the bell, an agent session did not: one that ran
into its limit, lost its model or was cut short by a restart stood there paused,
with the machine that it had launched still on, until somebody looked."""

import re
from pathlib import Path

import pytest

from app.harness import stops
from app.harness.eval_runner import EvalRunner
from app.harness.persistence import RESTART_CAUSE
from app.notifications import NotificationCenter
from app.preferences import PreferenceStore
from tests.harness_support import Reply, ScriptedModel, build_runtime, call, wait_run_end, wait_until

ADMIN = {"principal": "owner", "role": "admin"}
ROOT = Path(__file__).parents[2]


class Hours:
    """A clock that goes on by `step` seconds with each look."""

    def __init__(self, step: float = 0.0):
        self.now, self.step = 1000.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def with_a_bell(runtime):
    runtime._notifier = NotificationCenter(
        runtime.db, PreferenceStore(runtime.db), sender=lambda *_: None)
    return runtime


def rang(runtime) -> list[tuple]:
    return [(n["title"], n["body"], n["ref"]) for n in runtime.db.list_notifications()
            if n["kind"] == "session_stopped"]


@pytest.fixture
async def start(tmp_path):
    """start(replies, **settings) -> (runtime, session): its first message is answered."""
    made = []

    async def make(replies, *, clock=None, **settings):
        (tmp_path / "work").mkdir(exist_ok=True)
        runtime = with_a_bell(build_runtime(
            tmp_path, ScriptedModel(replies), clock=clock or Hours(), **settings))
        made.append(runtime)
        view = await runtime.create_session(
            {"title": "the secret film", "model": "coder",
             "workspace": {"kind": "local", "root": str(tmp_path / "work")}}, **ADMIN)
        await runtime.send_message(view["id"], "go on", **ADMIN)
        return runtime, view["id"]
    yield make
    for runtime in made:
        await runtime.stop()
        runtime.db.close()


async def test_an_answer_that_took_a_while(start):
    runtime, sid = await start([Reply("done")], clock=Hours(100))
    await wait_run_end(runtime, sid)
    [(title, body, ref)] = rang(runtime)
    assert title == "An agent session is done" and ref == sid
    assert re.fullmatch(rf"Session {sid} answered after \d+ minutes\.", body)


async def test_an_answer_that_came_at_once(start):
    runtime, sid = await start([Reply("done")])
    await wait_run_end(runtime, sid)
    assert rang(runtime) == []


async def test_a_limit_that_is_reached(start):
    runtime, sid = await start(
        [Reply(tool_calls=[call("list_dir", {"path": "."})])] * 3, max_steps_per_run=1)
    await wait_run_end(runtime, sid)
    [(title, body, ref)] = rang(runtime)
    assert title == "An agent session stopped" and ref == sid
    assert "as many model calls as one run may make" in body
    assert "film" not in title + body and "work" not in body      # every role reads it


async def test_a_machine_that_is_still_on_is_named(start):
    runtime, sid = await start([Reply("done")])
    await wait_run_end(runtime, sid)
    launch(runtime.db, "i-1", f"harness:{sid} to train")
    launch(runtime.db, "i-2", "somebody else's")
    runtime._ring(sid, "paused", "no_answer")
    [(title, body, _)] = rang(runtime)
    assert title == "An agent session stopped, its machine is still on"
    assert body.endswith("Still on: gpu_1x_a10, $1.29 an hour.")


async def test_the_machine_that_it_works_on_is_named_too(start):
    runtime, sid = await start([Reply("done")])
    await wait_run_end(runtime, sid)
    launch(runtime.db, "i-1", f"harness:{sid} to train")
    launch(runtime.db, "i-2", "somebody else's")
    runtime.db._execute("UPDATE harness_sessions SET instance_id = 'i-2' WHERE id = ?", (sid,))
    runtime._ring(sid, "paused", "no_answer")
    [(title, *_)] = rang(runtime)
    assert title == "An agent session stopped, 2 of its machines are still on"


def launch(db, instance: str, purpose: str) -> None:
    made = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem=None,
        connection_mode="direct-ssh", hourly_rate_cents=129, purpose=purpose)
    db.update_launch(made, status="active", lambda_instance_id=instance)


async def test_a_person_who_interrupts_it_is_looking_at_it(start):
    runtime, sid = await start([Reply("slow", hang=True)])
    await wait_until(lambda: runtime.db.get_harness_session(sid)["status"] == "running")
    await runtime.interrupt(sid, **ADMIN)
    await wait_run_end(runtime, sid)
    assert rang(runtime) == []


async def test_a_restart_rings_once_for_each(start, tmp_path):
    runtime, sid = await start([Reply("slow", hang=True)])
    await wait_until(lambda: runtime.db.get_harness_session(sid)["status"] == "running")
    after = with_a_bell(build_runtime(tmp_path, ScriptedModel([])))
    try:
        assert after.recover_after_restart() == [sid]
        assert after.recover_after_restart() == []
        [(title, body, ref)] = rang(after)
        assert title == "An agent session was cut short" and ref == sid
        assert body.startswith(f"Session {sid}. Manifold ended while it was working.")
    finally:
        after.db.close()


async def test_a_quit_says_it_too(start):
    runtime, sid = await start([Reply("slow", hang=True)])
    await wait_until(lambda: runtime.db.get_harness_session(sid)["status"] == "running")
    await runtime.stop()
    assert [title for title, *_ in rang(runtime)] == ["An agent session was cut short"]


async def test_a_run_of_a_comparison_answers_to_the_comparison(start):
    runtime, sid = await start([])
    await wait_run_end(runtime, sid)
    before = len(rang(runtime))
    runtime.db.create_harness_eval_run({
        "id": "r1", "eval_id": "e1", "task_index": 0, "task_id": "t", "session_id": sid,
        "candidate_label": "a", "model_ref": "coder", "status": "running"})
    runtime._ring(sid, "paused", "no_answer")
    assert len(rang(runtime)) == before


def test_the_page_and_the_bell_know_the_same_stops():
    page = (ROOT / "dashboard/lib/sessionStatus.ts").read_text(encoding="utf-8")
    page = page.partition("const PAUSED")[2].partition("\n};")[0]
    known = set(re.findall(r"^  (\w+): \{", page, re.MULTILINE))
    assert known - set(stops.PAUSED) == {"interrupted_by_user"}
    assert set(stops.PAUSED) <= known and RESTART_CAUSE in stops.PAUSED


async def test_a_comparison_rings_when_it_is_over(start):
    runtime, _ = await start([Reply("done")])
    comparisons = EvalRunner(runtime)
    for status in ("completed", "failed", "cancelled"):
        comparisons._close(f"ev_{status}", status, None)
    assert sorted((title, ref) for title, _, ref in rang(runtime)) == [
        ("A model comparison is done", "ev_completed"),
        ("A model comparison was cut short", "ev_failed")]
