"""Phase 127: a run that repeats one failing tool call is told, then paused.

A model was seen sending one failing call twelve times in a row with
nothing stepping in. LoopGuard (app/harness/loop_guard.py) counts such
failures; the runtime puts a hint in the reminder from the third and pauses
the run at harness.max_repeated_failures. What must never trip it is the
ordinary work it looks like: running the same failing test between edits,
and waiting for something to start.

No network, no Docker, no real cloud, no real model.
"""

from __future__ import annotations

import pytest

from app.harness import runtime as runtime_module
from app.harness.loop_guard import HINT_AFTER, SLOW_SECONDS, LoopGuard, Outcome, Repeat
from tests.harness_support import (
    EventLog,
    Reply,
    ScriptedModel,
    call,
    isolate_home,
    make_git_repo,
    wait_run_end,
)
from tests.test_harness_r1_runtime import ADMIN, local, runtimes  # noqa: F401  (fixture)

HINT = "You have sent the same"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


# == the rule itself ==============================================================


def failed(tool="edit_file", arguments=None, **over):
    return Outcome(tool=tool, arguments=arguments or {"path": "a"}, ok=False,
                   **{"read_only": False, **over})


def worked(tool="edit_file", arguments=None, **over):
    return Outcome(tool=tool, arguments=arguments or {"path": "b"}, ok=True,
                   **{"read_only": False, **over})


READ = worked("read_file", read_only=True)


def after(*replies) -> Repeat | None:
    guard = LoopGuard()
    for reply in replies:
        guard.reply_done(reply if isinstance(reply, list) else [reply])
    return guard.repeat


def test_the_same_failing_call_is_counted_per_reply():
    assert after(failed()) == Repeat("edit_file", 1)
    assert after(failed(), failed(), failed()) == Repeat("edit_file", 3)


def test_arguments_are_compared_by_value_not_by_key_order():
    one = failed(arguments={"path": "a", "old": "x"})
    two = failed(arguments={"old": "x", "path": "a"})
    assert after(one, two) == Repeat("edit_file", 2)


@pytest.mark.parametrize("other", [
    failed(arguments={"path": "a "}),
    failed("write_file"),
], ids=["other arguments", "other tool"])
def test_a_different_call_has_its_own_count(other):
    assert after(failed(), failed(), other) == Repeat(other.tool, 1)


def test_two_calls_taking_turns_are_both_counted():
    a, b = failed(arguments={"path": "a"}), failed(arguments={"path": "b"})
    assert after(a, b, a, b, a) == Repeat("edit_file", 3)


def test_reading_in_between_does_not_start_the_count_over():
    assert after(failed(), READ, failed(), READ, failed()) == Repeat("edit_file", 3)


@pytest.mark.parametrize("change", [
    worked(),
    worked("run_shell"),
    Outcome(tool="run_shell", arguments={}, ok=None, read_only=False),
], ids=["an edit", "a command", "an unknown outcome"])
def test_a_change_in_between_starts_the_count_over(change):
    assert after(failed(), failed(), change) is None
    assert after(failed(), failed(), change, failed()) == Repeat("edit_file", 1)
    # The same inside one reply: what failed after the change is a first try.
    assert after(failed(), failed(), [change, failed()]) == Repeat("edit_file", 1)


def test_copies_in_one_reply_are_one_attempt():
    assert after([failed()] * 50) == Repeat("edit_file", 1)
    assert after([failed()] * 50, [failed()] * 50) == Repeat("edit_file", 2)


def test_a_slow_failure_is_not_counted():
    slow, quick = failed(seconds=SLOW_SECONDS), failed(seconds=SLOW_SECONDS - 0.01)
    assert after(*[slow] * 20) is None
    assert after(quick, quick) == Repeat("edit_file", 2)


def test_only_the_newest_reply_is_reported():
    assert after(failed(), failed(), failed(), READ) is None


def test_the_most_repeated_call_of_a_reply_is_reported():
    a, b = failed(arguments={"path": "a"}), failed("run_shell", {"command": "x"})
    assert after(a, a, [a, b]) == Repeat("edit_file", 3)
    assert after(a, a, [b, a]) == Repeat("edit_file", 3)


def test_reset_forgets_everything():
    guard = LoopGuard()
    for _ in range(4):
        guard.reply_done([failed()])
    guard.reset()
    assert guard.repeat is None
    guard.reply_done([failed()])
    assert guard.repeat == Repeat("edit_file", 1)


def test_arguments_that_were_not_json_are_compared_as_text():
    # The raw text can hold a lone surrogate; it must not raise.
    bad = failed(arguments='{"path": "\ud800')
    assert after(bad, bad) == Repeat("edit_file", 2)


# == in a run =====================================================================

READ_MISSING = Reply(tool_calls=[call("read_file", {"path": "missing.txt"})])


async def session(tmp_path, runtimes, model, files=None, **settings):  # noqa: F811
    repo = make_git_repo(tmp_path / "repo", files or {"a.txt": "a\n"})
    runtime = runtimes(tmp_path, model, **settings)
    view = await runtime.create_session({"model": "scripted", **local(repo)}, **ADMIN)
    return runtime, view["id"]


def last_message(payload: dict) -> str:
    return str(payload["messages"][-1]["content"])


async def test_a_stuck_run_is_told_and_then_paused(tmp_path, runtimes):  # noqa: F811
    model = ScriptedModel([READ_MISSING] * 20)
    runtime, sid = await session(tmp_path, runtimes, model)
    log = EventLog(runtime.db)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)

    assert (row["status"], row["status_reason"]) == ("paused", "repeated_failure")
    assert row["last_error"] == ("The model sent the same read_file call 6 times and it failed "
                                 "every time, with nothing changed in between.")
    assert len(model.payloads) == 6                 # and it was not asked a seventh time
    hinted = [HINT in last_message(p) for p in model.payloads]
    # Request n answers n-1 failures: the hint starts with the third.
    assert hinted == [False] * HINT_AFTER + [True] * 3
    assert ("You have sent the same read_file call 4 times and it failed every time"
            in last_message(model.payloads[4]))
    assert "The run pauses at 6 such failures." in last_message(model.payloads[4])
    # Whoever follows the session is told why it stopped.
    assert log.of("session_status", sid)[-1] == {"status": "paused",
                                                 "reason": "repeated_failure"}


async def test_the_same_failing_check_between_edits_never_trips_it(tmp_path, runtimes):  # noqa: F811
    """The edit-and-test loop: one check fails 12 times, and each time the
    file it reads has changed."""
    script = []
    for n in range(12):
        script.append(Reply(tool_calls=[call("run_shell", {"command": "grep done a.txt"})]))
        script.append(Reply(tool_calls=[call("write_file", {"path": "a.txt",
                                                            "content": f"try {n}\n"})]))
    model = ScriptedModel([*script, Reply(content="stopping here")])
    runtime, sid = await session(tmp_path, runtimes, model)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("completed", None)
    results = [t["meta"]["ok"] for t in runtime.db.list_harness_turns(sid)
               if t["role"] == "tool"]
    assert results == [False, True] * 12            # the checks did fail, the writes worked
    assert not any(HINT in last_message(p) for p in model.payloads)


async def test_a_message_starts_the_count_over(tmp_path, runtimes):  # noqa: F811
    """A person who answers a stuck run gives it a full set of tries."""
    holder: dict = {}

    def fifth_try(_payload):
        # Someone writes while the model is on its fifth try.
        holder["runtime"].db.add_harness_inbox(holder["sid"], "the file is there now",
                                               kind="user", created_by=ADMIN["principal"])
        return READ_MISSING

    model = ScriptedModel([*[READ_MISSING] * 4, fifth_try, *[READ_MISSING] * 5,
                           Reply(content="gave up")])
    runtime, sid = await session(tmp_path, runtimes, model)
    holder.update(runtime=runtime, sid=sid)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    # Ten failures of one call in all, never six since the last message.
    assert (row["status"], row["status_reason"]) == ("completed", None)
    failures = [t for t in runtime.db.list_harness_turns(sid)
                if t["role"] == "tool" and t["meta"]["ok"] is False]
    assert len(failures) == 10


async def test_resume_gives_a_paused_run_a_new_count(tmp_path, runtimes):  # noqa: F811
    model = ScriptedModel([READ_MISSING] * 6)
    runtime, sid = await session(tmp_path, runtimes, model)
    await runtime.send_message(sid, "go", **ADMIN)
    assert (await wait_run_end(runtime, sid))["status_reason"] == "repeated_failure"

    model.push(READ_MISSING, Reply(content="found another way"))
    await runtime.resume(sid, **ADMIN)
    row = await wait_run_end(runtime, sid)
    # What stopped the run before is over: last_error is about this one.
    assert (row["status"], row["status_reason"], row["last_error"]) == (
        "completed", None, None)
    # The history still shows the failures, so the model knows what it did;
    # the hint counts only this run's.
    assert HINT not in last_message(model.payloads[-1])


async def test_zero_turns_the_pause_off_but_not_the_hint(tmp_path, runtimes):  # noqa: F811
    model = ScriptedModel([READ_MISSING] * 20)
    runtime, sid = await session(tmp_path, runtimes, model, max_repeated_failures=0,
                                 max_steps_per_run=12)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "step_limit_reached")
    assert len(model.payloads) == 12
    assert HINT in last_message(model.payloads[-1])
    assert "The run pauses" not in last_message(model.payloads[-1])


async def test_a_command_that_waits_is_not_a_loop(tmp_path, runtimes):  # noqa: F811
    """`sleep 30 && curl ...` while a server starts: the clock says each
    try took longer than SLOW_SECONDS."""
    now = [0.0]

    def clock():
        now[0] += SLOW_SECONDS
        return now[0]

    model = ScriptedModel([READ_MISSING] * 10 + [Reply(content="it is up")])
    runtime, sid = await session(tmp_path, runtimes, model, clock=clock)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("completed", None)
    assert not any(HINT in last_message(p) for p in model.payloads)


async def test_asking_again_for_a_denied_command_is_a_loop(tmp_path, runtimes,  # noqa: F811
                                                           monkeypatch):
    """A person who said no is not asked the same thing for a hundred steps."""
    asked = []

    async def deny(self, *args, **kwargs):
        asked.append(args)
        return "denied"

    monkeypatch.setattr(runtime_module.ApprovalGate, "request", deny)
    model = ScriptedModel([Reply(tool_calls=[call("run_shell", {"command": "make deploy"})])] * 20)
    runtime, sid = await session(tmp_path, runtimes, model)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "repeated_failure")
    assert len(asked) == 6


async def test_an_unknown_tool_or_bad_arguments_are_counted_too(tmp_path, runtimes):  # noqa: F811
    for tool_call in (call("no_such_tool", {"x": 1}), call("read_file", '{"path": ')):
        where = tmp_path / tool_call["name"]
        model = ScriptedModel([Reply(tool_calls=[tool_call])] * 20)
        runtime, sid = await session(where, runtimes, model)
        await runtime.send_message(sid, "go", **ADMIN)
        row = await wait_run_end(runtime, sid)
        assert row["status_reason"] == "repeated_failure", tool_call
        assert len(model.payloads) == 6


async def test_one_reply_with_many_copies_does_not_pause_the_run(tmp_path, runtimes):  # noqa: F811
    copies = Reply(tool_calls=[call("read_file", {"path": "missing.txt"}) for _ in range(20)])
    model = ScriptedModel([copies, Reply(content="that file is missing")])
    runtime, sid = await session(tmp_path, runtimes, model)
    await runtime.send_message(sid, "go", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("completed", None)
