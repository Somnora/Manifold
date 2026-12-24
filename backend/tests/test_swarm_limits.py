"""Phase 134: a swarm's limits hold for the whole swarm.

- a limit of N helpers means N, however many are asked for at once;
- a token budget or spend limit covers the session's helpers, and theirs;
- what a coordinator reads about a helper is true: a refusal in its own
  words, a passed check only while the files are as they were checked, no
  "$0" for a cost nobody measured.

No spend, no network: scripted models on throwaway repositories.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from app.agent_capsules import last_check, launched_cost
from app.agent_cli import describe_tokens
from app.config import SwarmSettings
from app.harness import HarnessError, SwarmOrchestrator, budgets
from app.harness.prompts import build_reminder
from app.harness.tools import ToolProblem, ToolRegistry
from app.harness.tools.manifold_ops import _refuse_over_spend_limit
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    make_git_repo,
    wait_run_end,
    wait_until,
)

WHO = {"principal": "owner", "role_level": "admin"}


def _usage(total: int) -> dict:
    return {"prompt_tokens": total - 50, "completion_tokens": 50, "total_tokens": total}


@pytest.fixture
async def make_swarm(tmp_path):
    runtimes = []

    async def make(model, *, limit: int = 8, depth: int = 2, session: dict | None = None,
                   **options):
        repo = make_git_repo(tmp_path / "repo", {"a.py": "x = 1\n"})
        runtime = build_runtime(tmp_path, model, swarm=SwarmSettings(
            max_concurrent_subagents=limit, max_nesting_depth=depth), **options)
        runtimes.append(runtime)
        swarm = runtime.swarm = SwarmOrchestrator(
            runtime=runtime, db=runtime.db, settings=runtime.settings)
        parent = await runtime.create_session(
            {"model": "m", "workspace_kind": "local", "workspace_root": str(repo),
             **(session or {})}, principal="owner", role="admin")
        return runtime, swarm, parent["id"]

    yield make
    for runtime in runtimes:
        await runtime.stop()
        runtime.db.close()


# == how many helpers =================================================================


async def test_asking_for_many_at_once_starts_no_more_than_the_limit(make_swarm):
    go = asyncio.Event()
    runtime, swarm, parent = await make_swarm(
        ScriptedModel([Reply(content="x", wait_for=go) for _ in range(20)]), limit=2)
    results = await asyncio.gather(*(
        swarm.spawn_subagent(parent, role="coder", goal="g", **WHO) for _ in range(8)),
        return_exceptions=True)
    started = [r["subagent_id"] for r in results if isinstance(r, dict)]
    refused = [r for r in results if isinstance(r, HarnessError)]
    assert len(started) == 2 and len(refused) == 6
    assert all("concurrency limit" in r.message and r.status == 409 for r in refused)
    assert len(runtime.db.list_harness_subagents(parent_session_id=parent)) == 2
    go.set()
    for sid in started:
        await wait_run_end(runtime, sid)
    # A slot is free again, also after a start that failed.
    with pytest.raises(HarnessError):
        await swarm.spawn_subagent(parent, role="coder", goal="g", lora_name="x",
                                   lora_path="/etc/passwd", **WHO)
    assert swarm._active() == 0


async def test_a_message_that_starts_a_run_needs_a_free_slot(make_swarm):
    go = asyncio.Event()
    runtime, swarm, parent = await make_swarm(
        ScriptedModel([Reply(content="first"), Reply(content="x", wait_for=go),
                       Reply(content="more")]), limit=1)
    first = (await swarm.spawn_subagent(parent, role="coder", goal="g", **WHO))["subagent_id"]
    await wait_run_end(runtime, first)
    second = (await swarm.spawn_subagent(parent, role="coder", goal="g", **WHO))["subagent_id"]
    with pytest.raises(HarnessError, match="concurrency limit"):
        await swarm.message_subagent(first, "do more", **WHO)
    await swarm.message_subagent(second, "a word while it runs", **WHO)      # starts nothing
    go.set()
    await wait_run_end(runtime, second)


async def test_waiting_for_a_helper_without_a_run_does_not_spin(make_swarm, monkeypatch):
    """Its row can say running with no run here (it is just starting, or a
    crash left it): the wait asked the database in a tight loop."""
    runtime, swarm, parent = await make_swarm(ScriptedModel([Reply(content="x")]))
    sid = (await swarm.spawn_subagent(parent, role="coder", goal="g", **WHO))["subagent_id"]
    await wait_run_end(runtime, sid)
    runtime.db.set_harness_status(sid, "running")
    asked, real = 0, runtime.db.get_harness_session

    def counted(session_id):
        nonlocal asked
        asked += 1
        return real(session_id)

    monkeypatch.setattr(runtime.db, "get_harness_session", counted)
    res = await swarm.wait_subagents(parent, [sid], timeout_seconds=0.6, **WHO)
    assert res["all_finished"] is False and res["outcomes"][0]["timed_out"] is True
    assert asked < 30
    runtime.db.set_harness_status(sid, "completed")


# == tokens ============================================================================


async def test_a_token_budget_covers_the_helpers(make_swarm):
    runtime, swarm, parent = await make_swarm(
        ScriptedModel([Reply(content="x", usage=_usage(950)) for _ in range(9)]),
        session={"token_budget": 1000})
    first = await swarm.spawn_subagent(parent, role="explorer", goal="g", **WHO)
    await wait_run_end(runtime, first["subagent_id"])
    second = await swarm.spawn_subagent(parent, role="explorer", goal="g", **WHO)
    # It may use what is left of the 1,000, not another 1,000.
    assert runtime.db.get_harness_session(second["subagent_id"])["token_budget"] == 50
    await wait_run_end(runtime, second["subagent_id"])
    with pytest.raises(HarnessError) as refused:
        await swarm.spawn_subagent(parent, role="explorer", goal="g", **WHO)
    assert "token_budget exhausted" in refused.value.message
    assert "1,900 tokens used, helpers included" in refused.value.message

    view = runtime.get(parent, role="admin")
    assert (view["tokens_used"], view["tokens_used_with_helpers"]) == (0, 1900)
    assert "1900 with its helpers" in describe_tokens(view)
    tree = await swarm.swarm_tree(parent, role_level="admin")
    assert (tree["tokens_used_total"], tree["token_budget"]) == (1900, 1000)


async def test_a_running_helper_stops_at_its_coordinators_budget(make_swarm):
    more = [call("read_file", {"path": "a.py"})]
    runtime, swarm, parent = await make_swarm(
        ScriptedModel([Reply(tool_calls=more, usage=_usage(400)) for _ in range(9)]),
        session={"token_budget": 1000})
    sid = (await swarm.spawn_subagent(parent, role="explorer", goal="g", **WHO))["subagent_id"]
    # The coordinator uses 300 meanwhile: the helper's own budget would
    # still allow a third call, the 1,000 in all do not.
    runtime.db.update_harness_session(parent, tokens_used=300)
    row = await wait_run_end(runtime, sid)
    assert (row["status"], row["status_reason"]) == ("paused", "token_budget_reached")
    assert row["tokens_used"] < row["token_budget"] == 1000
    assert f"set on session {parent}, which started this helper," in row["last_error"]


def test_the_reminder_says_when_the_figures_include_helpers():
    common = dict(step=1, tokens_used=7, token_budget=9)
    alone = build_reminder(**common)
    together = build_reminder(**common, with_helpers=True)
    assert "Tokens used by this session: 7" in alone
    assert "Tokens used by this session and its helpers: 7" in together


# == dollars ===========================================================================


def _spend(**by_session):
    def of(sid):
        low, up, launches = by_session.get(sid, (0.0, 0.0, 0))
        return {"spend_usd": low, "spend_usd_upper": up, "launches": launches}
    return of


async def test_a_spend_limit_covers_the_helpers(make_swarm):
    runtime, swarm, parent = await make_swarm(
        ScriptedModel([Reply(content="x") for _ in range(9)]),
        session={"spend_limit_usd": 2.0})
    sid = (await swarm.spawn_subagent(parent, role="coder", goal="g", **WHO))["subagent_id"]
    await wait_run_end(runtime, sid)
    db = runtime.db

    def refusal(session_id: str, spend_of) -> str | None:
        ctx = SimpleNamespace(session=db.get_harness_session(session_id),
                              services=SimpleNamespace(db=db, spend_of_session=spend_of))
        try:
            _refuse_over_spend_limit(ctx)
        except ToolProblem as exc:
            return str(exc)
        return None

    assert refusal(parent, _spend(**{sid: (1.0, 1.0, 1)})) is None
    # The helper spent it, the coordinator may not launch; and the reverse.
    assert "limit of $2.00" in refusal(parent, _spend(**{sid: (2.5, 2.5, 1)}))
    both = refusal(sid, _spend(**{parent: (2.5, 2.5, 1)}))
    assert f"the spend limit of session {parent}, which covers its helpers," in both
    unknown = refusal(sid, _spend(**{parent: (None, None, 1)}))
    assert "cannot be bounded" in unknown

    runtime._spend_fn = _spend(**{sid: (2.5, 2.5, 1)})
    reached = budgets.reached(db, runtime._spend, parent)
    assert (reached.reason, reached.owner, reached.used) == ("spend_limit_reached", parent, 2.5)
    with pytest.raises(HarnessError, match="spend_limit_usd exhausted"):
        await swarm.spawn_subagent(parent, role="coder", goal="g", **WHO)


def test_no_launch_is_not_a_cost_of_zero():
    assert launched_cost({"spend_usd": 0.0, "launches": 0}) is None
    assert launched_cost({"spend_usd": None, "launches": 1}) is None
    assert launched_cost(None) is None
    assert launched_cost({"spend_usd": 0.5, "launches": 1}) == 0.5


# == what the coordinator is told ==========================================================


async def test_a_refusal_reaches_the_model_in_its_own_words(make_swarm):
    spawn = call("spawn_subagent", {"role": "coder", "goal": "g"})
    runtime, swarm, coordinator = await make_swarm(ScriptedModel([
        Reply(tool_calls=[spawn]), Reply(content="ok")]), limit=1, session={"swarm": True})
    swarm._starting.add("another helper")               # the one slot is taken
    await runtime.send_message(coordinator, "go", principal="owner", role="admin")
    await wait_run_end(runtime, coordinator)
    swarm._starting.clear()
    [result] = [t for t in runtime.db.list_harness_turns(coordinator) if t["role"] == "tool"]
    assert result["meta"]["ok"] is False
    assert "swarm concurrency limit reached (1/1 active subagents)" in result["content"]
    assert "internal error" not in result["content"]


def test_an_argument_an_older_session_still_sends_is_not_refused():
    """A session keeps the tool schemas it was created with, and the merge
    tool's had a `strategy` until phase 134."""
    registry = ToolRegistry.for_session(
        workspace_kind="local", manifold_ops=False, mcp_specs=(), checkpoints_available=True,
        swarm_tools=True)
    call_args = {"subagent_id": "hs_1", "strategy": "cherry_pick"}
    assert registry.validate("integrate_subagent_diff", call_args) == []
    assert registry.validate("integrate_subagent_diff", {**call_args, "force": True}) == [
        "unknown argument 'force'"]
    assert "strategy" not in json.dumps(registry.get("integrate_subagent_diff").schema())


def _turns(*steps) -> list[dict]:
    """[(tool, arguments, ok, extra meta)] as stored turns."""
    turns = []
    for n, (tool, arguments, ok, meta) in enumerate(steps):
        turns += [
            {"role": "assistant", "tool_calls": [
                {"id": f"c{n}", "name": tool, "arguments": json.dumps(arguments)}]},
            {"role": "tool", "tool_name": tool, "tool_call_id": f"c{n}",
             "meta": {"ok": ok, **meta}}]
    return turns


PASSED = ("verify_workspace", {"command": "pytest -q"}, True, {"risk": "build_test"})
FAILED = ("verify_workspace", {"command": "pytest -q"}, False,
          {"risk": "build_test", "data": {"exit_code": 1}})


@pytest.mark.parametrize("later", [
    ("write_file", {"path": "a.py"}, True, {}),
    ("edit_file", {"path": "a.py"}, None, {}),                  # how it ended is unknown
    ("git_rollback", {}, True, {"data": {"outcome": "partial"}}),
    ("integrate_subagent_diff", {}, False, {"data": {"outcome": "partial"}}),
    ("run_shell", {"command": "sed -i s/a/b/ a.py"}, True, {"risk": "mutating"}),
    ("run_shell", {"command": "make gen"}, False,
     {"risk": "mutating", "data": {"exit_code": 2}}),
])
def test_a_passed_check_is_void_once_files_may_have_changed(later):
    check = last_check(_turns(PASSED, later))
    assert (check.command, check.passed) == ("pytest -q", None)
    assert "passed" in check.note
    assert last_check(_turns(PASSED, later, FAILED)).passed is False


@pytest.mark.parametrize("later", [
    ("read_file", {"path": "a.py"}, True, {}),
    ("edit_file", {"path": "a.py"}, False, {}),
    ("write_file", {"path": "a.py"}, None, {"approval": "denied"}),
    ("integrate_subagent_diff", {}, False, {"data": {"outcome": "conflict"}}),
    ("run_shell", {"command": "ls"}, True, {"risk": "read_only"}),
    ("run_shell", {"command": "pytest"}, True, {"risk": "build_test"}),
    ("run_shell", {"command": "rm x"}, False, {"risk": "mutating"}),        # never ran
])
def test_a_passed_check_stands_while_nothing_changed(later):
    check = last_check(_turns(PASSED, later))
    assert (check.passed, check.note) == (True, None)


def test_no_check_and_an_unknown_end():
    assert last_check(_turns(("read_file", {}, True, {}))) == last_check([])
    assert last_check([]).passed is None and last_check([]).note is None
    unknown = last_check(_turns(PASSED, ("verify_workspace", {"command": "x"}, None, {})))
    assert (unknown.command, unknown.passed) == ("x", None) and "unknown" in unknown.note


@pytest.mark.parametrize("extra", [{}, {"approval": "denied"}, {"synthetic": "x", "started": False}])
def test_a_check_that_never_started_is_no_check(extra):
    """A model that forgot the command had "failed" its check: in its capsule,
    towards its coordinator, and on the way to the more expensive model."""
    never = ("verify_workspace", {}, False, extra)
    assert last_check(_turns(never)) == last_check([])
    assert last_check(_turns(PASSED, never)).passed is True
    stopped = ("verify_workspace", {"command": "x"}, False, {"synthetic": "x", "started": True})
    assert last_check(_turns(stopped)).passed is None


async def test_a_helpers_summary_and_the_tree_tell_what_is_not_merged(make_swarm):
    runtime, swarm, parent = await make_swarm(ScriptedModel([
        Reply(tool_calls=[call("verify_workspace", {"command": "true"})]),
        Reply(tool_calls=[call("write_file", {"path": "b.py", "content": "y = 1\n"})]),
        Reply(content="done")]))
    sid = (await swarm.spawn_subagent(parent, role="coder", goal="g", **WHO))["subagent_id"]

    async def approve_until_done():
        while runtime.is_running(sid):
            for card in runtime.db.pending_approvals():
                runtime.db.decide_approval(card["id"], "approved")
            await asyncio.sleep(0.02)

    await asyncio.wait_for(approve_until_done(), 60)
    [one] = (await swarm.wait_subagents(parent, [sid], **WHO))["outcomes"]
    assert one["status"] == "completed", one["last_error"]
    assert one["verification_passed"] is None and "after the last check" in one["verification_note"]
    assert (one["files_changed_count"], one["diff_error"]) == (1, None)
    assert one["estimated_cost_usd"] is None
    assert one["did"] == ("Wrote b.py. Ran 1 command, 0 failed. The check (true): files may have "
                          "changed after the last check, which passed.")

    node = (await swarm.swarm_tree(parent, role_level="admin"))["tree"]["children"][0]
    assert node["unmerged_files"] == 1 and node["estimated_cost_usd"] is None
    await swarm.integrate_subagent_diff(sid, **WHO)
    node = (await swarm.swarm_tree(parent, role_level="admin"))["tree"]["children"][0]
    assert node["unmerged_files"] == 0 and node["worktree_state"] == "integrated"
    await wait_until(lambda: not runtime.is_running(sid))
