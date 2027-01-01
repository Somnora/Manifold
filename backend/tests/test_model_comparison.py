"""Phase 134: what a model comparison ("shootout") may claim.

Before it, a chosen LoRA adapter was never used although the scorecard named
it, a model that never answered could get a pass rate of 100%, every run
cost "$0" and the cost cap never stopped anything, and a comparison that was
running when the app stopped stayed "running" for ever, its copies left on
disk. All of it runs through the real app; no spend, no network.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent_capsules import counts_as_verified
from app.harness import eval_runner as evals
from app.harness.distill_export import build_dataset_rows
from app.harness.eval_runner import STOPPED_EARLY, EvalError, EvalRunner, compute_scorecard
from tests.harness_support import (
    PATIENCE_SECONDS,
    FakeGateway,
    Reply,
    ScriptedModel,
    build_harness_app,
    build_runtime,
    call,
    git_test,
    isolate_home,
    make_git_repo,
)
from tests.test_reconcile import launch_connected

OWNER = "owner-token-comparison"
HEADERS = {"Authorization": f"Bearer {OWNER}"}
WRONG = "def add(a, b):\n    return a - b\n"
RIGHT = "def add(a, b):\n    return a + b\n"
CHECK = "python3 -c 'import calc; assert calc.add(2, 3) == 5'"


def fixes_it() -> ScriptedModel:
    return ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "calc.py", "content": RIGHT})]),
        Reply(content="done")])


def says(text: str = "done", times: int = 1) -> ScriptedModel:
    return ScriptedModel([Reply(content=text) for _ in range(times)])


class ByName(FakeGateway):
    """Each model name has its own scripted model; any other name has no route."""

    def __init__(self, models: dict[str, ScriptedModel], **more):
        super().__init__(next(iter(models.values())), **more)
        self.models = models

    async def plan(self, requested, *, affinity=None, principal=None, wake=False):
        from app.gateway_router import RouteError
        if requested not in self.models:
            raise RouteError(404, f"nothing serves {requested}", "model_not_found")
        plan = await super().plan(requested, affinity=affinity, principal=principal, wake=wake)
        plan.attempts[0].client = self.models[requested]
        plan.attempts[0].upstream_model = requested
        return plan


@pytest.fixture
def compare(tmp_path, monkeypatch):
    """compare(models, files=..., tasks=..., ...) runs one comparison to its
    end through the routes and returns what GET /harness/evals/{id} says."""
    isolate_home(monkeypatch, tmp_path)

    def run(models: dict[str, ScriptedModel], *, files: dict | None = None, tasks=None,
            candidates=None, kind: str = "local", before=None, status: int = 201,
            root: str = "", app_options: dict | None = None, **body):
        repo = make_git_repo(tmp_path / "work" / "repo", files or {"calc.py": WRONG})
        if before:
            before(repo)
        app = build_harness_app(tmp_path, api_token=OWNER, **(app_options or {}))
        gateway = app.state.harness.gateway = ByName(models, kind=kind)
        with TestClient(app, headers=HEADERS) as client:
            if kind == "instance":
                gateway.instance_id = launch_connected(client)[1]
            answer = client.post("/harness/evals", json={
                "name": "t", "workspace_root": str(repo / root),
                "tasks": tasks or [{"goal": "fix add", "verification_command": CHECK}],
                "candidates": candidates or [{"label": m, "model_ref": m} for m in models],
                **body})
            assert answer.status_code == status, answer.text
            if status != 201:
                return answer.json()["detail"]
            done = wait_for_end(client, answer.json()["id"])
            listed = client.get(
                "/agent-capsules", params={"eval_id": done["id"]}).json()["capsules"]
            done["capsules"] = [client.get(f"/agent-capsules/{c['id']}").json()["capsule"]
                                for c in listed]
            left = app.state.harness.scratch_root / "worktrees"
            done["left"] = sorted(p.name for p in left.iterdir()) if left.exists() else []
            done["asked"] = {c["requested"] for c in gateway.plan_calls}
            done["repo"] = repo
            return done
    return run


def wait_for_end(client: TestClient, eval_id: str) -> dict:
    deadline = time.monotonic() + PATIENCE_SECONDS
    while time.monotonic() < deadline:
        ev = client.get(f"/harness/evals/{eval_id}").json()
        if ev["status"] != "running" and not ev["running"]:
            return ev
        time.sleep(0.03)
    raise AssertionError(f"comparison {eval_id} never ended")


def rows(done: dict) -> dict[str, dict]:
    return {run["candidate_label"]: run for run in done["runs"]}


def board(done: dict) -> dict[str, dict]:
    return {row["label"]: row for row in done["scorecard"]}


# == who is asked ======================================================================


def test_a_chosen_adapter_is_what_answers(compare):
    done = compare({"base": says(times=1), "my-adapter": fixes_it()}, candidates=[
        {"label": "plain", "model_ref": "base"},
        {"label": "tuned", "model_ref": "base", "lora_name": "my-adapter"}])
    assert rows(done)["tuned"]["verification_passed"] is True
    assert rows(done)["plain"]["verification_passed"] is False
    assert board(done)["tuned"]["lora_name"] == "my-adapter"
    sealed = {c["candidate_label"]: c["model_ref"] for c in done["capsules"]}
    assert sealed == {"plain": "base", "tuned": "my-adapter"}


def test_an_adapter_nobody_serves_fails_and_the_base_is_not_asked_instead(compare):
    base = fixes_it()
    done = compare({"base": base, "other": fixes_it()}, candidates=[
        {"label": "other", "model_ref": "other"},
        {"label": "tuned", "model_ref": "base", "lora_name": "missing"}])
    run = rows(done)["tuned"]
    assert run["status"] == "failed" and "nothing serves missing" in run["error"]
    assert run["verification_passed"] is None and base.payloads == []


# == what counts ========================================================================


def test_a_model_that_never_answered_is_not_graded(compare):
    dead = ScriptedModel([Reply(error="model is not loaded", status=404) for _ in range(9)])
    done = compare({"good": fixes_it(), "dead": dead})
    run = rows(done)["dead"]
    assert run["status"] == "failed" and "model is not loaded" in run["error"]
    assert (run["verification_passed"], run["check_output"]) == (None, None)
    assert board(done)["dead"]["pass_rate"] is None
    assert board(done)["good"]["pass_rate"] == 1.0


def test_a_check_that_passed_before_any_work_proves_nothing(compare):
    breaks = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "calc.py", "content": WRONG})]),
        Reply(content="done")])
    done = compare({"idle": says(), "breaks": breaks}, files={"calc.py": RIGHT})
    assert done["baselines"] == [{"task_index": 0, "passed": True, "output": "exit 0\n(no output)"}]
    idle, broke = rows(done)["idle"], rows(done)["breaks"]
    assert (idle["baseline_passed"], idle["verification_passed"]) == (True, True)
    assert board(done)["idle"] | {"pass_rate": None, "verified_count": 0,
                                  "already_passing_count": 1} == board(done)["idle"]
    # Breaking it still counts.
    assert broke["verification_passed"] is False
    assert "AssertionError" in broke["check_output"]
    assert board(done)["breaks"]["pass_rate"] == 0.0

    # And it is no "verified" example to train on.
    capsules = {c["candidate_label"]: c for c in done["capsules"]}
    assert capsules["idle"]["verification_passed"] is True          # what the check said
    assert not counts_as_verified(capsules["idle"])
    _rows, _n, stats = build_dataset_rows(list(capsules.values()), fmt="sharegpt_tools")
    assert stats["exported_rows"] == 0
    pairs, _n, _stats = build_dataset_rows(list(capsules.values()), fmt="dpo_pairs")
    assert pairs == []


def test_a_model_that_ran_out_of_steps_is_still_checked(compare):
    busy = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "calc.py", "content": RIGHT})]),
        *[Reply(tool_calls=[call("read_file", {"path": "calc.py"})]) for _ in range(9)]])
    done = compare({"busy": busy, "good": fixes_it()}, max_steps_per_task=2)
    run = rows(done)["busy"]
    assert run["status"] == "failed" and "all its steps" in run["error"]
    assert run["verification_passed"] is True


def test_a_check_that_cannot_start_says_so(compare):
    done = compare({"a": says(), "b": says()}, tasks=[
        {"goal": "g", "verification_command": "no-such-program --check"}])
    assert done["baselines"][0]["passed"] is False
    assert done["baselines"][0]["output"].startswith("exit 127")
    assert "no-such-program" in rows(done)["a"]["check_output"]


# == where a run starts ===================================================================


def test_every_run_starts_from_the_folder_as_it_was_at_the_start(compare):
    """Unsaved work included. A commit made meanwhile changes nothing."""
    def unsaved(repo: Path):
        (repo / "calc.py").write_text(RIGHT)
        (repo / "new.txt").write_text("not in git\n")

    def commits_meanwhile(payload):
        repo = Path(os.environ["COMPARED_REPO"])
        (repo / "new.txt").write_text("changed during the comparison\n")
        git_test(repo, "add", "-A")
        git_test(repo, "commit", "-q", "-m", "meanwhile")
        return Reply(content="done")

    check = "grep -q 'not in git' new.txt && " + CHECK
    first = ScriptedModel([commits_meanwhile])

    def before(repo):
        unsaved(repo)
        os.environ["COMPARED_REPO"] = str(repo)
    try:
        done = compare({"a": first, "b": says()}, before=before, tasks=[
            {"goal": "g", "verification_command": check}])
    finally:
        os.environ.pop("COMPARED_REPO", None)
    assert [r["verification_passed"] for r in done["runs"]] == [True, True]
    # The capsules name a commit that still exists after the copies are gone.
    named = {c["workspace_git_commit"] for c in done["capsules"]}
    assert named == {done["base_commit"]}
    shown = git_test(done["repo"], "show", f"{done['base_commit']}:new.txt").stdout
    assert shown == b"not in git\n"
    refs = git_test(done["repo"], "for-each-ref", "--format=%(refname)", "refs/manifold").stdout
    assert refs.decode().split() == [f"refs/manifold/worktrees/{done['id']}/base"]
    assert done["left"] == []


def test_a_task_can_start_from_a_commit(compare):
    def two_commits(repo):
        (repo / "calc.py").write_text(RIGHT)
        git_test(repo, "commit", "-q", "-am", "fixed")

    # One answer for each task: without one a session waits for its model, half a minute each.
    done = compare({"a": says(times=2), "b": says(times=2)}, before=two_commits, tasks=[
        {"goal": "old", "verification_command": CHECK, "base_commit": "HEAD~1"},
        {"goal": "new", "verification_command": CHECK}])
    assert [row["passed"] for row in done["baselines"]] == [False, True]
    assert len(done["tasks"][0]["base_commit"]) == 40


def test_what_cannot_be_compared_is_refused_at_the_start(compare):
    files = {"app/calc.py": WRONG, "calc.py": WRONG}
    problem = compare({"a": says(), "b": says()}, files=files, root="app", status=409)
    assert "no private copies of it can be made" in problem and "top level" in problem


def test_an_unknown_commit_is_refused_at_the_start(compare):
    problem = compare({"a": says(), "b": says()}, status=422, tasks=[
        {"goal": "g", "task_id": "t9", "base_commit": "no-such-commit"}])
    assert "task t9" in problem and "'no-such-commit' does not exist" in problem


# == what it costs ========================================================================


def test_the_cost_is_the_price_of_the_machine_that_served_it(compare):
    done = compare({"a": fixes_it(), "b": says()}, kind="instance")
    for run in done["runs"]:
        assert 0 < run["estimated_cost_usd"] < 0.01
    assert board(done)["a"]["cost_per_solved_task"] == board(done)["a"]["total_cost_usd"] > 0
    assert {c["metrics"]["estimated_cost_usd"] for c in done["capsules"]} == {
        run["estimated_cost_usd"] for run in done["runs"]}


@pytest.mark.parametrize("kind,cost", [("local", 0.0), ("api", None)])
def test_this_machine_costs_nothing_and_an_api_is_not_known(compare, kind, cost):
    done = compare({"a": fixes_it(), "b": says()}, kind=kind)
    assert [run["estimated_cost_usd"] for run in done["runs"]] == [cost, cost]
    assert board(done)["a"]["total_cost_usd"] == cost


def test_a_cap_nobody_could_keep_is_refused(compare):
    problem = compare({"a": says(), "b": says()}, kind="api", budget_usd_cap=1.0, status=422)
    assert "what a, b costs is not known" in problem


def test_figures_an_older_version_made_up_are_not_shown(tmp_path):
    """Before phase 134 every run was stored with a cost of 0, and a model
    that never answered with the verdict of a check that proved nothing."""
    evals = build_harness_app(tmp_path).state.eval_runner
    db = evals.db
    db.create_harness_eval({"id": "ev_old", "name": "old", "status": "completed",
                            "workspace_root": str(tmp_path), "tasks": [{"goal": "g"}],
                            "candidates": [{"label": "a", "model_ref": "a"},
                                           {"label": "b", "model_ref": "b"}]})
    for label, turns in (("a", 3), ("b", 0)):
        db.create_harness_eval_run({
            "id": f"er_{label}", "eval_id": "ev_old", "task_index": 0, "task_id": "t",
            "candidate_label": label, "model_ref": label, "status": "completed",
            "session_id": f"hs_{label}", "turns": turns, "verification_passed": True,
            "estimated_cost_usd": 0.0})
    assert evals.get_eval("ev_old", role="admin")["scorecard"][0]["total_cost_usd"] == 0.0
    db._execute("UPDATE harness_evals SET not_copied_json = NULL")
    old = evals.get_eval("ev_old", role="admin")
    assert old["not_copied"] is None
    assert [(row["pass_rate"], row["total_cost_usd"]) for row in old["scorecard"]] == [
        (1.0, None), (None, None)]


def test_the_scorecard_has_the_speeds_without_reading_the_work(tmp_path, monkeypatch):
    """The page asks for every comparison every few seconds, and each capsule
    of each one was read and hashed for these three figures."""
    evals = build_harness_app(tmp_path).state.eval_runner
    db = evals.db
    db.create_harness_eval({"id": "ev_1", "name": "n", "status": "completed",
                            "workspace_root": str(tmp_path), "tasks": [{"goal": "g"}],
                            "candidates": [{"label": "a", "model_ref": "a"}]})
    for n, ttft in enumerate((100.0, 300.0, None)):
        db.insert_agent_capsule({
            "id": f"ac_{n}", "created_at": "2026-12-23T00:00:00+00:00", "eval_id": "ev_1",
            "session_id": f"hs_{n}", "goal_prompt": "g", "model_ref": "a",
            "metrics": {"avg_ttft_ms": ttft, "avg_tok_per_sec": 20.0},
            "capsule_sha256": "x"})
        db.create_harness_eval_run({
            "id": f"er_{n}", "eval_id": "ev_1", "task_index": n, "task_id": "t",
            "candidate_label": "a", "model_ref": "a", "status": "completed",
            "session_id": f"hs_{n}", "capsule_id": f"ac_{n}"})
    monkeypatch.setattr(db, "_agent_capsule_row", None)     # reads a whole one
    [listed] = evals.list_evals(role="admin")
    [row] = listed["scorecard"]
    assert (row["avg_ttft_ms"], row["avg_tok_per_sec"], row["cache_hit_ratio"]) == (
        200.0, 20.0, None)


def test_one_unknown_cost_makes_the_total_unknown():
    cand = [{"label": "a", "model_ref": "m"}]
    run = {"candidate_label": "a", "session_id": "hs_1", "status": "completed"}
    [row] = compute_scorecard(cand, [{**run, "estimated_cost_usd": 0.5},
                                     {**run, "estimated_cost_usd": None}], {})
    assert row["total_cost_usd"] is None
    never_asked = {**run, "session_id": None, "estimated_cost_usd": None, "status": "failed"}
    [row] = compute_scorecard(cand, [{**run, "estimated_cost_usd": 0.5}, never_asked], {})
    assert row["total_cost_usd"] == 0.5


# == stopping ==============================================================================


def _start(client, repo, **body) -> str:
    answer = client.post("/harness/evals", json={
        "name": "t", "workspace_root": str(repo), "tasks": [{"goal": "g"}],
        "candidates": [{"label": "a", "model_ref": "a"}, {"label": "b", "model_ref": "b"}],
        **body})
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


def _until(check):
    deadline = time.monotonic() + PATIENCE_SECONDS
    while not check():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.02)


def test_cancelling_stops_the_model_and_leaves_no_copy(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "r", {"v": "0\n"})
    model = ScriptedModel([Reply(hang=True)])
    app = build_harness_app(tmp_path, model, api_token=OWNER)
    copies = app.state.harness.scratch_root / "worktrees"
    with TestClient(app, headers=HEADERS) as client:
        eid = _start(client, repo)
        _until(lambda: model.payloads)
        done = client.post(f"/harness/evals/{eid}/cancel").json()
        assert (done["status"], done["running"], done["error"]) == ("cancelled", False, None)
        assert [r["status"] for r in done["runs"]] == ["cancelled", "cancelled"]
        assert list(copies.iterdir()) == []
        session = client.get(f"/harness/sessions/{done['runs'][0]['session_id']}").json()
        assert (session["status"], session["running"]) == ("cancelled", False)


def test_cancelling_during_a_check_stops_what_it_started(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "r", {"v": "0\n"})
    app = build_harness_app(tmp_path, says(times=2), api_token=OWNER)
    pids = tmp_path / "pids"
    check = f"sleep 600 & echo $! > {pids}; echo $$ >> {pids}; wait"
    with TestClient(app, headers=HEADERS) as client:
        eid = _start(client, repo, tasks=[{"goal": "g", "verification_command": check}])
        _until(lambda: pids.exists() and len(pids.read_text().split()) == 2)
        assert client.post(f"/harness/evals/{eid}/cancel").json()["status"] == "cancelled"
        for pid in pids.read_text().split():
            _until(lambda: not _alive(int(pid)))
        assert list((app.state.harness.scratch_root / "worktrees").iterdir()) == []


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_check_that_hangs_ends_at_its_limit(compare):
    """No verdict when it never finishes. When only the model's version
    hangs, the model broke it."""
    hangs = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "slow.txt", "content": "x\n"})]),
        Reply(content="done")])
    options = {"app_options": {"shell_timeout_seconds": 1.5}}
    done = compare({"idle": says(), "hangs": hangs}, **options, tasks=[
        {"goal": "g", "verification_command": "test ! -f slow.txt || (sleep 600 & sleep 600)"}])
    assert rows(done)["idle"]["verification_passed"] is True
    assert rows(done)["hangs"]["verification_passed"] is False
    assert "timed out after 1.5s" in rows(done)["hangs"]["check_output"]


def test_a_check_that_never_finishes_gives_no_verdict(compare):
    done = compare({"a": says(), "b": says()}, app_options={"shell_timeout_seconds": 1.0},
                   tasks=[{"goal": "g", "verification_command": "sleep 600"}])
    assert done["baselines"][0]["passed"] is None
    assert [r["verification_passed"] for r in done["runs"]] == [None, None]
    assert all(row["pass_rate"] is None for row in done["scorecard"])


def test_after_a_crash_it_says_so_and_cleans_up(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "r", {"v": "0\n"})
    model = ScriptedModel([Reply(hang=True)])
    app = build_harness_app(tmp_path, model, api_token=OWNER)
    copies = app.state.harness.scratch_root / "worktrees"
    crashed = TestClient(app, headers=HEADERS)
    crashed.__enter__()
    try:
        eid = _start(crashed, repo)
        _until(lambda: model.payloads)
        (copies / "hs_a_helpers_copy").mkdir()          # not a comparison's
        (copies / "er_unknown00001").mkdir()            # another database's
        # The next start, with the old process gone from the database's view.
        with TestClient(build_harness_app(tmp_path, says(), api_token=OWNER),
                        headers=HEADERS) as client:
            ev = client.get(f"/harness/evals/{eid}").json()
            assert (ev["status"], ev["running"], ev["error"]) == ("failed", False, STOPPED_EARLY)
            assert [r["status"] for r in ev["runs"]] == ["cancelled", "cancelled"]
            session = client.get(f"/harness/sessions/{ev['runs'][0]['session_id']}").json()
            assert session["status"] == "cancelled"
            _until(lambda: sorted(p.name for p in copies.iterdir())
                   == ["er_unknown00001", "hs_a_helpers_copy"])
            assert git_test(repo, "worktree", "list").stdout.count(b"\n") == 1
    finally:
        crashed.__exit__(None, None, None)


def test_quitting_the_app_closes_a_running_comparison(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "work" / "r", {"v": "0\n"})
    model = ScriptedModel([Reply(hang=True)])
    app = build_harness_app(tmp_path, model, api_token=OWNER)
    with TestClient(app, headers=HEADERS) as client:
        eid = _start(client, repo)
        _until(lambda: model.payloads)
    assert list((app.state.harness.scratch_root / "worktrees").iterdir()) == []
    with TestClient(build_harness_app(tmp_path, says(), api_token=OWNER),
                    headers=HEADERS) as client:
        ev = client.get(f"/harness/evals/{eid}").json()
        assert (ev["status"], ev["error"]) == ("failed", STOPPED_EARLY)


async def test_a_lost_cancel_does_not_let_it_go_on(tmp_path, monkeypatch):
    """asyncio can drop a cancel that lands just as a wait ends. The
    comparison then stops before its next run."""
    isolate_home(monkeypatch, tmp_path)
    repo = make_git_repo(tmp_path / "repo", {"v": "0\n"})
    model = says(times=9)
    runtime = build_runtime(tmp_path, model)
    runner = EvalRunner(runtime)
    real = runner._run_one

    async def and_the_cancel_is_lost(ev, run, folder, **more):
        cost = await real(ev, run, folder, **more)
        runner._stopping[ev["id"]] = ("cancelled", None)
        return cost

    monkeypatch.setattr(runner, "_run_one", and_the_cancel_is_lost)
    ev = await runner.start_eval(
        name="t", workspace_root=str(repo), tasks=[{"goal": "g"}],
        candidates=[{"label": x, "model_ref": x} for x in "ab"], principal="owner")
    await asyncio.wait({runner._tasks[ev["id"]]})
    done = runner.get_eval(ev["id"], role="admin")
    assert (done["status"], [r["status"] for r in done["runs"]]) == (
        "cancelled", ["completed", "cancelled"])
    with pytest.raises(EvalError):
        await runner.start_eval(name="t", workspace_root=str(tmp_path / "nowhere"),
                                tasks=[{"goal": "g"}], candidates=[], principal="owner")
    await runtime.stop()
    runtime.db.close()


async def test_work_that_must_finish_finishes_under_repeated_cancels():
    done = []

    async def cleanup():
        await asyncio.sleep(0.05)
        done.append(True)
        return json.dumps(done)

    task = asyncio.create_task(evals._to_the_end(cleanup()))
    for _ in range(3):
        await asyncio.sleep(0.01)
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert done == [True]
    assert await evals._to_the_end(cleanup()) == "[true, true]"
