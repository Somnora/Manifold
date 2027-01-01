"""Model comparisons ("shootouts"): the same tasks given to several models
(Phases 123 and 134).

Every (task x candidate) run gets its own private copy of the folder
(worktree.py) and a headless harness session in it. Then the task's check
runs there, the result is sealed in an Agent Run Capsule, and the copy is
deleted. Runs go one after the other. The folder itself is never touched.

What the numbers may claim:
- Every run of a task starts from the same state: the folder as it was when
  the comparison started, unsaved work included, or the commit a task names.
- A check says something about a model only when the model worked, and when
  the check did not pass before it started. So each task's check runs once
  on an untouched copy first (`baselines`); a pass that was there already is
  shown and not counted. A model that could not be reached, or whose server
  failed, is not graded: its check does not run.
- Cost is the hourly price of the GPU instance that serves the model, for as
  long as the run used it. It is 0 on this machine and None (not known) for
  an API. `budget_usd_cap` stops a run that reaches it, and a cap that could
  not be kept is refused at the start.
- Anything not measured is None, never 0.

A comparison is not resumed after a restart: `recover` says that it stopped
and deletes the copies it left.
"""

from __future__ import annotations

import asyncio
import json
import logging
import statistics
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable

from app.agent_capsules import (
    seal_session_capsule,
    verify_agent_capsule_integrity,
)
from app.gateway_router import RouteError
from app.harness.context_engine import display_name, display_text
from app.harness.runtime import HarnessError, new_session_id
from app.harness.tools.shell import command_succeeded, output_body, status_line
from app.harness.workspace import WorkspaceAdapter, WorkspaceError
from app.harness.worktree import (
    WorktreeError,
    copy_problem,
    create_worktree,
    folder_commit,
    keep_commit,
    remove_worktree,
    resolve_commit,
    worktree_diff,
)

logger = logging.getLogger("manifold.harness.evals")

MAX_CANDIDATES = 12
MAX_TASKS = 50
# How much of a check's output is kept: its end, where test runners sum up.
CHECK_OUTPUT_CHARS = 4000
CANCEL_WAIT_SECONDS = 60.0

STOPPED_EARLY = ("Manifold stopped while this comparison was running. It is not resumed: "
                 "start it again.")
# Ways a session pauses that are the model's own doing. Its work so far is
# still checked, but the run is not "completed".
MODEL_STOPPED = {
    "step_limit_reached": "it used all its steps before it was done",
    "repeated_failure": "it kept sending the same failing call",
    "context_exhausted": "the conversation no longer fits the model's context",
    "no_answer": "it stopped without an answer",
    "tool_call_not_run": "it kept writing tool calls that cannot be run",
}


class EvalError(Exception):
    """Actionable refusal or failure for a model shootout evaluation."""

    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class Check:
    """How a task's check ended. passed None: no verdict, because it ran out
    of time or because whether it ran is not known."""
    passed: bool | None
    timed_out: bool
    output: str


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_eval_id() -> str:
    return f"ev_{uuid.uuid4().hex[:12]}"


def new_eval_run_id() -> str:
    return f"er_{uuid.uuid4().hex[:12]}"


async def _to_the_end(work: Awaitable) -> Any:
    """Await `work` until it is finished, even when this task is cancelled
    meanwhile (more than once, too). The cancel is raised afterwards."""
    task = asyncio.ensure_future(work)
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return task.result()


def _how_it_ended(session: dict[str, Any]) -> tuple[str, str | None, bool]:
    """(the run's status, why it is not "completed", may its work be
    checked?) for the finished session of a run."""
    status, reason = session.get("status"), session.get("status_reason")
    if status == "completed":
        return "completed", None, True
    if status == "paused" and reason in MODEL_STOPPED:
        return "failed", f"The model did not finish: {MODEL_STOPPED[reason]}.", True
    return "failed", (session.get("last_error")
                      or f"the session ended {status} ({reason or 'no reason given'})"), False


def compute_scorecard(
    candidates: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    metrics_by_capsule: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pure, 100% truthful comparative scorecard per candidate.

    Every unmeasured figure is strictly `None` (never `0`).
    `cost_per_solved_task` is strictly `None` when `verified_count == 0`
    or when cost was not measured. A check that already passed before the
    model did anything (`baseline_passed`) proves nothing when it passes
    again: such runs are in `already_passing_count`, not in the pass rate.
    One that fails now counts, because the model broke it.
    """
    board: list[dict[str, Any]] = []
    for cand in candidates:
        label = cand["label"]
        c_runs = [r for r in runs if r.get("candidate_label") == label]

        passed = [r for r in c_runs if r.get("verification_passed") is True]
        already_passing_count = sum(1 for r in passed if r.get("baseline_passed") is True)
        verified_count = len(passed) - already_passing_count
        failed_count = sum(1 for r in c_runs if r.get("verification_passed") is False)
        unverified_count = sum(1 for r in c_runs if r.get("verification_passed") is None)
        completed_tasks = sum(1 for r in c_runs if r.get("status") == "completed")
        graded = verified_count + failed_count
        pass_rate = round(verified_count / graded, 4) if graded > 0 else None

        tc_total = 0
        tc_valid = 0
        turns_samples: list[int] = []
        ttft_samples: list[float] = []
        tps_samples: list[float] = []
        cache_samples: list[float] = []
        cost_samples: list[float] = []
        cost_unknown = False

        for r in c_runs:
            if isinstance(r.get("turns"), int):
                turns_samples.append(r["turns"])
            if isinstance(r.get("tool_calls_total"), int):
                tc_total += r["tool_calls_total"]
            if isinstance(r.get("tool_calls_valid"), int):
                tc_valid += r["tool_calls_valid"]
            if isinstance(r.get("estimated_cost_usd"), (int, float)):
                cost_samples.append(float(r["estimated_cost_usd"]))
            elif r.get("session_id"):
                cost_unknown = True         # the model worked, at a price nobody knows

            metrics = metrics_by_capsule.get(r.get("capsule_id")) or {}
            if isinstance(metrics.get("avg_ttft_ms"), (int, float)):
                ttft_samples.append(float(metrics["avg_ttft_ms"]))
            if isinstance(metrics.get("avg_tok_per_sec"), (int, float)):
                tps_samples.append(float(metrics["avg_tok_per_sec"]))
            if isinstance(metrics.get("cache_hit_ratio"), (int, float)):
                cache_samples.append(float(metrics["cache_hit_ratio"]))

        tool_validity_rate = round(tc_valid / tc_total, 4) if tc_total > 0 else None
        median_turns = (
            float(statistics.median(turns_samples)) if turns_samples else None
        )
        avg_ttft_ms = (
            round(sum(ttft_samples) / len(ttft_samples), 2) if ttft_samples else None
        )
        avg_tok_per_sec = (
            round(sum(tps_samples) / len(tps_samples), 2) if tps_samples else None
        )
        cache_hit_ratio = (
            round(sum(cache_samples) / len(cache_samples), 4) if cache_samples else None
        )
        total_cost_usd = (round(sum(cost_samples), 6)
                          if cost_samples and not cost_unknown else None)
        cost_per_solved_task = (
            round(total_cost_usd / verified_count, 6)
            if (total_cost_usd is not None and verified_count > 0)
            else None
        )

        board.append({
            "label": label,
            "model_ref": cand["model_ref"],
            "lora_name": cand.get("lora_name"),
            "total_tasks": len(c_runs),
            "completed_tasks": completed_tasks,
            "verified_count": verified_count,
            "failed_count": failed_count,
            "unverified_count": unverified_count,
            "already_passing_count": already_passing_count,
            "pass_rate": pass_rate,
            "tool_validity_rate": tool_validity_rate,
            "median_turns": median_turns,
            "avg_ttft_ms": avg_ttft_ms,
            "avg_tok_per_sec": avg_tok_per_sec,
            "cache_hit_ratio": cache_hit_ratio,
            "total_cost_usd": total_cost_usd,
            "cost_per_solved_task": cost_per_solved_task,
        })
    return board


class EvalRunner:
    """Runs model comparisons over a HarnessRuntime, one task per comparison."""

    def __init__(self, runtime: Any):
        self.runtime = runtime
        self.db = runtime.db
        self._tasks: dict[str, asyncio.Task] = {}
        # eval id -> (status, error) a comparison being stopped is to end with.
        self._stopping: dict[str, tuple[str, str | None]] = {}
        self._cleanup: asyncio.Task | None = None

    # -- what was asked for ---------------------------------------------------

    def _resolve_tasks(
        self,
        *,
        source_capsule_ids: list[str],
        inline_tasks: list[dict[str, Any]],
        role: str,
    ) -> list[dict[str, Any]]:
        resolved: list[dict[str, Any]] = []
        for idx, cid in enumerate(source_capsule_ids):
            cap = self.db.get_agent_capsule(cid)
            if cap is None:
                raise EvalError(404, f"source capsule {cid} not found")
            if cap.get("workspace_kind") == "local" and role != "admin":
                raise EvalError(404, f"source capsule {cid} not found")
            ok, err = verify_agent_capsule_integrity(cap)
            if not ok:
                raise EvalError(409, f"refusing to replay tampered capsule {cid}: {err}")
            resolved.append({
                "task_id": f"cap_{cid}",
                "source_capsule_id": cid,
                "goal": cap["goal_prompt"],
                "verification_command": cap.get("verification_command"),
                "base_commit": cap.get("workspace_git_commit"),
            })
        for idx, raw in enumerate(inline_tasks):
            goal = str(raw.get("goal") or "").strip()
            if not goal:
                raise EvalError(422, f"inline task #{idx + 1} is missing a non-empty goal")
            resolved.append({
                "task_id": str(raw.get("task_id") or f"task_{idx + 1}"),
                "source_capsule_id": None,
                "goal": goal,
                "verification_command": (
                    str(raw["verification_command"]).strip()
                    if raw.get("verification_command")
                    else None
                ),
                "base_commit": (
                    str(raw["base_commit"]).strip()
                    if raw.get("base_commit")
                    else None
                ),
            })
        if not resolved:
            raise EvalError(
                422, "provide at least one task via source_capsule_ids or tasks"
            )
        if len(resolved) > MAX_TASKS:
            raise EvalError(422, f"at most {MAX_TASKS} tasks per shootout eval")
        return resolved

    def _validate_candidates(self, raw_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not isinstance(raw_candidates, list) or len(raw_candidates) < 2:
            raise EvalError(422, "a model shootout requires at least 2 candidates")
        if len(raw_candidates) > MAX_CANDIDATES:
            raise EvalError(422, f"at most {MAX_CANDIDATES} candidates per shootout")
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for idx, c in enumerate(raw_candidates):
            label = str(c.get("label") or "").strip()
            model_ref = str(c.get("model_ref") or "").strip()
            if not label or not model_ref:
                raise EvalError(
                    422, f"candidate #{idx + 1} requires non-empty label and model_ref"
                )
            if label in seen:
                raise EvalError(422, f"duplicate candidate label {label!r}")
            seen.add(label)
            out.append({
                "label": label,
                "model_ref": model_ref,
                "lora_name": (str(c.get("lora_name") or "").strip() or None),
                "lora_path": (str(c.get("lora_path") or "").strip() or None),
                "system_prompt_override": (
                    str(c["system_prompt_override"]).strip()
                    if c.get("system_prompt_override")
                    else None
                ),
            })
        return out

    # -- the folder, the models and their price --------------------------------

    async def _open(self, root: str) -> WorkspaceAdapter:
        """A folder on this machine, opened as a session would open it: the
        commands run in it go to the configured sandbox."""
        return self.runtime._make_adapter({
            "id": new_session_id(), "workspace_kind": "local", "workspace_root": str(root),
            "sandbox": await self.runtime._local_sandbox(), "instance_id": None})

    @property
    def _max_file_bytes(self) -> int:
        return self.runtime.hs.checkpoint_max_file_bytes

    async def _hourly_usd(self, model_ref: str, principal: str | None) -> float | None:
        """What the machine that serves this model costs per hour: 0 on this
        machine, None when it is not known (an API bills by the token, an
        instance without a recorded price, one node of a cluster, replicas
        with different prices). RouteError: nothing serves the model."""
        plan = await self.runtime.gateway.plan(model_ref, principal=principal)
        prices: set[float] = set()
        for attempt in plan.attempts:
            if attempt.kind == "local":
                prices.add(0.0)
                continue
            launch = (self.db.find_launch_by_instance(attempt.instance_id)
                      if attempt.kind == "instance" and attempt.instance_id else None)
            if (launch is None or launch.get("hourly_rate_cents") is None
                    or self.db.cluster_node_for_launch(launch["id"]) is not None):
                return None
            prices.add(launch["hourly_rate_cents"] / 100.0)
        return prices.pop() if len(prices) == 1 else None

    async def _require_prices(self, candidates: list[dict], cap: float,
                              principal: str | None) -> None:
        """Refuse a cap nobody could keep, before anything is spent."""
        unknown = []
        for cand in candidates:
            try:
                if await self._hourly_usd(cand["model_ref"], principal) is None:
                    unknown.append(cand["label"])
            except RouteError:
                continue            # nothing serves it: its runs fail, and cost nothing
        if unknown:
            raise EvalError(422, (
                f"budget_usd_cap ${cap:g} cannot be kept, because what "
                f"{', '.join(unknown)} costs is not known. Manifold knows the cost of a "
                f"model on this computer or on a GPU machine with a known price, not of an "
                f"API. Leave budget_usd_cap out to compare them without a cap."))

    async def _model_to_ask(self, cand: dict) -> str:
        """The model name for this candidate's requests. With a LoRA adapter
        that is the adapter's own name on the server: asking for the base
        model would silently compare the wrong thing."""
        if not cand.get("lora_name"):
            return cand["model_ref"]
        if self.runtime.swarm is None:
            raise EvalError(409, "LoRA adapters are not available here")
        model, _name, _path = await self.runtime.swarm.resolve_adapter(
            cand["model_ref"], cand["lora_name"], cand.get("lora_path"))
        return model

    # -- starting one -----------------------------------------------------------

    async def start_eval(
        self,
        *,
        name: str,
        workspace_root: str,
        candidates: list[dict[str, Any]],
        source_capsule_ids: list[str] | None = None,
        tasks: list[dict[str, Any]] | None = None,
        max_steps_per_task: int = 12,
        budget_usd_cap: float | None = None,
        principal: str | None = None,
        role: str = "admin",
    ) -> dict[str, Any]:
        if role != "admin":
            raise EvalError(
                403,
                "a comparison in a folder of this computer needs the admin role: "
                "its check runs on this computer",
            )
        clean_name = (name or "").strip()
        if not clean_name:
            raise EvalError(422, "name is required")
        if not workspace_root or not str(workspace_root).strip():
            raise EvalError(422, "workspace_root is required")
        try:
            validated_root = self.runtime._validate_local_root(workspace_root)
        except Exception as exc:
            status = getattr(exc, "status", 422)
            msg = getattr(exc, "message", str(exc))
            raise EvalError(status, msg) from exc

        resolved_tasks = self._resolve_tasks(
            source_capsule_ids=list(source_capsule_ids or []),
            inline_tasks=list(tasks or []),
            role=role,
        )
        resolved_candidates = self._validate_candidates(candidates)
        steps = max(1, min(int(max_steps_per_task), 100))

        eval_id = new_eval_id()
        base, not_copied = await self._fix_start(eval_id, str(validated_root), resolved_tasks)
        if budget_usd_cap is not None:
            await self._require_prices(resolved_candidates, budget_usd_cap, principal)
        self.db.create_harness_eval({
            "id": eval_id,
            "name": clean_name[:120],
            "created_by": principal,
            "status": "running",
            "workspace_root": str(validated_root),
            "max_steps_per_task": steps,
            "budget_usd_cap": budget_usd_cap,
            "tasks": resolved_tasks,
            "candidates": resolved_candidates,
            "base_commit": base,
            "not_copied": [{**row, "path": display_name(row["path"])} for row in not_copied],
        })

        for t_idx, t in enumerate(resolved_tasks):
            for c in resolved_candidates:
                self.db.create_harness_eval_run({
                    "id": new_eval_run_id(),
                    "eval_id": eval_id,
                    "task_index": t_idx,
                    "task_id": t["task_id"],
                    "candidate_label": c["label"],
                    "model_ref": c["model_ref"],
                    "lora_name": c.get("lora_name"),
                    "status": "pending",
                })

        self.db.record_audit(
            principal or "api",
            "harness_eval_start",
            json.dumps({
                "eval_id": eval_id,
                "name": clean_name[:80],
                "tasks": len(resolved_tasks),
                "candidates": [c["label"] for c in resolved_candidates],
            }, sort_keys=True),
        )

        task = asyncio.create_task(
            self._execute_eval(eval_id, principal=principal, role=role),
            name=f"eval:{eval_id}",
        )
        self._tasks[eval_id] = task
        return self.get_eval(eval_id, role=role)

    async def _fix_start(self, eval_id: str, root: str,
                         tasks: list[dict]) -> tuple[str | None, list[dict]]:
        """Decide what every run starts from, once: the folder as it is now
        (a commit, kept by a ref so the capsules can name it) and the full
        id of each commit a task names. Returns (that commit, or None when
        every task names its own; what it could not hold)."""
        try:
            folder = await self._open(root)
            problem = await copy_problem(folder)
            if problem is not None:
                raise EvalError(409, f"nothing can be compared in this folder, because no "
                                     f"private copies of it can be made: {problem}")
            for task in tasks:
                if task["base_commit"]:
                    try:
                        task["base_commit"] = await resolve_commit(folder, task["base_commit"])
                    except WorktreeError as exc:
                        raise EvalError(422, f"task {task['task_id']}: {exc}") from exc
            if all(task["base_commit"] for task in tasks):
                return None, []
            base, not_copied = await folder_commit(folder, max_file_bytes=self._max_file_bytes)
            await keep_commit(folder, eval_id, "base", base)
            return base, not_copied
        except HarnessError as exc:
            raise EvalError(exc.status, exc.message) from exc
        except (WorktreeError, WorkspaceError, OSError) as exc:
            raise EvalError(409, f"the folder could not be read: {exc}") from exc

    # -- running one ------------------------------------------------------------

    async def _execute_eval(
        self, eval_id: str, *, principal: str | None, role: str
    ) -> None:
        ev = self.db.get_harness_eval(eval_id)
        if ev is None:
            return
        cap, spent = ev["budget_usd_cap"], 0.0
        status, error = "completed", None
        try:
            folder = await self._open(ev["workspace_root"])
            for run in self.db.list_harness_eval_runs(eval_id):
                if cap is not None and spent >= cap:
                    self.db.update_harness_eval_run(
                        run["id"], status="skipped_budget", finished_at=_utcnow(),
                        error=f"not run: the cap of ${cap:g} is used up")
                    continue
                spent += await self._run_one(ev, run, folder, left=None if cap is None
                                             else cap - spent, principal=principal, role=role)
                if eval_id in self._stopping:
                    raise asyncio.CancelledError    # its cancel was lost on the way
        except asyncio.CancelledError:
            status, error = self._stopping.get(eval_id, ("failed", STOPPED_EARLY))
        except Exception as exc:
            logger.exception("eval %s crashed", eval_id)
            status, error = "failed", str(exc)[:500]
        finally:
            self._close(eval_id, status, error)
            self._tasks.pop(eval_id, None)
            self._stopping.pop(eval_id, None)

    def _close(self, eval_id: str, status: str, error: str | None) -> None:
        """Write how a comparison ended, for it and the runs it did not finish."""
        for run in self.db.list_harness_eval_runs(eval_id):
            if run["status"] in ("pending", "running"):
                self.db.update_harness_eval_run(
                    run["id"], status="cancelled", error=error, finished_at=_utcnow())
        self.db.update_harness_eval(eval_id, status=status, error=error, finished_at=_utcnow())
        if status != "cancelled":       # who cancels it is looking at it
            self.runtime.say(
                f"A model comparison {'is done' if status == 'completed' else 'was cut short'}",
                f"Comparison {eval_id}. Its results are on the Workbench.", ref=eval_id)

    async def _run_one(self, ev: dict, run: dict, folder: WorkspaceAdapter, *,
                       left: float | None, principal: str | None, role: str) -> float:
        """One candidate on one task. Returns what it cost, as far as known.
        `left`: what may still be spent, None without a cap."""
        rid = run["id"]
        task = ev["tasks"][run["task_index"]]
        cand = next(c for c in ev["candidates"] if c["label"] == run["candidate_label"])
        began, cost, copy, ended = time.monotonic(), None, None, {}
        self.db.update_harness_eval_run(rid, status="running", started_at=_utcnow())
        try:
            baseline = await self._baseline(ev, run["task_index"], folder)
            start = task["base_commit"] or ev["base_commit"]
            hourly = await self._hourly_usd(cand["model_ref"], principal)
            if left is not None and hourly is None:
                raise EvalError(409, "not run: what this model costs is no longer known, so "
                                     "the cap could not be kept")
            model = await self._model_to_ask(cand)
            copy = await create_worktree(folder, rid, scratch_root=self.runtime.scratch_root,
                                         base_commit=start,
                                         max_file_bytes=self._max_file_bytes)
            view = await self.runtime.create_eval_worktree_session(
                parent_workspace_root=ev["workspace_root"], worktree_path=copy.path,
                title=f"{ev['name']}: {cand['label']}"
                      + (f", {task['task_id']}" if len(ev["tasks"]) > 1 else ""),
                model=model, message=task["goal"], max_steps=ev["max_steps_per_task"],
                system_prompt_override=cand.get("system_prompt_override"),
                principal=principal, role=role)
            sid = view["id"]
            self.db.update_harness_eval_run(rid, session_id=sid)
            seconds, over = await self._let_it_work(
                sid, limit=left / hourly * 3600 if left is not None and hourly else None,
                principal=principal, role=role)
            cost = None if hourly is None else round(seconds / 3600 * hourly, 6)

            session = self.db.get_harness_session(sid)
            status, error, graded = _how_it_ended(session)
            if over:
                status, graded = "failed", False
                error = f"stopped: the cap of ${ev['budget_usd_cap']:g} was reached"
            adapter = self.runtime._adapter(session)
            diff = await worktree_diff(adapter, copy.base_commit, patch=True,
                                       max_file_bytes=self._max_file_bytes)
            command, check = task["verification_command"], None
            if graded and command:
                check = await self._check(adapter, command)
                if check.timed_out and baseline.passed is not None:
                    # It finished in time before the model's changes.
                    check = Check(False, True, check.output)
            capsule = seal_session_capsule(
                self.db, sid, created_by=principal,
                parent_capsule_id=task.get("source_capsule_id"), eval_id=ev["id"],
                candidate_label=cand["label"], workspace_git_commit=start,
                final_git_patch=diff.patch or None, verification_command=command,
                verification_passed=check.passed if check else None,
                baseline_passed=baseline.passed if baseline else None,
                cost_usd=cost, lora_name=cand.get("lora_name"))
            metrics = capsule["metrics"]
            calls = metrics.get("tool_calls_total") or 0
            ended = {"status": status, "error": error, "capsule_id": capsule["id"],
                     "verification_passed": check.passed if check else None,
                     "check_output": check.output if check else None,
                     "turns": metrics.get("turns"), "tool_calls_total": calls,
                     "tool_calls_valid": max(0, calls - (metrics.get("tool_calls_failed") or 0))}
        except (EvalError, HarnessError, RouteError, WorktreeError, WorkspaceError,
                OSError) as exc:
            ended = {"status": "failed", "error": str(getattr(exc, "message", exc))[:2000]}
        except Exception as exc:
            logger.exception("eval %s run %s failed", ev["id"], rid)
            ended = {"status": "failed", "error": f"internal error: {exc}"[:500]}
        finally:
            if copy is not None:
                await _to_the_end(self._delete_copy(folder, copy.path))
        self.db.update_harness_eval_run(
            rid, **ended, estimated_cost_usd=cost, finished_at=_utcnow(),
            wall_seconds=round(time.monotonic() - began, 3))
        return cost or 0.0

    async def _let_it_work(self, sid: str, *, limit: float | None, principal: str | None,
                           role: str) -> tuple[float, bool]:
        """Wait for the session's run to end. Returns (how long it took,
        whether it was stopped because `limit` seconds were over)."""
        task, began, over = self.runtime._tasks.get(sid), time.monotonic(), False
        if task is not None:
            async def stop() -> None:
                try:
                    await self.runtime.interrupt(sid, cancel=True, principal=principal,
                                                 role=role)
                except HarnessError:
                    pass                        # its row says it ended already
                if not task.done():
                    task.cancel()
                    await self.runtime._wait_cancelled({sid: task}, CANCEL_WAIT_SECONDS)
            try:
                # wait(), not `await task`: that would hand a cancel of the
                # comparison to the session's run, which it must end itself.
                _done, still = await asyncio.wait({task}, timeout=limit)
                if still:
                    over = True
                    await _to_the_end(stop())
            except asyncio.CancelledError:
                await _to_the_end(stop())
                raise
        return time.monotonic() - began, over

    async def _check(self, adapter: WorkspaceAdapter, command: str) -> Check:
        """Run a task's check in a copy: through the workspace, so where the
        config says commands run (Docker too), with its time limit, and with
        everything the command started stopped at the end."""
        limit = float(self.runtime.hs.shell_timeout_seconds)
        result = await adapter.shell(command, timeout=limit)
        output = output_body(result)
        if len(output) > CHECK_OUTPUT_CHARS:
            output = "[only the end is shown]\n" + output[-CHECK_OUTPUT_CHARS:]
        return Check(passed=None if result.timed_out else command_succeeded(result),
                     timed_out=bool(result.timed_out),
                     output=display_text(f"{status_line(result, limit)}\n{output}"))

    async def _baseline(self, ev: dict, index: int, folder: WorkspaceAdapter) -> Check | None:
        """The task's check on a copy nobody worked in, once per task. None
        when the task has no check."""
        command = ev["tasks"][index]["verification_command"]
        if not command:
            return None
        known = next((row for row in ev["baselines"] if row["task_index"] == index), None)
        if known is None:
            copy = await create_worktree(
                folder, f"{ev['id']}_t{index}", scratch_root=self.runtime.scratch_root,
                base_commit=ev["tasks"][index]["base_commit"] or ev["base_commit"],
                max_file_bytes=self._max_file_bytes)
            try:
                check = await self._check(await self._open(copy.path), command)
            finally:
                await _to_the_end(self._delete_copy(folder, copy.path))
            known = {"task_index": index, "passed": check.passed, "output": check.output}
            ev["baselines"].append(known)
            self.db.update_harness_eval(ev["id"], baselines=ev["baselines"])
        return Check(known["passed"], False, known["output"])

    async def _delete_copy(self, folder: WorkspaceAdapter, path: str) -> None:
        try:
            await remove_worktree(folder, path, scratch_root=self.runtime.scratch_root)
        except Exception:           # `recover` tries again at the next start
            logger.warning("the copy of a comparison was left at %s", path, exc_info=True)

    # -- stopping ----------------------------------------------------------------

    async def _stop_one(self, eval_id: str, status: str, error: str | None) -> None:
        task = self._tasks.get(eval_id)
        if task is None or task.done():
            return
        if eval_id not in self._stopping:
            self._stopping[eval_id] = (status, error)
            task.cancel()
        await self.runtime._wait_cancelled({eval_id: task}, CANCEL_WAIT_SECONDS)

    async def cancel_eval(
        self, eval_id: str, *, principal: str | None, role: str
    ) -> dict[str, Any]:
        ev = self.db.get_harness_eval(eval_id)
        if ev is None or role != "admin":
            raise EvalError(404, f"eval {eval_id} not found")
        await self._stop_one(eval_id, "cancelled", None)
        self.db.record_audit(
            principal or "api",
            "harness_eval_cancel",
            json.dumps({"eval_id": eval_id}, sort_keys=True),
        )
        return self.get_eval(eval_id, role=role)

    async def stop(self) -> None:
        """The backend is stopping."""
        if self._cleanup is not None:
            self._cleanup.cancel()
        await asyncio.gather(*(self._stop_one(eid, "failed", STOPPED_EARLY)
                               for eid in list(self._tasks)))

    def recover(self) -> list[str]:
        """At startup, before any request: close the comparisons a stopped
        backend left running, and delete left copies in the background."""
        stopped = []
        for ev in self.db.running_harness_evals():
            if ev["id"] in self._tasks:
                continue            # this backend's own
            for run in self.db.list_harness_eval_runs(ev["id"]):
                if run["status"] == "running" and run["session_id"]:
                    # Its folder, the copy, is about to go: it cannot go on.
                    self.db.set_harness_status(run["session_id"], "cancelled",
                                               "comparison_stopped")
            self._close(ev["id"], "failed", STOPPED_EARLY)
            stopped.append(ev["id"])
        self._cleanup = asyncio.create_task(self._delete_left_copies())
        return stopped

    async def _delete_left_copies(self) -> None:
        """Delete the copies of comparisons that are over. Only folders this
        database knows by name: another data directory's are not ours."""
        base = Path(self.runtime.scratch_root).resolve() / "worktrees"
        names = await asyncio.to_thread(
            lambda: sorted(p.name for p in base.iterdir()) if base.is_dir() else [])
        for name in names:
            run = self.db.get_harness_eval_run(name) if name.startswith("er_") else None
            eval_id = run["eval_id"] if run else name.rpartition("_t")[0]
            ev = self.db.get_harness_eval(eval_id) if eval_id.startswith("ev_") else None
            if ev is None or ev["status"] == "running":
                continue
            try:
                await self._delete_copy(await self._open(ev["workspace_root"]),
                                        str(base / name))
            except HarnessError as exc:
                logger.warning("the copy %s of a comparison was left: %s", name, exc.message)

    # -- reading -------------------------------------------------------------------

    def get_eval(self, eval_id: str, *, role: str) -> dict[str, Any]:
        ev = self.db.get_harness_eval(eval_id)
        if ev is None:
            raise EvalError(404, f"eval {eval_id} not found")
        if role != "admin":
            raise EvalError(404, f"eval {eval_id} not found")
        before = {row["task_index"]: row["passed"] for row in ev["baselines"]}
        runs = [{**run, "baseline_passed": before.get(run["task_index"])}
                for run in self.db.list_harness_eval_runs(eval_id)]
        if ev["not_copied"] is None:
            # From before phase 134, which stored a cost of 0 for every run
            # and graded a model that never answered.
            runs = [{**run, "estimated_cost_usd": None,
                     "verification_passed": run["verification_passed"] if run["turns"] else None}
                    for run in runs]
        scorecard = compute_scorecard(ev["candidates"], runs,
                                      self.db.agent_capsule_metrics(eval_id))
        return {
            **ev,
            "running": eval_id in self._tasks and not self._tasks[eval_id].done(),
            "runs": runs,
            "scorecard": scorecard,
        }

    def list_evals(self, *, role: str, limit: int = 50) -> list[dict[str, Any]]:
        if role != "admin":
            return []
        out = []
        for ev in self.db.list_harness_evals(limit=limit):
            out.append(self.get_eval(ev["id"], role=role))
        return out

    def count_evals(self, *, role: str) -> int:
        return self.db.count_harness_evals() if role == "admin" else 0
