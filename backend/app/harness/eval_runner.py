"""Automated Model Shootout & Replay Evaluation Harness (Phase 123).

Runs every `(task x candidate)` head-to-head inside a fresh, detached git
worktree checked out at `base_commit`, executes the candidate model headless
through `HarnessRuntime`, runs the task's `verification_command` inside the
isolated worktree, seals an immutable child `agent_capsule` linked to
`eval_id`, and removes the worktree in `finally`.

Invariants:
- Strict worktree isolation: candidate A never sees candidate B's edits, and
  the parent repository's working tree is never touched.
- Enforces `budget_usd_cap` strictly before each run; remaining runs are marked
  `skipped_budget`.
- Supports clean cancellation (`cancel_eval`) and lifespan shutdown (`stop`).
- 100% truthful comparative scorecard: unmeasured metrics stay `None`;
  `cost_per_solved_task` is strictly `None` when 0 tasks pass (never divides
  by zero or reports `$0`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.agent_capsules import (
    attach_integrity,
    seal_session_capsule,
    verify_agent_capsule_integrity,
)
from app.harness import worktree as wt_mod
from app.harness.workspace import scrubbed_env

logger = logging.getLogger("manifold.harness.evals")

DEFAULT_VERIFY_TIMEOUT_SECONDS = 120.0
MAX_CANDIDATES = 12
MAX_TASKS = 50


class EvalError(Exception):
    """Actionable refusal or failure for a model shootout evaluation."""

    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(message)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_eval_id() -> str:
    return f"ev_{uuid.uuid4().hex[:12]}"


def new_eval_run_id() -> str:
    return f"er_{uuid.uuid4().hex[:12]}"


async def default_verify_worktree(
    worktree_path: str,
    command: str,
    *,
    timeout: float = DEFAULT_VERIFY_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Run `command` inside the isolated worktree with scrubbed env and timeout."""
    proc = await asyncio.create_subprocess_exec(
        "/bin/sh", "-c", command,
        cwd=str(worktree_path),
        env=scrubbed_env(),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return False, f"verification timed out after {timeout:.0f}s"
    text = (out or b"").decode("utf-8", errors="replace")[-4000:]
    return int(proc.returncode or 0) == 0, text


def compute_scorecard(
    candidates: list[dict[str, Any]],
    runs: list[dict[str, Any]],
    capsules_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pure, 100% truthful comparative scorecard per candidate.

    Every unmeasured figure is strictly `None` (never `0`).
    `cost_per_solved_task` is strictly `None` when `verified_count == 0`
    or when cost was not measured.
    """
    board: list[dict[str, Any]] = []
    for cand in candidates:
        label = cand["label"]
        c_runs = [r for r in runs if r.get("candidate_label") == label]

        verified_count = sum(1 for r in c_runs if r.get("verification_passed") is True)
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

        for r in c_runs:
            if isinstance(r.get("turns"), int):
                turns_samples.append(r["turns"])
            if isinstance(r.get("tool_calls_total"), int):
                tc_total += r["tool_calls_total"]
            if isinstance(r.get("tool_calls_valid"), int):
                tc_valid += r["tool_calls_valid"]
            if isinstance(r.get("estimated_cost_usd"), (int, float)):
                cost_samples.append(float(r["estimated_cost_usd"]))

            cid = r.get("capsule_id")
            cap = capsules_by_id.get(cid) if cid else None
            metrics = (cap or {}).get("metrics") or {}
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
        total_cost_usd = round(sum(cost_samples), 6) if cost_samples else None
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
    """Supervises multi-model replay & shootout evaluations on isolated worktrees."""

    def __init__(
        self,
        runtime: Any,
        *,
        verify_fn: Callable[..., Any] | None = None,
    ):
        self.runtime = runtime
        self.db = runtime.db
        self._verify_fn = verify_fn or default_verify_worktree
        self._tasks: dict[str, asyncio.Task] = {}
        self._cancelled: set[str] = set()
        self._active_sessions: dict[str, str] = {}   # eval_id -> current sid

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
                "lora_name": str(c["lora_name"]).strip() if c.get("lora_name") else None,
                "system_prompt_override": (
                    str(c["system_prompt_override"]).strip()
                    if c.get("system_prompt_override")
                    else None
                ),
            })
        return out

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
                "local workspace shootout evals require the admin role "
                "(verification commands execute on this machine)",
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

    async def _execute_eval(
        self, eval_id: str, *, principal: str | None, role: str
    ) -> None:
        ev = self.db.get_harness_eval(eval_id)
        if ev is None:
            return
        tasks_list = ev["tasks"]
        cands_by_label = {c["label"]: c for c in ev["candidates"]}
        runs = self.db.list_harness_eval_runs(eval_id)
        budget_cap = ev.get("budget_usd_cap")
        accumulated_cost = 0.0

        try:
            for run_row in runs:
                rid = run_row["id"]
                if eval_id in self._cancelled:
                    self.db.update_harness_eval_run(
                        rid, status="cancelled", finished_at=_utcnow()
                    )
                    continue
                if budget_cap is not None and accumulated_cost >= float(budget_cap):
                    self.db.update_harness_eval_run(
                        rid,
                        status="skipped_budget",
                        error=f"budget cap ${float(budget_cap):.4f} reached",
                        finished_at=_utcnow(),
                    )
                    continue

                t_spec = tasks_list[run_row["task_index"]]
                cand = cands_by_label[run_row["candidate_label"]]
                started_mono = time.monotonic()
                self.db.update_harness_eval_run(
                    rid, status="running", started_at=_utcnow()
                )
                wt_info = None
                sid: str | None = None
                try:
                    wt_info = await wt_mod.create_worktree(
                        workspace_kind="local",
                        parent_root=ev["workspace_root"],
                        subagent_id=rid,
                        scratch_root=self.runtime.scratch_root,
                        base_commit=t_spec.get("base_commit"),
                    )
                    view = await self.runtime.create_eval_worktree_session(
                        parent_workspace_root=ev["workspace_root"],
                        worktree_path=wt_info.path,
                        title=f"Eval {ev['name']} [{cand['label']}] {t_spec['task_id']}",
                        model=cand["model_ref"],
                        message=t_spec["goal"],
                        max_steps=ev["max_steps_per_task"],
                        system_prompt_override=cand.get("system_prompt_override"),
                        principal=principal,
                        role=role,
                    )
                    sid = view["id"]
                    self._active_sessions[eval_id] = sid
                    self.db.update_harness_eval_run(rid, session_id=sid)

                    # Wait for the harness session run task to finish cleanly.
                    bg_task = self.runtime._tasks.get(sid)
                    if bg_task is not None:
                        await bg_task

                    if eval_id in self._cancelled:
                        self.db.update_harness_eval_run(
                            rid,
                            status="cancelled",
                            wall_seconds=round(time.monotonic() - started_mono, 3),
                            finished_at=_utcnow(),
                        )
                        continue

                    wt_diff = await wt_mod.worktree_diff(
                        workspace_kind="local",
                        worktree_path=wt_info.path,
                        base_commit=wt_info.base_commit,
                    )
                    ver_cmd = t_spec.get("verification_command")
                    ver_passed: bool | None = None
                    if ver_cmd:
                        ver_passed, _ver_out = await self._verify_fn(
                            wt_info.path, ver_cmd
                        )

                    capsule = seal_session_capsule(
                        self.db,
                        sid,
                        created_by=principal,
                        parent_capsule_id=t_spec.get("source_capsule_id"),
                        eval_id=eval_id,
                        candidate_label=cand["label"],
                        workspace_git_commit=wt_info.base_commit,
                        final_git_patch=wt_diff.patch or None,
                        verification_command=ver_cmd,
                        verification_passed=ver_passed,
                        spend_fn=self.runtime._spend_fn,
                        lora_name=cand.get("lora_name"),
                    )

                    metrics = capsule.get("metrics") or {}
                    tc_total = metrics.get("tool_calls_total") or 0
                    tc_failed = metrics.get("tool_calls_failed") or 0
                    tc_valid = max(0, tc_total - tc_failed)
                    est_cost = metrics.get("estimated_cost_usd")
                    if isinstance(est_cost, (int, float)):
                        accumulated_cost += float(est_cost)

                    sess_after = self.db.get_harness_session(sid) or {}
                    run_status = (
                        "completed"
                        if sess_after.get("status") == "completed"
                        else "failed"
                    )
                    self.db.update_harness_eval_run(
                        rid,
                        capsule_id=capsule["id"],
                        status=run_status,
                        verification_passed=ver_passed,
                        turns=metrics.get("turns"),
                        tool_calls_total=tc_total,
                        tool_calls_valid=tc_valid,
                        wall_seconds=round(time.monotonic() - started_mono, 3),
                        estimated_cost_usd=est_cost,
                        error=(
                            None
                            if run_status == "completed"
                            else f"session ended with status {sess_after.get('status')}"
                            f" ({sess_after.get('status_reason') or 'no reason given'})"
                        ),
                        finished_at=_utcnow(),
                    )
                except asyncio.CancelledError:
                    self.db.update_harness_eval_run(
                        rid,
                        status="cancelled",
                        wall_seconds=round(time.monotonic() - started_mono, 3),
                        finished_at=_utcnow(),
                    )
                    raise
                except Exception as exc:
                    logger.warning("eval %s run %s failed: %s", eval_id, rid, exc)
                    self.db.update_harness_eval_run(
                        rid,
                        status="failed",
                        error=str(exc)[:500],
                        wall_seconds=round(time.monotonic() - started_mono, 3),
                        finished_at=_utcnow(),
                    )
                finally:
                    self._active_sessions.pop(eval_id, None)
                    if wt_info is not None:
                        try:
                            await wt_mod.remove_worktree(
                                workspace_kind="local",
                                parent_root=ev["workspace_root"],
                                worktree_path=wt_info.path,
                                scratch_root=self.runtime.scratch_root,
                            )
                        except Exception:
                            logger.debug("cleanup of eval worktree %s failed", wt_info.path, exc_info=True)

            final_status = "cancelled" if eval_id in self._cancelled else "completed"
            self.db.update_harness_eval(
                eval_id, status=final_status, finished_at=_utcnow()
            )
        except asyncio.CancelledError:
            for r in self.db.list_harness_eval_runs(eval_id):
                if r["status"] in ("pending", "running"):
                    self.db.update_harness_eval_run(
                        r["id"], status="cancelled", finished_at=_utcnow()
                    )
            self.db.update_harness_eval(
                eval_id, status="cancelled", finished_at=_utcnow()
            )
        except Exception as exc:
            logger.exception("eval %s crashed", eval_id)
            self.db.update_harness_eval(
                eval_id, status="failed", error=str(exc)[:500], finished_at=_utcnow()
            )
        finally:
            self._tasks.pop(eval_id, None)
            self._cancelled.discard(eval_id)

    async def cancel_eval(
        self, eval_id: str, *, principal: str | None, role: str
    ) -> dict[str, Any]:
        ev = self.db.get_harness_eval(eval_id)
        if ev is None or role != "admin":
            raise EvalError(404, f"eval {eval_id} not found")
        self._cancelled.add(eval_id)
        active_sid = self._active_sessions.get(eval_id)
        if active_sid:
            try:
                await self.runtime.interrupt(
                    active_sid, cancel=True, principal=principal, role=role
                )
            except Exception:
                pass
        task = self._tasks.get(eval_id)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.db.record_audit(
            principal or "api",
            "harness_eval_cancel",
            json.dumps({"eval_id": eval_id}, sort_keys=True),
        )
        return self.get_eval(eval_id, role=role)

    def get_eval(self, eval_id: str, *, role: str) -> dict[str, Any]:
        ev = self.db.get_harness_eval(eval_id)
        if ev is None:
            raise EvalError(404, f"eval {eval_id} not found")
        if role != "admin":
            raise EvalError(404, f"eval {eval_id} not found")
        runs = self.db.list_harness_eval_runs(eval_id)
        capsules = self.db.list_agent_capsules(eval_id=eval_id, include_local=True, limit=500)
        by_id = {c["id"]: attach_integrity(c) for c in capsules}
        scorecard = compute_scorecard(ev["candidates"], runs, by_id)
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

    async def stop(self) -> None:
        for eid, task in list(self._tasks.items()):
            self._cancelled.add(eid)
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._tasks.clear()
