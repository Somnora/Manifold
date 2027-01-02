"""Helpers: child sessions a coordinator starts, waits for and merges
(Phase 120, reworked in Phase 134).

Built directly on top of the durable `HarnessRuntime`:
- Every helper is a first-class `harness_sessions` row linked by
  `harness_subagents` (parent_session_id, root_session_id, depth, role,
  workspace_mode, worktree_path, base_commit, integrated_commit,
  worktree_state, lora_name/path).
- Hard limits: `max_nesting_depth`; `max_concurrent_subagents`, counted from
  the moment a helper is asked for; the token and dollar limits of every
  session above a helper, which cover all their helpers together
  (budgets.py); cancelling a session cancels its helpers.
- A coding helper works in a private copy of the coordinator's folder,
  unsaved work included, and its changes come back only when somebody asks
  for the merge (worktree.py): nothing is written on a conflict, the state
  before it is a checkpoint, and no rollback, merge or new run touches the
  folder meanwhile (the runtime's workspace claim).
- Roles can use different models, or adapters loaded on a served model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from app.agent_capsules import last_check, launched_cost
from app.counted import counted
from app.harness import budgets
from app.harness.checkpoints import RollbackProgress
from app.harness.context_engine import display_name
from app.harness.persistence import new_session_id
from app.harness.swarm_roles import get_role_profile, resolve_workspace_mode
from app.harness.worktree import (
    IntegrationResult,
    WorktreeDiff,
    WorktreeError,
    create_worktree,
    integrate_worktree,
    patch_between,
    remove_worktree,
    save_unmerged,
    worktree_diff,
)
from app.loras import LoraError, confine_lora_path, upstream_model_name, validate_lora_name

logger = logging.getLogger("manifold.harness.swarm")

BUSY_STATUSES = ("running", "waiting_approval")
# How long the measured changes of a copy are good for in the tree, which
# the dashboard asks for every few seconds: measuring reads the whole copy.
# A helper that did something since is measured again at once when at rest.
TREE_DIFF_SECONDS_RUNNING = 15.0
TREE_DIFF_SECONDS_AT_REST = 60.0
# How many file names an answer lists (the counts are always whole).
NAMES_SHOWN = 50
# The helper's side of the files that conflicted, so that a coordinator, which
# cannot read the copy, can bring the change over by hand.
CONFLICT_DIFF_MAX_BYTES = 16_000


@dataclass(frozen=True)
class _Measured:
    seen: tuple                   # what the helper had done when it was measured
    at: float
    diff: WorktreeDiff | None     # None: the copy could not be read
    error: str | None


def _named(rows: list[dict]) -> list[dict]:
    """The first rows of a list of files, each name as git lists it (so a
    name that is not UTF-8 can be stored and sent)."""
    return [{**row, "path": display_name(row["path"])} for row in rows[:NAMES_SHOWN]]


def _sentence_list(rows: list[str]) -> str:
    more = f", ... ({len(rows)} in all)" if len(rows) > 20 else ""
    return ", ".join(rows[:20]) + more


def merge_text(result: IntegrationResult, checkpoint_id: str | None, *,
               merged_before: bool = False) -> str:
    """What a merge did, in words, for the model and for a person."""
    changed = [f"{row['status']} {display_name(row['path'])}" for row in result.files_changed]
    undo = f" The state before it is checkpoint {checkpoint_id}." if checkpoint_id else ""
    if result.outcome == "nothing" and not result.helper_changed:
        since = "its work was last merged" if merged_before else "it started"
        lines = [f"Nothing to merge: the helper changed no file since {since}."]
    elif result.outcome == "nothing":
        lines = ["Nothing to merge: the folder already has every change of this helper."]
    elif result.outcome == "done":
        lines = [f"Merged {counted(len(changed), 'file')}: {_sentence_list(changed)}.{undo}"]
    elif result.outcome == "conflict":
        lines = [f"Nothing was merged and no file was changed. In conflict: "
                 f"{counted(len(result.conflicts), 'file')}."]
        lines += [f"- {display_name(row['path'])}: {row['reason']}"
                  for row in result.conflicts[:20]]
    elif result.outcome == "unchanged":
        lines = [f"The merge failed and no file was changed.{undo}"]
    else:
        lines = [f"The merge stopped part way. Changed for certain: "
                 f"{_sentence_list(changed) or 'nothing'}.{undo}"]
    lines += [f"- {display_name(row.get('path')) or '(general)'}: {row['error']}"
              for row in result.errors[:20]]
    if result.left_out:
        lines.append("Not brought over: " + "; ".join(
            f"{display_name(row['path'])} ({row['reason']})" for row in result.left_out[:20]))
    if result.ignored_count:
        lines.append(f"Files git ignores stay in the helper's copy ({result.ignored_count}): "
                     + _sentence_list([display_name(name) for name in result.ignored]))
    return "\n".join(lines)


class SwarmOrchestrator:
    """Coordinates parent-child multi-turn harness subagents and worktrees."""

    def __init__(self, *, runtime: Any, db: Any, settings: Any,
                 subagent_engine: Any = None):
        self.runtime = runtime
        self.db = db
        self.settings = settings
        self.subagent_engine = subagent_engine
        # Helpers being started. They count as active, so eight asked for at
        # once cannot all pass a limit of two (Phase 134).
        self._starting: set[str] = set()
        # helper id -> its copy as last measured for the tree, one
        # measurement at a time per copy.
        self._measured: dict[str, _Measured] = {}
        self._measuring: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @property
    def cfg(self):
        return self.settings.swarm

    # -- helpers --------------------------------------------------------------

    def _harness_error(self, status: int, message: str):
        from app.harness.runtime import HarnessError
        return HarnessError(status, message)

    def _lineage(self, session_id: str) -> tuple[str, int]:
        """(root_session_id, depth) for any top-level or child session."""
        sub = self.db.get_harness_subagent(session_id)
        if sub is None:
            return session_id, 0
        return sub["root_session_id"], int(sub["depth"])

    def _verify_parent_relation(self, subagent_id: str,
                                expected_parent: str | None) -> dict:
        sub = self.db.get_harness_subagent(subagent_id)
        if sub is None:
            raise self._harness_error(
                404, f"subagent {subagent_id} not found"
            )
        if expected_parent is not None and sub["parent_session_id"] != expected_parent:
            # Allow any ancestor in the same root swarm to coordinate too?
            # Strictly require direct parent or same root coordinator.
            ancestors = self._ancestor_ids(subagent_id)
            if expected_parent not in ancestors:
                raise self._harness_error(
                    403,
                    f"subagent {subagent_id} does not belong to session {expected_parent}",
                )
        return sub

    def _ancestor_ids(self, session_id: str) -> set[str]:
        out: set[str] = set()
        cur = self.db.get_harness_subagent(session_id)
        while cur is not None and len(out) < 16:
            pid = cur["parent_session_id"]
            if pid in out:
                break
            out.add(pid)
            cur = self.db.get_harness_subagent(pid)
        return out

    def _descendants(self, session_id: str) -> list[dict]:
        """Breadth-first list of all descendant harness_subagents rows."""
        out: list[dict] = []
        queue = [session_id]
        seen = {session_id}
        while queue:
            cur = queue.pop(0)
            for child in self.db.list_harness_subagents(parent_session_id=cur):
                cid = child["session_id"]
                if cid in seen:
                    continue
                seen.add(cid)
                out.append(child)
                queue.append(cid)
        return out

    @property
    def _max_file_bytes(self) -> int:
        return self.runtime.hs.checkpoint_max_file_bytes

    def _active(self) -> int:
        """Helpers that are running, waiting for approval or being started."""
        rows = [self.db.get_harness_session(sid) for sid in self._starting]
        return self.db.count_active_harness_subagents() + sum(
            1 for row in rows if row is None or row["status"] not in BUSY_STATUSES)

    def _require_slot(self) -> None:
        """HarnessError when no more helpers may run now. The caller takes
        the slot before its next await."""
        active, limit = self._active(), self.cfg.max_concurrent_subagents
        if active >= limit:
            raise self._harness_error(
                409, f"swarm concurrency limit reached ({active}/{limit} active subagents): "
                     f"wait for one to finish, or cancel one")

    @staticmethod
    def _has_copy(sub: dict | None) -> bool:
        return bool(sub and sub.get("workspace_mode") == "worktree"
                    and sub.get("worktree_path") and sub.get("base_commit")
                    and sub.get("worktree_state") not in ("none", "cleaned"))

    @staticmethod
    def _merged_up_to(sub: dict) -> str:
        """What of the copy the coordinator's folder already has."""
        return sub.get("integrated_commit") or sub["base_commit"]

    async def _unmerged(self, sub: dict, *, patch: bool = False) -> WorktreeDiff:
        """What a merge of this helper's copy would bring over now."""
        child = self.db.get_harness_session(sub["session_id"])
        return await worktree_diff(self.runtime._adapter(child), self._merged_up_to(sub),
                                   patch=patch, max_file_bytes=self._max_file_bytes)

    async def _resolve_model_and_lora(
        self,
        parent_model: str,
        role: str,
        requested_model: str | None,
        requested_lora: str | None,
        requested_lora_path: str | None,
    ) -> tuple[str, str | None, str | None]:
        """Return (effective_model_ref, lora_name, lora_path)."""
        role_cfg = self.cfg.roles.get(role)
        base_model = (
            (requested_model or "").strip()
            or (role_cfg.model_ref if role_cfg else "")
            or parent_model
        )
        lora_name = (
            (requested_lora or "").strip()
            or (role_cfg.lora_name if role_cfg else "")
            or None
        )
        lora_path = (
            (requested_lora_path or "").strip()
            or (role_cfg.lora_path if role_cfg else "")
            or None
        )
        return await self.resolve_adapter(base_model, lora_name, lora_path)

    async def resolve_adapter(self, base_model: str, lora_name: str | None,
                              lora_path: str | None = None
                              ) -> tuple[str, str | None, str | None]:
        """(the model name that makes the server apply the adapter, the
        adapter's name, its path). Loads the adapter when the server lets
        us. Also used by the model comparison (eval_runner.py)."""
        if not lora_name:
            return base_model, None, None

        try:
            validate_lora_name(lora_name)
            if lora_path is not None:
                lora_path = confine_lora_path(lora_path)
        except LoraError as exc:
            raise self._harness_error(422, str(exc)) from exc

        engine_dialect: str | None = None
        if self.subagent_engine is not None:
            ep = await self.subagent_engine.get_healthy_endpoint(base_model)
            if ep is not None:
                await self.subagent_engine.ensure_adapter_loaded(
                    ep, lora_name, lora_path
                )
                engine_dialect = ep.engine
        effective = upstream_model_name(engine_dialect, base_model, lora_name)
        return effective, lora_name, lora_path

    def _inherit_budgets(
        self,
        parent: dict,
        requested_tokens: int | None,
        requested_spend: float | None,
    ) -> tuple[int | None, float | None]:
        """A helper's own limits: what was asked for, and never more than
        every session above it has left, helpers included (budgets.py)."""
        tokens, dollars = budgets.left_for_helper(self.db, self.runtime._spend, parent["id"])
        used_up = budgets.reached(self.db, self.runtime._spend, parent["id"])
        if used_up is not None:
            limit = ("token_budget" if used_up.reason == "token_budget_reached"
                     else "spend_limit_usd")
            raise self._harness_error(409, f"cannot spawn subagent, {limit} exhausted: "
                                           f"{used_up.sentence(parent['id'])}")

        def tightest(*limits):
            return min((v for v in limits if v is not None), default=None)
        return tightest(requested_tokens, tokens), tightest(requested_spend, dollars)

    # -- public swarm operations ----------------------------------------------

    async def spawn_subagent(
        self,
        parent_session_id: str,
        *,
        role: str,
        goal: str,
        model_ref: str | None = None,
        lora_name: str | None = None,
        lora_path: str | None = None,
        workspace_mode: str | None = None,
        max_steps: int | None = None,
        token_budget: int | None = None,
        spend_limit_usd: float | None = None,
        allow_nesting: bool = False,
        principal: str | None,
        role_level: str,
    ) -> dict:
        if not self.cfg.enabled:
            raise self._harness_error(
                409, "swarm orchestration is disabled in config.yaml (swarm.enabled: false)"
            )
        if not goal or not str(goal).strip():
            raise self._harness_error(422, "goal must not be empty")

        parent = self.runtime._control_session(parent_session_id, principal, role_level)
        if parent["status"] == "cancelled":
            raise self._harness_error(
                409, f"parent session {parent_session_id} is cancelled"
            )

        try:
            profile = get_role_profile(role)
        except ValueError as exc:
            raise self._harness_error(422, str(exc)) from exc

        root_id, parent_depth = self._lineage(parent_session_id)
        child_depth = parent_depth + 1
        if child_depth > self.cfg.max_nesting_depth:
            raise self._harness_error(
                409,
                f"swarm nesting depth limit reached "
                f"(depth {child_depth} > max_nesting_depth={self.cfg.max_nesting_depth})",
            )

        role_cfg = self.cfg.roles.get(profile.name)
        try:
            resolved_mode = resolve_workspace_mode(
                profile,
                workspace_mode,
                parent_workspace_kind=parent["workspace_kind"],
                config_mode=role_cfg.workspace_mode if role_cfg else "",
            )
        except ValueError as exc:
            raise self._harness_error(422, str(exc)) from exc

        child_tb, child_spend = self._inherit_budgets(
            parent, token_budget, spend_limit_usd
        )
        # Checked and taken in one step of the event loop: no await between
        # the two. Freed when the helper runs (then its row is counted), or
        # when starting it failed.
        self._require_slot()
        child_sid = new_session_id()
        self._starting.add(child_sid)
        try:
            return await self._start_helper(
                child_sid, parent, profile, resolved_mode, root_id=root_id,
                child_depth=child_depth, goal=goal, model_ref=model_ref,
                lora_name=lora_name, lora_path=lora_path, max_steps=max_steps,
                token_budget=child_tb, spend_limit_usd=child_spend,
                allow_nesting=allow_nesting, principal=principal, role_level=role_level)
        finally:
            self._starting.discard(child_sid)

    async def _start_helper(
        self, child_sid: str, parent: dict, profile, resolved_mode: str, *,
        root_id: str, child_depth: int, goal: str, model_ref: str | None,
        lora_name: str | None, lora_path: str | None, max_steps: int | None,
        token_budget: int | None, spend_limit_usd: float | None,
        allow_nesting: bool, principal: str | None, role_level: str,
    ) -> dict:
        """spawn_subagent, once everything it was asked for is allowed: the
        model, the copy, then the session."""
        parent_session_id = parent["id"]
        role_cfg = self.cfg.roles.get(profile.name)
        effective_model, resolved_lora, resolved_lora_path = (
            await self._resolve_model_and_lora(
                parent["model_ref"],
                profile.name,
                model_ref,
                lora_name,
                lora_path,
            )
        )

        effective_max_steps = (
            max_steps
            or (role_cfg.max_steps if role_cfg and role_cfg.max_steps else None)
            or self.cfg.default_max_steps
        )
        effective_max_steps = max(1, min(int(effective_max_steps), 100))

        worktree_path: str | None = None
        base_commit: str | None = None
        worktree_state = "none"
        not_copied: list[dict] = []

        if resolved_mode == "none":
            child_ws_kind = "none"
            child_ws_root = None
            child_instance_id = None
        elif resolved_mode == "worktree":
            # Verify parent local root is still permitted right now.
            self.runtime._require_access(
                parent, principal=principal, role=role_level,
                at="spawn_subagent", mcp=False, creator=True,
            )
            try:
                wt = await create_worktree(
                    self.runtime._adapter(parent), child_sid,
                    scratch_root=self.runtime.scratch_root,
                    max_file_bytes=self._max_file_bytes)
            except WorktreeError as exc:
                raise self._harness_error(
                    409, f"{exc}. With workspace_mode 'inherit' a helper works in the "
                         f"coordinator's folder itself, with no copy.") from exc
            not_copied = wt.not_copied
            child_ws_kind = parent["workspace_kind"]
            child_ws_root = wt.path
            child_instance_id = parent.get("instance_id")
            worktree_path = wt.path
            base_commit = wt.base_commit
            worktree_state = "active"
        else:
            # read_only or inherit: share parent workspace root with role's
            # strict tool allowlist.
            child_ws_kind = parent["workspace_kind"]
            child_ws_root = parent.get("workspace_root")
            child_instance_id = parent.get("instance_id")

        child_mcp = list(parent.get("mcp_servers") or []) if profile.allow_mcp else []
        child_swarm_tools = bool(
            allow_nesting and child_depth < self.cfg.max_nesting_depth
        )

        parent_is_wt = bool(
            parent_ws_kind == "local"
            and child_ws_root
            and self.runtime._is_managed_worktree_path(child_ws_root)
        ) if (parent_ws_kind := parent["workspace_kind"]) else False

        # Create the durable child harness session; roll back worktree on failure.
        try:
            view = await self.runtime.create_child_session(
                session_id=child_sid,
                parent_session=parent,
                title=f"[{profile.name}] {str(goal).strip().splitlines()[0][:140]}",
                model=effective_model,
                workspace_kind=child_ws_kind,
                workspace_root=child_ws_root,
                instance_id=child_instance_id,
                message=str(goal),
                allowed_tools=profile.allowed_tools,
                manifold_ops=profile.allow_manifold_ops and bool(parent.get("manifold_ops")),
                mcp_servers=child_mcp,
                swarm_tools=child_swarm_tools,
                role_prompt_appendix=profile.prompt_appendix,
                token_budget=token_budget,
                spend_limit_usd=spend_limit_usd,
                principal=parent.get("created_by") or principal,
                role=role_level,
                is_worktree=(resolved_mode == "worktree" or parent_is_wt),
                subagent_record={
                    "session_id": child_sid,
                    "parent_session_id": parent_session_id,
                    "root_session_id": root_id,
                    "depth": child_depth,
                    "role": profile.name,
                    "workspace_mode": resolved_mode,
                    "worktree_path": worktree_path,
                    "base_commit": base_commit,
                    "worktree_state": worktree_state,
                    "lora_name": resolved_lora,
                    "lora_path": resolved_lora_path,
                    "max_steps": effective_max_steps,
                },
            )
        except BaseException:        # a cancelled call must not leave its copy either
            if worktree_path:
                try:
                    await remove_worktree(self.runtime._adapter(parent), worktree_path,
                                          scratch_root=self.runtime.scratch_root)
                    self.db.update_harness_subagent(child_sid, worktree_state="cleaned")
                except Exception:
                    logger.warning("the copy of a helper that failed to start was left at %s",
                                   worktree_path, exc_info=True)
            raise

        audit_detail: dict = {
            "parent_session": parent_session_id,
            "subagent_id": child_sid,
            "root_session": root_id,
            "depth": child_depth,
            "role": profile.name,
            "workspace_mode": resolved_mode,
        }
        if parent["workspace_kind"] != "local":
            audit_detail["model"] = effective_model
            if resolved_lora:
                audit_detail["lora_name"] = resolved_lora
        self.db.record_audit(
            principal or "api",
            "harness_subagent_spawn",
            json.dumps(audit_detail, sort_keys=True),
        )
        self.runtime.events.publish(
            parent_session_id,
            "subagent_spawned",
            {
                "subagent_id": child_sid,
                "role": profile.name,
                "model": effective_model,
                "lora_name": resolved_lora,
                "workspace_mode": resolved_mode,
                "depth": child_depth,
            },
        )
        return {
            "subagent_id": child_sid,
            "parent_session_id": parent_session_id,
            "root_session_id": root_id,
            "depth": child_depth,
            "role": profile.name,
            "model_ref": effective_model,
            "lora_name": resolved_lora,
            "workspace_mode": resolved_mode,
            "worktree_state": worktree_state,
            "max_steps": effective_max_steps,
            "status": view["status"],
            # What the copy does not hold although the folder does. Files
            # git ignores are never copied, and are not listed here.
            "not_copied": _named(not_copied),
            "not_copied_count": len(not_copied),
        }

    async def message_subagent(
        self,
        subagent_id: str,
        message: str,
        *,
        parent_session_id: str | None = None,
        principal: str | None,
        role_level: str,
    ) -> dict:
        sub = self._verify_parent_relation(subagent_id, parent_session_id)
        if sub["worktree_state"] == "cleaned":
            raise self._harness_error(
                409, f"subagent {subagent_id}'s private copy was deleted, so it cannot go "
                     f"on: start a new one")
        row = self.db.get_harness_session(subagent_id)
        if row["status"] not in BUSY_STATUSES and subagent_id not in self.runtime._tasks:
            self._require_slot()       # the message starts a run, before any await
        res = await self.runtime.send_message(
            subagent_id, message, principal=principal, role=role_level
        )
        return {"subagent_id": subagent_id, **res}

    async def wait_subagents(
        self,
        parent_session_id: str,
        subagent_ids: list[str],
        *,
        timeout_seconds: float = 120.0,
        principal: str | None,
        role_level: str,
    ) -> dict:
        self.runtime.visible_session(parent_session_id, role=role_level)
        if not subagent_ids:
            raise self._harness_error(422, "subagent_ids must not be empty")
        subs: dict[str, dict] = {}
        for sid in subagent_ids:
            subs[sid] = self._verify_parent_relation(sid, parent_session_id)

        bound = max(0.1, min(float(timeout_seconds), 300.0))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + bound

        async def _wait_one(sid: str) -> None:
            while True:
                row = self.db.get_harness_session(sid)
                if row is None or row["status"] not in BUSY_STATUSES:
                    return
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return
                task = self.runtime._tasks.get(sid)
                if task is not None and not task.done():
                    await asyncio.wait({task}, timeout=min(remaining, 1.0))
                else:
                    # Busy, but no run of this process: look again shortly.
                    await asyncio.sleep(min(remaining, 0.25))

        await asyncio.gather(*(_wait_one(sid) for sid in subagent_ids))

        outcomes = []
        for sid in subagent_ids:
            outcomes.append(await self._summarize_subagent(sid, subs[sid]))
        return {
            "parent_session_id": parent_session_id,
            "outcomes": outcomes,
            "all_finished": all(not o["timed_out"] for o in outcomes),
        }

    async def _summarize_subagent(self, sid: str, sub: dict) -> dict:
        row = self.db.get_harness_session(sid) or {}
        turns = self.db.list_harness_turns(sid)
        summary = next((t["content"] for t in reversed(turns)
                        if t["role"] == "assistant" and (t.get("content") or "").strip()),
                       None)
        check = last_check(turns)
        did = self.runtime.did(row, turns) if row else None
        diff: WorktreeDiff | None = None
        diff_error: str | None = None
        if self._has_copy(sub):
            try:
                diff = await self._unmerged(sub)
            except Exception as exc:
                logger.info("the copy of helper %s could not be measured", sid, exc_info=True)
                diff_error = str(exc)

        cost_usd = launched_cost(self.runtime._spend(sid))
        status = row.get("status")
        return {
            "subagent_id": sid,
            "role": sub["role"],
            "model_ref": row.get("model_ref"),
            "lora_name": sub.get("lora_name"),
            "status": status,
            "status_reason": row.get("status_reason"),
            "last_error": row.get("last_error"),
            "timed_out": status in BUSY_STATUSES,
            "summary": summary,
            # Beside the helper's own words: what its tool results show.
            "did": (did or {}).get("text"),
            "tokens_used": row.get("tokens_used"),
            # What a merge would bring over now. None: there is no copy to
            # measure, or it could not be read (diff_error says why).
            "diff_stat": diff.diff_stat if diff is not None else None,
            "files_changed": _named(diff.files_changed) if diff is not None else None,
            "files_changed_count": len(diff.files_changed) if diff is not None else None,
            "diff_error": diff_error,
            "worktree_state": sub.get("worktree_state"),
            "verification_passed": check.passed,
            "verification_note": check.note,
            "estimated_cost_usd": cost_usd,
        }

    async def cancel_subagent(
        self,
        subagent_id: str,
        *,
        parent_session_id: str | None = None,
        cleanup_worktree: bool | None = None,
        principal: str | None,
        role_level: str,
    ) -> dict:
        sub = self._verify_parent_relation(subagent_id, parent_session_id)
        self.runtime._control_session(subagent_id, principal, role_level)
        do_cleanup = (
            self.cfg.worktree_cleanup_on_cancel
            if cleanup_worktree is None
            else bool(cleanup_worktree)
        )
        cancelled_ids, copies = await self._cancel_tree(
            subagent_id,
            cleanup_worktree=do_cleanup,
            principal=principal,
            role_level=role_level,
        )
        self.db.record_audit(
            principal or "api",
            "harness_subagent_cancel",
            json.dumps(
                {
                    "subagent_id": subagent_id,
                    "parent_session": sub["parent_session_id"],
                    "cancelled": cancelled_ids,
                    "copies_deleted": sum(c["copy"] == "deleted" for c in copies),
                    "copies_kept": sum(c["copy"] == "kept" for c in copies),
                },
                sort_keys=True,
            ),
        )
        self.runtime.events.publish(
            sub["parent_session_id"],
            "subagent_cancelled",
            {"subagent_id": subagent_id, "cancelled": cancelled_ids, "copies": copies},
        )
        return {
            "subagent_id": subagent_id,
            "status": "cancelled",
            "cancelled_sessions": cancelled_ids,
            "copies": copies,
        }

    async def cascade_cancel_children(
        self,
        parent_session_id: str,
        *,
        principal: str | None,
        role_level: str,
    ) -> list[str]:
        """Called by HarnessRuntime.interrupt(..., cancel=True) to ensure
        cancelling a coordinator cascades cleanly to all descendants."""
        children = self.db.list_harness_subagents(parent_session_id=parent_session_id)
        cancelled: list[str] = []
        for child in children:
            ids, _copies = await self._cancel_tree(
                child["session_id"],
                cleanup_worktree=self.cfg.worktree_cleanup_on_cancel,
                principal=principal,
                role_level=role_level,
            )
            cancelled.extend(ids)
        return cancelled

    async def _cancel_tree(
        self,
        sid: str,
        *,
        cleanup_worktree: bool,
        principal: str | None,
        role_level: str,
    ) -> tuple[list[str], list[dict]]:
        """(the sessions that were cancelled, what became of their copies)."""
        # Cancel deepest children first so grandchildren never outlive parents.
        targets = [d["session_id"] for d in reversed(self._descendants(sid))] + [sid]
        cancelled: list[str] = []
        copies: list[dict] = []
        for target_id in targets:
            row = self.db.get_harness_session(target_id)
            if row is None:
                continue
            if row["status"] in BUSY_STATUSES:
                try:
                    await self.runtime.interrupt(
                        target_id,
                        principal=principal,
                        role=role_level,
                        cancel=True,
                        _cascade=False,
                    )
                except Exception:
                    logger.warning("interrupting child %s during cascade failed", target_id)
                row = self.db.get_harness_session(target_id)
            if row["status"] not in (*BUSY_STATUSES, "cancelled"):
                self.db.set_harness_status(
                    target_id, "cancelled", "cancelled_by_parent"
                )
                self.runtime.events.publish(
                    target_id,
                    "session_status",
                    {"status": "cancelled", "reason": "cancelled_by_parent"},
                )
            cancelled.append(target_id)
            sub = self.db.get_harness_subagent(target_id)
            if cleanup_worktree and self._has_copy(sub):
                if target_id in self.runtime._tasks:
                    copies.append({"subagent_id": target_id, "copy": "kept",
                                   "saved_commit": None, "reason": "its run is still stopping"})
                else:
                    copies.append(await self._delete_copy(sub))
        return cancelled, copies

    async def _delete_copy(self, sub: dict) -> dict:
        """Delete a helper's copy. Work in it that was never merged is saved
        first, as a commit the repository keeps (`saved_commit`); when that
        fails, or the copy holds something a commit cannot, the copy stays
        and `reason` says why."""
        sid = sub["session_id"]
        saved = None
        try:
            child = self.db.get_harness_session(sid)
            parent = self.db.get_harness_session(sub["parent_session_id"])
            saved = await save_unmerged(self.runtime._adapter(child), self._merged_up_to(sub),
                                        max_file_bytes=self._max_file_bytes)
            await remove_worktree(self.runtime._adapter(parent), sub["worktree_path"],
                                  scratch_root=self.runtime.scratch_root)
        except Exception as exc:
            logger.warning("the copy of helper %s was kept", sid, exc_info=True)
            return {"subagent_id": sid, "copy": "kept", "saved_commit": saved,
                    "reason": str(exc)}
        self.db.update_harness_subagent(
            sid, worktree_state="cleaned", saved_commit=saved or sub.get("saved_commit"))
        self._measured.pop(sid, None)
        self._measuring.pop(sid, None)
        return {"subagent_id": sid, "copy": "deleted", "saved_commit": saved, "reason": None}

    # -- merging a helper's work ----------------------------------------------

    def _mergeable(self, subagent_id: str, parent_session_id: str | None,
                   principal: str | None, role_level: str) -> tuple[dict, dict, dict]:
        """(the helper's row, its coordinator's session, its own session)
        when its work may be merged now; HarnessError otherwise."""
        sub = self._verify_parent_relation(subagent_id, parent_session_id)
        parent = self.runtime._control_session(sub["parent_session_id"], principal, role_level)
        child = self.runtime._control_session(subagent_id, principal, role_level)
        if sub["workspace_mode"] != "worktree" or not sub.get("worktree_path"):
            raise self._harness_error(
                409,
                f"subagent {subagent_id} does not have an isolated worktree "
                f"(workspace_mode={sub['workspace_mode']!r})",
            )
        if sub["worktree_state"] == "cleaned":
            raise self._harness_error(
                409, f"subagent {subagent_id}'s worktree has already been cleaned up"
            )
        if not sub.get("base_commit"):
            # Rows from before phase 134: a copy on a GPU instance did not
            # record what it started from.
            raise self._harness_error(
                409, f"what subagent {subagent_id}'s copy started from was not recorded, so "
                     f"its changes cannot be told apart. The copy is at "
                     f"{sub['worktree_path']}")
        if child["status"] in BUSY_STATUSES:
            raise self._harness_error(
                409,
                f"subagent {subagent_id} is still {child['status']}; wait or cancel "
                f"before integrating its diff",
            )
        self.runtime._require_access(
            parent, principal=principal, role=role_level,
            at="integrate_subagent_diff", mcp=False, creator=True,
        )
        return sub, parent, child

    def merge_target(self, subagent_id: Any, caller_id: str) -> dict | None:
        """The session whose folder a merge of this helper writes, which the
        runtime claims before the tool runs. None: `caller_id` has no such
        helper, and the tool will say so."""
        sub = self.db.get_harness_subagent(str(subagent_id))
        if sub is None or caller_id not in self._ancestor_ids(sub["session_id"]):
            return None
        return self.db.get_harness_session(sub["parent_session_id"])

    async def preview_merge(self, subagent_id: str, *, parent_session_id: str,
                            principal: str | None, role_level: str
                            ) -> tuple[dict, WorktreeDiff]:
        """(the helper's session, what a merge would bring over with its
        diff), for the approval card."""
        sub, _parent, child = self._mergeable(subagent_id, parent_session_id,
                                              principal, role_level)
        try:
            return child, await self._unmerged(sub, patch=True)
        except WorktreeError as exc:
            raise self._harness_error(409, str(exc)) from exc

    async def integrate_subagent_diff(
        self,
        subagent_id: str,
        *,
        parent_session_id: str | None = None,
        strategy: str = "apply_check",
        cleanup_after: bool = False,
        principal: str | None,
        role_level: str,
    ) -> dict:
        """Merge a helper's work into its coordinator's folder, for a person
        or an outside agent (the route and its MCP tool). Once started it is
        never cut in half: a request that goes away ends only the wait.

        `strategy` changes nothing any more. "cherry_pick" used to stage
        the files in the user's own git index; it stays accepted."""
        sub, parent, child = self._mergeable(subagent_id, parent_session_id,
                                             principal, role_level)
        claim = self.runtime.claim_merge(parent)
        task = self.runtime._spawn_rollback(claim, self._merge(
            sub, parent, child, step=max(self.runtime._last_step(parent["id"]), 0),
            tree=None, strategy=strategy, cleanup_after=cleanup_after,
            principal=principal, caller_id=None))
        return await self.runtime._await_rollback(task)

    async def merge_held(self, subagent_id: str, *, caller_id: str, step: int,
                         tree: str | None, cleanup_after: bool,
                         principal: str | None, role_level: str) -> dict:
        """The integrate_subagent_diff tool: the runtime has claimed the
        folder already and sees the merge through (runtime.HELD_TOOLS).
        `tree`: the state of the copy a person approved, when one did."""
        sub, parent, child = self._mergeable(subagent_id, caller_id, principal, role_level)
        if parent["id"] != caller_id:      # a helper's helper: the checkpoint is its own
            step = max(self.runtime._last_step(parent["id"]), 0)
        return await self._merge(sub, parent, child, step=step, tree=tree,
                                 strategy="apply_check", cleanup_after=cleanup_after,
                                 principal=principal, caller_id=caller_id)

    async def _merge(self, sub: dict, parent: dict, child: dict, *, step: int,
                     tree: str | None, strategy: str, cleanup_after: bool,
                     principal: str | None, caller_id: str | None) -> dict:
        """The merge itself, and everything it must leave behind: the
        checkpoint that undoes it, what the next merge starts from, the
        audit row, the event and the notes. `caller_id`: the session whose
        model asked, None for a person."""
        sid, parent_id, runtime = sub["session_id"], parent["id"], self.runtime
        copy, start = runtime._adapter(child), self._merged_up_to(sub)
        progress = RollbackProgress(on_saved=lambda safety: runtime.safety_saved(
            parent_id, step, safety, kind="pre_integrate",
            under_way={"merge": sid, "by": principal}))
        try:
            result = await integrate_worktree(
                runtime._adapter(parent), copy, start, session_id=parent_id,
                step_index=step, tree=tree, progress=progress,
                max_file_bytes=self._max_file_bytes)
        except asyncio.CancelledError:
            # Only an event loop tearing down cancels a merge. How it is
            # undone is still recorded.
            runtime.record_safety_checkpoint(parent_id, step, progress.safety,
                                             kind="pre_integrate")
            raise
        except WorktreeError as exc:
            self._audit_merge(principal, parent, sid, {"applied": False, "outcome": "refused"})
            raise self._harness_error(409, str(exc)) from exc
        checkpoint_id = runtime.record_safety_checkpoint(
            parent_id, step, result.checkpoint, kind="pre_integrate")

        # A merge that stopped part way keeps its state and its starting
        # point: asked again, it finds the files it wrote already in place.
        state = ("integrated" if result.integrated_commit else
                 "conflict" if result.outcome == "conflict" else sub["worktree_state"])
        changes: dict = {"worktree_state": state}
        if result.integrated_commit:
            changes["integrated_commit"] = result.integrated_commit
        self.db.update_harness_subagent(sid, **changes)

        text = merge_text(result, checkpoint_id,
                          merged_before=bool(sub.get("integrated_commit")))
        if cleanup_after and result.applied:
            if result.left_out:
                text += "\nThe helper's copy was kept, because of what was not brought over."
            else:
                deleted = await self._delete_copy({**sub, **changes})
                if deleted["copy"] == "deleted":
                    state = "cleaned"
                else:
                    text += f"\nThe helper's copy was kept: {deleted['reason']}"

        conflict_diff = None
        if result.conflicts:
            try:
                conflict_diff = await patch_between(
                    copy, start, result.tree, [row["path"] for row in result.conflicts],
                    max_bytes=CONFLICT_DIFF_MAX_BYTES)
            except WorktreeError:
                logger.info("no diff of the conflicts of %s", sid, exc_info=True)

        self._audit_merge(principal, parent, sid, {
            "applied": result.applied, "outcome": result.outcome,
            "file_count": len(result.files_changed), "checkpoint_id": checkpoint_id,
            "conflict_count": len(result.conflicts)})
        runtime.events.publish(parent_id, "subagent_integrated", {
            "subagent_id": sid, "applied": result.applied, "outcome": result.outcome,
            "file_count": len(result.files_changed), "checkpoint_id": checkpoint_id,
            "worktree_state": state})
        if result.outcome not in ("nothing", "conflict", "unchanged"):
            who = (f"The agent of session {caller_id}" if caller_id
                   else principal or "An unknown principal")
            runtime._note_sharers(
                parent, f"[{who} merged the work of helper {sid} ({child['title']}) into "
                        f"this workspace. {text}]",
                include_self=caller_id != parent_id, by=principal, resting=False)
        return {
            "subagent_id": sid,
            "parent_session_id": parent_id,
            "strategy": strategy,
            "applied": result.applied,
            "outcome": result.outcome,
            "files_changed": _named(result.files_changed),
            "files_changed_count": len(result.files_changed),
            "checkpoint_id": checkpoint_id,
            "conflicts": [display_name(row["path"]) for row in result.conflicts],
            "conflict_reasons": _named(result.conflicts),
            "conflict_diff": conflict_diff,
            "left_out": _named(result.left_out),
            "ignored_files": [display_name(name) for name in result.ignored],
            "ignored_count": result.ignored_count,
            "errors": [{**row, "path": display_name(row.get("path"))}
                       for row in result.errors],
            "worktree_state": state,
            "detail": text,
        }

    def _audit_merge(self, principal: str | None, parent: dict, sid: str,
                     facts: dict) -> None:
        # Ids and counts only: the audit log is readable by viewers, and a
        # local session's file names are not.
        self.db.record_audit(principal or "api", "harness_subagent_integrate", json.dumps(
            {"subagent_id": sid, "parent_session": parent["id"], **facts}, sort_keys=True))

    # -- the tree -------------------------------------------------------------

    async def _changes_for_tree(self, sub: dict, row: dict) -> _Measured:
        """The copy's unmerged changes, measured again only when the helper
        did something or the last answer is old (TREE_DIFF_SECONDS_*)."""
        sid = sub["session_id"]
        seen = (row.get("status"), row.get("run_seq"), sub.get("worktree_state"),
                sub.get("integrated_commit"))
        good_for = (TREE_DIFF_SECONDS_RUNNING if row.get("status") in BUSY_STATUSES
                    else TREE_DIFF_SECONDS_AT_REST)
        async with self._measuring[sid]:
            last = self._measured.get(sid)
            if (last is not None and last.seen == seen
                    and time.monotonic() - last.at < good_for):
                return last
            diff: WorktreeDiff | None = None
            error: str | None = None
            try:
                diff = await self._unmerged(sub)
            except Exception as exc:
                logger.info("the copy of helper %s could not be measured", sid, exc_info=True)
                error = str(exc)
            self._measured[sid] = _Measured(seen, time.monotonic(), diff, error)
            return self._measured[sid]

    @staticmethod
    def _tokens_per_second(turns: list[dict]) -> float | None:
        """Observed, from the replies that carry both a token count and a
        duration; None when none does."""
        tokens = milliseconds = 0.0
        for turn in turns:
            made = (turn.get("usage") or {}).get("completion_tokens")
            took = turn.get("latency_ms")
            if (turn["role"] == "assistant" and isinstance(made, int) and made > 0
                    and isinstance(took, (int, float)) and took > 0):
                tokens += made
                milliseconds += took
        return round(tokens / (milliseconds / 1000.0), 1) if milliseconds else None

    async def swarm_tree(self, session_id: str, *, role_level: str) -> dict:
        """Full live recursive tree of a session and all spawned subagents."""
        self.runtime.visible_session(session_id, role=role_level)
        root_id, _ = self._lineage(session_id)
        root = self.runtime.visible_session(root_id, role=role_level)
        all_subs = self.db.list_harness_subagents(root_session_id=root_id)
        by_parent: dict[str, list[dict]] = {}
        for s in all_subs:
            by_parent.setdefault(s["parent_session_id"], []).append(s)

        async def _node(sid: str, sub: dict | None) -> dict:
            row = self.db.get_harness_session(sid) or {}
            changes = (await self._changes_for_tree(sub, row)
                       if sub is not None and self._has_copy(sub) else None)
            diff = changes.diff if changes is not None else None
            cost_usd = launched_cost(self.runtime._spend(sid))
            return {
                "session_id": sid,
                "parent_session_id": sub["parent_session_id"] if sub else None,
                "depth": int(sub["depth"]) if sub else 0,
                "role": sub["role"] if sub else "coordinator",
                "title": row.get("title"),
                "model_ref": row.get("model_ref"),
                "lora_name": sub.get("lora_name") if sub else None,
                "status": row.get("status"),
                "status_reason": row.get("status_reason"),
                "last_error": row.get("last_error"),
                "workspace_mode": sub["workspace_mode"] if sub else row.get("workspace_kind"),
                "worktree_state": sub["worktree_state"] if sub else "none",
                # What a merge would bring over now. Null: no copy, or it
                # could not be read (diff_error).
                "diff_stat": diff.diff_stat if diff is not None else None,
                "unmerged_files": len(diff.files_changed) if diff is not None else None,
                "diff_error": changes.error if changes is not None else None,
                # A deleted copy's work that was never merged, if any.
                "saved_commit": sub.get("saved_commit") if sub else None,
                "tokens_used": row.get("tokens_used"),
                "observed_tok_per_sec": self._tokens_per_second(
                    self.db.list_harness_turns(sid)),
                "estimated_cost_usd": cost_usd,
                "children": [await _node(c["session_id"], c) for c in by_parent.get(sid, [])],
            }

        tree = await _node(root_id, None)
        used, estimated = budgets.tokens_used(self.db, root_id)
        return {
            "root_session_id": root_id,
            "queried_session_id": session_id,
            "active_subagents": self.db.count_active_harness_subagents(
                root_session_id=root_id),
            "total_subagents": len(all_subs),
            "max_nesting_depth": self.cfg.max_nesting_depth,
            "max_concurrent_subagents": self.cfg.max_concurrent_subagents,
            # The coordinator and all its helpers, which its budget covers.
            "tokens_used_total": used,
            "tokens_estimated": estimated,
            "token_budget": root.get("token_budget"),
            "tree": tree,
        }
