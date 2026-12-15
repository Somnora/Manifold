"""True parallel multi-agent & multi-LoRA swarm orchestrator (Phase 120).

Built directly on top of Phase 119's durable `HarnessRuntime`:
- Every spawned subagent is a first-class SQLite `harness_sessions` row linked
  by `harness_subagents` (parent_session_id, root_session_id, depth, role,
  workspace_mode, worktree_path, base_commit, worktree_state, lora_name/path).
- Enforces hard anti-runaway guards: `max_nesting_depth`,
  `max_concurrent_subagents`, inherited parent token & dollar ceilings,
  and recursive cascade cancellation.
- Isolates parallel coding subagents in detached git worktrees (local or
  remote GPU over ManagedConnection) and integrates diffs only after a
  clean conflict check + automatic parent checkpoint.
- Routes roles heterogeneously to configured models or dynamically loaded
  multi-LoRA adapters (via `subagent_engine` + `loras`).
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from app.harness.persistence import new_session_id
from app.harness.swarm_roles import get_role_profile, resolve_workspace_mode
from app.harness.worktree import (
    WorktreeError,
    create_worktree,
    integrate_diff,
    remove_worktree,
    worktree_diff,
)
from app.loras import LoraError, confine_lora_path, upstream_model_name, validate_lora_name

logger = logging.getLogger("manifold.harness.swarm")

BUSY_STATUSES = ("running", "waiting_approval")


class SwarmOrchestrator:
    """Coordinates parent-child multi-turn harness subagents and worktrees."""

    def __init__(self, *, runtime: Any, db: Any, settings: Any,
                 subagent_engine: Any = None):
        self.runtime = runtime
        self.db = db
        self.settings = settings
        self.subagent_engine = subagent_engine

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

    def _connection_for_session(self, session: dict) -> Any:
        if session.get("workspace_kind") != "remote_gpu":
            return None
        iid = session.get("instance_id")
        if not iid:
            return None
        return self.runtime._connection_for(iid)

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
        # Token budget ceiling inherited from parent.
        parent_tb = parent.get("token_budget")
        child_tb = requested_tokens
        if parent_tb is not None:
            used = int(parent.get("tokens_used") or 0)
            remaining = parent_tb - used
            if remaining <= 0:
                raise self._harness_error(
                    409,
                    f"parent session {parent['id']} has exhausted its token_budget "
                    f"({used}/{parent_tb}); cannot spawn subagent",
                )
            child_tb = remaining if child_tb is None else min(child_tb, remaining)

        # Spend ceiling inherited from parent.
        parent_spend_cap = parent.get("spend_limit_usd")
        child_spend = requested_spend
        if parent_spend_cap is not None:
            spend_info = self.runtime._spend(parent["id"])
            spent = float((spend_info or {}).get("spend_usd") or 0.0)
            rem_usd = max(0.0, float(parent_spend_cap) - spent)
            if rem_usd <= 0.0 and float(parent_spend_cap) > 0:
                raise self._harness_error(
                    409,
                    f"parent session {parent['id']} has reached its spend_limit_usd "
                    f"(${parent_spend_cap:.2f}); cannot spawn subagent",
                )
            child_spend = rem_usd if child_spend is None else min(child_spend, rem_usd)
        return child_tb, child_spend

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

        active = self.db.count_active_harness_subagents()
        if active >= self.cfg.max_concurrent_subagents:
            raise self._harness_error(
                409,
                f"swarm concurrency limit reached "
                f"({active}/{self.cfg.max_concurrent_subagents} active subagents)",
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

        # Pre-allocate child session id so the worktree directory matches it.
        child_sid = new_session_id()
        worktree_path: str | None = None
        base_commit: str | None = None
        worktree_state = "none"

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
            conn = self._connection_for_session(parent)
            try:
                wt = await create_worktree(
                    workspace_kind=parent["workspace_kind"],
                    parent_root=parent["workspace_root"],
                    subagent_id=child_sid,
                    scratch_root=self.runtime.scratch_root,
                    connection=conn,
                )
            except WorktreeError as exc:
                raise self._harness_error(409, str(exc)) from exc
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
                token_budget=child_tb,
                spend_limit_usd=child_spend,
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
        except Exception:
            if worktree_path:
                try:
                    await remove_worktree(
                        workspace_kind=parent["workspace_kind"],
                        parent_root=parent["workspace_root"],
                        worktree_path=worktree_path,
                        scratch_root=self.runtime.scratch_root,
                        connection=self._connection_for_session(parent),
                    )
                except Exception:
                    logger.warning("cleanup of failed worktree %s failed", worktree_path)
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
        self._verify_parent_relation(subagent_id, parent_session_id)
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
                    # Wait reactively on the event hub (never busy-spin).
                    last_ev = self.db.harness_events_after(sid, 0, limit=500)
                    cursor = last_ev[-1]["id"] if last_ev else 0
                    await self.runtime.events.wait(sid, cursor, min(remaining, 1.0))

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
        summary: str | None = None
        for t in reversed(turns):
            if t["role"] == "assistant" and (t.get("content") or "").strip():
                summary = t["content"]
                break
        verification_passed: bool | None = None
        for t in reversed(turns):
            if t["role"] == "tool" and t.get("tool_name") == "verify_workspace":
                meta = t.get("meta") or {}
                if isinstance(meta.get("ok"), bool):
                    verification_passed = meta["ok"]
                break

        diff_stat: str | None = None
        files_changed: list[dict] = []
        if sub.get("workspace_mode") == "worktree" and sub.get("worktree_path") and sub.get("base_commit"):
            if sub.get("worktree_state") in ("active", "conflict", "integrated"):
                try:
                    d = await worktree_diff(
                        workspace_kind=row.get("workspace_kind", "local"),
                        worktree_path=sub["worktree_path"],
                        base_commit=sub["base_commit"],
                        connection=self._connection_for_session(row),
                    )
                    diff_stat = d.diff_stat
                    files_changed = d.files_changed
                except Exception:
                    diff_stat = None

        spend_info = self.runtime._spend(sid)
        cost_usd = spend_info.get("spend_usd") if isinstance(spend_info, dict) else None
        status = row.get("status")
        return {
            "subagent_id": sid,
            "role": sub["role"],
            "model_ref": row.get("model_ref"),
            "lora_name": sub.get("lora_name"),
            "status": status,
            "status_reason": row.get("status_reason"),
            "timed_out": status in BUSY_STATUSES,
            "summary": summary,
            "tokens_used": row.get("tokens_used"),
            "diff_stat": diff_stat,
            "files_changed": files_changed,
            "worktree_state": sub.get("worktree_state"),
            "verification_passed": verification_passed,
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
        cancelled_ids = await self._cancel_tree(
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
                    "cleaned_worktree": do_cleanup,
                },
                sort_keys=True,
            ),
        )
        self.runtime.events.publish(
            sub["parent_session_id"],
            "subagent_cancelled",
            {"subagent_id": subagent_id, "cancelled": cancelled_ids},
        )
        return {
            "subagent_id": subagent_id,
            "status": "cancelled",
            "cancelled_sessions": cancelled_ids,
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
            cancelled.extend(
                await self._cancel_tree(
                    child["session_id"],
                    cleanup_worktree=self.cfg.worktree_cleanup_on_cancel,
                    principal=principal,
                    role_level=role_level,
                )
            )
        return cancelled

    async def _cancel_tree(
        self,
        sid: str,
        *,
        cleanup_worktree: bool,
        principal: str | None,
        role_level: str,
    ) -> list[str]:
        # Cancel deepest children first so grandchildren never outlive parents.
        descendants = list(reversed(self._descendants(sid)))
        targets = [d["session_id"] for d in descendants] + [sid]
        cancelled: list[str] = []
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
            elif row["status"] != "cancelled":
                self.db.set_harness_status(
                    target_id, "cancelled", "cancelled_by_parent"
                )
                self.runtime.events.publish(
                    target_id,
                    "session_status",
                    {"status": "cancelled", "reason": "cancelled_by_parent"},
                )
            cancelled.append(target_id)
            sub_row = self.db.get_harness_subagent(target_id)
            if (
                cleanup_worktree
                and sub_row
                and sub_row.get("workspace_mode") == "worktree"
                and sub_row.get("worktree_path")
                and sub_row.get("worktree_state") != "cleaned"
            ):
                parent_row = self.db.get_harness_session(sub_row["parent_session_id"])
                if parent_row and parent_row.get("workspace_root"):
                    try:
                        await remove_worktree(
                            workspace_kind=parent_row["workspace_kind"],
                            parent_root=parent_row["workspace_root"],
                            worktree_path=sub_row["worktree_path"],
                            scratch_root=self.runtime.scratch_root,
                            connection=self._connection_for_session(parent_row),
                        )
                        self.db.update_harness_subagent(
                            target_id, worktree_state="cleaned"
                        )
                    except Exception:
                        logger.warning(
                            "removing worktree %s for cancelled subagent %s failed",
                            sub_row["worktree_path"], target_id,
                        )
        return cancelled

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
        sub = self._verify_parent_relation(subagent_id, parent_session_id)
        parent_id = sub["parent_session_id"]
        parent = self.runtime._control_session(parent_id, principal, role_level)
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
        parent_adapter = self.runtime._adapter(parent)
        conn = self._connection_for_session(parent)
        try:
            result = await integrate_diff(
                workspace_kind=parent["workspace_kind"],
                parent_root=parent["workspace_root"],
                worktree_path=sub["worktree_path"],
                base_commit=sub["base_commit"],
                strategy=strategy,
                parent_adapter=parent_adapter,
                parent_session_id=parent_id,
                db=self.db,
                connection=conn,
            )
        except WorktreeError as exc:
            raise self._harness_error(409, str(exc)) from exc

        new_state = "integrated" if result.applied else "conflict"
        if result.applied and cleanup_after:
            try:
                await remove_worktree(
                    workspace_kind=parent["workspace_kind"],
                    parent_root=parent["workspace_root"],
                    worktree_path=sub["worktree_path"],
                    scratch_root=self.runtime.scratch_root,
                    connection=conn,
                )
                new_state = "cleaned"
            except Exception:
                logger.warning("post-integrate worktree cleanup failed for %s", subagent_id)

        self.db.update_harness_subagent(subagent_id, worktree_state=new_state)
        audit_detail: dict = {
            "subagent_id": subagent_id,
            "parent_session": parent_id,
            "strategy": strategy,
            "applied": result.applied,
            "file_count": len(result.files_changed),
            "checkpoint_id": result.checkpoint_id,
        }
        if parent["workspace_kind"] != "local":
            audit_detail["conflicts"] = result.conflicts
        self.db.record_audit(
            principal or "api",
            "harness_subagent_integrate",
            json.dumps(audit_detail, sort_keys=True),
        )
        self.runtime.events.publish(
            parent_id,
            "subagent_integrated",
            {
                "subagent_id": subagent_id,
                "applied": result.applied,
                "file_count": len(result.files_changed),
                "checkpoint_id": result.checkpoint_id,
                "worktree_state": new_state,
            },
        )
        return {
            "subagent_id": subagent_id,
            "parent_session_id": parent_id,
            "strategy": strategy,
            "applied": result.applied,
            "files_changed": result.files_changed,
            "checkpoint_id": result.checkpoint_id,
            "conflicts": result.conflicts,
            "worktree_state": new_state,
            "detail": result.detail,
        }

    async def swarm_tree(self, session_id: str, *, role_level: str) -> dict:
        """Full live recursive tree of a session and all spawned subagents."""
        self.runtime.visible_session(session_id, role=role_level)
        root_id, _ = self._lineage(session_id)
        root_session = self.runtime.visible_session(root_id, role=role_level)
        all_subs = self.db.list_harness_subagents(root_session_id=root_id)
        by_parent: dict[str, list[dict]] = {}
        for s in all_subs:
            by_parent.setdefault(s["parent_session_id"], []).append(s)

        async def _node(sid: str, sub: dict | None) -> dict:
            row = self.db.get_harness_session(sid) or {}
            turns = self.db.list_harness_turns(sid)
            # Compute truthful observed tok/s from recorded assistant turns
            # that carried both completion_tokens and latency_ms; None if none.
            obs_tps: float | None = None
            tot_comp = 0
            tot_ms = 0
            for t in turns:
                if t["role"] != "assistant":
                    continue
                usage = t.get("usage") or {}
                comp = usage.get("completion_tokens")
                lat = t.get("latency_ms")
                if isinstance(comp, int) and comp > 0 and isinstance(lat, (int, float)) and lat > 0:
                    tot_comp += comp
                    tot_ms += lat
            if tot_comp > 0 and tot_ms > 0:
                obs_tps = round(tot_comp / (tot_ms / 1000.0), 1)

            diff_stat: str | None = None
            if (
                sub is not None
                and sub.get("workspace_mode") == "worktree"
                and sub.get("worktree_path")
                and sub.get("base_commit")
                and sub.get("worktree_state") in ("active", "conflict", "integrated")
            ):
                try:
                    d = await worktree_diff(
                        workspace_kind=row.get("workspace_kind", "local"),
                        worktree_path=sub["worktree_path"],
                        base_commit=sub["base_commit"],
                        connection=self._connection_for_session(row),
                    )
                    diff_stat = d.diff_stat
                except Exception:
                    diff_stat = None

            spend_info = self.runtime._spend(sid)
            cost_usd = spend_info.get("spend_usd") if isinstance(spend_info, dict) else None
            children = [
                await _node(c["session_id"], c)
                for c in by_parent.get(sid, [])
            ]
            return {
                "session_id": sid,
                "parent_session_id": sub["parent_session_id"] if sub else None,
                "depth": int(sub["depth"]) if sub else 0,
                "role": sub["role"] if sub else "coordinator",
                "model_ref": row.get("model_ref"),
                "lora_name": sub.get("lora_name") if sub else None,
                "status": row.get("status"),
                "status_reason": row.get("status_reason"),
                "workspace_mode": sub["workspace_mode"] if sub else row.get("workspace_kind"),
                "worktree_state": sub["worktree_state"] if sub else "none",
                "diff_stat": diff_stat,
                "tokens_used": row.get("tokens_used"),
                "observed_tok_per_sec": obs_tps,
                "estimated_cost_usd": cost_usd,
                "children": children,
            }

        tree = await _node(root_id, None)
        active_in_tree = self.db.count_active_harness_subagents(
            root_session_id=root_id
        )
        return {
            "root_session_id": root_id,
            "queried_session_id": session_id,
            "active_subagents": active_in_tree,
            "total_subagents": len(all_subs),
            "max_nesting_depth": self.cfg.max_nesting_depth,
            "max_concurrent_subagents": self.cfg.max_concurrent_subagents,
            "tree": tree,
        }
