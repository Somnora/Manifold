"""Coordinator tools for spawning and orchestrating parallel subagents (Phase 120).

Offered to a harness session when `swarm=True` (or via frozen `tools_json`).
Every tool delegates strictly to `ctx.swarm` (`SwarmOrchestrator`), which
enforces nesting depth, concurrency, inherited token/spend budgets, role tool
allowlists, worktree isolation, and audit logging. A refusal from there
reaches the model in its own words (`_refusals_in_words`).
"""

from __future__ import annotations

import functools
import json
from typing import Any

from app.harness.approvals import merge_preview
from app.harness.context_engine import display_name
from app.harness.swarm_roles import VALID_ROLES, VALID_WORKSPACE_MODES
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    approval_for,
    error_output,
    session_id,
)


def _require_swarm(ctx: ToolContext) -> Any:
    if ctx.swarm is None:
        raise ToolProblem("swarm orchestration is not enabled on this backend")
    return ctx.swarm


def _caller_role(ctx: ToolContext) -> str:
    return ctx.caller_role or ("admin" if ctx.session["workspace_kind"] == "local" else "operator")


def _refusals_in_words(step):
    """A HarnessError is a refusal with a sentence for the caller ("swarm
    concurrency limit reached ..."). The registry knows only ToolProblem as
    one; anything else is logged as a bug, and the model used to read
    "internal error (HarnessError: ...)" (phase 134)."""
    @functools.wraps(step)
    async def worded(*args):
        from app.harness.runtime import HarnessError
        try:
            return await step(*args)
        except HarnessError as exc:
            raise ToolProblem(exc.message) from exc
    return worded


def _answer(res: dict) -> ToolOutput:
    return ToolOutput(text=json.dumps(res, indent=2, sort_keys=True, ensure_ascii=False),
                      ok=True, data=res, spillable=True)


# -- spawn_subagent -----------------------------------------------------------

async def _prep_spawn(call: ToolCall, ctx: ToolContext) -> Prepared:
    return Prepared(call=call, mutating=False, parallel_safe=True)


async def _run_spawn(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    swarm = _require_swarm(ctx)
    args = prepared.call.arguments or {}
    res = await swarm.spawn_subagent(
        session_id(ctx),
        role=args["role"],
        goal=args["goal"],
        model_ref=args.get("model_ref"),
        lora_name=args.get("lora_name"),
        lora_path=args.get("lora_path"),
        workspace_mode=args.get("workspace_mode"),
        max_steps=args.get("max_steps"),
        token_budget=args.get("max_tokens"),
        spend_limit_usd=args.get("budget_usd"),
        principal=ctx.session.get("created_by"),
        role_level=_caller_role(ctx),
    )
    return _answer(res)


SPAWN_TOOL = Tool(
    name="spawn_subagent",
    description=(
        "Spawn an asynchronous specialized multi-turn subagent child session "
        "(roles: planner, explorer, coder, reviewer, verifier, researcher, "
        "gpu_ops). A coding subagent works in a private copy of this workspace "
        "as it is now (uncommitted changes included, files git ignores not), so "
        "parallel workers never overwrite each other. Its changes reach this "
        "workspace only through integrate_subagent_diff."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["role", "goal"],
        "properties": {
            "role": {"type": "string", "enum": list(VALID_ROLES)},
            "goal": {"type": "string", "minLength": 1, "maxLength": 16000},
            "model_ref": {"type": "string", "minLength": 1, "maxLength": 300},
            "lora_name": {"type": "string", "minLength": 1, "maxLength": 64},
            "lora_path": {"type": "string", "minLength": 1, "maxLength": 1024},
            "workspace_mode": {"type": "string", "enum": list(VALID_WORKSPACE_MODES)},
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 100},
            "max_tokens": {"type": "integer", "minimum": 1},
            "budget_usd": {"type": "number", "minimum": 0},
        },
    },
    prepare=_prep_spawn,
    run=_refusals_in_words(_run_spawn),
)


# -- message_subagent ---------------------------------------------------------

async def _prep_message(call: ToolCall, ctx: ToolContext) -> Prepared:
    return Prepared(call=call, mutating=False, parallel_safe=True)


async def _run_message(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    swarm = _require_swarm(ctx)
    args = prepared.call.arguments or {}
    res = await swarm.message_subagent(
        args["subagent_id"],
        args["message"],
        parent_session_id=session_id(ctx),
        principal=ctx.session.get("created_by"),
        role_level=_caller_role(ctx),
    )
    return _answer(res)


MESSAGE_TOOL = Tool(
    name="message_subagent",
    description="Send guidance or a follow-up instruction to a spawned subagent.",
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["subagent_id", "message"],
        "properties": {
            "subagent_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "message": {"type": "string", "minLength": 1, "maxLength": 16000},
        },
    },
    prepare=_prep_message,
    run=_refusals_in_words(_run_message),
)


# -- wait_subagents -----------------------------------------------------------

async def _prep_wait(call: ToolCall, ctx: ToolContext) -> Prepared:
    return Prepared(call=call, mutating=False, parallel_safe=False)


async def _run_wait(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    swarm = _require_swarm(ctx)
    args = prepared.call.arguments or {}
    res = await swarm.wait_subagents(
        session_id(ctx),
        args["subagent_ids"],
        timeout_seconds=float(args.get("timeout_seconds", 120.0)),
        principal=ctx.session.get("created_by"),
        role_level=_caller_role(ctx),
    )
    return _answer(res)


WAIT_TOOL = Tool(
    name="wait_subagents",
    description=(
        "Wait for one or more spawned subagents to settle and return their "
        "summaries, the changes not merged yet, verification outcomes, and token "
        "usage."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["subagent_ids"],
        "properties": {
            "subagent_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1, "maxLength": 128},
            },
            "timeout_seconds": {"type": "number", "minimum": 1, "maximum": 300},
        },
    },
    prepare=_prep_wait,
    run=_refusals_in_words(_run_wait),
)


# -- cancel_subagent ----------------------------------------------------------

async def _prep_cancel(call: ToolCall, ctx: ToolContext) -> Prepared:
    return Prepared(call=call, mutating=False, parallel_safe=False)


async def _run_cancel(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    swarm = _require_swarm(ctx)
    args = prepared.call.arguments or {}
    res = await swarm.cancel_subagent(
        args["subagent_id"],
        parent_session_id=session_id(ctx),
        cleanup_worktree=args.get("cleanup_worktree"),
        principal=ctx.session.get("created_by"),
        role_level=_caller_role(ctx),
    )
    return _answer(res)


CANCEL_TOOL = Tool(
    name="cancel_subagent",
    description=(
        "Cancel a subagent (and any nested children) and delete its private copy. "
        "Work in the copy that was never merged is saved as a git commit first."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["subagent_id"],
        "properties": {
            "subagent_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "cleanup_worktree": {"type": "boolean"},
        },
    },
    prepare=_prep_cancel,
    run=_refusals_in_words(_run_cancel),
)


# -- integrate_subagent_diff --------------------------------------------------

async def _prep_integrate(call: ToolCall, ctx: ToolContext) -> Prepared:
    cls = approval_for(ctx, "integrate_subagent_diff")
    if cls is None:
        return Prepared(call=call, mutating=True, parallel_safe=False)
    # A person is asked: the card shows the diff, and exactly that state of
    # the copy is merged, whatever the helper does while the card waits.
    child, diff = await _require_swarm(ctx).preview_merge(
        call.arguments["subagent_id"], parent_session_id=session_id(ctx),
        principal=ctx.session.get("created_by"), role_level=_caller_role(ctx))
    if not diff.has_changes:
        cls = None                      # nothing to ask about
    names = [display_name(row["path"]) for row in diff.files_changed]
    left = [display_name(row["path"]) for row in diff.not_included]
    preview = merge_preview(
        helper=child["title"], subagent_id=child["id"], files=names, diff=diff.patch,
        note=(f"Not brought over (repositories of their own, or too large): "
              f"{', '.join(left[:20])}" if left else None)) if cls else None
    return Prepared(call=call, approval_class=cls, preview=preview, mutating=True,
                    parallel_safe=False, extra={"tree": diff.tree})


async def _run_integrate(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    args = prepared.call.arguments or {}
    res = await _require_swarm(ctx).merge_held(
        args["subagent_id"],
        caller_id=session_id(ctx),
        step=prepared.call.step_index,
        tree=prepared.extra.get("tree"),
        cleanup_after=bool(args.get("cleanup_after", False)),
        principal=ctx.session.get("created_by"),
        role_level=_caller_role(ctx),
    )
    text = res["detail"]
    if res["conflict_diff"]:
        text += ("\nThe helper's changes to these files, so that you can bring them over "
                 "by hand:\n" + res["conflict_diff"])
    if not res["applied"]:
        return error_output(text, **res)
    return ToolOutput(text=text, ok=True, data=res, spillable=True)


INTEGRATE_TOOL = Tool(
    name="integrate_subagent_diff",
    description=(
        "Merge a finished coding subagent's changes into this workspace. A file "
        "both sides changed is merged line by line. If anything conflicts, no file "
        "is changed and each conflict is listed with the subagent's diff. The state "
        "before the merge is saved as a checkpoint. After the subagent did more "
        "work, call it again: only what is new is merged."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["subagent_id"],
        "properties": {
            "subagent_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "cleanup_after": {"type": "boolean"},
        },
    },
    prepare=_refusals_in_words(_prep_integrate),
    run=_refusals_in_words(_run_integrate),
    retired_args=frozenset({"strategy"}),
)


TOOLS: tuple[Tool, ...] = (
    SPAWN_TOOL,
    MESSAGE_TOOL,
    WAIT_TOOL,
    CANCEL_TOOL,
    INTEGRATE_TOOL,
)
