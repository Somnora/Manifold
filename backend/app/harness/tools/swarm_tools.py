"""Coordinator tools for spawning and orchestrating parallel subagents (Phase 120).

Offered to a harness session when `swarm=True` (or via frozen `tools_json`).
Every tool delegates strictly to `ctx.swarm` (`SwarmOrchestrator`), which
enforces nesting depth, concurrency, inherited token/spend budgets, role tool
allowlists, worktree isolation, and audit logging.
"""

from __future__ import annotations

import json
from typing import Any

from app.harness.swarm_roles import VALID_ROLES, VALID_WORKSPACE_MODES
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    error_output,
    session_id,
)


def _require_swarm(ctx: ToolContext) -> Any:
    if ctx.swarm is None:
        raise ToolProblem("swarm orchestration is not enabled on this backend")
    return ctx.swarm


def _caller_role(ctx: ToolContext) -> str:
    return ctx.caller_role or ("admin" if ctx.session["workspace_kind"] == "local" else "operator")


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
    return ToolOutput(
        text=json.dumps(res, indent=2, sort_keys=True),
        ok=True,
        data=res,
        spillable=True,
    )


SPAWN_TOOL = Tool(
    name="spawn_subagent",
    description=(
        "Spawn an asynchronous specialized multi-turn subagent child session "
        "(roles: planner, explorer, coder, reviewer, verifier, researcher, "
        "gpu_ops). Coding subagents run in isolated git worktrees by default "
        "so parallel workers never overwrite each other."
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
    run=_run_spawn,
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
    return ToolOutput(
        text=json.dumps(res, indent=2, sort_keys=True),
        ok=True,
        data=res,
        spillable=True,
    )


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
    run=_run_message,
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
    return ToolOutput(
        text=json.dumps(res, indent=2, sort_keys=True),
        ok=True,
        data=res,
        spillable=True,
    )


WAIT_TOOL = Tool(
    name="wait_subagents",
    description=(
        "Wait for one or more spawned subagents to settle and return their "
        "structured summaries, diff stats, verification outcomes, and token usage."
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
    run=_run_wait,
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
    return ToolOutput(
        text=json.dumps(res, indent=2, sort_keys=True),
        ok=True,
        data=res,
        spillable=True,
    )


CANCEL_TOOL = Tool(
    name="cancel_subagent",
    description="Cancel a running subagent (and any nested children) and optionally remove its worktree.",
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
    run=_run_cancel,
)


# -- integrate_subagent_diff --------------------------------------------------

async def _prep_integrate(call: ToolCall, ctx: ToolContext) -> Prepared:
    return Prepared(call=call, mutating=True, parallel_safe=False)


async def _run_integrate(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    swarm = _require_swarm(ctx)
    args = prepared.call.arguments or {}
    res = await swarm.integrate_subagent_diff(
        args["subagent_id"],
        parent_session_id=session_id(ctx),
        strategy=args.get("strategy", "apply_check"),
        cleanup_after=bool(args.get("cleanup_after", False)),
        principal=ctx.session.get("created_by"),
        role_level=_caller_role(ctx),
    )
    if not res.get("applied"):
        return error_output(
            res.get("detail") or "could not integrate subagent diff",
            **res,
        )
    return ToolOutput(
        text=json.dumps(res, indent=2, sort_keys=True),
        ok=True,
        data=res,
        spillable=True,
    )


INTEGRATE_TOOL = Tool(
    name="integrate_subagent_diff",
    description=(
        "Preview-check and cleanly apply a completed worktree subagent's diff "
        "into the parent workspace (checkpoints parent first; refuses cleanly "
        "without modifying files on merge conflict)."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["subagent_id"],
        "properties": {
            "subagent_id": {"type": "string", "minLength": 1, "maxLength": 128},
            "strategy": {"type": "string", "enum": ["apply_check", "cherry_pick"]},
            "cleanup_after": {"type": "boolean"},
        },
    },
    prepare=_prep_integrate,
    run=_run_integrate,
)


TOOLS: tuple[Tool, ...] = (
    SPAWN_TOOL,
    MESSAGE_TOOL,
    WAIT_TOOL,
    CANCEL_TOOL,
    INTEGRATE_TOOL,
)
