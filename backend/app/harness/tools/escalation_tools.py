"""Explicit `escalate_turn` tool for hybrid local <-> cloud-GPU sessions (Phase 121).

Offered to a harness session ONLY when a hybrid `model_tier_policy` is
configured (leaving `tools_json` byte-identical for standard sessions).
"""

from __future__ import annotations

import json

from app.harness.escalation import (
    ESCALATION_TOOL_NAME,
    TierPolicyError,
    request_manual_escalation,
)
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    audit_tool,
    session_id,
)


async def _prep_escalate(call: ToolCall, ctx: ToolContext) -> Prepared:
    if ctx.store is None:
        return Prepared(call=call, error="hybrid tier escalation requires a session store")
    sid = session_id(ctx)
    policy = ctx.store.db.get_harness_tier_policy(sid)
    if policy is None:
        return Prepared(
            call=call,
            error="no hybrid tier policy is configured for this session",
        )
    if policy["escalations_used"] >= policy["max_escalations"]:
        return Prepared(
            call=call,
            error=(
                f"escalation budget exhausted ({policy['escalations_used']}/"
                f"{policy['max_escalations']} deep turns already used)"
            ),
        )
    args = call.arguments or {}
    reason = str(args.get("reason") or "").strip()
    if not reason:
        return Prepared(call=call, error="reason must be a non-empty string")
    if ctx.deep_model_problem is not None:
        problem = await ctx.deep_model_problem(policy["deep_model"])
        if problem is not None:
            return Prepared(call=call, error=(
                f"{policy['deep_model']} cannot take a turn now: {problem.message} "
                f"Nothing was escalated. Go on with your own work."))
    approval_class = None
    preview = None
    if policy["require_approval"]:
        approval_class = "gpu_spend"
        preview = {
            "action": ESCALATION_TOOL_NAME,
            "fast_model": policy["fast_model"],
            "deep_model": policy["deep_model"],
            "reason": reason[:300],
            "escalations_used": policy["escalations_used"],
            "max_escalations": policy["max_escalations"],
        }
    return Prepared(
        call=call,
        approval_class=approval_class,
        preview=preview,
        mutating=False,
        parallel_safe=False,
    )


async def _run_escalate(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
    if ctx.store is None:
        raise ToolProblem("hybrid tier escalation requires a session store")
    sid = session_id(ctx)
    reason = str((prepared.call.arguments or {}).get("reason") or "").strip()
    try:
        updated = request_manual_escalation(ctx.store.db, sid, reason)
    except TierPolicyError as exc:
        raise ToolProblem(str(exc)) from exc
    remaining = max(0, updated["max_escalations"] - updated["escalations_used"])
    audit_tool(
        ctx,
        "harness_tier_escalate",
        tool=ESCALATION_TOOL_NAME,
        ok=True,
        detail={
            "trigger": "manual",
            "fast_model": updated["fast_model"],
            "deep_model": updated["deep_model"],
            "reason": reason[:200],
            "escalations_used": updated["escalations_used"],
            "max_escalations": updated["max_escalations"],
        },
        local_safe={
            "trigger": "manual",
            "escalations_used": updated["escalations_used"],
            "max_escalations": updated["max_escalations"],
        },
    )
    data = {
        "armed": True,
        "fast_model": updated["fast_model"],
        "deep_model": updated["deep_model"],
        "reason": reason,
        "escalations_used": updated["escalations_used"],
        "max_escalations": updated["max_escalations"],
        "escalations_remaining": remaining,
    }
    return ToolOutput(
        text=(
            f"Escalation armed: the next turn will run on {updated['deep_model']} "
            f"(budget: {updated['escalations_used']}/{updated['max_escalations']} used; "
            f"{remaining} remaining). Following turns automatically return to "
            f"{updated['fast_model']}.\n"
            + json.dumps(data, sort_keys=True)
        ),
        ok=True,
        data=data,
        spillable=False,
    )


TOOL = Tool(
    name=ESCALATION_TOOL_NAME,
    description=(
        "Escalate the NEXT model turn to the session's configured deep model "
        "(e.g. a larger cloud-GPU model) when stuck on a hard problem or after "
        "failed verification. The turn after automatically returns to the fast "
        "local model. Subject to the session's escalation budget."
    ),
    parameters={
        "type": "object",
        "additionalProperties": False,
        "required": ["reason"],
        "properties": {
            "reason": {
                "type": "string",
                "minLength": 1,
                "maxLength": 500,
                "description": "Concise explanation of why the next turn needs the deep model.",
            },
        },
    },
    prepare=_prep_escalate,
    run=_run_escalate,
    spillable=False,
)
