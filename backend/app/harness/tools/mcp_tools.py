"""External MCP server tools as harness tools: `mcp__<server>__<tool>`
(Phase 119, DESIGN 10.2, 12 and 20.11).

Each tool's name, description and argument schema come from the server's
listing, frozen when the session was created (the McpToolSpec), so a
server that later changes its tools cannot change a live session's cached
prompt prefix. A call goes to the frozen tool by the server's own name for
it, never to another tool that took its sanitized name later. The
arguments are passed through: the server validates them.

Approval (owner decision 4): every call asks a human unless the admin
listed that tool under its server's `auto_approve`. The server's
readOnlyHint is shown on the card and never trusted.

What this module must never do:
- treat a server's hints as permission;
- claim an outcome it does not know: a call whose connection died or
  timed out mid-flight may have run, so its `ok` is None (unknown);
- say an interrupted call never reached the server once it was handed
  over (Prepared.dispatched records the hand-off, see
  ToolRegistry.interrupted_text).
"""

from __future__ import annotations

import asyncio

from app.harness.approvals import mcp_preview
from app.harness.mcp_client import unsendable_arguments
from app.harness.tools import (
    Prepared,
    Tool,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolProblem,
    approval_for,
    audit_tool,
)

# McpCallResult.error_kind values after which the tool may or may not have
# run on the server: the outcome is unknown, not failed. invalid_result is
# kept for rows stored before review round 21, when mcp_client still checked
# output schemas; it is no longer produced.
OUTCOME_UNKNOWN_KINDS = frozenset({"timeout", "connection_lost", "internal",
                                   "invalid_result"})


def _description(spec) -> str:
    text = spec.description.strip() or f"The {spec.name} tool."
    return f"[external tool from MCP server '{spec.server}'] {text}"


def mcp_tool(spec) -> Tool:
    """The harness tool for one frozen McpToolSpec."""

    async def prepare(call: ToolCall, ctx: ToolContext) -> Prepared:
        if spec.unresolved is not None:
            # Which of the server's tools this is could not be recovered
            # (runtime._session_mcp_specs): refused before anyone is asked,
            # with nothing sent, rather than calling a guess.
            raise ToolProblem(spec.unresolved)
        cls = approval_for(ctx, call.name, mcp_auto_approved=spec.auto_approved)
        if cls:
            # Nobody is asked to approve a call that could never be sent
            # (review round 5). An auto-approved call gets the same refusal
            # from the client, with nothing dispatched.
            problem = (unsendable_arguments(call.arguments)
                       if isinstance(call.arguments, dict) else None)
            if problem is not None:
                raise ToolProblem(f"the arguments hold {problem}, so the call was not "
                                  f"sent to {spec.server} and {spec.name} did not run")
        preview = (mcp_preview(server=spec.server, tool=spec.name,
                               arguments=call.arguments, hints=spec.hints)
                   if cls else None)
        return Prepared(call=call, approval_class=cls, preview=preview,
                        mcp_server=spec.server, dispatched=False)

    async def run(ctx: ToolContext, prepared: Prepared) -> ToolOutput:
        if ctx.mcp is None:
            raise ToolProblem(f"external MCP tools are not available right now, so "
                              f"{spec.server} was not called")

        def on_dispatch() -> None:
            # Read by the runtime after an interrupt, when no ToolOutput exists.
            prepared.dispatched = True

        approval = "approved" if prepared.approval_class else "auto_approve"
        try:
            # By the frozen tool's OWN name: the name auto_approve was
            # checked against, the card showed and the audit records is the
            # name that runs. The client refuses it when the server no
            # longer lists it. Mapping the sanitized name through the
            # server's listing at call time reached whichever tool held it
            # then: a namesake added later ran in its place, unasked
            # (review round 12, conf3).
            result = await ctx.mcp.call(
                spec.server, spec.name, prepared.call.arguments, on_dispatch=on_dispatch)
        except asyncio.CancelledError:
            audit_tool(ctx, "harness_mcp_call", tool=spec.namespaced, ok=None,
                       detail={"server": spec.server, "tool": spec.name,
                               "approval": approval, "interrupted": True})
            raise
        ok = None if result.error_kind in OUTCOME_UNKNOWN_KINDS else result.ok
        audit_tool(ctx, "harness_mcp_call", tool=spec.namespaced, ok=ok,
                   detail={"server": spec.server, "tool": spec.name,
                           "approval": approval})
        data = {"server": spec.server, "tool": spec.name,
                "dispatched": bool(prepared.dispatched),
                "error_kind": result.error_kind, "content": result.content_summary}
        return ToolOutput(text=result.text, ok=ok, data=data, spillable=True)

    return Tool(spec.namespaced, _description(spec), spec.input_schema, prepare, run,
                server_validates=True)
