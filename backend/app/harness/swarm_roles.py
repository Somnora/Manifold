"""Built-in swarm role profiles and tool allowlists (Phase 120).

Pure, side-effect-free definitions. Every role declares:
- `allowed_tools`: exact subset of harness tools this subagent may be offered.
  Read-only roles (explorer, reviewer, planner, researcher) NEVER receive
  mutating file/shell/git-rollback tools, enforced in ToolRegistry.for_session.
- `allow_mcp`: whether external MCP tools configured on the parent may be
  inherited by this role.
- `allow_manifold_ops`: whether guarded Manifold GPU/job tools are offered.
- `default_workspace_mode`: read_only | worktree | inherit | none.
- `mutating`: whether the role can write workspace files or run commands
  (used to refuse mismatched modes like `coder` with `workspace_mode="read_only"`).
- `prompt_appendix`: concise role instructions appended to the frozen system
  prompt at child creation (preserving KV prefix caching across turns).
"""

from __future__ import annotations

from dataclasses import dataclass

READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "read_file", "glob_files", "grep_search", "git_status", "git_diff",
})

CODING_TOOLS: frozenset[str] = frozenset({
    "read_file", "edit_file", "write_file", "glob_files", "grep_search",
    "run_shell", "verify_workspace", "git_status", "git_diff", "git_rollback",
})

VERIFIER_TOOLS: frozenset[str] = frozenset({
    "read_file", "glob_files", "grep_search", "git_status", "git_diff",
    "run_shell", "verify_workspace",
})

GPU_OPS_TOOLS: frozenset[str] = frozenset({
    "read_file", "manifold_ops",
})

SWARM_TOOL_NAMES: frozenset[str] = frozenset({
    "spawn_subagent",
    "message_subagent",
    "wait_subagents",
    "cancel_subagent",
    "integrate_subagent_diff",
})

VALID_WORKSPACE_MODES: tuple[str, ...] = ("read_only", "worktree", "inherit", "none")


@dataclass(frozen=True)
class SwarmRoleProfile:
    name: str
    description: str
    allowed_tools: frozenset[str]
    default_workspace_mode: str
    mutating: bool
    allow_mcp: bool = False
    allow_manifold_ops: bool = False
    prompt_appendix: str = ""


ROLE_PROFILES: dict[str, SwarmRoleProfile] = {
    "planner": SwarmRoleProfile(
        name="planner",
        description="Read-only architecture & implementation planner.",
        allowed_tools=READ_ONLY_TOOLS,
        default_workspace_mode="read_only",
        mutating=False,
        prompt_appendix=(
            "## Swarm role: planner\n"
            "You are a read-only planning subagent spawned by a coordinator. "
            "Inspect the codebase carefully and return a concise, concrete, "
            "file-referenced implementation plan with clear verification steps. "
            "Do not attempt to modify files."
        ),
    ),
    "explorer": SwarmRoleProfile(
        name="explorer",
        description="Read-only codebase researcher and file/symbol finder.",
        allowed_tools=READ_ONLY_TOOLS,
        default_workspace_mode="read_only",
        mutating=False,
        prompt_appendix=(
            "## Swarm role: explorer\n"
            "You are a read-only codebase exploration subagent. Locate exact "
            "files, symbols, call paths, and invariants relevant to the goal, "
            "and report strictly verified findings with file paths and line "
            "numbers. Never guess or fabricate symbols."
        ),
    ),
    "coder": SwarmRoleProfile(
        name="coder",
        description="Isolated coding subagent (runs in a git worktree by default).",
        allowed_tools=CODING_TOOLS,
        default_workspace_mode="worktree",
        mutating=True,
        prompt_appendix=(
            "## Swarm role: coder\n"
            "You are a coding subagent. Unless your goal says otherwise you "
            "work in a private copy of the coordinator's folder: it has their "
            "uncommitted changes, and yours reach them only when they merge. "
            "Files git ignores (.env, node_modules, virtual environments, build "
            "output) are not in the copy; do not take that for a broken project. "
            "Make focused, minimal, well-tested changes that satisfy the assigned "
            "goal, run relevant tests before finishing, and summarize the "
            "exact files changed and verification results for the coordinator."
        ),
    ),
    "reviewer": SwarmRoleProfile(
        name="reviewer",
        description="Read-only adversarial code reviewer.",
        allowed_tools=READ_ONLY_TOOLS,
        default_workspace_mode="read_only",
        mutating=False,
        prompt_appendix=(
            "## Swarm role: reviewer\n"
            "You are an independent read-only code reviewer. Inspect diffs "
            "and surrounding code for bugs, security holes, broken invariants, "
            "missing edge cases, and regressions. Report concrete findings "
            "with severity, file paths, and exact fixes."
        ),
    ),
    "verifier": SwarmRoleProfile(
        name="verifier",
        description="Test, lint, and build verification subagent.",
        allowed_tools=VERIFIER_TOOLS,
        default_workspace_mode="inherit",
        mutating=False,
        prompt_appendix=(
            "## Swarm role: verifier\n"
            "You are a verification subagent. Run tests, typechecks, linters, "
            "or builds as requested and report exact pass/fail counts, failing "
            "test names, and root causes truthfully. Never edit source files "
            "or invent a passing result."
        ),
    ),
    "researcher": SwarmRoleProfile(
        name="researcher",
        description="Read-only codebase + external MCP researcher.",
        allowed_tools=READ_ONLY_TOOLS,
        default_workspace_mode="read_only",
        mutating=False,
        allow_mcp=True,
        prompt_appendix=(
            "## Swarm role: researcher\n"
            "You are a read-only research subagent with access to workspace "
            "reading tools and configured external MCP tools. Gather accurate "
            "evidence and return a concise, cited summary to the coordinator."
        ),
    ),
    "gpu_ops": SwarmRoleProfile(
        name="gpu_ops",
        description="Manifold guarded GPU, job, cluster, and model ops subagent.",
        allowed_tools=GPU_OPS_TOOLS,
        default_workspace_mode="none",
        mutating=False,
        allow_manifold_ops=True,
        prompt_appendix=(
            "## Swarm role: gpu_ops\n"
            "You are a Manifold GPU operations subagent. Use `manifold_ops` "
            "exclusively (all actions pass Manifold's spend, policy, and "
            "rescue guards). Quote hourly rates honestly and report exact "
            "instance, job, or endpoint IDs back to the coordinator."
        ),
    ),
}

VALID_ROLES: tuple[str, ...] = tuple(ROLE_PROFILES.keys())


def get_role_profile(role: str) -> SwarmRoleProfile:
    key = str(role or "").strip().lower()
    profile = ROLE_PROFILES.get(key)
    if profile is None:
        raise ValueError(
            f"unknown swarm role {role!r}; valid roles: {', '.join(VALID_ROLES)}"
        )
    return profile


def resolve_workspace_mode(
    profile: SwarmRoleProfile,
    requested_mode: str | None,
    *,
    parent_workspace_kind: str,
    config_mode: str = "",
) -> str:
    """Resolve and validate the workspace mode for a subagent."""
    mode = (requested_mode or config_mode or profile.default_workspace_mode).strip()
    if mode not in VALID_WORKSPACE_MODES:
        raise ValueError(
            f"workspace_mode must be one of: {', '.join(VALID_WORKSPACE_MODES)}"
        )
    if parent_workspace_kind == "none":
        if requested_mode in ("worktree", "read_only", "inherit"):
            raise ValueError(
                f"workspace_mode={mode!r} requires a parent session with a "
                f"workspace (parent workspace_kind is 'none')"
            )
        return "none"
    if mode == "read_only" and profile.mutating:
        raise ValueError(
            f"role '{profile.name}' requires edit/shell tools and cannot run "
            f"with workspace_mode='read_only'; use 'worktree' or 'inherit'"
        )
    return mode
