// What an agent did, in words: "Change prices.py" and not
// edit_file {"path": "prices.py", ...}. A new tool of the harness goes in here
// (backend/tests/test_tool_words.py).

// The words before what the tool was used on, and the argument that names that.
const TOOLS: Record<string, [string, string?]> = {
  read_file: ["Read", "path"],
  edit_file: ["Change", "path"],
  write_file: ["Write", "path"],
  glob_files: ["Find files", "pattern"],
  grep_search: ["Search for", "pattern"],
  run_shell: ["Run", "command"],
  verify_workspace: ["Check the work with", "command"],
  git_status: ["See which files changed"],
  git_diff: ["See what changed", "path"],
  git_rollback: ["Go back to checkpoint", "checkpoint_id"],
  escalate_turn: ["Ask the deeper model", "reason"],
  spawn_subagent: ["Start a helper", "goal"],
  message_subagent: ["Write to helper", "subagent_id"],
  wait_subagents: ["Wait for the helpers"],
  cancel_subagent: ["Stop helper", "subagent_id"],
  integrate_subagent_diff: ["Merge the work of helper", "subagent_id"],
};

// The same for the operations of manifold_ops, whose arguments stand in `args`.
const OPERATIONS: Record<string, [string, string?]> = {
  list_instances: ["Look which machines run"],
  list_instance_types: ["Look up GPU machines and prices"],
  list_files: ["Look what is on the filesystem", "filesystem"],
  launch_gpu: ["Launch a GPU machine", "instance_type"],
  get_launch_status: ["Look how the launch goes"],
  cancel_launch: ["Cancel the launch", "launch_id"],
  terminate_instance: ["End the machine", "instance_id"],
  list_templates: ["Look up the job templates"],
  run_job: ["Start the job", "template"],
  get_job_status: ["Look how the job goes", "task_id"],
  get_job_logs: ["Read the log of the job", "task_id"],
  get_job_results: ["Look at the results of the job", "task_id"],
  cancel_job: ["Cancel the job", "task_id"],
  sync_outputs: ["Save the results of the machine", "instance_id"],
  spend_summary: ["Look up what was spent"],
  list_models: ["Look up the models"],
};

function fields(value: unknown): Record<string, unknown> {
  if (typeof value === "string") {
    try {
      return fields(JSON.parse(value));
    } catch {
      return {}; // a model can write anything there
    }
  }
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

export function toolInWords(name: string, given: unknown): { does: string; to: string } {
  let known = TOOLS[name];
  let args = fields(given);
  if (name === "manifold_ops") {
    known = OPERATIONS[String(args.op)];
    args = fields(args.args);
  }
  if (known) {
    const to = known[1] ? args[known[1]] : "";
    if (typeof to !== "string") return { does: known[0], to: "" };
    const inside = known[1] === "pattern" && typeof args.path === "string" && args.path;
    return { does: known[0], to: inside ? `${to} in ${inside}` : to };
  }
  // A tool of an MCP server the person added, or a name that a model made up.
  const [, server, tool] = name.match(/^mcp__(.+?)__(.+)$/) ?? [];
  return {
    does: server ? `Ask ${server} for ${tool}` : name,
    to: typeof given === "string" ? given : "",
  };
}
