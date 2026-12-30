import type { HarnessCheckpoint, RollbackAnswer } from "@/lib/api";

// The saved states of a session's folder, and what going back to one did, in words.
// `manifold-agent` says the same after /undo (describe_rollback in agent_cli.py).

export function savedWhen(cp: HarnessCheckpoint): string {
  if (cp.kind === "pre_rollback") return "Before going back";
  if (cp.kind === "pre_integrate") return "Before a helper's work was merged";
  return `Before step ${cp.step_index}`;
}

function names(files: { path: string }[] | string[], most = 6): string {
  const all = files.map((f) => (typeof f === "string" ? f : f.path));
  const more = all.length > most ? ` and ${all.length - most} more` : "";
  return all.slice(0, most).join(", ") + more;
}

export function whatWentBack(answer: RollbackAnswer): { whole: boolean; text: string } {
  const whole = answer.ok && !answer.incomplete;
  const said = [
    whole
      ? answer.performed
        ? `The files are as they were at ${answer.checkpoint_id}.`
        : `Nothing to put back: the files are as they were at ${answer.checkpoint_id}.`
      : answer.performed
        ? `Only a part went back to ${answer.checkpoint_id}.`
        : `No file was changed: going back to ${answer.checkpoint_id} did not work.`,
  ];
  for (const [label, files] of [
    ["Put back", answer.restored_files],
    ["Removed", answer.removed_files],
    ["Not known whether changed", answer.uncertain_files],
    ["Left alone, ignored by git", answer.kept_ignored],
    ["Left alone, a git repository of its own", answer.skipped_nested],
  ] as const) {
    if (files?.length) said.push(`${label}: ${names(files)}.`);
  }
  for (const { path, error } of (answer.errors ?? []).slice(0, 6)) {
    said.push(`Failed: ${path ? `${path}: ` : ""}${error}`);
  }
  if (answer.performed && answer.safety_checkpoint_id) {
    said.push(`To take this back, go back to ${answer.safety_checkpoint_id}.`);
  }
  return { whole, text: said.join("\n") };
}
