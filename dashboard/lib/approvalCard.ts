// What an approval card says will happen, read from where the backend puts it.
//
// A harness card (run_id "harness:<session>") keeps what will run under
// args.preview: a command and where it runs, a path and its diff, a GPU and
// its price, an MCP tool and its arguments (the *_preview functions in
// backend/app/harness/approvals.py). It also carries its own deadline,
// args.expires_at. An Autopilot card keeps its arguments in args itself and
// expires on Autopilot's clock.
//
// Both approval surfaces read cards through this one function. They used to
// look for args.command and args.path, found neither on a harness card, and
// showed only the approval class: "Approve" with nothing to approve.
import type { Approval } from "./api";
import { cloudName, formatDuration, formatMoney } from "./format";
import { jobTitle } from "./jobGoals";
import { toolInWords } from "./toolWords";

export type ApprovalCardView = {
  // Who asks, and the page where one sees what they were doing.
  who: string;
  href: string | null;
  // What they want to do, in words: "Change" and "calc.py".
  does: string;
  to: string;
  command: string | null;
  diff: string | null;
  // What the backend says about it in a sentence: where it runs, how far it goes.
  note: string | null;
  // Every other field the card carries, in the card's own order.
  details: { label: string; value: string }[];
  // The card's own deadline (harness cards). null = use the list's timeout.
  expiresAt: string | null;
  // The backend marked this card as one that may be approved "for this
  // session" (args.session_allow, Phase 126). The backend decides which
  // commands qualify; a surface only shows the button when this is true.
  sessionAllow: boolean;
};

const WHERE: Record<string, string> = {
  host: "on this computer",
  docker: "in a container on this computer",
  remote: "on the GPU machine",
};

// The fields of a card in words (backend/tests/test_approval_words.py). One that
// is not in here is shown under its own name.
const LABELS: Record<string, string> = {
  cwd: "In the folder",
  sandbox: "Where it runs",
  risk: "How far it goes",
  network: "Network",
  files_changed_by_session: "Files this session changed",
  files_changed_by_session_not_listed: "More such files, not listed",
  replacements: "Places that change",
  checkpoint: "Can be undone",
  op: "Operation",
  instance_type: "Machine",
  region: "Region",
  provider: "Cloud",
  filesystem: "Filesystem",
  instance_id: "On the machine",
  template: "Job",
  parameters: "Settings of the job",
  brings: "Brings from the session's folder",
  copy_results: "Copies its results to this computer",
  auto_manage: "Gets a machine of its own",
  machine: "Its machine",
  name: "Name of the machine",
  stops_jobs: "Jobs that run there and would be stopped",
  force: "Ends it without saving its files",
  lose_home_files: "Gives up the files in its home folder",
  save_here: "Saves its files to this computer first",
  server: "MCP server",
  tool: "Tool",
  arguments: "What it sends",
  server_hints: "What the server says about this tool, not checked",
  checkpoint_id: "Checkpoint",
  step_index: "From step",
  git_ref: "Git ref",
  helper: "Helper",
  subagent_id: "Session of the helper",
  files: "Files",
  action: "Tool",
  fast_model: "Model now",
  deep_model: "Deeper model",
  reason: "Why",
  escalations_used: "Times asked so far",
  max_escalations: "Times allowed",
  alias: "Name for the model",
  model_id: "Model",
  max_active_seconds: "Longest time awake",
  idle_timeout_seconds: "Ends when unused for",
  max_lifetime_seconds: "Ends in any case after",
  requested_by: "Asked by",
  preview_notes: "Not shown exactly as it is",
};

// What "Allow for session" does, in the words both surfaces show beside the
// button. Printed on the card, not in a tooltip: the second sentence is the
// thing a person has to know before they choose it.
export const SESSION_ALLOW_HINT =
  "Allow for session also stops asking for this exact command in this " +
  "folder until you revoke it. It then runs whatever the files say at that " +
  "moment, including files the agent changed.";

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const text = (v: unknown): string | null =>
  typeof v === "string" && v.trim() !== "" ? v : null;

const DETAIL_CHARS = 300;

function shown(value: unknown): string {
  const raw =
    typeof value === "string"
      ? value
      : typeof value === "boolean"
        ? value ? "yes" : "no"
        : JSON.stringify(value) ?? String(value);
  const flat = raw.replace(/\s+/g, " ").trim();
  return flat.length <= DETAIL_CHARS
    ? flat
    : `${flat.slice(0, DETAIL_CHARS - 3)}...`;
}

function inWords(field: string, value: unknown): string {
  if (field === "provider" && typeof value === "string") return cloudName(value);
  if (field === "checkpoint" && typeof value === "string") {
    return value === "available"
      ? "yes, there is a checkpoint"
      : value.replace(/^unavailable/, "no");
  }
  if (field.endsWith("_seconds") && typeof value === "number") return formatDuration(value);
  if (field === "brings" && Array.isArray(value)) return value.join(", ");
  if (field === "stops_jobs" && Array.isArray(value)) return value.map((t) => jobTitle(String(t))).join(", ");
  if (field === "files_changed_by_session" && Array.isArray(value)) {
    // A name with a comma in it keeps its quotes, so that it is not two.
    return value.map((n) => (String(n).includes(",") ? JSON.stringify(n) : n)).join(", ");
  }
  return shown(value);
}

export function describeApproval(card: Approval): ApprovalCardView {
  const args = isRecord(card.args) ? card.args : {};
  const preview = isRecord(args.preview) ? args.preview : null;
  const body = preview ?? args;
  const tool = text(args.tool);
  const command = text(body.command);
  const note = text(body.note);
  const [owner, id] = card.run_id.split(/:(.*)/);
  const agent = owner === "harness";

  let { does, to } = agent
    ? toolInWords(tool ?? card.action, { ...body, args: body })
    : toolInWords("manifold_ops", { op: card.action, args: body });
  if (command) {
    does = `Run a command ${WHERE[String(body.sandbox)] ?? ""}`.trim();
    to = "";
  } else if (typeof body.server === "string" && typeof body.tool === "string") {
    does = `Use a tool of the MCP server ${body.server}:`;
    to = body.tool;
  }

  const skip = new Set(["command", "diff", "note", "hourly_rate_usd"]);
  // What the first line says already.
  for (const field of ["path", "template", "instance_type", "server", "tool"]) {
    if (to !== "" && (body[field] === to || field === "server")) skip.add(field);
  }
  if (tool === "manifold_ops") skip.add("op");
  // The sentence says where a command runs and how far it goes.
  if (command && note) ["sandbox", "risk", "network"].forEach((k) => skip.add(k));
  if (!preview) {
    // An Autopilot card's args are the action's arguments and nothing else;
    // these keys are the harness card's own bookkeeping.
    ["tool", "call_id", "expires_at"].forEach((k) => skip.add(k));
  }
  const details: { label: string; value: string }[] = [];
  for (const [field, value] of Object.entries(body)) {
    if (skip.has(field) || value === null || value === undefined) continue;
    details.push({ label: LABELS[field] ?? field, value: inWords(field, value) });
  }
  if (body.instance_type || body.hourly_rate_usd !== undefined) {
    // A machine will be rented: say what it costs, or that nobody can tell.
    const rate = body.hourly_rate_usd;
    details.push({
      label: "Price",
      value: typeof rate === "number"
        ? `${formatMoney(rate)} per hour`
        : "not known: the cloud's price list could not be read",
    });
  }
  if (preview && args.preview_notes) {
    details.push({ label: LABELS.preview_notes, value: shown(args.preview_notes) });
  }
  return {
    who: agent
      ? "An agent"
      : owner === "autowake"
        ? `A request to the model name ${id}`
        : "Autopilot",
    href: agent
      ? `/workbench/?session=${encodeURIComponent(id)}`
      : owner === "autowake"
        ? null
        : "/autopilot/",
    does,
    to,
    command,
    diff: text(body.diff),
    note,
    details,
    expiresAt: preview ? text(args.expires_at) : null,
    sessionAllow: preview !== null && args.session_allow === true,
  };
}

// The brains a harness session can run on. A CLI brain cannot serve the
// harness, and a paid frontier API is reached only through an alias that
// allows it, so offering either as a one-click choice offers a refusal. The
// same for a model that gives embeddings only.
export function harnessModelChoices<
  B extends { kind: string; ready: boolean; gives_embeddings?: true | null },
>(brains: B[]): B[] {
  return brains.filter((b) => servesRequests(b) && b.ready && !b.gives_embeddings);
}

// The name under which /v1 and a session know a brain.
export function requestName(b: { kind: string; ref: string; model: string }): string {
  return b.kind === "local" || b.kind === "server" ? b.ref : b.model;
}

// Can it be asked through /v1, as sessions, shells and other agents do? A
// signed-in program (codex, claude) cannot, and a paid API only through an
// alias that allows it. Both can drive Autopilot.
export function servesRequests(b: { kind: string }): boolean {
  return b.kind === "instance" || b.kind === "local" || b.kind === "server";
}
