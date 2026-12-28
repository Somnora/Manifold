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
import { formatMoney } from "./format";

export type ApprovalCardView = {
  tool: string | null;
  command: string | null;
  path: string | null;
  diff: string | null;
  // Every other field the card carries, in the card's own order.
  details: { label: string; value: string }[];
  // The card's own deadline (harness cards). null = use the list's timeout.
  expiresAt: string | null;
  // The backend marked this card as one that may be approved "for this
  // session" (args.session_allow, Phase 126). The backend decides which
  // commands qualify; a surface only shows the button when this is true.
  sessionAllow: boolean;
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
    typeof value === "string" ? value : JSON.stringify(value) ?? String(value);
  const flat = raw.replace(/\s+/g, " ").trim();
  return flat.length <= DETAIL_CHARS
    ? flat
    : `${flat.slice(0, DETAIL_CHARS - 3)}...`;
}

export function describeApproval(card: Approval): ApprovalCardView {
  const args = isRecord(card.args) ? card.args : {};
  const preview = isRecord(args.preview) ? args.preview : null;
  const body = preview ?? args;
  const command = text(body.command);
  const path = text(body.path);
  const diff = text(body.diff);
  const skip = new Set(["command", "path", "diff", "hourly_rate_usd"]);
  if (!preview) {
    // An Autopilot card's args are the action's arguments and nothing else;
    // these keys are the harness card's own bookkeeping.
    ["tool", "call_id", "expires_at"].forEach((k) => skip.add(k));
  }
  const details: { label: string; value: string }[] = [];
  for (const [label, value] of Object.entries(body)) {
    if (skip.has(label) || value === null || value === undefined) continue;
    details.push({ label, value: shown(value) });
  }
  if (body.instance_type) {
    // A machine will be rented: say what it costs, or that nobody can tell.
    const rate = body.hourly_rate_usd;
    details.push({
      label: "price",
      value: typeof rate === "number"
        ? `${formatMoney(rate)} per hour`
        : "not known: the cloud's price list could not be read",
    });
  }
  if (preview && args.preview_notes) {
    details.push({ label: "preview_notes", value: shown(args.preview_notes) });
  }
  return {
    tool: text(args.tool),
    command,
    path,
    diff,
    details,
    expiresAt: preview ? text(args.expires_at) : null,
    sessionAllow: preview !== null && args.session_allow === true,
  };
}

// The brains a harness session can run on. A CLI brain cannot serve the
// harness, and a paid frontier API is reached only through an alias that
// allows it, so offering either as a one-click choice offers a refusal.
export function harnessModelChoices<
  B extends { kind: string; ready: boolean },
>(brains: B[]): B[] {
  return brains.filter((b) => servesRequests(b) && b.ready);
}

// The name under which /v1 and a session know a brain.
export function requestName(b: { kind: string; ref: string; model: string }): string {
  return b.kind === "local" ? b.ref : b.model;
}

// Can it be asked through /v1, as sessions, shells and other agents do? A
// signed-in program (codex, claude) cannot, and a paid API only through an
// alias that allows it. Both can drive Autopilot.
export function servesRequests(b: { kind: string }): boolean {
  return b.kind === "instance" || b.kind === "local";
}
