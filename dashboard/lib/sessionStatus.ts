// Why a harness session stopped, and what a person can do about it.
//
// The backend records a reason (status_reason) and, for the ones that need
// explaining, a sentence (last_error). The Workbench used to show only the
// status, so a run that stopped on a limit read "paused" and nothing else.
// The reasons are listed in docs/agent-harness.md, "Statuses".
import type { HarnessSessionView } from "./api";

// A session's status in words, also a helper's and a comparison's.
const STATUS_WORDS: Record<string, string> = {
  idle: "not started",
  pending: "not started",
  running: "working",
  waiting_approval: "waits for you",
  completed: "done",
  skipped_budget: "not run: the budget was used up",
};

export function statusWords(status: string): string {
  return STATUS_WORDS[status] ?? status.replaceAll("_", " ");
}

export type SessionStop = {
  tone: "amber" | "red";
  title: string;
  // What happened, when there is more to say than the title.
  detail: string | null;
  // The way on.
  next: string;
};

const PAUSED: Record<string, Omit<SessionStop, "tone">> = {
  interrupted_by_user: {
    title: "Interrupted",
    detail: null,
    next: "Resume continues from here, or send a message.",
  },
  interrupted_by_restart: {
    title: "Interrupted: the backend stopped while this was running",
    detail: null,
    next: "Resume continues from here, or send a message.",
  },
  step_limit_reached: {
    title: "Paused: it reached the most model calls one run may make",
    detail: null,
    next: "Resume gives it another run.",
  },
  repeated_failure: {
    title: "Paused: it kept repeating a call that fails",
    detail: null,
    next: "Send a message saying what to try instead, or Resume to let it try again.",
  },
  tool_call_not_run: {
    title: "Paused: it kept writing tool calls that cannot be run",
    detail: null,
    next: "Resume lets it try again. If this happens often, Change model, to one that is better at calling tools.",
  },
  no_answer: {
    title: "Paused: it stopped without an answer",
    detail: null,
    next: "Send a message to go on.",
  },
  token_budget_reached: {
    title: "Paused: its token limit is used up",
    detail: null,
    next: "Raise the limit or empty it, under Limits beside the conversation. Then Resume.",
  },
  spend_limit_reached: {
    title: "Paused: its GPU spend limit is reached",
    detail: null,
    next: "Raise the limit or empty it, under Limits beside the conversation. Then Resume.",
  },
  context_exhausted: {
    title: "Paused: the conversation no longer fits the model's context",
    detail: null,
    next: "Change model, to one that reads more, or fork from an earlier step.",
  },
  access_revoked: {
    title: "Paused: this session may no longer use something it needs",
    detail: null,
    next:
      "An admin has to restore that access before it can go on, or fork the " +
      "session when the key that created it was revoked.",
  },
};

// Reasons whose sentence is in last_error. Before Phase 479 a later run did not
// clear it, so under any other reason it may describe an older stop.
const EXPLAINED = new Set([
  "repeated_failure",
  "tool_call_not_run",
  "no_answer",
  "access_revoked",
]);
// A backend older than Phase 134 did not write a sentence for these two, so
// what is there may be about an older stop. The newer one names the limit.
const LIMIT_SENTENCE = /^The (token budget|spend limit) of .* is used up /;
// The same for this one before Phase 343.
const WINDOW_SENTENCE = /^The model (reads at most|server refused the request as too long)/;

export function describeStop(
  session: Pick<HarnessSessionView, "status" | "status_reason" | "last_error" | "running">,
): SessionStop | null {
  if (session.running) return null;
  const reason = session.status_reason ?? "";
  if (session.status === "failed") {
    return {
      tone: "red",
      title: "Failed",
      detail: session.last_error || reason || null,
      next: "Resume tries again. If its model is gone, Change model.",
    };
  }
  if (session.status !== "paused") return null;
  const known = PAUSED[reason];
  if (!known) {
    return {
      tone: "amber",
      title: reason ? `Paused: ${reason}` : "Paused",
      detail: null,
      next: "Resume continues from here, or send a message.",
    };
  }
  const sentence = session.last_error ?? null;
  const isAboutThis =
    EXPLAINED.has(reason) ||
    ((reason === "token_budget_reached" || reason === "spend_limit_reached") &&
      LIMIT_SENTENCE.test(sentence ?? "")) ||
    (reason === "context_exhausted" && WINDOW_SENTENCE.test(sentence ?? ""));
  return { ...known, tone: "amber", detail: isAboutThis ? sentence : null };
}
