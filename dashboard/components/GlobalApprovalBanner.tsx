"use client";

import Link from "next/link";
import {
  createContext,
  useCallback,
  useContext,
  useState,
  type ReactNode,
} from "react";
import { api, ApiError, type Approval } from "@/lib/api";
import {
  describeApproval,
  SESSION_ALLOW_HINT,
  type ApprovalCardView,
} from "@/lib/approvalCard";
import { useGpuWords, useWhere } from "@/lib/gpuWords";
import { usePolling } from "@/lib/usePolling";
import { ModalPortal } from "@/components/ModalPortal";
import { PollErrorBanner } from "@/components/PollErrorBanner";

type ApprovalsState = {
  pending: Approval[];
  // How many are waiting. null when that is not known: before the first
  // answer, and when a poll failed after an empty one. The list was empty
  // then, which says nothing about now.
  waiting: number | null;
  // Autopilot's auto-deny clock. null until the backend has said it.
  timeoutSeconds: number | null;
  error: string;
  stale: boolean;
  lastSuccess: Date | null;
  busyId: string | null;
  decideError: string;
  open: boolean;
  setOpen: (v: boolean) => void;
  refresh: () => void;
  decide: (
    id: string,
    approve: boolean,
    allowForSession?: boolean,
  ) => Promise<void>;
};

const ApprovalsContext = createContext<ApprovalsState | null>(null);

export function useApprovals(): ApprovalsState {
  const ctx = useContext(ApprovalsContext);
  if (!ctx) {
    throw new Error("useApprovals must be used inside ApprovalsProvider");
  }
  return ctx;
}

// Single shared polling source for pending approvals (mounted once in
// app/layout.tsx) so BOTH the header chip and Workbench inline session
// approvals stay live without adding an extra polling connection.
export function ApprovalsProvider({ children }: { children: ReactNode }) {
  const { data, error, stale, lastSuccess, refresh } = usePolling(
    () => api.pendingApprovals(),
    2500,
  );
  const [open, setOpen] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [decideError, setDecideError] = useState("");

  const pending = data?.approvals ?? [];
  const waiting =
    pending.length > 0 || (data !== null && !error) ? pending.length : null;
  const timeoutSeconds = data?.timeout_seconds ?? null;

  const decide = useCallback(
    async (id: string, approve: boolean, allowForSession = false) => {
      setDecideError("");
      setBusyId(id);
      try {
        await api.decideGlobalApproval(id, approve, allowForSession);
      } catch (e) {
        if (e instanceof ApiError && (e.status === 409 || e.status === 404)) {
          /* already decided, expired or gone; refresh below clears it */
        } else if (e instanceof ApiError && e.status >= 400 && e.status < 500) {
          // Refused before it was decided (the caller's role, or a card
          // that cannot be allowed for the session). The card stays
          // pending, and the backend's sentence says why.
          setDecideError(`${e.message} (the action is STILL PENDING)`);
        } else {
          setDecideError(
            `${approve ? "Approve" : "Deny"} did not reach the backend (${
              e instanceof Error ? e.message : String(e)
            }). The action is STILL PENDING: retry before auto-deny.`,
          );
        }
      } finally {
        setBusyId(null);
        refresh();
      }
    },
    [refresh],
  );

  return (
    <ApprovalsContext.Provider
      value={{
        pending,
        waiting,
        timeoutSeconds,
        error,
        stale,
        lastSuccess,
        busyId,
        decideError,
        open,
        setOpen,
        refresh,
        decide,
      }}
    >
      {children}
    </ApprovalsContext.Provider>
  );
}

// Global Pending-Approvals chip + portal-mounted drawer (Phase 124).
// Mounted in app/layout.tsx so GPU launches, shell commands, file writes,
// MCP writes, and hybrid escalations are visible and decidable from ANY page
// instead of silently auto-denying when the user is away from /autopilot.
export function GlobalApprovalBanner() {
  const { pending, waiting, error, lastSuccess, open, setOpen, refresh } =
    useApprovals();
  const hasPending = pending.length > 0;

  let title = "Pending approvals across Agent Workbench and Autopilot";
  if (error) {
    title = lastSuccess
      ? `Not live: at ${lastSuccess.toLocaleTimeString()}, the last answer, ${pending.length} were waiting`
      : "Pending approvals could not be loaded";
  } else if (hasPending) {
    title = `${pending.length} pending approval${pending.length === 1 ? "" : "s"} waiting for your decision`;
  }

  let chip =
    "border-zinc-200 bg-white text-zinc-500 hover:border-zinc-300 hover:text-zinc-800";
  let dot = waiting === 0 ? "bg-emerald-500" : "bg-zinc-400";
  if (hasPending) {
    chip = "border-amber-300 bg-amber-100 text-amber-900 hover:bg-amber-200";
    dot = "animate-pulse bg-amber-500";
  } else if (error) {
    chip = "border-red-200 bg-red-50 text-red-700 hover:bg-red-100";
    dot = "bg-red-400";
  }

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        data-testid="global-approvals-chip"
        title={title}
        className={`flex h-8 items-center gap-1.5 rounded border px-2.5 text-xs font-medium transition-colors ${chip}`}
      >
        <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
        Approvals
        <span className="font-mono text-[11px]">{waiting ?? "—"}</span>
      </button>

      {open && (
        <ModalPortal
          onClose={() => setOpen(false)}
          labelledBy="global-approvals-title"
        >
          <div
            className="fixed inset-0 bg-zinc-950/60 backdrop-blur-[1px]"
            onClick={() => setOpen(false)}
          />
          <div className="relative z-10 flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-xl border border-zinc-200 bg-white shadow-2xl">
            <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-50 px-5 py-3.5">
              <div>
                <h2
                  id="global-approvals-title"
                  className="text-sm font-semibold text-zinc-900"
                >
                  Waiting for your approval ({waiting ?? "—"})
                </h2>
                <p className="text-xs text-zinc-500">
                  What nobody answers in time counts as denied.
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={refresh}
                  className="rounded border border-zinc-200 bg-white px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-100"
                >
                  Refresh
                </button>
                <button
                  type="button"
                  onClick={() => setOpen(false)}
                  className="rounded border border-zinc-200 bg-white px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-100"
                >
                  Close
                </button>
              </div>
            </div>

            <div className="space-y-3 overflow-y-auto p-5">
              <ApprovalList />

              {waiting === 0 && (
                <div className="rounded-lg border border-dashed border-zinc-200 bg-zinc-50 px-4 py-8 text-center">
                  <p className="text-sm font-medium text-zinc-700">
                    Nothing is waiting for you
                  </p>
                  <p className="mt-1 text-xs text-zinc-500">
                    When an agent or Autopilot needs your yes for something, it
                    appears here.
                  </p>
                </div>
              )}
            </div>
          </div>
        </ModalPortal>
      )}
    </>
  );
}

// What both lists show, the header's and the Autopilot page's: the error when
// the backend did not answer, a decision it refused, and the pending cards.
export function ApprovalList() {
  const { pending, error, stale, lastSuccess, decideError } = useApprovals();
  return (
    <>
      <PollErrorBanner
        error={error}
        stale={stale}
        lastSuccess={lastSuccess}
        what="list of pending approvals"
      />
      {stale && pending.length === 0 && (
        <p className="text-xs text-zinc-600">Nothing was waiting then.</p>
      )}
      {decideError && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs font-medium text-red-800">
          {decideError}
        </p>
      )}
      {pending.map((card) => (
        <ApprovalCard key={card.id} card={card} />
      ))}
    </>
  );
}

// One card with its buttons below it. In the Workbench (inItsSession) it stands
// between the conversation and the message field, so a long one scrolls in itself
// and the buttons stay in view.
export function ApprovalCard({
  card,
  inItsSession = false,
}: {
  card: Approval;
  inItsSession?: boolean;
}) {
  const { timeoutSeconds, stale, lastSuccess, busyId, decide } = useApprovals();
  const view = describeApproval(card);
  const busy = busyId === card.id;

  return (
    <div className="space-y-2.5 rounded-lg border border-amber-300 bg-amber-50/70 p-3.5">
      <div className={inItsSession ? "max-h-[38vh] overflow-y-auto" : ""}>
        <ApprovalWords card={card} view={view} inItsSession={inItsSession} />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={busy || stale}
          onClick={() => decide(card.id, true)}
          className="rounded bg-emerald-600 px-3 py-1 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
        >
          {busy ? "..." : "Approve"}
        </button>
        {view.sessionAllow && (
          <button
            type="button"
            disabled={busy || stale}
            data-testid="approval-allow-session"
            onClick={() => decide(card.id, true, true)}
            className="rounded border border-emerald-400 bg-white px-3 py-1 text-xs font-medium text-emerald-800 hover:bg-emerald-50 disabled:opacity-50"
          >
            Allow for session
          </button>
        )}
        <button
          type="button"
          disabled={busy || stale}
          onClick={() => decide(card.id, false)}
          className="rounded border border-red-300 bg-white px-3 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50"
        >
          Deny
        </button>
        {stale && inItsSession ? (
          <p className="text-xs text-red-800">
            Manifold does not answer, so nothing can be decided now.
          </p>
        ) : (
          <ApprovalCountdown
            createdAt={card.created_at}
            timeout={timeoutSeconds}
            expiresAt={view.expiresAt}
            nowMs={lastSuccess ? lastSuccess.getTime() : null}
          />
        )}
      </div>
    </div>
  );
}

// What a card asks for, in words (Phase 484): who wants to do what, the whole
// command or change, and what else there is to know. Here and in the Workbench,
// where the open session is not named once more.
function ApprovalWords({
  card,
  view,
  inItsSession = false,
}: {
  card: Approval;
  view: ApprovalCardView;
  inItsSession?: boolean;
}) {
  // Only a field that is a machine type as a whole: a path or a command is shown
  // as it will be used.
  const gpu = useGpuWords();
  const where = useWhere();
  const { setOpen } = useApprovals();
  return (
    <div data-testid="approval-words" className="space-y-1.5 text-xs text-zinc-700">
      <p className="text-sm font-medium text-zinc-900">
        {view.does}
        {view.to && <span className="break-all font-mono text-[13px]"> {gpu(view.to)}</span>}
      </p>
      {inItsSession ? (
        <p className="font-medium text-amber-900">This waits for your approval.</p>
      ) : (
        <p>
          {view.who} asks.{" "}
          {card.run_goal &&
            (view.href ? (
              <Link
                href={view.href}
                onClick={() => setOpen(false)}
                className="text-teal-700 underline"
              >
                {card.run_goal}
              </Link>
            ) : (
              card.run_goal
            ))}
        </p>
      )}
      {view.command && (
        <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded border border-zinc-200 bg-zinc-950 px-2.5 py-1.5 font-mono text-zinc-800">
          $ {view.command}
        </pre>
      )}
      {view.diff && (
        <pre className="max-h-48 overflow-auto rounded border border-zinc-200 bg-zinc-950 px-2.5 py-1.5 font-mono text-[11px] text-zinc-800">
          {view.diff}
        </pre>
      )}
      {view.note && <p className="break-words">{view.note}</p>}
      {view.details.length > 0 && (
        <dl className="space-y-0.5 text-zinc-600">
          {view.details.map((d) => (
            <div key={d.label} className="flex gap-1.5">
              <dt className="shrink-0">{d.label}:</dt>
              <dd className="min-w-0 break-words text-zinc-800">{d.label === "Region" ? where(d.value) : gpu(d.value)}</dd>
            </div>
          ))}
        </dl>
      )}
      <details>
        <summary className="w-fit cursor-pointer text-[11px] text-zinc-600 hover:text-zinc-900">
          The exact request
        </summary>
        <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded border border-zinc-200 bg-zinc-950 p-2.5 font-mono text-[11px] text-zinc-700">
          {JSON.stringify(card.args ?? {}, null, 2)}
        </pre>
      </details>
      {view.sessionAllow && (
        <p className="text-[11px] text-zinc-600">{SESSION_ALLOW_HINT}</p>
      )}
    </div>
  );
}

// expiresAt is a harness card's own deadline (args.expires_at). The harness
// and Autopilot timeouts are separate settings, so a harness card counted
// down on Autopilot's clock can show the wrong time. Without expiresAt the
// deadline is createdAt + timeout, as before.
function ApprovalCountdown({
  createdAt,
  timeout,
  nowMs,
  expiresAt = null,
}: {
  createdAt: string;
  timeout: number | null;
  nowMs: number | null;
  expiresAt?: string | null;
}) {
  const deadline = expiresAt
    ? new Date(expiresAt).getTime()
    : timeout === null
      ? NaN
      : new Date(createdAt).getTime() + timeout * 1000;
  if (!Number.isFinite(deadline) || nowMs === null) {
    return <p className="font-mono text-[11px] text-zinc-400">countdown: —</p>;
  }
  const left = Math.max(0, (deadline - nowMs) / 1000);
  const minutes = Math.floor(left / 60);
  const seconds = Math.floor(left % 60);
  const urgent = left < 120;
  return (
    <p
      className={`font-mono text-[11px] ${
        urgent ? "font-semibold text-red-700" : "text-zinc-500"
      }`}
    >
      auto-denies in {minutes}m {String(seconds).padStart(2, "0")}s
    </p>
  );
}
