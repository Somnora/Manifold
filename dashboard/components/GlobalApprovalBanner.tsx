"use client";

import {
  createContext,
  useCallback,
  useContext,
  useState,
  type ReactNode,
} from "react";
import { api, ApiError, type Approval } from "@/lib/api";
import { describeApproval, SESSION_ALLOW_HINT } from "@/lib/approvalCard";
import { usePolling } from "@/lib/usePolling";
import { ModalPortal } from "@/components/ModalPortal";
import { PollErrorBanner } from "@/components/PollErrorBanner";

type ApprovalsState = {
  pending: Approval[];
  timeoutSeconds: number;
  loaded: boolean;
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
  const timeoutSeconds = data?.timeout_seconds ?? 600;
  const loaded = data !== null;

  const decide = useCallback(
    async (id: string, approve: boolean, allowForSession = false) => {
      setDecideError("");
      setBusyId(id);
      try {
        await api.decideGlobalApproval(id, approve, allowForSession);
      } catch (e) {
        if (e instanceof ApiError && e.status === 409) {
          /* already decided or expired; refresh below clears it */
        } else if (e instanceof ApiError && e.status >= 400 && e.status < 500) {
          // Refused before it was decided (the caller's role, or a card
          // that cannot be allowed for the session). The card stays
          // pending, and the backend's sentence says why.
          setDecideError(`${e.message} (the action is STILL PENDING)`);
        } else {
          setDecideError(
            `${approve ? "Approve" : "Deny"} did not reach the backend (${
              e instanceof Error ? e.message : String(e)
            }). The action is STILL PENDING — retry before auto-deny.`,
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
        timeoutSeconds,
        loaded,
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
  const {
    pending,
    timeoutSeconds,
    loaded,
    error,
    stale,
    lastSuccess,
    busyId,
    decideError,
    open,
    setOpen,
    refresh,
    decide,
  } = useApprovals();
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const hasPending = loaded && pending.length > 0;

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        data-testid="global-approvals-chip"
        title={
          hasPending
            ? `${pending.length} pending approval${pending.length === 1 ? "" : "s"} waiting for your decision`
            : "Pending approvals across Agent Workbench and Autopilot"
        }
        className={`flex h-8 items-center gap-1.5 rounded border px-2.5 text-xs font-medium transition-colors ${
          hasPending
            ? "border-amber-300 bg-amber-100 text-amber-900 hover:bg-amber-200"
            : error && !loaded
              ? "border-red-200 bg-red-50 text-red-700 hover:bg-red-100"
              : "border-zinc-200 bg-white text-zinc-500 hover:border-zinc-300 hover:text-zinc-800"
        }`}
      >
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            hasPending
              ? "animate-pulse bg-amber-500"
              : error && !loaded
                ? "bg-red-400"
                : "bg-emerald-500"
          }`}
        />
        <span className={hasPending ? "" : "hidden xl:inline"}>Approvals</span>
        <span className="font-mono text-[11px]">
          {loaded ? pending.length : "—"}
        </span>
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
                  Pending Approvals {loaded ? `(${pending.length})` : "(—)"}
                </h2>
                <p className="text-xs text-zinc-500">
                  Unanswered requests auto-deny when their countdown expires.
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
              <PollErrorBanner
                error={error}
                stale={stale}
                lastSuccess={lastSuccess}
                what="pending approvals queue"
              />

              {decideError && (
                <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs font-medium text-red-800">
                  {decideError}
                </p>
              )}

              {loaded && pending.length === 0 && (
                <div className="rounded-lg border border-dashed border-zinc-200 bg-zinc-50 px-4 py-8 text-center">
                  <p className="text-sm font-medium text-zinc-700">
                    No pending approvals
                  </p>
                  <p className="mt-1 text-xs text-zinc-500">
                    Gated GPU launches, host shell commands, file writes, and
                    external MCP actions will appear here immediately.
                  </p>
                </div>
              )}

              {pending.map((card: Approval) => {
                const isHarness = (card.run_id || "").startsWith("harness:");
                const args = card.args || {};
                const view = describeApproval(card);
                const { command: cmd, path, diff } = view;
                const expanded = expandedId === card.id;
                const busy = busyId === card.id;

                return (
                  <div
                    key={card.id}
                    className="rounded-lg border border-amber-300 bg-amber-50/70 p-4"
                  >
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="rounded bg-amber-200 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-amber-900">
                            {card.action}
                          </span>
                          <span className="rounded bg-zinc-200 px-1.5 py-0.5 font-mono text-[10px] text-zinc-700">
                            {isHarness ? "Agent Harness" : "Autopilot"}
                          </span>
                          <span className="font-mono text-[11px] text-zinc-500">
                            {card.run_id}
                          </span>
                        </div>
                        {cmd && (
                          <pre className="mt-1.5 overflow-x-auto rounded border border-zinc-200 bg-zinc-950 px-2.5 py-1.5 font-mono text-xs text-zinc-800">
                            $ {cmd}
                          </pre>
                        )}
                        {path && (
                          <p className="font-mono text-xs text-zinc-700">
                            path: {path}
                          </p>
                        )}
                        <ApprovalDetails details={view.details} />
                        {view.sessionAllow && (
                          <p className="text-[11px] text-zinc-600">
                            {SESSION_ALLOW_HINT}
                          </p>
                        )}
                        {card.run_goal && (
                          <p className="text-xs text-zinc-600">
                            goal: {card.run_goal}
                          </p>
                        )}
                        <ApprovalCountdown
                          createdAt={card.created_at}
                          timeout={timeoutSeconds}
                          expiresAt={view.expiresAt}
                          nowMs={lastSuccess ? lastSuccess.getTime() : null}
                        />
                      </div>

                      <div className="flex shrink-0 items-center gap-2">
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedId(expanded ? null : card.id)
                          }
                          className="rounded border border-zinc-300 bg-white px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-100"
                        >
                          {expanded ? "Hide preview" : "Preview"}
                        </button>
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
                      </div>
                    </div>

                    {expanded && (
                      <div className="mt-3 space-y-2 border-t border-amber-200 pt-2.5">
                        {diff && (
                          <pre className="max-h-48 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-2.5 font-mono text-[11px] text-zinc-800">
                            {diff}
                          </pre>
                        )}
                        <pre className="max-h-48 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-2.5 font-mono text-[11px] text-zinc-700">
                          {JSON.stringify(args, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </ModalPortal>
      )}
    </>
  );
}

// The fields of a card that are neither its command, its path nor its diff
// (where it runs, the sandbox, the risk, a price, MCP arguments), one per line.
export function ApprovalDetails({
  details,
}: {
  details: { label: string; value: string }[];
}) {
  if (details.length === 0) return null;
  return (
    <dl className="space-y-0.5 font-mono text-[11px] text-zinc-600">
      {details.map((d) => (
        <div key={d.label} className="flex gap-1.5">
          <dt className="shrink-0 text-zinc-400">{d.label}:</dt>
          <dd className="min-w-0 break-words">{d.value}</dd>
        </div>
      ))}
    </dl>
  );
}

// expiresAt is a harness card's own deadline (args.expires_at). The harness
// and Autopilot timeouts are separate settings, so a harness card counted
// down on Autopilot's clock can show the wrong time. Without expiresAt the
// deadline is createdAt + timeout, as before.
export function ApprovalCountdown({
  createdAt,
  timeout,
  nowMs,
  expiresAt = null,
}: {
  createdAt: string;
  timeout: number;
  nowMs: number | null;
  expiresAt?: string | null;
}) {
  const deadline = expiresAt
    ? new Date(expiresAt).getTime()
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
