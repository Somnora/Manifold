"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  api,
  ApiError,
  type Approval,
  type HarnessSessionSummary,
  type HarnessSessionView,
  type HarnessTurn,
  type Instance,
} from "@/lib/api";
import { followSession, type SessionEvent } from "@/lib/sessionEvents";
import { usePolling } from "@/lib/usePolling";
import { useFollow } from "@/lib/useFollow";
import { CopyButton } from "@/components/CopyButton";
import { LocalFolderField } from "@/components/LocalFolders";
import { McpServersField } from "@/components/McpServersField";
import { ModalPortal } from "@/components/ModalPortal";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import {
  readSandboxFields,
  SandboxField,
  type SandboxId,
} from "@/components/SandboxField";
import { ShootoutCapsulesPanel } from "@/components/ShootoutCapsulesPanel";
import { SwarmTree } from "@/components/SwarmTree";
import {
  ApprovalCountdown,
  ApprovalDetails,
  useApprovals,
} from "@/components/GlobalApprovalBanner";
import { formatMoney } from "@/lib/format";
import {
  describeApproval,
  SESSION_ALLOW_HINT,
} from "@/lib/approvalCard";
import { NoModelYet } from "@/components/NoModelYet";
import { useSessionModels } from "@/lib/sessionModels";
import { LIMITS_COVER, SessionLimits } from "@/components/SessionLimits";
import { describeStop } from "@/lib/sessionStatus";

type WorkbenchTab = "cockpit" | "evals";

function renderDiffLines(diff: string) {
  return diff.split("\n").map((line, i) => {
    let cls = "text-zinc-600";
    if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("diff --git")) {
      cls = "font-semibold text-zinc-900";
    } else if (line.startsWith("@@")) {
      cls = "text-sky-700";
    } else if (line.startsWith("+")) {
      cls = "bg-emerald-50 text-emerald-800";
    } else if (line.startsWith("-")) {
      cls = "bg-red-50 text-red-800";
    }
    return (
      <div key={i} className={`whitespace-pre px-2 ${cls}`}>
        {line || " "}
      </div>
    );
  });
}

// The end of a long path is the part that tells two folders apart, and the
// part a narrow column cut off.
function pathEnd(folder: string): string {
  const parts = folder.split("/");
  return parts.length > 4 ? `.../${parts.slice(-2).join("/")}` : folder;
}

function FencedCodeBlock({ lang, code }: { lang: string; code: string }) {
  return (
    <div className="overflow-hidden rounded-md border border-zinc-200 bg-zinc-950">
      <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-100 px-3 py-1 font-mono text-[10px] text-zinc-500">
        <span>{lang || "code"}</span>
        <CopyButton
          text={code}
          className="rounded border border-zinc-300 bg-white px-1.5 py-0.5 text-[10px] text-zinc-700 hover:bg-zinc-200"
        />
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-xs leading-relaxed text-zinc-800">
        {code}
      </pre>
    </div>
  );
}

// Lightweight inline formatting: **bold** and `inline code` (pure text nodes, zero HTML injection).
function renderInlineTokens(text: string) {
  const tokens = text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g);
  return tokens.map((tok, idx) => {
    if (tok.startsWith("`") && tok.endsWith("`") && tok.length > 2) {
      return (
        <code
          key={idx}
          className="rounded border border-zinc-200 bg-zinc-100 px-1 py-0.5 font-mono text-[12px] text-teal-800"
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    if (tok.startsWith("**") && tok.endsWith("**") && tok.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-zinc-900">
          {tok.slice(2, -2)}
        </strong>
      );
    }
    return <span key={idx}>{tok}</span>;
  });
}

// Lightweight fenced-code + inline-markdown renderer (zero heavy markdown deps; safe text only).
function RichMessageText({ text }: { text: string }) {
  const parts = text.split(/(```[\s\S]*?```)/g);
  return (
    <div className="space-y-2 text-sm leading-relaxed text-zinc-800">
      {parts.map((part, i) => {
        if (part.startsWith("```") && part.endsWith("```")) {
          const inner = part.slice(3, -3);
          const nl = inner.indexOf("\n");
          const lang = nl > 0 ? inner.slice(0, nl).trim() : "";
          const code = nl >= 0 ? inner.slice(nl + 1) : inner;
          return <FencedCodeBlock key={i} lang={lang} code={code} />;
        }
        if (!part) return null;
        return (
          <p key={i} className="whitespace-pre-wrap break-words">
            {renderInlineTokens(part)}
          </p>
        );
      })}
    </div>
  );
}

export default function WorkbenchPage() {
  const [pageTab, setPageTab] = useState<WorkbenchTab>("cockpit");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [prefillModel, setPrefillModel] = useState<string>("");
  const [showNewModal, setShowNewModal] = useState(false);
  const [showLeft, setShowLeft] = useState(true);
  const [showRight, setShowRight] = useState(true);

  const [composer, setComposer] = useState("");
  const [sending, setSending] = useState(false);
  const [actionErr, setActionErr] = useState("");
  const [actionMsg, setActionMsg] = useState("");

  // Live SSE streaming deltas (reset whenever turn completes or session changes).
  const [liveThinking, setLiveThinking] = useState("");
  const [liveText, setLiveText] = useState("");
  // What a running session waits for: its model's server, or its machine.
  const [noAnswer, setNoAnswer] = useState("");
  const [liveToolOutput, setLiveToolOutput] = useState("");
  const [sseConnected, setSseConnected] = useState(false);
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [expandedThink, setExpandedThink] = useState<Record<number, boolean>>({});
  const { box, onScroll, follow, following } = useFollow();
  const composerRef = useRef<HTMLTextAreaElement | null>(null);
  const {
    pending: allPendingApprovals,
    timeoutSeconds: approvalTimeoutSeconds,
    stale: approvalsStale,
    lastSuccess: approvalsLastSuccess,
    busyId: approvalBusyId,
    decideError: approvalDecideError,
    decide: decideApproval,
    setOpen: setGlobalApprovalsOpen,
  } = useApprovals();

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const t = params.get("tab");
    const m = params.get("model");
    const sid = params.get("session");
    const act = params.get("action");
    queueMicrotask(() => {
      if (t === "evals") setPageTab("evals");
      if (m) {
        setPrefillModel(m);
        setShowNewModal(true);
      } else if (act === "new") {
        setShowNewModal(true);
      }
      if (sid) setSelectedId(sid);
    });
  }, []);

  const {
    data: sessions,
    error: sessErr,
    stale: sessStale,
    lastSuccess: sessLast,
    refresh: refreshSessions,
  } = usePolling(() => api.harnessSessions(), 3500);

  const { data: instances } = usePolling(() => api.instances(), 8000);

  // Nobody chose a session: it is the newest one that is not some
  // coordinator's helper (a fork has a parent too). It stays chosen then. An
  // agent may start a newer one at any time, and the message somebody is
  // writing would go there.
  const isHelper = (s: HarnessSessionSummary) =>
    s.parent_session_id != null && s.forked_from_step == null;
  const newestId =
    (sessions?.find((s) => !isHelper(s)) ?? sessions?.[0])?.id ?? null;
  if (selectedId === null && newestId !== null) setSelectedId(newestId);
  const activeId = selectedId ?? newestId;
  // Without a session there is nothing to say at the right.
  const details = showRight && !!activeId;

  const loadSelected = useCallback(async () => {
    if (!activeId) return null;
    return api.harnessSession(activeId);
  }, [activeId]);

  const {
    data: session,
    error: detailErr,
    stale: detailStale,
    lastSuccess: detailLast,
    refresh: refreshSession,
  } = usePolling<HarnessSessionView | null>(loadSelected, 3000, activeId);

  const loadSwarm = useCallback(async () => {
    if (!activeId) return null;
    return api.harnessSwarm(activeId);
  }, [activeId]);

  const {
    data: swarmTree,
    error: swarmErr,
    refresh: refreshSwarm,
  } = usePolling(loadSwarm, 4000, activeId);

  // What was said about the session before is not about this one.
  function choose(id: string) {
    setSelectedId(id);
    setActionErr("");
    setActionMsg("");
  }

  // Live text and output, between the polls above.
  useEffect(() => {
    const ctrl = new AbortController();

    function onEvent({ kind, data }: SessionEvent) {
      const text = data?.text ? String(data.text) : "";
      if (kind === "model_retry") {
        // The reply starts again from the beginning.
        setLiveThinking("");
        setLiveText("");
        setNoAnswer(`The model gives no answer, so it is asked again: ${data?.message ?? ""}`);
      } else if (kind === "machine_waiting") {
        setNoAnswer(`The machine does not answer, so the session waits for it: ${data?.message ?? ""}`);
      } else if (
        kind === "turn_started" ||
        kind === "tool_started" ||
        kind === "reasoning_delta" ||
        kind === "text_delta" ||
        kind === "assistant_turn" ||
        kind === "session_status"
      ) {
        setNoAnswer("");
      }
      if (kind === "reasoning_delta") {
        setLiveThinking((prev) => prev + text);
      } else if (kind === "text_delta") {
        setLiveText((prev) => prev + text);
      } else if (kind === "tool_output_delta") {
        setLiveToolOutput((prev) => (prev + text).slice(-4000));
      } else if (kind === "assistant_turn") {
        setLiveThinking("");
        setLiveText("");
        refreshSession();
      } else if (
        kind === "tool_result" ||
        kind === "session_status" ||
        kind === "checkpoint_created" ||
        kind === "tier_escalated" ||
        kind === "tier_escalation_failed" ||
        kind === "subagent_spawned" ||
        kind === "subagent_integrated" ||
        kind === "subagent_cancelled"
      ) {
        setLiveToolOutput("");
        refreshSession();
        refreshSessions();
        refreshSwarm();
      } else if (
        kind === "command_allow_granted" ||
        kind === "command_allow_revoked"
      ) {
        // Not with the kinds above: a command may be running, and
        // its live output must stay on screen.
        refreshSession();
      }
    }

    async function follow() {
      setLiveThinking("");
      setLiveText("");
      setNoAnswer("");
      setLiveToolOutput("");
      setSseConnected(false);
      if (activeId) await followSession(activeId, ctrl.signal, onEvent, setSseConnected);
    }

    follow();
    return () => ctrl.abort();
  }, [activeId, refreshSession, refreshSessions, refreshSwarm]);

  function resizeComposer(el: HTMLTextAreaElement | null) {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }

  async function submitComposer() {
    if (!activeId || !composer.trim() || sending) return;
    setSending(true);
    setActionErr("");
    setActionMsg("");
    const sent = composer.trim();
    try {
      await api.sendHarnessMessage(activeId, sent);
      // Only what was sent goes: somebody may have written on meanwhile.
      const now = (composerRef.current?.value ?? "").trimStart();
      const left = now.startsWith(sent) ? now.slice(sent.length).trimStart() : now;
      setComposer(left);
      if (!left && composerRef.current) composerRef.current.style.height = "auto";
      follow();
      refreshSession();
      refreshSessions();
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    } finally {
      setSending(false);
    }
  }

  async function sendMessage(e: React.FormEvent) {
    e.preventDefault();
    await submitComposer();
  }

  function onComposerKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.nativeEvent.isComposing) return;
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submitComposer();
    }
  }

  async function interrupt(cancel = false) {
    if (!activeId) return;
    setActionErr("");
    try {
      await api.interruptHarnessSession(activeId, cancel);
      refreshSession();
      refreshSessions();
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    }
  }

  async function resume() {
    if (!activeId) return;
    setActionErr("");
    try {
      await api.resumeHarnessSession(activeId);
      refreshSession();
      refreshSessions();
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    }
  }

  async function setLimits(
    limits: Parameters<typeof api.setHarnessSessionLimits>[1],
  ) {
    if (!activeId) return;
    setActionErr("");
    try {
      await api.setHarnessSessionLimits(activeId, limits);
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    }
    refreshSession();
  }

  async function forkAt(stepIndex: number) {
    if (!activeId) return;
    setActionErr("");
    setActionMsg("");
    try {
      const forked = await api.forkHarnessSession(activeId, {
        from_step: stepIndex,
      });
      setSelectedId(forked.id);
      setActionMsg(`Forked new session ${forked.id} from step ${stepIndex}.`);
      refreshSessions();
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    }
  }

  async function revokeAllow(allowId: string) {
    if (!activeId) return;
    setActionErr("");
    setActionMsg("");
    try {
      await api.revokeHarnessCommandAllow(activeId, allowId);
      setActionMsg("Revoked. That command asks again from its next run.");
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    } finally {
      refreshSession();
    }
  }

  async function rollbackTo(checkpointId: string) {
    if (!activeId) return;
    setActionErr("");
    setActionMsg("");
    try {
      await api.rollbackHarnessSession(activeId, checkpointId);
      setActionMsg(`Rolled back workspace to checkpoint ${checkpointId}.`);
      refreshSession();
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    }
  }

  async function sealCapsule() {
    if (!activeId) return;
    setActionErr("");
    setActionMsg("");
    try {
      const cap = await api.sealAgentCapsule(activeId);
      setActionMsg(`Saved as run record ${cap.id}. Its checksum shows any later change.`);
    } catch (ex) {
      setActionErr(ex instanceof ApiError ? ex.message : String(ex));
    }
  }

  // Group sessions by workspace for the left rail. A helper works in a
  // private copy with a path of its own, which says nothing to a person: it
  // is listed after its coordinator, under the coordinator's folder. Forks
  // follow the session they came from the same way.
  const grouped: Record<string, HarnessSessionSummary[]> = {};
  const listed = new Set((sessions ?? []).map((s) => s.id));
  const below = (id: string) =>
    (sessions ?? []).filter((s) => s.parent_session_id === id);
  const place = (s: HarnessSessionSummary, key: string) => {
    (grouped[key] ??= []).push(s);
    below(s.id).forEach((child) => place(child, key));
  };
  for (const s of sessions ?? []) {
    if (s.parent_session_id && listed.has(s.parent_session_id)) continue;
    place(
      s,
      s.workspace_root ||
        (s.workspace_kind === "remote_gpu"
          ? `remote:${s.instance_id || "?"}`
          : "No workspace"),
    );
  }

  const cacheHitPct =
    session?.cache?.last_prompt_tokens &&
    session.cache.last_cached_tokens != null &&
    session.cache.last_prompt_tokens > 0
      ? Math.round(
          (session.cache.last_cached_tokens /
            session.cache.last_prompt_tokens) *
            1000,
        ) / 10
      : null;

  const stop = session ? describeStop(session) : null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h1 className="text-xl font-semibold tracking-tight text-zinc-900">
            Agent Workbench
          </h1>
          <div className="flex overflow-hidden rounded border border-zinc-300 bg-white text-xs">
            <button
              type="button"
              onClick={() => setPageTab("cockpit")}
              className={`px-3 py-1 ${
                pageTab === "cockpit"
                  ? "bg-zinc-900 text-white"
                  : "text-zinc-600 hover:bg-zinc-50"
              }`}
            >
              Sessions
            </button>
            <button
              type="button"
              onClick={() => setPageTab("evals")}
              className={`px-3 py-1 ${
                pageTab === "evals"
                  ? "bg-zinc-900 text-white"
                  : "text-zinc-600 hover:bg-zinc-50"
              }`}
            >
              Comparisons & run records
            </button>
          </div>
        </div>

        {pageTab === "cockpit" && (
          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              onClick={() => setShowLeft((v) => !v)}
              className="rounded border border-zinc-200 bg-white px-2.5 py-1 text-zinc-600 hover:bg-zinc-50"
            >
              {showLeft ? "Hide Sessions" : "Sessions"}
            </button>
            {activeId && (
              <button
                type="button"
                onClick={() => setShowRight((v) => !v)}
                className="rounded border border-zinc-200 bg-white px-2.5 py-1 text-zinc-600 hover:bg-zinc-50"
              >
                {showRight ? "Hide details" : "Details"}
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowNewModal(true)}
              data-testid="new-workbench-session-btn"
              className="rounded bg-zinc-900 px-3 py-1.5 font-medium text-white hover:bg-zinc-800"
            >
              + New Session
            </button>
          </div>
        )}
      </div>

      {pageTab === "evals" ? (
        <ShootoutCapsulesPanel />
      ) : (
        <>
          <PollErrorBanner
            error={sessErr || detailErr}
            stale={sessStale || detailStale}
            lastSuccess={sessLast || detailLast}
            what="agent workbench sessions"
          />

          {actionErr && (
            <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
              {actionErr}
            </p>
          )}
          {actionMsg && (
            <p className="rounded border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
              {actionMsg}
            </p>
          )}

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* LEFT RAIL: Persistent sessions grouped by workspace */}
            {showLeft && (
              <aside className="max-h-[75vh] space-y-3 overflow-y-auto rounded-lg border border-zinc-200 bg-white p-3 lg:col-span-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wide text-zinc-500">
                    Sessions {sessions ? `(${sessions.length})` : "(—)"}
                  </span>
                  <button
                    type="button"
                    onClick={refreshSessions}
                    className="text-[11px] text-zinc-400 hover:text-zinc-800"
                  >
                    Refresh
                  </button>
                </div>

                {sessions !== null && sessions.length === 0 && (
                  <p className="rounded border border-dashed border-zinc-200 p-4 text-center text-xs text-zinc-500">
                    No sessions yet.
                  </p>
                )}

                {Object.entries(grouped).map(([ws, list]) => (
                  <div key={ws} className="space-y-1" data-testid="session-group">
                    <p
                      title={ws}
                      className="truncate font-mono text-[10px] font-semibold text-zinc-400"
                    >
                      {pathEnd(ws)}
                    </p>
                    {list.map((s) => {
                      const active = s.id === activeId;
                      return (
                        <button
                          key={s.id}
                          type="button"
                          onClick={() => choose(s.id)}
                          className={`w-full rounded border px-2.5 py-2 text-left text-xs transition-colors ${
                            active
                              ? "border-zinc-900 bg-zinc-900 text-white"
                              : "border-zinc-200 bg-white text-zinc-800 hover:bg-zinc-50"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="truncate font-medium">
                              {s.parent_session_id ? "↳ " : ""}
                              {s.title}
                            </span>
                            <span
                              className={`shrink-0 rounded px-1 py-0.5 font-mono text-[9px] ${
                                active
                                  ? "bg-zinc-700 text-zinc-100"
                                  : s.status === "running"
                                    ? "bg-amber-100 text-amber-800"
                                    : s.status === "completed"
                                      ? "bg-emerald-100 text-emerald-800"
                                      : "bg-zinc-100 text-zinc-600"
                              }`}
                            >
                              {s.status}
                            </span>
                          </div>
                          <div
                            className={`mt-0.5 truncate font-mono text-[10px] ${
                              active ? "text-zinc-300" : "text-zinc-400"
                            }`}
                          >
                            {s.model_ref}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                ))}
              </aside>
            )}

            {/* CENTER STREAM: Conversation + Thinking + Tool Cards + Composer */}
            <section
              data-testid="session-pane"
              className={`flex max-h-[75vh] flex-col overflow-hidden rounded-lg border border-zinc-200 bg-white ${
                showLeft && details
                  ? "lg:col-span-6"
                  : showLeft || details
                    ? "lg:col-span-9"
                    : "lg:col-span-12"
              }`}
            >
              {!session && activeId ? (
                <div className="flex flex-1 items-center justify-center p-10 text-center text-xs">
                  {detailErr ? (
                    <p className="break-words text-red-700">
                      This session could not be loaded: {detailErr}
                    </p>
                  ) : (
                    <p className="text-zinc-500">Loading the session...</p>
                  )}
                </div>
              ) : !session ? (
                <NothingOpen
                  first={sessions !== null && sessions.length === 0}
                  onNew={() => setShowNewModal(true)}
                />
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-zinc-50 px-4 py-2.5 text-xs">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="truncate font-semibold text-zinc-900">
                          {session.title}
                        </span>
                        <span className="rounded bg-zinc-200 px-1.5 py-0.5 font-mono text-[10px]">
                          {session.status}
                        </span>
                        <span
                          className={`h-2 w-2 rounded-full ${
                            sseConnected ? "bg-teal-500" : "bg-zinc-300"
                          }`}
                          title={
                            sseConnected
                              ? "Live: text and output appear as they come"
                              : "Not live now: this page asks every few seconds, and goes back for the live text by itself"
                          }
                        />
                      </div>
                      <p className="truncate font-mono text-[10px] text-zinc-500">
                        {session.id} · {session.model_ref} · sandbox:{" "}
                        {session.sandbox}
                        {session.sandbox_image && ` (${session.sandbox_image})`}
                        {!!session.mcp_servers?.length &&
                          ` · MCP: ${session.mcp_servers.join(", ")}`}
                      </p>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={sealCapsule}
                        className="rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] hover:bg-zinc-100"
                      >
                        Save run record
                      </button>
                      {session.running ? (
                        <button
                          type="button"
                          onClick={() => interrupt(false)}
                          className="rounded border border-amber-400 bg-amber-50 px-2.5 py-1 text-[11px] font-medium text-amber-900 hover:bg-amber-100"
                        >
                          Interrupt
                        </button>
                      ) : session.status === "paused" ||
                        session.status === "failed" ? (
                        <button
                          type="button"
                          onClick={resume}
                          className="rounded bg-teal-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-teal-500"
                        >
                          Resume
                        </button>
                      ) : null}
                    </div>
                  </div>

                  {stop && (
                    <div
                      data-testid="session-stop"
                      className={`border-b px-4 py-2 text-xs ${
                        stop.tone === "red"
                          ? "border-red-200 bg-red-50 text-red-900"
                          : "border-amber-200 bg-amber-50 text-amber-900"
                      }`}
                    >
                      <p className="font-medium">{stop.title}</p>
                      {stop.detail && (
                        <p className="mt-0.5 break-words">{stop.detail}</p>
                      )}
                      <p className="mt-0.5 opacity-80">{stop.next}</p>
                    </div>
                  )}

                  <div
                    ref={box}
                    data-testid="session-stream"
                    onScroll={onScroll}
                    className="relative flex-1 overflow-y-auto p-4"
                  >
                    <div className="space-y-3">
                      {(session.turns ?? []).map((t: HarnessTurn, idx: number) => {
                        // After a summary the newest turns are stored once
                        // more, for the model. They happened once.
                        if (t.meta?.copied_from_step != null) return null;
                        if (t.role === "user") {
                          // Manifold writes to the model in the user's place
                          // when a reply could not be used. Those are not the
                          // user's words.
                          const note = !!t.meta?.synthetic;
                          return (
                            <div
                              key={`${t.step_index}-${idx}`}
                              className={`ml-8 rounded-lg border border-zinc-200 bg-zinc-50 p-3 ${
                                note ? "border-dashed" : ""
                              }`}
                            >
                              <div className="mb-1 flex items-center justify-between text-[10px] text-zinc-400">
                                <span className="font-mono uppercase">
                                  {note ? "note from Manifold to the model" : "user"} · step{" "}
                                  {t.step_index}
                                </span>
                                <button
                                  type="button"
                                  onClick={() => forkAt(t.step_index)}
                                  className="hover:text-zinc-800 hover:underline"
                                >
                                  Fork from here
                                </button>
                              </div>
                              <p className="whitespace-pre-wrap text-sm text-zinc-900">
                                {t.content}
                              </p>
                            </div>
                          );
                        }

                        if (t.role === "tool") {
                          const toolKey = `${t.step_index}-${t.tool_call_id || idx}`;
                          const isOpen = !!expandedTools[toolKey];
                          const ok = t.meta?.ok;
                          const diff =
                            typeof (t.meta?.data as Record<string, unknown> | undefined)
                              ?.diff === "string"
                              ? String(
                                  (t.meta?.data as Record<string, unknown>).diff,
                                )
                              : null;
                          return (
                            <div
                              key={toolKey}
                              className="rounded-lg border border-zinc-200 bg-zinc-50/70 text-xs"
                            >
                              <button
                                type="button"
                                onClick={() =>
                                  setExpandedTools((prev) => ({
                                    ...prev,
                                    [toolKey]: !prev[toolKey],
                                  }))
                                }
                                className="flex w-full items-center justify-between px-3 py-2 text-left hover:bg-zinc-100/70"
                              >
                                <div className="flex items-center gap-2 font-mono">
                                  <span className="font-semibold text-zinc-800">
                                    {t.tool_name || "tool"}
                                  </span>
                                  {ok === true ? (
                                    <span className="rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-800">
                                      passed
                                    </span>
                                  ) : ok === false ? (
                                    <span className="rounded bg-red-100 px-1.5 py-0.5 text-[10px] text-red-800">
                                      failed
                                    </span>
                                  ) : (
                                    <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] text-amber-800">
                                      unknown
                                    </span>
                                  )}
                                  {t.meta?.approval === "session_allow" && (
                                    <span
                                      data-testid="workbench-not-asked"
                                      className="rounded bg-sky-100 px-1.5 py-0.5 text-[10px] text-sky-800"
                                    >
                                      not asked: allowed for session
                                    </span>
                                  )}
                                </div>
                                <span className="text-[10px] text-zinc-400">
                                  {isOpen ? "Hide" : "Expand"}
                                </span>
                              </button>
                              {isOpen && (
                                <div className="space-y-2 border-t border-zinc-200 p-3">
                                  {diff && (
                                    <div className="max-h-64 overflow-auto rounded border border-zinc-200 bg-zinc-950 py-1 font-mono text-[11px]">
                                      {renderDiffLines(diff)}
                                    </div>
                                  )}
                                  <pre className="max-h-56 overflow-auto whitespace-pre-wrap rounded border border-zinc-200 bg-white p-2 font-mono text-[11px] text-zinc-700">
                                    {t.content || "(empty output)"}
                                  </pre>
                                </div>
                              )}
                            </div>
                          );
                        }

                        if (t.role === "assistant") {
                          const thinkOpen = !!expandedThink[t.step_index];
                          const tier = t.meta?.tier as string | undefined;
                          return (
                            <div
                              key={`${t.step_index}-${idx}`}
                              className="space-y-2 rounded-lg border border-zinc-200 bg-white p-3.5"
                            >
                              <div className="flex items-center justify-between text-[10px] text-zinc-400">
                                <div className="flex items-center gap-2 font-mono">
                                  <span>assistant · step {t.step_index}</span>
                                  {tier === "deep" && (
                                    <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-indigo-800">
                                      deep tier ({String(t.meta?.escalated_model || "")})
                                    </span>
                                  )}
                                  {t.latency_ms != null && (
                                    <span>{t.latency_ms}ms</span>
                                  )}
                                </div>
                                <button
                                  type="button"
                                  onClick={() => forkAt(t.step_index)}
                                  className="hover:text-zinc-800 hover:underline"
                                >
                                  Fork from here
                                </button>
                              </div>

                              {t.reasoning_content && (
                                <div className="rounded border border-zinc-200 bg-zinc-50 text-xs">
                                  <button
                                    type="button"
                                    onClick={() =>
                                      setExpandedThink((prev) => ({
                                        ...prev,
                                        [t.step_index]: !prev[t.step_index],
                                      }))
                                    }
                                    className="flex w-full items-center justify-between px-2.5 py-1.5 text-left font-mono text-[11px] text-zinc-500"
                                  >
                                    <span>Thinking trace</span>
                                    <span>{thinkOpen ? "Hide" : "Show"}</span>
                                  </button>
                                  {thinkOpen && (
                                    <pre className="whitespace-pre-wrap border-t border-zinc-200 p-2.5 font-mono text-[11px] text-zinc-600">
                                      {t.reasoning_content}
                                    </pre>
                                  )}
                                </div>
                              )}

                              {t.content && <RichMessageText text={t.content} />}

                              {t.tool_calls && t.tool_calls.length > 0 && (
                                <div className="space-y-1 pt-1">
                                  {t.tool_calls.map((tc) => (
                                    <div
                                      key={tc.id}
                                      className="rounded border border-zinc-200 bg-zinc-50 px-2.5 py-1.5 font-mono text-[11px] text-zinc-700"
                                    >
                                      <span className="font-semibold text-teal-700">
                                        → {tc.name}
                                      </span>{" "}
                                      <span className="text-zinc-500">
                                        {String(tc.arguments).slice(0, 180)}
                                      </span>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          );
                        }

                        return (
                          <details
                            key={`${t.step_index}-${idx}`}
                            className="rounded border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs text-amber-800"
                          >
                            <summary className="cursor-pointer">
                              Context compacted at step {t.step_index}. The model goes on
                              from a summary of the earlier steps, which all stay here.
                            </summary>
                            <p className="mt-1.5 whitespace-pre-wrap break-words">
                              {t.content}
                            </p>
                          </details>
                        );
                      })}

                      {/* Live SSE streaming buffer */}
                      {(liveThinking || liveText || liveToolOutput) && (
                        <div className="space-y-2 rounded-lg border border-teal-300 bg-teal-50/70 p-3.5">
                          <p className="font-mono text-[10px] font-semibold uppercase text-teal-800">
                            Streaming live...
                          </p>
                          {liveThinking && (
                            <pre className="whitespace-pre-wrap rounded border border-zinc-200 bg-zinc-100 p-2 font-mono text-[11px] text-zinc-600">
                              {liveThinking}
                            </pre>
                          )}
                          {liveText && <RichMessageText text={liveText} />}
                          {liveToolOutput && (
                            <pre className="max-h-36 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-2 font-mono text-[11px] text-zinc-800">
                              {liveToolOutput}
                            </pre>
                          )}
                        </div>
                      )}

                      {noAnswer && session.running && (
                        <p
                          role="status"
                          className="break-words rounded border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
                        >
                          {noAnswer}
                        </p>
                      )}

                      {/* What the run did by Manifold's own records, below
                          the answer in which the model says what it did. */}
                      {session.did &&
                        session.status !== "running" &&
                        session.status !== "waiting_approval" && (
                          <div
                            data-testid="run-record"
                            className={`break-words rounded border px-3 py-2 text-xs ${
                              session.did.failed_edits.length > 0 ||
                              session.did.check?.passed === false
                                ? "border-amber-200 bg-amber-50 text-amber-900"
                                : "border-zinc-200 bg-zinc-50 text-zinc-600"
                            }`}
                          >
                            <span className="font-medium">
                              What this run did, by Manifold&apos;s records:
                            </span>{" "}
                            {session.did.text}
                          </div>
                        )}
                    </div>
                  </div>

                  {!following && (
                    <div className="flex justify-center border-t border-zinc-100 bg-zinc-50/80 py-1">
                      <button
                        type="button"
                        onClick={follow}
                        className="rounded-full border border-zinc-300 bg-white px-2.5 py-0.5 font-mono text-[10px] text-zinc-700 hover:bg-zinc-100"
                      >
                        Jump to latest ↓
                      </button>
                    </div>
                  )}

                  {/* Inline approval prompt for THIS active session (shared with GlobalApprovalBanner, zero extra polls) */}
                  {(() => {
                    const sessionRunId = `harness:${session.id}`;
                    const mine = allPendingApprovals.filter(
                      (a: Approval) => a.run_id === sessionRunId,
                    );
                    const others = allPendingApprovals.length - mine.length;
                    if (mine.length === 0 && others === 0) return null;
                    return (
                      <div className="space-y-2 border-t border-amber-300 bg-amber-50/80 px-3.5 py-2.5 text-xs">
                        {approvalDecideError && (
                          <p className="rounded border border-red-200 bg-red-50 px-2.5 py-1 text-[11px] text-red-800">
                            {approvalDecideError}
                          </p>
                        )}
                        {mine.map((card: Approval) => {
                          const view = describeApproval(card);
                          const { command: cmd, path } = view;
                          const busy = approvalBusyId === card.id;
                          return (
                            <div
                              key={card.id}
                              className="flex flex-wrap items-center justify-between gap-2"
                            >
                              <div className="min-w-0 flex-1 space-y-1">
                                <div className="flex flex-wrap items-center gap-2">
                                  <span className="rounded bg-amber-200 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-900">
                                    Approval needed: {card.action}
                                    {view.tool ? ` (${view.tool})` : ""}
                                  </span>
                                  <ApprovalCountdown
                                    createdAt={card.created_at}
                                    timeout={approvalTimeoutSeconds}
                                    expiresAt={view.expiresAt}
                                    nowMs={
                                      approvalsLastSuccess
                                        ? approvalsLastSuccess.getTime()
                                        : null
                                    }
                                  />
                                </div>
                                {cmd && (
                                  <pre className="overflow-x-auto rounded border border-zinc-200 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-800">
                                    $ {cmd}
                                  </pre>
                                )}
                                {path && (
                                  <p className="truncate font-mono text-[11px] text-zinc-700">
                                    path: {path}
                                  </p>
                                )}
                                {view.diff && (
                                  <pre className="max-h-40 overflow-auto rounded border border-zinc-200 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-800">
                                    {view.diff}
                                  </pre>
                                )}
                                <ApprovalDetails details={view.details} />
                                {view.sessionAllow && (
                                  <p className="text-[11px] text-zinc-600">
                                    {SESSION_ALLOW_HINT}
                                  </p>
                                )}
                              </div>
                              <div className="flex shrink-0 items-center gap-1.5">
                                <button
                                  type="button"
                                  disabled={busy || approvalsStale}
                                  onClick={() => decideApproval(card.id, true)}
                                  className="rounded bg-emerald-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                                >
                                  {busy ? "..." : "Approve"}
                                </button>
                                {view.sessionAllow && (
                                  <button
                                    type="button"
                                    disabled={busy || approvalsStale}
                                    data-testid="workbench-allow-session"
                                    onClick={() =>
                                      decideApproval(card.id, true, true)
                                    }
                                    className="rounded border border-emerald-400 bg-white px-2.5 py-1 text-xs font-medium text-emerald-800 hover:bg-emerald-50 disabled:opacity-50"
                                  >
                                    Allow for session
                                  </button>
                                )}
                                <button
                                  type="button"
                                  disabled={busy || approvalsStale}
                                  onClick={() => decideApproval(card.id, false)}
                                  className="rounded border border-red-300 bg-white px-2.5 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50"
                                >
                                  Deny
                                </button>
                              </div>
                            </div>
                          );
                        })}
                        {mine.length === 0 && others > 0 && (
                          <div className="flex items-center justify-between gap-2 text-[11px] text-amber-900">
                            <span>
                              {others} pending approval{others === 1 ? "" : "s"}{" "}
                              in another run or session.
                            </span>
                            <button
                              type="button"
                              onClick={() => setGlobalApprovalsOpen(true)}
                              className="rounded border border-amber-300 bg-amber-100 px-2 py-0.5 font-medium text-amber-900 hover:bg-amber-200"
                            >
                              Review queue
                            </button>
                          </div>
                        )}
                      </div>
                    );
                  })()}

                  <form
                    onSubmit={sendMessage}
                    className="space-y-1.5 border-t border-zinc-200 bg-zinc-50 p-3"
                  >
                    <div className="flex items-end gap-2">
                      <textarea
                        ref={composerRef}
                        rows={1}
                        value={composer}
                        onChange={(e) => {
                          setComposer(e.target.value);
                          resizeComposer(e.target);
                        }}
                        onKeyDown={onComposerKeyDown}
                        placeholder={
                          session.running
                            ? "Steer the active agent (queued for next turn)..."
                            : "Send a coding task, paste a stack trace, or ask a follow-up..."
                        }
                        className="max-h-40 min-h-[38px] flex-1 resize-none rounded border border-zinc-300 bg-white px-3 py-2 text-sm leading-snug text-zinc-900 placeholder:text-zinc-400 focus:border-teal-500 focus:outline-none"
                      />
                      <button
                        type="submit"
                        disabled={sending || !composer.trim()}
                        className="h-[38px] shrink-0 rounded bg-zinc-900 px-4 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
                      >
                        {sending ? "..." : session.running ? "Steer" : "Send"}
                      </button>
                    </div>
                    <p className="font-mono text-[10px] text-zinc-400">
                      Enter to {session.running ? "steer" : "send"} · Shift+Enter for newline
                    </p>
                  </form>
                </>
              )}
            </section>

            {/* RIGHT: what the open session used, its helpers and checkpoints */}
            {details && (
              <aside className="max-h-[75vh] space-y-4 overflow-y-auto rounded-lg border border-zinc-200 bg-white p-3.5 text-xs lg:col-span-3">
                <div>
                  <h2 className="font-semibold uppercase tracking-wide text-zinc-500">
                    Usage
                  </h2>
                  {!session ? (
                    <p className="mt-1 text-zinc-400">—</p>
                  ) : (
                    <dl className="mt-2 space-y-1.5 font-mono text-[11px]">
                      <div className="flex justify-between">
                        <dt
                          className="text-zinc-500"
                          title="How much of what the model can read at once this conversation takes. Before it is full, the older part is summarized."
                        >
                          Context
                        </dt>
                        <dd data-testid="workbench-context">
                          {session.context?.percent != null
                            ? `${session.context.percent}%`
                            : session.context?.tokens != null
                              ? `${session.context.exact ? "" : "~"}${session.context.tokens.toLocaleString()} tok`
                              : "—"}
                        </dd>
                      </div>
                      {session.context?.percent == null &&
                        session.context?.tokens != null &&
                        session.context.effective_window != null && (
                          // No percent: the model server did not report its
                          // window, and one is not made up from an assumption.
                          <p className="text-[10px] text-zinc-400">
                            Window not reported by the model server; Manifold
                            assumes {session.context.effective_window.toLocaleString()}.
                          </p>
                        )}
                      {session.context?.percent != null && (
                        <div className="h-1.5 w-full overflow-hidden rounded bg-zinc-100">
                          <div
                            className="h-full bg-teal-500"
                            style={{
                              width: `${Math.min(100, session.context.percent)}%`,
                            }}
                          />
                        </div>
                      )}
                      <div className="flex justify-between">
                        <dt
                          className="text-zinc-500"
                          title="The part of its requests that the model had already read in an earlier one. More is faster."
                        >
                          Read from cache
                        </dt>
                        <dd>{cacheHitPct != null ? `${cacheHitPct}%` : "—"}</dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-zinc-500">GPU Spend</dt>
                        <dd>
                          {session.spend_usd != null
                            ? formatMoney(session.spend_usd)
                            : "—"}
                        </dd>
                      </div>
                      <div className="flex justify-between">
                        <dt className="text-zinc-500">Tokens Used</dt>
                        <dd
                          data-testid="workbench-tokens-used"
                          title={
                            session.tokens_estimated
                              ? "Partly estimated: a model call reported no usage."
                              : undefined
                          }
                        >
                          {session.tokens_used != null
                            ? `${session.tokens_estimated ? "~" : ""}${session.tokens_used.toLocaleString()}`
                            : "—"}
                        </dd>
                      </div>
                      {session.tokens_used_with_helpers != null &&
                        session.tokens_used_with_helpers !== session.tokens_used && (
                          <div className="flex justify-between">
                            <dt className="text-zinc-500">With Its Helpers</dt>
                            <dd data-testid="workbench-tokens-with-helpers">
                              {session.tokens_used_with_helpers.toLocaleString()}
                            </dd>
                          </div>
                        )}
                    </dl>
                  )}
                </div>

                {session && (
                  <div className="border-t border-zinc-100 pt-3">
                    <h2 className="mb-2 font-semibold uppercase tracking-wide text-zinc-500">
                      Limits
                    </h2>
                    <SessionLimits session={session} onSave={setLimits} />
                  </div>
                )}

                {session?.tier_policy && (
                  <div className="border-t border-zinc-100 pt-3">
                    <h2 className="font-semibold uppercase tracking-wide text-zinc-500">
                      Deeper model
                    </h2>
                    <p className="mt-1 font-mono text-[11px] text-zinc-700">
                      fast: {session.tier_policy.fast_model}
                      <br />
                      deep: {session.tier_policy.deep_model}
                      <br />
                      used: {session.tier_policy.escalations_used}/
                      {session.tier_policy.max_escalations}
                    </p>
                    <button
                      type="button"
                      onClick={() => {
                        setActionErr("");
                        api
                          .setTierPolicy(session.id, {
                            escalate_next_turn: true,
                            reason: "Manual boost from Workbench inspector",
                          })
                          .then(refreshSession)
                          .catch((ex) =>
                            setActionErr(
                              ex instanceof ApiError ? ex.message : String(ex),
                            ),
                          );
                      }}
                      className="mt-2 w-full rounded border border-indigo-300 bg-indigo-50 px-2 py-1 text-[11px] font-medium text-indigo-800 hover:bg-indigo-100"
                    >
                      Use the deeper model for the next turn
                    </button>
                  </div>
                )}

                <div className="border-t border-zinc-100 pt-3">
                  <h2 className="font-semibold uppercase tracking-wide text-zinc-500">
                    Helpers
                  </h2>
                  {!swarmTree?.tree ? (
                    <p
                      className={`mt-1 ${swarmErr ? "text-red-700" : "text-zinc-400"}`}
                    >
                      {swarmErr
                        ? `The helpers could not be loaded: ${swarmErr}`
                        : activeId
                          ? "Loading..."
                          : "—"}
                    </p>
                  ) : (
                    <>
                      {swarmErr && (
                        <p className="mt-1 text-red-700">
                          Not live: the helpers could not be reloaded ({swarmErr}).
                        </p>
                      )}
                      <SwarmTree
                        key={activeId}
                        swarm={swarmTree}
                        onSelect={choose}
                        onChanged={() => {
                          refreshSwarm();
                          refreshSession();
                          refreshSessions();
                        }}
                      />
                    </>
                  )}
                </div>

                {session && (session.command_allows?.length ?? 0) > 0 && (
                  <div
                    className="border-t border-zinc-100 pt-3"
                    data-testid="workbench-command-allows"
                  >
                    <h2 className="font-semibold uppercase tracking-wide text-zinc-500">
                      Runs Without Asking ({session.command_allows?.length})
                    </h2>
                    <div className="mt-2 space-y-1.5">
                      {session.command_allows?.map((allow) => (
                        <div
                          key={allow.id}
                          className="flex items-start justify-between gap-2 rounded border border-zinc-200 bg-zinc-50 px-2 py-1.5 font-mono text-[10px]"
                        >
                          <div className="min-w-0">
                            <div className="break-all font-semibold text-zinc-800">
                              $ {allow.command}
                            </div>
                            <div className="break-all text-zinc-400">
                              {allow.cwd}
                            </div>
                            <div className="text-zinc-400">
                              {allow.sandbox} · allowed by {allow.granted_by}
                            </div>
                          </div>
                          <button
                            type="button"
                            onClick={() => revokeAllow(allow.id)}
                            className="shrink-0 rounded border border-zinc-300 bg-white px-1.5 py-0.5 text-zinc-700 hover:bg-zinc-100"
                          >
                            Revoke
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="border-t border-zinc-100 pt-3">
                  <h2 className="font-semibold uppercase tracking-wide text-zinc-500">
                    Git Checkpoints{" "}
                    {session ? `(${session.checkpoints.length})` : "(—)"}
                  </h2>
                  {session && session.checkpoints.length === 0 && (
                    <p className="mt-1 text-zinc-400">
                      No checkpoints created yet.
                    </p>
                  )}
                  <div className="mt-2 space-y-1.5">
                    {(session?.checkpoints ?? []).map((cp) => (
                      <div
                        key={cp.id}
                        data-testid="checkpoint"
                        className="flex items-center justify-between gap-2 rounded border border-zinc-200 bg-zinc-50 px-2 py-1.5 font-mono text-[10px]"
                      >
                        <div className="min-w-0">
                          <div className="truncate font-semibold text-zinc-800">
                            {cp.id}
                          </div>
                          <div className="text-zinc-400">
                            step {cp.step_index} ·{" "}
                            {cp.files_changed?.length ?? 0} {cp.files_changed?.length === 1 ? "file" : "files"}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => rollbackTo(cp.id)}
                          className="shrink-0 rounded border border-zinc-300 bg-white px-1.5 py-0.5 text-zinc-700 hover:bg-zinc-100"
                        >
                          Rollback
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              </aside>
            )}
          </div>
        </>
      )}

      {showNewModal && (
        <NewSessionModal
          instances={instances ?? null}
          initialModel={prefillModel}
          onClose={() => setShowNewModal(false)}
          onCreated={(created) => {
            setShowNewModal(false);
            setSelectedId(created.id);
            refreshSessions();
          }}
        />
      )}
    </div>
  );
}

const LAST_SESSION_KEY = "manifold-workbench-last-session";

function readLastSessionPref(): {
  model?: string;
  workspaceKind?: "none" | "local" | "remote_gpu";
  workspaceRoot?: string;
  sandbox?: SandboxId;
  sandboxImage?: string;
} {
  if (typeof window === "undefined") return {};
  try {
    const raw = window.localStorage.getItem(LAST_SESSION_KEY);
    return raw ? (JSON.parse(raw) as Record<string, string>) : {};
  } catch {
    return {};
  }
}

// The middle of the page while no session is open. For somebody new it says
// what an agent is and what it needs.
function NothingOpen({ first, onNew }: { first: boolean; onNew: () => void }) {
  const { models } = useSessionModels();
  const none = models?.length === 0;
  return (
    <div className="flex flex-1 flex-col items-center justify-center p-10 text-center">
      <p className="text-sm font-medium text-zinc-700">
        {first ? "Give an agent something to do" : "Select a session or start a new one"}
      </p>
      <p className="mt-1 max-w-md text-xs text-zinc-500">
        An agent works in a folder on this computer or on a GPU machine: it reads
        and changes files, runs commands and starts jobs, and you see every step.
        Before it changes something with a command that runs directly on this
        computer, it asks you.
      </p>
      {none ? (
        <div className="mt-4 max-w-md">
          <NoModelYet />
        </div>
      ) : (
        <button
          type="button"
          onClick={onNew}
          className="mt-4 rounded bg-zinc-900 px-3.5 py-1.5 text-xs font-medium text-white"
        >
          + New session
        </button>
      )}
    </div>
  );
}

function NewSessionModal({
  instances,
  initialModel,
  onClose,
  onCreated,
}: {
  // null: not known yet, which is not "none".
  instances: Instance[] | null;
  initialModel: string;
  onClose: () => void;
  onCreated: (session: HarnessSessionView) => void;
}) {
  const saved = readLastSessionPref();
  const { models: choices, error: choicesError } = useSessionModels();
  const [title, setTitle] = useState("");
  // What is running is proposed, until something is typed.
  const [typedModel, setModel] = useState<string | null>(null);
  const model = typedModel ?? (initialModel || choices?.[0]?.name || saved.model || "");
  const [workspaceKind, setWorkspaceKind] = useState<
    "none" | "local" | "remote_gpu"
  >(saved.workspaceKind || "none");
  // A folder of this computer is none of a GPU machine, and the other way round.
  const [roots, setRoots] = useState<{ local?: string; remote_gpu?: string }>(
    saved.workspaceKind && saved.workspaceKind !== "none"
      ? { [saved.workspaceKind]: saved.workspaceRoot }
      : {},
  );
  const workspaceRoot = workspaceKind === "none" ? "" : (roots[workspaceKind] ?? "");
  const [typedInstance, setInstanceId] = useState("");
  const instanceId = typedInstance || (instances?.[0]?.id ?? "");
  const [message, setMessage] = useState("");
  const [spendCap, setSpendCap] = useState("");
  const [tokenCap, setTokenCap] = useState("");
  const [deepModel, setDeepModel] = useState("");
  const [swarm, setSwarm] = useState(true);
  const [more, setMore] = useState(false);
  const optionsSet = [spendCap, tokenCap, title.trim(), deepModel.trim(), !swarm]
    .filter(Boolean).length;
  const [mcpServers, setMcpServers] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  async function submit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const { sandbox, sandboxImage } = readSandboxFields(e.currentTarget);
    setErr("");
    setBusy(true);
    try {
      const created = await api.createHarnessSession({
        title: title.trim() || undefined,
        model: model.trim(),
        workspace_kind: workspaceKind,
        workspace_root:
          workspaceKind !== "none" && workspaceRoot.trim()
            ? workspaceRoot.trim()
            : undefined,
        instance_id: workspaceKind === "remote_gpu" ? instanceId : undefined,
        sandbox,
        sandbox_image: sandboxImage,
        mcp_servers: mcpServers.length ? mcpServers : undefined,
        message: message.trim() || undefined,
        spend_limit_usd: spendCap ? Number(spendCap) : undefined,
        token_budget: tokenCap ? Number(tokenCap) : undefined,
        swarm,
        model_tier_policy: deepModel.trim()
          ? { deep_model: deepModel.trim() }
          : undefined,
      });
      try {
        window.localStorage.setItem(
          LAST_SESSION_KEY,
          JSON.stringify({
            model: model.trim(),
            workspaceKind,
            workspaceRoot: workspaceRoot.trim(),
            // Only a local session has a sandbox to pick: starting another
            // kind does not forget the last choice.
            sandbox: sandbox ?? saved.sandbox,
            sandboxImage: sandbox === "docker" ? sandboxImage : saved.sandboxImage,
          }),
        );
      } catch {
        /* ignore storage failures */
      }
      onCreated(created);
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
    } finally {
      setBusy(false);
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="new-session-title">
      <div className="fixed inset-0 bg-zinc-950/60 backdrop-blur-[1px]" onClick={onClose} />
      <form
        onSubmit={submit}
        className="relative z-10 w-full max-w-xl space-y-3 rounded-xl border border-zinc-200 bg-white p-5 text-xs shadow-2xl"
      >
        <div className="flex items-center justify-between">
          <h3 id="new-session-title" className="text-sm font-semibold">
            New session
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-zinc-500 hover:text-zinc-900"
          >
            Close
          </button>
        </div>

        {err && (
          <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
            {err}
          </p>
        )}

        {choices === null ? (
          <p className="text-zinc-500">
            {choicesError
              ? `The models could not be loaded: ${choicesError}`
              : "Looking for models..."}
          </p>
        ) : choices.length > 0 ? (
          <div className="space-y-1">
            <span className="font-medium text-zinc-500">Models you can use now</span>
            <div className="flex flex-wrap gap-1.5">
              {choices.slice(0, 6).map((choice) => {
                const active = model === choice.name;
                return (
                  <button
                    key={choice.name}
                    type="button"
                    onClick={() => setModel(choice.name)}
                    className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-colors ${
                      active
                        ? "border-teal-300 bg-teal-100 text-teal-900"
                        : "border-zinc-200 bg-zinc-50 text-zinc-700 hover:border-zinc-300 hover:bg-zinc-100"
                    }`}
                  >
                    {choice.label}
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          <NoModelYet onLeave={onClose} />
        )}

        <label className="block space-y-1">
          <span className="font-medium text-zinc-700">Model</span>
          <input
            required
            list="workbench-brains"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            placeholder="one of the above, or an alias"
            className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono"
          />
        </label>
        {/* Not inside the label: every model of the list would be part of the
            field's name. */}
        <datalist id="workbench-brains">
          {(choices ?? []).map((choice) => (
            <option key={choice.name} value={choice.name}>
              {choice.label}
            </option>
          ))}
        </datalist>
        {choices?.find((choice) => choice.name === model)?.paid && (
          <p className="text-amber-800">
            A company bills you for each request to this model. A token limit,
            under More options, bounds that.
          </p>
        )}

        <label className="block space-y-1">
          <span className="font-medium text-zinc-700">Where it works</span>
          <select
            value={workspaceKind}
            onChange={(e) =>
              setWorkspaceKind(e.target.value as "none" | "local" | "remote_gpu")
            }
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
          >
            <option value="none">In no folder: it answers, and uses GPUs and jobs</option>
            <option value="local">In a folder on this computer</option>
            <option value="remote_gpu">On a GPU machine</option>
          </select>
        </label>

        {workspaceKind === "local" && (
          <>
            <LocalFolderField
              value={workspaceRoot}
              onChange={(folder) => setRoots((was) => ({ ...was, local: folder }))}
            />
            <SandboxField
              lastSandbox={saved.sandbox}
              lastImage={saved.sandboxImage}
            />
          </>
        )}

        {workspaceKind === "remote_gpu" &&
          (instances?.length === 0 ? (
            <p className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-amber-800">
              No GPU machine is running.{" "}
              <Link href="/" onClick={onClose} className="font-medium underline">
                Launch one
              </Link>{" "}
              first.
            </p>
          ) : (
            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">GPU machine</span>
                <select
                  value={instanceId}
                  onChange={(e) => setInstanceId(e.target.value)}
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
                >
                  {(instances ?? []).map((i) => (
                    <option key={i.id} value={i.id}>
                      {i.name || i.id}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">Folder there (optional)</span>
                <input
                  placeholder="/workspace/ephemeral"
                  title="Under /workspace/ephemeral, or in a filesystem under /lambda/nfs/."
                  value={workspaceRoot}
                  onChange={(e) =>
                    setRoots((was) => ({ ...was, remote_gpu: e.target.value }))
                  }
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
                />
              </label>
            </div>
          ))}

        <label className="block space-y-1">
          <span className="font-medium text-zinc-700">What should it do? (optional)</span>
          <textarea
            rows={2}
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            placeholder="Find out why the tests fail, and fix it."
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
          />
        </label>

        <McpServersField given={mcpServers} onChange={setMcpServers} />

        <details
          open={more}
          onToggle={(e) => setMore(e.currentTarget.open)}
          className="rounded border border-zinc-200 p-3"
        >
          <summary className="cursor-pointer font-medium text-zinc-600">
            More options
            {optionsSet > 0 && (
              <span className="ml-2 font-normal text-teal-700">{optionsSet} set</span>
            )}
          </summary>
          <div className="mt-3 space-y-3">
            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">GPU limit in USD</span>
                <input
                  type="number"
                  step="any"
                  min="0"
                  value={spendCap}
                  // A value it cannot take is no help in a closed fold.
                  onInvalid={() => setMore(true)}
                  onChange={(e) => setSpendCap(e.target.value)}
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
                />
              </label>
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">Token limit</span>
                <input
                  type="number"
                  step="1"
                  min="1"
                  value={tokenCap}
                  onInvalid={() => setMore(true)}
                  onChange={(e) => setTokenCap(e.target.value)}
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
                />
              </label>
            </div>
            <p className="text-[11px] text-zinc-500">{LIMITS_COVER}</p>
            <label className="block space-y-1">
              <span className="font-medium text-zinc-700">Name of the session</span>
              <input
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
              />
            </label>
            <label className="block space-y-1">
              <span className="font-medium text-zinc-700">
                Deeper model: a stronger one that it may ask when it is stuck
              </span>
              <input
                list="workbench-brains"
                value={deepModel}
                onChange={(e) => setDeepModel(e.target.value)}
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
              />
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={swarm}
                onChange={(e) => setSwarm(e.target.checked)}
              />
              <span>
                Let it start helpers: more agents that work at the same time, each
                on its own copy of the folder
              </span>
            </label>
          </div>
        </details>

        <div className="flex justify-end gap-2 pt-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-zinc-300 px-3 py-1.5"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={busy || (workspaceKind === "remote_gpu" && !instanceId)}
            className="rounded bg-zinc-900 px-3.5 py-1.5 font-medium text-white disabled:opacity-50"
          >
            {busy ? "Starting..." : "Start session"}
          </button>
        </div>
      </form>
    </ModalPortal>
  );
}
