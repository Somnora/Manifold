"use client";

import { useEffect, useState } from "react";
import {
  api,
  ApiError,
  type AgentCapsule,
  type AgentCapsuleSummary,
  type DatasetExportResponse,
  type EvalRunRow,
  type HarnessEval,
  type Instance,
} from "@/lib/api";
import { useNewest } from "@/lib/useNewest";
import { usePolling } from "@/lib/usePolling";
import { LocalFolderField } from "@/components/LocalFolders";
import { MachineSelect, useMachine } from "@/components/MachineSelect";
import { AgentSteps } from "@/components/AgentSteps";
import { CopyButton } from "@/components/CopyButton";
import { ModalPortal } from "@/components/ModalPortal";
import { statusWords } from "@/lib/sessionStatus";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { ShowFolder } from "@/components/ShowFolder";
import { ShowOlder } from "@/components/ShowOlder";
import { useSessionModels } from "@/lib/sessionModels";
import { useProposal } from "@/lib/useProposal";
import { formatDate, formatMoney } from "@/lib/format";
import { fieldTitle, jobTitle } from "@/lib/jobGoals";
import { modelName, modelWords, nameFromLink } from "@/lib/modelName";

function fmtPct(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(1)}%`;
}

function fmtNum(v: number | null | undefined, suffix = "", digits = 1): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}

// A model's whole share of a shootout is often less than a cent, and two
// candidates at "$0.00" could not be told apart.
function fmtCost(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  return v > 0 && v < 1 ? `$${v.toFixed(4)}` : formatMoney(v);
}

const counted = (n: number, what: string) => `${n} ${what}${n === 1 ? "" : "s"}`;

function CheckVerdict({ run, checked }: { run: EvalRunRow; checked: boolean }) {
  if (run.verification_passed === false) {
    return <span className="text-red-700">failed</span>;
  }
  if (run.verification_passed === true) {
    return run.baseline_passed === true ? (
      <span className="text-amber-700">passed, as it did before any work</span>
    ) : (
      <span className="text-emerald-700">passed</span>
    );
  }
  return <span className="text-zinc-500">{checked ? "no verdict" : "no check"}</span>;
}

// The columns of a comparison, and what each one counts.
const FIGURES = [
  ["Pass rate", "Runs whose check passed only after the model worked, of those with a verdict"],
  ["Solved", "Solved tasks, of all tasks"],
  ["Valid calls", "Tool calls that could be carried out as the model wrote them"],
  ["Turns", "Turns of a typical run (the median)"],
  ["Tokens/s", "How fast the model wrote, on average"],
  ["From cache", "Part of the prompts that the server did not have to read again"],
  ["Cost", "What all runs cost together. Empty when the price of one is not known"],
  ["Per solved", "Cost for each solved task"],
];

// What happened in each run: the scorecard's figures say who won, not why a
// candidate has no figure at all.
function ShootoutRuns({ ev }: { ev: HarnessEval }) {
  const broken = ev.runs.filter((r) => r.error).length;
  return (
    <details className="mt-3 text-xs" data-testid="shootout-runs">
      <summary className="cursor-pointer font-medium text-zinc-700">
        Every run ({ev.runs.length}
        {broken > 0 ? `, ${broken} with an error` : ""})
      </summary>
      <div className="mt-2 space-y-2">
        {ev.runs.map((run) => (
          <div key={run.id} className="rounded border border-zinc-200 bg-zinc-50 p-2.5">
            <p className="text-zinc-800">
              <span className="font-medium">{run.candidate_label}</span>
              {" · "}
              <span title={ev.tasks[run.task_index]?.goal}>
                {run.task_id.replace(/^task_(?=\d+$)/, "task ")}
              </span>
              {" · "}
              {statusWords(run.status)}
              {" · check: "}
              <CheckVerdict
                run={run}
                checked={Boolean(ev.tasks[run.task_index]?.verification_command)}
              />
              {run.estimated_cost_usd != null && ` · ${fmtCost(run.estimated_cost_usd)}`}
            </p>
            {run.error && (
              <p className="mt-1 break-words text-red-700">{run.error}</p>
            )}
            {run.check_output && (
              <pre className="mt-1.5 max-h-40 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-2 font-mono text-[11px] text-zinc-800">
                {run.check_output}
              </pre>
            )}
          </div>
        ))}
      </div>
    </details>
  );
}

// One capsule. The list only has summaries, because one long session is
// hundreds of thousands of characters: the trajectory and the patch are
// read when a capsule is opened.
function CapsuleWindow({
  listed,
  onClose,
}: {
  listed: AgentCapsuleSummary;
  onClose: () => void;
}) {
  const [whole, setWhole] = useState<AgentCapsule | null>(null);
  const [err, setErr] = useState("");
  const { id } = listed;

  useEffect(() => {
    let open = true;
    api.agentCapsule(id).then(
      (capsule) => open && setWhole(capsule),
      (e) => open && setErr(e instanceof ApiError ? e.message : String(e)),
    );
    return () => {
      open = false;
    };
  }, [id]);

  // The whole capsule was just verified; the list's answer can be older.
  const verified = whole ?? listed;
  return (
    <ModalPortal onClose={onClose} labelledBy="inspect-capsule-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={onClose} />
      <div className="relative z-10 flex max-h-[85vh] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-zinc-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-50 px-5 py-3">
          <div>
            <h3
              id="inspect-capsule-title"
              className="text-sm font-semibold text-zinc-900"
            >
              Run record of {formatDate(listed.created_at)}
            </h3>
            <p className="break-all font-mono text-[11px] text-zinc-500">
              {id} · sha256: {verified.capsule_sha256}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-zinc-200 bg-white px-2.5 py-1 text-xs"
          >
            Close
          </button>
        </div>
        <div className="space-y-4 overflow-y-auto p-5 text-xs">
          {!verified.integrity_ok && (
            <p className="rounded border border-red-300 bg-red-50 px-3 py-2 font-medium text-red-800">
              {verified.integrity_error || "This record does not match its checksum."}
            </p>
          )}
          <div>
            <p className="font-semibold text-zinc-700">Goal</p>
            <p className="mt-1 whitespace-pre-wrap rounded bg-zinc-50 p-2.5 text-zinc-800">
              {listed.goal_prompt}
            </p>
          </div>
          {err && (
            <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
              Its steps and changes could not be loaded: {err}
            </p>
          )}
          {!whole && !err && (
            <p className="text-zinc-500">
              Loading {listed.trajectory_turns} steps
              {listed.final_git_patch_chars ? " and the changes" : ""}...
            </p>
          )}
          {whole?.final_git_patch && (
            <div>
              <p className="font-semibold text-zinc-700">What it changed in the files</p>
              <pre className="mt-1 max-h-60 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-800">
                {whole.final_git_patch}
              </pre>
            </div>
          )}
          {whole && (
            <div>
              <p className="font-semibold text-zinc-700">Every step</p>
              <div className="mt-1 space-y-3">
                <AgentSteps turns={whole.trajectory} />
              </div>
              <details className="mt-3 text-zinc-500">
                <summary className="cursor-pointer">The steps exactly as they are kept</summary>
                <pre className="mt-1 max-h-64 overflow-auto rounded border border-zinc-200 bg-zinc-50 p-3 font-mono text-[11px] text-zinc-700">
                  {JSON.stringify(whole.trajectory, null, 2)}
                </pre>
              </details>
            </div>
          )}
        </div>
      </div>
    </ModalPortal>
  );
}

export function ShootoutCapsulesPanel() {
  const [subTab, setSubTab] = useState<"shootouts" | "capsules">("shootouts");
  const {
    data: newestEvals,
    error: evalsErr,
    stale: evalsStale,
    lastSuccess: evalsLast,
    refresh: refreshEvals,
    more: moreEvals,
  } = useNewest(api.harnessEvals, 3500, { first: 50, step: 50, most: 200 });
  const {
    data: newestCapsules,
    error: capsErr,
    stale: capsStale,
    lastSuccess: capsLast,
    refresh: refreshCaps,
    more: moreCaps,
  } = useNewest((limit) => api.agentCapsules({ limit }), 5000, {
    first: 100,
    step: 100,
    most: 500,
  });
  const evals = newestEvals?.evals ?? null;
  const capsules = newestCapsules?.capsules ?? null;
  const { data: instances } = usePolling(() => api.instances(), 10000);

  const [selectedCaps, setSelectedCaps] = useState<string[]>([]);
  const [inspectCap, setInspectCap] = useState<AgentCapsuleSummary | null>(null);
  const [showShootoutModal, setShowShootoutModal] = useState(false);
  const [showExportModal, setShowExportModal] = useState(false);
  const [actionErr, setActionErr] = useState("");

  function toggleSelect(id: string) {
    setSelectedCaps((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id],
    );
  }

  async function cancelEval(id: string) {
    setActionErr("");
    try {
      await api.cancelHarnessEval(id);
      refreshEvals();
    } catch (e) {
      setActionErr(e instanceof ApiError ? e.message : String(e));
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex w-fit overflow-hidden rounded border border-zinc-300 bg-white text-xs">
          <button
            type="button"
            onClick={() => setSubTab("shootouts")}
            className={`px-3.5 py-1.5 ${
              subTab === "shootouts"
                ? "bg-zinc-900 text-white"
                : "text-zinc-600 hover:bg-zinc-50"
            }`}
          >
            Comparisons {newestEvals ? `(${newestEvals.total})` : "(—)"}
          </button>
          <button
            type="button"
            onClick={() => setSubTab("capsules")}
            className={`px-3.5 py-1.5 ${
              subTab === "capsules"
                ? "bg-zinc-900 text-white"
                : "text-zinc-600 hover:bg-zinc-50"
            }`}
          >
            Run records {newestCapsules ? `(${newestCapsules.total})` : "(—)"}
          </button>
        </div>

        <div className="flex items-center gap-2">
          {selectedCaps.length > 0 && (
            <button
              type="button"
              onClick={() => setShowExportModal(true)}
              className="rounded border border-teal-600 bg-teal-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-teal-500"
            >
              Make a training file ({selectedCaps.length} selected)
            </button>
          )}
          <button
            type="button"
            onClick={() => setShowShootoutModal(true)}
            className="rounded bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800"
          >
            + Compare models
          </button>
        </div>
      </div>

      {actionErr && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
          {actionErr}
        </p>
      )}

      {subTab === "shootouts" ? (
        <div className="space-y-4">
          <PollErrorBanner
            error={evalsErr}
            stale={evalsStale}
            lastSuccess={evalsLast}
            what="comparisons"
          />
          {evals !== null && evals.length === 0 && (
            <div className="rounded-lg border border-dashed border-zinc-200 bg-white p-8 text-center">
              <p className="text-sm font-medium text-zinc-700">
                No comparisons yet
              </p>
              <p className="mt-1 text-xs text-zinc-500">
                Give two or more local or cloud models the same tasks, each on
                its own copy of a folder, and compare how many they solve, how
                fast, and at what cost.
              </p>
            </div>
          )}

          {(evals ?? []).map((ev: HarnessEval) => (
            <section
              key={ev.id}
              className="rounded-lg border border-zinc-200 bg-white p-4"
            >
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="min-w-0 break-words text-sm font-semibold text-zinc-900">
                      {ev.name}
                    </h3>
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                        ev.status === "completed"
                          ? "bg-emerald-100 text-emerald-800"
                          : ev.status === "running"
                            ? "bg-amber-100 text-amber-800"
                            : "bg-zinc-100 text-zinc-700"
                      }`}
                    >
                      {statusWords(ev.status)}
                    </span>
                    <span className="font-mono text-[11px] text-zinc-400">
                      {ev.id}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-zinc-500">
                    {ev.tasks.length === 1 ? "1 task" : `${ev.tasks.length} tasks`} in{" "}
                    <span className="break-all font-mono">{ev.workspace_root}</span>
                    {ev.base_commit && (
                      <>
                        , each from the state{" "}
                        <span className="font-mono">{ev.base_commit.slice(0, 12)}</span>
                      </>
                    )}
                    {" · "}
                    {formatDate(ev.created_at)}
                    {ev.budget_usd_cap != null &&
                      ` · stops at ${formatMoney(ev.budget_usd_cap)}`}
                  </p>
                  {ev.error && (
                    <p className="mt-1 break-words text-xs text-red-700">{ev.error}</p>
                  )}
                  {(ev.not_copied?.length ?? 0) > 0 && (
                    <p className="mt-1 break-words text-xs text-amber-700">
                      Missing from every copy:{" "}
                      {ev.not_copied!.map((f) => `${f.path} (${f.reason})`).join("; ")}
                    </p>
                  )}
                </div>
                {ev.running && (
                  <button
                    type="button"
                    onClick={() => cancelEval(ev.id)}
                    className="rounded border border-red-300 px-2.5 py-1 text-xs text-red-700 hover:bg-red-50"
                  >
                    Cancel comparison
                  </button>
                )}
              </div>

              <div className="mt-3 overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-zinc-50 text-left uppercase tracking-wide text-zinc-500">
                    <tr>
                      <th className="px-3 py-2 font-medium">Name</th>
                      <th className="px-3 py-2 font-medium">Model</th>
                      {FIGURES.map(([name, means]) => (
                        <th
                          key={name}
                          title={means}
                          className="px-3 py-2 text-right font-medium"
                        >
                          {name}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-100 font-mono">
                    {ev.scorecard.map((row) => (
                      <tr key={row.label} className="hover:bg-zinc-50">
                        <td className="px-3 py-2 font-sans font-medium text-zinc-900">
                          {row.label}
                        </td>
                        <td className="px-3 py-2 text-zinc-600" title={row.model_ref}>
                          {modelWords(row.model_ref)}
                          {row.lora_name ? ` +lora:${row.lora_name}` : ""}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {fmtPct(row.pass_rate)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {row.verified_count}/{row.total_tasks}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {fmtPct(row.tool_validity_rate)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {fmtNum(row.median_turns, "", 1)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {fmtNum(row.avg_tok_per_sec, "", 1)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {fmtPct(row.cache_hit_ratio)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {fmtCost(row.total_cost_usd)}
                        </td>
                        <td className="px-3 py-2 text-right">
                          {fmtCost(row.cost_per_solved_task)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {ev.scorecard.some((row) => (row.already_passing_count ?? 0) > 0) && (
                <p className="mt-2 text-xs text-amber-700">
                  Not counted as solved: runs whose check had passed before any
                  model worked. Use a check that fails until the task is done.
                </p>
              )}
              <ShootoutRuns ev={ev} />
            </section>
          ))}
          {newestEvals && (
            <ShowOlder
              shown={newestEvals.evals.length}
              of={newestEvals.total}
              what="comparisons"
              onMore={moreEvals}
            />
          )}
        </div>
      ) : (
        <div className="space-y-3">
          <PollErrorBanner
            error={capsErr}
            stale={capsStale}
            lastSuccess={capsLast}
            what="run records"
          />
          {capsules !== null && capsules.length === 0 && (
            <div className="rounded-lg border border-dashed border-zinc-200 bg-white p-8 text-center">
              <p className="text-sm font-medium text-zinc-700">
                No run records yet
              </p>
              <p className="mt-1 text-xs text-zinc-500">
                What an agent did, step by step, with a checksum that shows any
                later change. Finished sessions and comparisons put theirs here by themselves.
              </p>
            </div>
          )}

          {capsules && capsules.length > 0 && (
            <div className="overflow-x-auto rounded-lg border border-zinc-200 bg-white">
              <table className="w-full text-xs">
                <thead className="bg-zinc-50 text-left uppercase tracking-wide text-zinc-500">
                  <tr>
                    <th className="px-3 py-2">Choose</th>
                    <th className="px-3 py-2">Goal</th>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2">Check</th>
                    <th className="px-3 py-2">Checksum</th>
                    <th className="px-3 py-2 text-right">Turns</th>
                    <th className="px-3 py-2 text-right">From cache</th>
                    <th className="px-3 py-2" />
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100">
                  {capsules.map((c) => (
                    <tr key={c.id} className="hover:bg-zinc-50">
                      <td className="px-3 py-2">
                        <input
                          type="checkbox"
                          checked={selectedCaps.includes(c.id)}
                          onChange={() => toggleSelect(c.id)}
                          aria-label={`Select run record ${c.id}`}
                        />
                      </td>
                      <td className="max-w-md px-3 py-2">
                        <div className="truncate text-zinc-800" title={c.goal_prompt || undefined}>
                          {c.goal_prompt || "—"}
                        </div>
                        <div className="font-mono text-[10px] text-zinc-400">
                          {formatDate(c.created_at)} · {c.id}
                        </div>
                      </td>
                      <td className="px-3 py-2 font-mono text-zinc-600" title={c.model_ref}>
                        {modelWords(c.model_ref)}
                      </td>
                      <td className="px-3 py-2">
                        {c.verification_passed === true ? (
                          <span
                            className="rounded bg-emerald-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-800"
                            title={
                              c.metrics?.baseline_passed
                                ? "It had passed before the model did anything."
                                : undefined
                            }
                          >
                            {c.metrics?.baseline_passed ? "passed before too" : "passed"}
                          </span>
                        ) : c.verification_passed === false ? (
                          <span className="rounded bg-red-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-red-800">
                            failed
                          </span>
                        ) : (
                          <span
                            className="font-mono text-[10px] text-zinc-400"
                            title={c.metrics?.verification_note ?? undefined}
                          >
                            {c.verification_command ? "no verdict" : "not run"}
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2">
                        {c.integrity_ok ? (
                          <span className="rounded bg-teal-50 px-1.5 py-0.5 font-mono text-[10px] text-teal-800">
                            matches
                          </span>
                        ) : (
                          <span className="rounded bg-red-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-red-800">
                            does not match
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-right font-mono">
                        {c.metrics?.turns ?? "—"}
                      </td>
                      <td className="px-3 py-2 text-right font-mono">
                        {fmtPct(c.metrics?.cache_hit_ratio)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        <button
                          type="button"
                          onClick={() => setInspectCap(c)}
                          className="rounded border border-zinc-200 px-2 py-0.5 text-[11px] text-zinc-700 hover:bg-zinc-100"
                        >
                          Open
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {newestCapsules && (
            <ShowOlder
              shown={newestCapsules.capsules.length}
              of={newestCapsules.total}
              what="run records"
              onMore={moreCaps}
            />
          )}
        </div>
      )}

      {inspectCap && (
        <CapsuleWindow
          key={inspectCap.id}
          listed={inspectCap}
          onClose={() => setInspectCap(null)}
        />
      )}

      {showShootoutModal && (
        <NewShootoutModal
          selectedCaps={selectedCaps}
          onClose={() => setShowShootoutModal(false)}
          onCreated={() => {
            setShowShootoutModal(false);
            setSubTab("shootouts");
            refreshEvals();
            refreshCaps();
          }}
        />
      )}

      {showExportModal && (
        <ExportDatasetModal
          capsuleIds={selectedCaps}
          instances={instances}
          onClose={() => setShowExportModal(false)}
        />
      )}
    </div>
  );
}

type Candidate = { label: string; model_ref: string; lora_name: string };

function NewShootoutModal({
  selectedCaps,
  onClose,
  onCreated,
}: {
  selectedCaps: string[];
  onClose: () => void;
  onCreated: () => void;
}) {
  const [name, setName] = useState("Comparison");
  const [workspaceRoot, setWorkspaceRoot] = useState("");
  const [goal, setGoal] = useState("");
  const [verifyCmd, setVerifyCmd] = useState("pytest -q");
  // What is running is proposed, until something is typed.
  const { models } = useSessionModels();
  const served = (models ?? []).filter((m) => !m.alias);
  const first = useProposal(served[0]?.name);
  const second = useProposal(served.find((m) => m.name !== first)?.name);
  const [typed, setTyped] = useState<Partial<Candidate>[]>([{}, {}]);
  const candidates = typed.map((t, i): Candidate => ({
    label: `Model ${"AB"[i]}`,
    model_ref: [first, second][i],
    lora_name: "",
    ...t,
  }));
  const [budgetCap, setBudgetCap] = useState("2.0");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setErr("");
    setBusy(true);
    try {
      await api.createHarnessEval({
        name: name.trim(),
        workspace_root: workspaceRoot.trim(),
        source_capsule_ids: selectedCaps,
        tasks: goal.trim()
          ? [
              {
                goal: goal.trim(),
                verification_command: verifyCmd.trim() || undefined,
              },
            ]
          : [],
        candidates: candidates.map((c) => ({
          label: c.label.trim(),
          model_ref: c.model_ref.trim(),
          lora_name: c.lora_name.trim() || undefined,
        })),
        budget_usd_cap: budgetCap ? Number(budgetCap) : undefined,
      });
      onCreated();
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
    } finally {
      setBusy(false);
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="new-shootout-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={onClose} />
      <form
        onSubmit={submit}
        className="relative z-10 w-full max-w-xl space-y-3 rounded-xl border border-zinc-200 bg-white p-5 shadow-2xl"
      >
        <div className="flex items-center justify-between">
          <h3 id="new-shootout-title" className="text-sm font-semibold">
            Compare models
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-xs text-zinc-500 hover:text-zinc-900"
          >
            Close
          </button>
        </div>

        {err && (
          <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
            {err}
          </p>
        )}

        <div className="grid grid-cols-2 gap-3 text-xs">
          <label className="space-y-1">
            <span className="font-medium text-zinc-700">Name of the comparison</span>
            <input
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium text-zinc-700">
              Stop at this cost (USD, empty: no limit)
            </span>
            <input
              type="number"
              step="any"
              min="0"
              value={budgetCap}
              onChange={(e) => setBudgetCap(e.target.value)}
              className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
            />
          </label>
        </div>

        <div className="space-y-1 text-xs">
          <LocalFolderField value={workspaceRoot} onChange={setWorkspaceRoot} />
          <p className="text-zinc-500">
            It has to be a git repository. Every run starts from the folder as
            it is now, unsaved work included, and changes only its own copy.
          </p>
        </div>

        {selectedCaps.length > 0 && (
          <p className="rounded bg-teal-50 px-2.5 py-1.5 text-xs text-teal-800">
            Does the tasks of the {selectedCaps.length} chosen run record(s) again, and
            the one below if you write one.
          </p>
        )}

        <label className="block space-y-1 text-xs">
          <span className="font-medium text-zinc-700">
            Task {selectedCaps.length > 0 ? "(optional)" : ""}
          </span>
          <textarea
            rows={2}
            required={selectedCaps.length === 0}
            placeholder="Fix the failing parser edge case in src/parser.py"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
          />
        </label>

        <label className="block space-y-1 text-xs">
          <span className="font-medium text-zinc-700">
            Command that checks the result (it runs in each copy, once before the
            model works and once after)
          </span>
          <input
            value={verifyCmd}
            onChange={(e) => setVerifyCmd(e.target.value)}
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
          />
        </label>

        <div className="grid grid-cols-2 gap-3 text-xs">
          {candidates.map((c, i) => {
            const change = (patch: Partial<Candidate>) =>
              setTyped((all) => all.map((t, k) => (k === i ? { ...t, ...patch } : t)));
            return (
              <div
                key={i}
                className="space-y-1.5 rounded border border-zinc-200 bg-zinc-50 p-2.5"
              >
                <p className="font-semibold text-zinc-700">
                  Model {"AB"[i]}
                </p>
                <input
                  required
                  placeholder="Name in the table"
                  aria-label={`Name of model ${"AB"[i]} in the table`}
                  value={c.label}
                  onChange={(e) => change({ label: e.target.value })}
                  className="w-full rounded border border-zinc-300 bg-white px-2 py-1"
                />
                <input
                  required
                  list="shootout-models"
                  placeholder="Model, or your name for it"
                  aria-label={`Model ${"AB"[i]}`}
                  value={c.model_ref}
                  onChange={(e) => change({ model_ref: e.target.value })}
                  className="w-full rounded border border-zinc-300 bg-white px-2 py-1 font-mono"
                />
                <input
                  placeholder="LoRA adapter (optional)"
                  aria-label={`LoRA adapter of model ${"AB"[i]}`}
                  value={c.lora_name}
                  onChange={(e) => change({ lora_name: e.target.value })}
                  className="w-full rounded border border-zinc-300 bg-white px-2 py-1 font-mono"
                />
              </div>
            );
          })}
          <datalist id="shootout-models">
            {(models ?? []).map((m) => (
              <option key={m.name} value={m.name}>
                {m.label}
              </option>
            ))}
          </datalist>
          {models?.length === 0 && (
            <p className="col-span-2 text-zinc-500">
              No model is being served right now. Start one on the Models page.
            </p>
          )}
        </div>

        <div className="flex justify-end gap-2 pt-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-zinc-300 px-3 py-1.5 text-xs"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={busy}
            className="rounded bg-zinc-900 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
          >
            {busy ? "Starting..." : "Start comparison"}
          </button>
        </div>
      </form>
    </ModalPortal>
  );
}

function ExportDatasetModal({
  capsuleIds,
  instances,
  onClose,
}: {
  capsuleIds: string[];
  instances: Instance[] | null;
  onClose: () => void;
}) {
  const [fmt, setFmt] = useState<
    "sharegpt_tools" | "openai_messages" | "dpo_pairs"
  >("openai_messages");
  const [datasetName, setDatasetName] = useState("agent-trajectories.jsonl");
  const [onlyVerified, setOnlyVerified] = useState(true);
  const [includeReasoning, setIncludeReasoning] = useState(true);
  const [dest, setDest] = useState<"local" | "remote">("local");
  const machine = useMachine(instances);
  const instanceId = (machine.picked ?? machine.connected[0])?.id;
  const [studentBase, setStudentBase] = useState("Qwen/Qwen3-4B-Instruct-2507");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [result, setResult] = useState<DatasetExportResponse | null>(null);

  async function runExport(e: React.FormEvent) {
    e.preventDefault();
    setErr("");
    setBusy(true);
    try {
      const rawName = datasetName.trim() || "agent-trajectories.jsonl";
      const normalizedName = rawName.endsWith(".jsonl")
        ? rawName
        : `${rawName}.jsonl`;
      const res = await api.exportCapsulesDataset({
        capsule_ids: capsuleIds,
        format: fmt,
        only_verified_passing: onlyVerified,
        include_reasoning: includeReasoning,
        destination: dest,
        dataset_name: normalizedName,
        instance_id: dest === "remote" ? instanceId : undefined,
        student_base_model: modelName(studentBase),
      });
      setResult(res);
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
    } finally {
      setBusy(false);
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="export-dataset-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={onClose} />
      <div className="relative z-10 max-h-[85vh] w-full max-w-2xl overflow-y-auto rounded-xl border border-zinc-200 bg-white p-5 shadow-2xl">
        <div className="flex items-center justify-between">
          <h3 id="export-dataset-title" className="text-sm font-semibold">
            Make a training file from {counted(capsuleIds.length, "run record")}
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-xs text-zinc-500 hover:text-zinc-900"
          >
            Close
          </button>
        </div>

        <p className="mt-1 text-xs text-zinc-500">
          API keys, tokens and passwords of known forms, and the values of
          Manifold&apos;s own .env, are taken out before a row is written. Look
          through the file before you share it: a secret of another form can
          still be in it. You get a recipe to review; nothing is trained by
          itself.
        </p>

        {err && (
          <p className="mt-3 rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
            {err}
          </p>
        )}

        {!result ? (
          <form onSubmit={runExport} className="mt-3 space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">Format</span>
                <select
                  value={fmt}
                  onChange={(e) =>
                    setFmt(
                      e.target.value as
                        | "sharegpt_tools"
                        | "openai_messages"
                        | "dpo_pairs",
                    )
                  }
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
                >
                  <option value="openai_messages">Conversations (OpenAI messages)</option>
                  <option value="dpo_pairs">Pairs of a good and a bad answer (DPO)</option>
                  <option value="sharegpt_tools">
                    ShareGPT with tools, for trainers elsewhere
                  </option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">Name of the file</span>
                <input
                  required
                  value={datasetName}
                  onChange={(e) => setDatasetName(e.target.value)}
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">Where to</span>
                <select
                  value={dest}
                  onChange={(e) =>
                    setDest(e.target.value as "local" | "remote")
                  }
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
                >
                  <option value="local">This computer</option>
                  <option
                    value="remote"
                    disabled={machine.machines.length === 0}
                  >
                    The filesystem of a GPU machine
                  </option>
                </select>
              </label>
              <label className="space-y-1">
                <span className="font-medium text-zinc-700">
                  Model to train
                </span>
                <input
                  value={studentBase}
                  onChange={(e) => setStudentBase(nameFromLink(e.target.value))}
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
                />
              </label>
            </div>

            {dest === "remote" && (
              <label className="block space-y-1">
                <span className="font-medium text-zinc-700">
                  GPU machine
                </span>
                <MachineSelect
                  of={machine}
                  className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
                />
                {machine.lost && (
                  <span className="block text-amber-800">
                    {machine.picked?.name} is {machine.lost}. Choose another machine.
                  </span>
                )}
              </label>
            )}

            <div className="flex items-center gap-5 pt-1">
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={onlyVerified}
                  onChange={(e) => setOnlyVerified(e.target.checked)}
                />
                <span>Only runs whose check passed</span>
              </label>
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={includeReasoning}
                  onChange={(e) => setIncludeReasoning(e.target.checked)}
                />
                <span>With the model&apos;s thinking</span>
              </label>
            </div>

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
                disabled={busy || (dest === "remote" && (!instanceId || machine.lost !== ""))}
                className="rounded bg-teal-600 px-3.5 py-1.5 font-medium text-white hover:bg-teal-500 disabled:opacity-50"
              >
                {busy ? "Writing..." : "Write the file"}
              </button>
            </div>
          </form>
        ) : (
          <div className="mt-4 space-y-3 text-xs">
            <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-emerald-900">
              <p className="font-semibold">
                {counted(result.stats.exported_rows, "row")} written (
                {counted(result.bytes, "byte")}),{" "}
                {counted(result.redactions, "secret")} taken out
              </p>
              <p className="mt-1 font-mono text-[11px]">{result.path}</p>
              {result.destination === "local" && (
                <ShowFolder
                  path={result.path.replace(/[\\/][^\\/]*$/, "")}
                  className="mt-1 underline"
                />
              )}
              {result.earlier && (
                <p className="mt-1">
                  The file that had this name is kept as {result.earlier}.
                </p>
              )}
            </div>
            {result.stats.left_out.length > 0 && (
              <p className="text-amber-800">
                Left out:{" "}
                {result.stats.left_out
                  .map((one) => `${counted(one.runs, "run record")} because ${one.why}`)
                  .join(", ")}
                .
              </p>
            )}
            <div>
              {result.recipe.stages.length > 0 && (
                <p className="font-semibold text-zinc-700">
                  How to train with it
                </p>
              )}
              <p className="mt-1 text-zinc-600">{result.recipe.note}</p>
              {result.recipe.stages[0]?.axolotl_config_yaml && (
                <>
                  <div className="mt-2 flex items-center justify-between gap-3">
                    <span className="min-w-0 font-mono text-[11px]">
                      {result.recipe.stages[0].suggested_config_path}
                    </span>
                    <CopyButton
                      text={result.recipe.stages[0].axolotl_config_yaml}
                      className="shrink-0 rounded border border-zinc-300 px-2 py-0.5"
                    />
                  </div>
                  <pre className="mt-1.5 max-h-52 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-800">
                    {result.recipe.stages[0].axolotl_config_yaml}
                  </pre>
                </>
              )}
              {result.recipe.stages.length > 0 && (
                <>
                  <p className="mt-3 text-zinc-600">
                    The jobs for it on the Jobs page, and what to fill in:
                  </p>
                  <ol className="mt-1 list-decimal space-y-1 pl-5">
                    {result.recipe.stages.map((stage) => (
                      <li key={stage.stage}>
                        <span className="font-medium">{jobTitle(stage.template)}</span>
                        {Object.entries(stage.parameters).map(([name, value]) => (
                          <span key={name} className="block text-zinc-500">
                            {fieldTitle(name)}:{" "}
                            <span className="font-mono text-[11px]">{String(value)}</span>
                          </span>
                        ))}
                      </li>
                    ))}
                  </ol>
                </>
              )}
            </div>
            <div className="flex justify-end">
              <button
                type="button"
                onClick={onClose}
                className="rounded bg-zinc-900 px-3.5 py-1.5 text-white"
              >
                Done
              </button>
            </div>
          </div>
        )}
      </div>
    </ModalPortal>
  );
}
