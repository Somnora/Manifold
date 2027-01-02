"use client";

import { useState } from "react";
import Link from "next/link";
import {
  api,
  ApiError,
  type AgentRun,
  type AgentStep,
  type Brain,
  type GateableAction,
} from "@/lib/api";
import { ApprovalsPanel } from "@/components/ApprovalsPanel";
import { Asked } from "@/components/Asked";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { ShowOlder } from "@/components/ShowOlder";
import { ResumeRun } from "@/components/ResumeRun";
import { useGpuWords } from "@/lib/gpuWords";
import { type Pointed, usePointed, usePointedAt } from "@/lib/useIntoView";
import { useNewest } from "@/lib/useNewest";
import { ONCE, usePolling } from "@/lib/usePolling";
import { PageTitle } from "@/components/PageTitle";
import { Badge, StatusBadge } from "@/components/Badge";
import { formatDate } from "@/lib/format";
import { RUNS_ON } from "@/lib/runsOn";

const GATE_LABEL: Record<GateableAction, string> = {
  launch_gpu: "launches a machine",
  run_job: "runs a job",
  terminate_instance: "ends a machine",
};

const KIND_TONE: Record<Brain["kind"], string> = {
  instance: "bg-emerald-100 text-emerald-800",
  local: "bg-sky-100 text-sky-800",
  server: "bg-sky-100 text-sky-800",
  api: "bg-indigo-100 text-indigo-800",
  cli: "bg-amber-100 text-amber-800",
};

// Autopilot: a model (served on one of YOUR instances, running locally, or a
// frontier API) drives Manifold's guarded operations toward a goal. Every step
// is recorded below and on the Activity page's audit trail; budget and concurrency
// guards bind the autopilot exactly as they bind you.
export default function AutopilotPage() {
  const gpu = useGpuWords();
  const [pointed, point] = usePointed();
  const [picked, setPicked] = useState<{ ref: string; label: string } | null>(null);
  const [goal, setGoal] = useState("");
  const [maxSteps, setMaxSteps] = useState(20);
  const [tokenCap, setTokenCap] = useState("");
  const [unlimited, setUnlimited] = useState(false);
  // Which actions pause for approval: as Settings say, unless they are chosen
  // for this one run. null while Settings have not answered: then the run is
  // started without a list, and the backend goes by Settings. An empty list
  // would mean "ask me nothing".
  const { data: settings, error: settingsError } = usePolling(
    () => api.preferences(),
    ONCE,
  );
  const [chosenGates, setChosenGates] = useState<GateableAction[] | null>(null);
  const gates =
    chosenGates ??
    settings?.gateable_actions.filter(
      (a) => settings.preferences.approvals[a],
    ) ??
    null;
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  // Persistent project brief: included in every run's system prompt so a
  // goal reads as one step in the project, not an isolated command.
  // Nothing can be written before the saved one is there: leaving the empty
  // field saved it, over what somebody had written.
  const {
    data: savedBrief,
    error: briefError,
    refresh: reloadBrief,
  } = usePolling(() => api.projectBrief(), ONCE);
  const [typedBrief, setTypedBrief] = useState<string | null>(null);
  const [briefNote, setBriefNote] = useState("");

  async function saveBrief() {
    if (typedBrief === null || typedBrief.trim() === savedBrief?.content) return;
    try {
      await api.setProjectBrief(typedBrief.trim());
      reloadBrief();
      setBriefNote("saved");
      setTimeout(() => setBriefNote(""), 1500);
    } catch (err) {
      setBriefNote(
        `not saved: ${err instanceof ApiError ? err.message : String(err)}`,
      );
    }
  }

  // error/stale taken, not discarded: `(runs ?? [])` renders "No runs yet."
  // out of a request that never returned. See PollErrorBanner.
  const {
    data: newest,
    error: runsError,
    stale: runsStale,
    lastSuccess: runsLastSuccess,
    refresh,
    more,
  } = useNewest(api.autopilotRuns, 2000, { first: 50, step: 50, most: 1000 });
  const runs = newest?.runs ?? null;
  // Every model that can drive Manifold: served on a GPU instance, running
  // locally (Ollama/LM Studio), or a frontier API with a key in Settings.
  const { data: brainList, error: brainsError } = usePolling(
    () => api.brains(),
    5000,
  );
  const brains: Brain[] = (brainList ?? []).filter((b) => !b.gives_embeddings);

  // The first is proposed, and stays. When a model stopped, the next one took its place
  // without a word, and that can be a paid API.
  if (!picked && brains[0]) setPicked(brains.find((b) => b.ready) ?? brains[0]);
  const brain = picked?.ref ?? "";
  const brainGone = !!brainList && !!picked && !brains.some((b) => b.ref === brain);

  function toggleGate(action: GateableAction, on: boolean) {
    if (!gates) return;
    setChosenGates(
      on ? [...gates, action] : gates.filter((a) => a !== action),
    );
  }

  async function start(e: React.FormEvent) {
    e.preventDefault();
    setStarting(true);
    setError("");
    try {
      await api.startAutopilot({
        goal: goal.trim(),
        brain,
        max_steps: unlimited ? undefined : maxSteps,
        unlimited_steps: unlimited,
        token_budget: tokenCap ? Number(tokenCap) : undefined,
        approve_actions: gates ?? undefined,
      });
      setGoal("");
      refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* The Models page sends a visitor here with the one to use, a notification
          to the run it is about. */}
      <Asked
        keep={["brain"]}
        answers={{ brain: (ref) => setPicked({ ref, label: ref }), run: point }}
      />
      <PageTitle name="Autopilot">
        Give it a goal, and a model launches GPU machines, runs jobs and reads the
        results by itself until it is done. To work on code and files with an agent, use
        the{" "}
        <Link href="/workbench" className="text-teal-700 hover:underline">
          Workbench
        </Link>
        .
      </PageTitle>
      <section className="rounded-lg border border-zinc-200 bg-white p-4">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Start a run
        </h2>
        {brainList == null ? (
          /* Before /brains has answered - or when it cannot - "No brain
             available" plus the setup tutorial is a manufactured claim.
             During an outage it told the user to go configure things that
             may be configured perfectly. */
          <p className="mt-3 text-sm text-zinc-500">
            {brainsError
              ? `The models could not be loaded: ${brainsError}. Runs cannot start until the backend answers.`
              : "Looking for models..."}
          </p>
        ) : brains.length === 0 ? (
          <p className="mt-3 text-sm text-zinc-500">
            No model available. A run needs one that decides what to do. The ways
            to get one are listed below.
          </p>
        ) : (
          <form onSubmit={start} className="mt-3 space-y-3">
            <div className="flex flex-wrap gap-3">
              <label className="block min-w-0 text-xs font-medium text-zinc-600">
                Model
                <select
                  className="mt-1 block w-full min-w-0 max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
                  value={brain}
                  onChange={(e) =>
                    setPicked(brains.find((b) => b.ref === e.target.value) ?? picked)
                  }
                >
                  {brainGone && (
                    <option value={brain}>{picked.label} · not available now</option>
                  )}
                  {brains.map((b) => (
                    <option key={b.ref} value={b.ref}>
                      {b.label}
                      {b.ready ? "" : " · still loading"}
                    </option>
                  ))}
                </select>
              </label>
              <label className="block text-xs font-medium text-zinc-600">
                Step limit
                <span className="mt-1 flex items-center gap-2">
                  <input
                    type="number"
                    min={1}
                    max={50}
                    disabled={unlimited}
                    className="block w-24 rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm disabled:opacity-40"
                    value={maxSteps}
                    onChange={(e) => setMaxSteps(Number(e.target.value))}
                  />
                  <label
                    className="flex cursor-pointer items-center gap-1.5 text-xs font-normal text-zinc-600"
                    title="The run ends only when the agent finishes, fails, or you cancel it. What it spends on machines is still bounded by your guardrails and approval gates. What a paid API bills is bounded by a token limit alone."
                  >
                    <input
                      type="checkbox"
                      className="h-3.5 w-3.5 accent-teal-400"
                      checked={unlimited}
                      onChange={(e) => setUnlimited(e.target.checked)}
                    />
                    unlimited
                  </label>
                </span>
              </label>
              <label className="block text-xs font-medium text-zinc-600">
                Token limit (optional)
                <input
                  type="number"
                  min={1}
                  step={1}
                  className="mt-1 block w-32 rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
                  value={tokenCap}
                  onChange={(e) => setTokenCap(e.target.value)}
                />
              </label>
            </div>
            {brainGone && (
              <p className="text-xs text-amber-700">
                {picked.label} is not available now. Choose another model, or wait
                until it is back.
              </p>
            )}
            {brain.startsWith("api:") && (
              <p className="text-xs text-zinc-500">
                Each step sends the conversation so far to this company&apos;s API and is
                billed there. A token limit ends the run before that costs more than you want.
              </p>
            )}
            <textarea
              className="w-full rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
              rows={3}
              aria-label="Goal"
              placeholder='e.g. "Run the gpu-smoke job on this machine and report whether the GPU is healthy, then stop."'
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              // It is emptied when the run has started: a next goal written
              // before that would go with it.
              readOnly={starting}
              required
              minLength={4}
            />
            <p className="text-[11px] text-zinc-400">
              It knows your machines, your job templates and your limits, and
              nothing else. Say what should come out, where the data is and when
              to stop: &ldquo;Write 500 question and answer pairs from{" "}
              <span className="font-mono">datasets/scrape.jsonl</span> on the
              cheapest GPU that fits, save them to{" "}
              <span className="font-mono">outputs/qa/</span>, and end the
              machine.&rdquo; When no template fits, it can write one, which then
              stays on your Jobs page.
            </p>
            <div className="rounded border border-zinc-200 bg-zinc-50 p-2.5">
              <div className="flex items-baseline justify-between">
                <p className="text-xs font-medium text-zinc-600">
                  Project brief (saved, and read at the start of every run)
                </p>
                {briefNote && (
                  <span
                    className={`font-mono text-[11px] ${
                      briefNote === "saved" ? "text-teal-500" : "text-red-700"
                    }`}
                  >
                    {briefNote}
                  </span>
                )}
              </div>
              <textarea
                className="mt-1.5 w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
                rows={2}
                placeholder={
                  savedBrief
                    ? 'What you are working on overall, e.g. "A small model that tags film shots. The data is on the disk training-data under shots/; results go to models/."'
                    : briefError
                      ? `The saved brief could not be loaded: ${briefError}`
                      : "Loading the saved brief..."
                }
                aria-label="Project brief"
                disabled={!savedBrief}
                value={typedBrief ?? savedBrief?.content ?? ""}
                onChange={(e) => setTypedBrief(e.target.value)}
                onBlur={saveBrief}
              />
              <p className="mt-1 text-[11px] text-zinc-400">
                What stays the same from one goal to the next, so that you do not
                have to repeat it. New sessions in the Workbench read it too; those
                on this computer only if an admin was the last to save it.
              </p>
            </div>
            <div className="rounded border border-zinc-200 bg-zinc-50 p-2.5">
              <p className="text-xs font-medium text-zinc-600">
                Ask me before the agent...
              </p>
              <div className="mt-1.5 flex flex-wrap gap-x-5 gap-y-1.5">
                {(
                  Object.keys(GATE_LABEL) as GateableAction[]
                ).map((action) => (
                  <label
                    key={action}
                    className="flex cursor-pointer items-center gap-1.5 text-xs text-zinc-600"
                  >
                    <input
                      type="checkbox"
                      className="h-3.5 w-3.5 accent-teal-400"
                      disabled={!gates}
                      checked={gates?.includes(action) ?? false}
                      onChange={(e) => toggleGate(action, e.target.checked)}
                    />
                    {GATE_LABEL[action]}
                  </label>
                ))}
              </div>
              {gates?.includes("terminate_instance") && (
                <p className="mt-2 rounded border border-amber-300/40 bg-amber-50 px-2 py-1 text-[11px] text-amber-700">
                  While it waits for your answer the machine costs money, and
                  without one it is not ended. When this is off, the agent ends
                  machines by itself.
                </p>
              )}
              <p className="mt-1.5 text-[11px] text-zinc-400">
                {gates
                  ? "Defaults come from Settings. An action that is ticked waits here until you approve or deny it."
                  : settingsError
                    ? `Your defaults from Settings could not be loaded: ${settingsError} A run that is started now still follows them.`
                    : "Loading your defaults from Settings. A run that is started now still follows them."}
              </p>
            </div>
            <div className="flex items-center justify-between gap-4">
              <p className="text-xs text-zinc-400">
                It can launch GPU machines within your spending limits, run jobs, read
                logs, save results and end machines. Every step is recorded under
                Activity.
              </p>
              <button
                type="submit"
                disabled={starting || !goal.trim() || brainGone}
                className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
              >
                {starting ? "Starting..." : "Start run"}
              </button>
            </div>
          </form>
        )}
        {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
      </section>

      <ApprovalsPanel />

      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Runs
        </h2>
        {runsError && (
          <div className="mb-3">
            <PollErrorBanner
              error={runsError}
              stale={runsStale}
              lastSuccess={runsLastSuccess}
              what="run list"
            />
          </div>
        )}
        <div
          className={`space-y-3 ${runsStale ? "pointer-events-none opacity-40" : ""}`}
        >
          {runs && pointed.id && !runs.some((run) => run.id === pointed.id) && (
            <OlderRun key={pointed.id} brains={brainList ?? null} gpu={gpu} pointed={pointed} />
          )}
          {(runs ?? []).map((run) => (
            <RunCard
              key={run.id}
              run={run}
              brains={brainList ?? null}
              gpu={gpu}
              pointed={pointed}
              onChanged={refresh}
            />
          ))}
          {/* Only a fact once the list has loaded. */}
          {runs != null && runs.length === 0 && (
            <p className="rounded-lg border border-dashed border-zinc-300 p-6 text-center text-sm text-zinc-500">
              No runs yet.
            </p>
          )}
          {newest && (
            <ShowOlder shown={newest.runs.length} of={newest.total} what="runs" onMore={more} />
          )}
        </div>
      </section>

      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Models that can run it
        </h2>
        <div className="space-y-2">
          {brains.map((b: Brain) => (
            <div
              key={b.ref}
              className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-zinc-200 bg-white p-3"
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <span
                  className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium ${KIND_TONE[b.kind]}`}
                >
                  {RUNS_ON[b.kind]}
                </span>
                <span className="truncate text-sm font-medium">{b.model}</span>
              </div>
              <span className="truncate font-mono text-xs text-zinc-400" title={b.ref}>
                {b.detail || b.ref}
              </span>
            </div>
          ))}
          {brainList && brains.length === 0 && (
            <div className="rounded-lg border border-dashed border-zinc-300 p-6 text-sm text-zinc-500">
              <p className="font-medium text-zinc-600">No models found yet.</p>
              <ul className="mt-2 list-inside list-disc space-y-1 text-xs">
                <li>
                  Start one on this computer from the{" "}
                  <Link href="/models?action=runner" className="underline">
                    Models page
                  </Link>
                  , or start Ollama or LM Studio. That costs nothing.
                </li>
                <li>
                  Save the API key of Anthropic, OpenAI or Google{" "}
                  <Link href="/settings?tab=models#model-keys" className="underline">
                    under Settings
                  </Link>
                  . Its model appears here at once, and that company bills you for
                  each request.
                </li>
                <li>
                  Serve a model on a GPU machine from the{" "}
                  <Link href="/models?action=deploy" className="underline">
                    Models page
                  </Link>
                  . It appears here once it runs.
                </li>
                <li>
                  Log in to claude, codex or gemini in a terminal. It appears
                  here and uses your subscription, without an API key.
                </li>
              </ul>
            </div>
          )}
        </div>
        <p className="mt-2 text-xs text-zinc-400">
          Any of them can drive a run: one on this computer, one on a GPU
          machine, or one of a company whose key you saved.
        </p>
      </section>
    </div>
  );
}

type Card = {
  brains: Brain[] | null;
  gpu: (type: string) => string;
  pointed: Pointed;
};

// The run that a link asked for, when the list below does not reach back to it.
function OlderRun(props: Card) {
  const { data: run, error, refresh } = usePolling(
    () => api.autopilotRun(props.pointed.id),
    3000,
  );
  if (run) return <RunCard run={run} onChanged={refresh} {...props} />;
  return (
    <p className="rounded-lg border border-zinc-200 p-4 text-sm text-zinc-500">
      {error ? `That run could not be loaded: ${error}` : "Loading an older run..."}
    </p>
  );
}

function RunCard({
  run,
  brains,
  gpu,
  pointed,
  onChanged,
}: Card & { run: AgentRun; onChanged: () => void }) {
  const { ref, ring } = usePointedAt<HTMLDivElement>(run.id, pointed);
  const [open, setOpen] = useState(false);
  const [notCancelled, setNotCancelled] = useState("");

  async function cancel() {
    setNotCancelled("");
    try {
      await api.cancelAutopilot(run.id);
    } catch (err) {
      setNotCancelled(err instanceof ApiError ? err.message : String(err));
    }
    onChanged();
  }

  return (
    <div ref={ref} className={`rounded-lg border border-zinc-200 bg-white p-4 ${ring}`}>
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          {/* A run that only ever READ things did not accomplish anything,
              whatever its closing summary claims. Showing it as plain
              "succeeded" is how a fabricated answer came to wear the same
              green as a run that launched a GPU and cleaned up after
              itself. The status is still shown - it is true that the loop
              ended cleanly - but it no longer stands alone. */}
          {run.status === "succeeded" && run.effect === "no_effect" ? (
            <>
              <Badge label="no action taken" tone="zinc" />
              <span className="shrink-0 text-xs text-zinc-400">
                (ended cleanly)
              </span>
            </>
          ) : (
            <StatusBadge status={run.status} />
          )}
          {/* The expensive shape: it started a machine that nobody has
              stopped since, and the idle timer has not either. */}
          {run.status !== "running" &&
            (run.still_on ?? []).map((machine) => {
              const badge = (
                <Badge
                  tone="amber"
                  label={
                    `still on: ${gpu(machine.instance_type)}` +
                    (machine.hourly_rate_usd == null
                      ? ""
                      : `, $${machine.hourly_rate_usd.toFixed(2)}/h`)
                  }
                />
              );
              // To its card, which ends it. One that is still being made has none.
              return machine.instance_id ? (
                <Link
                  key={machine.launch_id}
                  href={`/?machine=${encodeURIComponent(machine.instance_id)}`}
                  title="Show the machine"
                  className="shrink-0 hover:underline"
                >
                  {badge}
                </Link>
              ) : (
                <span key={machine.launch_id} className="shrink-0">
                  {badge}
                </span>
              );
            })}
          <span className="truncate text-sm font-medium">{run.goal}</span>
        </div>
        <div className="flex shrink-0 items-center gap-3 text-xs text-zinc-500">
          <span>
            {run.steps_taken}/{run.max_steps === 0 ? "∞" : run.max_steps}{" "}
            steps
          </span>
          {run.tokens_used != null && (
            <span
              title={
                run.tokens_estimated
                  ? "Partly estimated: the model did not say how many it used."
                  : undefined
              }
            >
              {run.tokens_estimated && "~"}
              {run.tokens_used.toLocaleString()}
              {run.token_budget != null && ` of ${run.token_budget.toLocaleString()}`} tokens
            </span>
          )}
          <span>{formatDate(run.created_at)}</span>
          {run.status === "running" && (
            <button
              onClick={cancel}
              className="rounded border border-red-200 px-2 py-0.5 font-medium text-red-700 hover:bg-red-50"
            >
              Cancel
            </button>
          )}
          <button
            onClick={() => setOpen((s) => !s)}
            className="rounded border border-zinc-300 px-2 py-0.5 hover:bg-zinc-50"
          >
            {open ? "Hide steps" : "Steps"}
          </button>
        </div>
      </div>

      <p className="mt-1 text-xs text-zinc-400">
        model: <span className="font-mono">{run.brain_model}</span>
      </p>
      {run.summary && (
        /* The success tint only for a success that DID something. A refusal
           ("No GPU launched; no spend incurred. Reason: ...") used to render
           in the same green as a run that launched a GPU and cleaned up -
           the closing summary wearing a verdict the run did not earn. And
           pre-wrap: summaries arrive with real newlines, which collapsed
           into a single wall of text. */
        <p
          className={`mt-2 whitespace-pre-wrap rounded px-3 py-2 text-sm ${
            run.status === "succeeded" && run.effect !== "no_effect"
              ? "bg-emerald-50 text-emerald-900"
              : "bg-zinc-100 text-zinc-700"
          }`}
        >
          {run.summary}
        </p>
      )}
      {/* It may go on and cost money, so a Cancel that did not work is said. */}
      {notCancelled && run.status === "running" && (
        <p className="mt-2 text-xs text-red-700">Not cancelled: {notCancelled}</p>
      )}
      {run.error && (
        <p className="mt-2 whitespace-pre-wrap rounded bg-red-50 px-3 py-2 text-xs text-red-800">
          {run.error}
        </p>
      )}
      {["failed", "cancelled", "exhausted"].includes(run.status) && (
        <ResumeRun run={run} brains={brains} onChanged={onChanged} />
      )}

      {open && <RunSteps runId={run.id} live={run.status === "running"} />}
    </div>
  );
}

const RESULT_SHOWN = 600; // characters

function StepResult({ text }: { text: string }) {
  const [whole, setWhole] = useState(false);
  const left = whole ? 0 : text.length - RESULT_SHOWN;
  return (
    <div className="mt-1 text-zinc-500">
      <p className="max-h-24 overflow-y-auto break-all font-mono">
        → {left > 0 ? `${text.slice(0, RESULT_SHOWN)}…` : text}
      </p>
      {left > 0 && (
        <button
          type="button"
          onClick={() => setWhole(true)}
          className="mt-1 text-zinc-500 underline hover:text-zinc-800"
        >
          Show the other {left} characters
        </button>
      )}
    </div>
  );
}

// The step list, mounted only while expanded. Replaces a raw
// setInterval(load, 1500) with no in-flight guard and no document.hidden
// check - and /autopilot/runs/{id} returns the ENTIRE untruncated step
// history each time, growing monotonically, which made it the heaviest
// unguarded poll in the app. Mounting on expand gives usePolling's
// immediate first tick, so a finished run's steps appear at once instead
// of "No steps yet." for a full interval.
function RunSteps({ runId, live }: { runId: string; live: boolean }) {
  const { data, error } = usePolling(
    () => api.autopilotRun(runId),
    live ? 1500 : 3_600_000,
  );
  const steps: AgentStep[] | null = data?.steps ?? null;
  if (steps === null) {
    return (
      <p className="mt-3 text-xs text-zinc-400">
        {error ? `Steps unavailable (${error}).` : "Loading steps..."}
      </p>
    );
  }
  return (
    <ol className="mt-3 space-y-2">
      {steps.map((s) => (
        <li
          key={s.seq}
          className="rounded border border-zinc-100 bg-zinc-50 p-2 text-xs"
        >
          <div className="flex items-center gap-2">
            <span className="font-mono text-zinc-400">#{s.seq}</span>
            <span className="font-mono font-medium text-zinc-800">
              {s.action}
            </span>
            {"error" in s.result && (
              <span className="rounded bg-red-100 px-1.5 text-red-800">
                {"cut_short" in s.result ? "cut short" : "refused"}
              </span>
            )}
          </div>
          {s.thought && (
            <p className="mt-1 italic text-zinc-500">{s.thought}</p>
          )}
          {Object.keys(s.args).length > 0 && (
            <p className="mt-1 break-all font-mono text-zinc-600">
              {JSON.stringify(s.args)}
            </p>
          )}
          <StepResult text={JSON.stringify(s.result)} />
        </li>
      ))}
      {steps.length === 0 && (
        <p className="text-xs text-zinc-400">No steps yet.</p>
      )}
    </ol>
  );
}
