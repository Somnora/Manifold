"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import {
  api,
  ApiError,
  type Brain,
  type ExternalClientConfig,
  type ExternalClientName,
  type GatewaySummaryRow,
  type ModelPlanCandidate,
  type ModelPlanRequest,
  type ModelPlanResponse,
  type EngineChoice,
  type Volume,
} from "@/lib/api";
import { namesJobs } from "@/lib/jobGoals";
import { regionOfZone, volumeBlocker } from "@/lib/volumes";
import { ONCE, usePolling } from "@/lib/usePolling";
import { isListed, serversNow } from "@/lib/modelServers";
import { AddThisKey } from "@/components/AddThisKey";
import { WithLinks } from "@/components/WithLinks";
import { CopyButton } from "@/components/CopyButton";
import { ModalPortal } from "@/components/ModalPortal";
import { ModelServersDialog } from "@/components/ModelServersDialog";
import { ModelShelf as Shelf } from "@/components/ModelShelf";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { HubDownload } from "@/components/HubDownload";
import { OwnItLocallyPanel } from "@/components/OwnItLocallyPanel";
import { StartRunner, type RunnerChoice } from "@/components/StartRunner";
import { ShootoutCapsulesPanel } from "@/components/ShootoutCapsulesPanel";
import { Asked, remember } from "@/components/Asked";
import { RUNS_ON } from "@/lib/runsOn";
import { PageTitle } from "@/components/PageTitle";
import { useTerminalDock } from "@/components/TerminalDock";
import { cloudName, formatMoney } from "@/lib/format";
import { modelName, nameFromLink } from "@/lib/modelName";
import { requestName, servesRequests } from "@/lib/approvalCard";
import { useWhere } from "@/lib/gpuWords";
import { useUsualCloud } from "@/lib/useClouds";

type HubTab = "models" | "local" | "evals";

const CLIENT_TABS: { id: ExternalClientName; label: string }[] = [
  { id: "claude-code", label: "Claude Code" },
  { id: "codex", label: "Codex CLI" },
  { id: "opencode", label: "OpenCode" },
  { id: "aider", label: "Aider" },
  { id: "cursor", label: "Cursor" },
  { id: "curl", label: "curl" },
];

export default function ModelsHubPage() {
  const [tab, setTab] = useState<HubTab>("models");
  const [showDeploy, setShowDeploy] = useState(false);
  const [connectModel, setConnectModel] = useState<string | null>(null);
  const [extras, setExtras] = useState<{ instanceId: string; model: string } | null>(null);
  // What the form for a new local runner starts with. null: it is closed.
  const [runnerForm, setRunnerForm] = useState<RunnerChoice | null>(null);
  const { dockPanel, openChat, openModelShell } = useTerminalDock();

  // A model on a machine is talked to on that machine, where it has tools.
  function chatWith(b: Brain) {
    const [machine, port] = b.ref.replace(/^instance:/, "").split(":");
    if (b.kind !== "instance") openChat(b.ref, b.model.split("/").pop() || b.model);
    else
      dockPanel("chat", machine,
        instances?.find((i) => i.id === machine)?.name || machine,
        port ? Number(port) : undefined);
  }

  const {
    data: brains,
    error: brainsErr,
    stale: brainsStale,
    lastSuccess: brainsLast,
    refresh: refreshBrains,
  } = usePolling(() => api.brains(), 4000);
  const { data: servers, refresh: refreshServers } = usePolling(
    async () => serversNow(await api.tasks(), Date.now()),
    4000,
  );
  const { data: gwMetrics } = usePolling(() => api.gatewayMetrics(100), 6000);
  const { data: instances } = usePolling(() => api.instances(), 6000);
  const {
    data: localRunners,
    error: lrErr,
    stale: lrStale,
    lastSuccess: lrLast,
    refresh: refreshRunners,
  } = usePolling(() => api.localRunners(), 5000);
  // The model that a link of the Jobs page names.
  const [deployModel, setDeployModel] = useState("");
  const [deployWith, setDeployWith] = useState("");
  const [deployFrom, setDeployFrom] = useState("");

  const [actionErr, setActionErr] = useState("");

  const notYet = (servers ?? []).filter((t) => !isListed(t, brains ?? []));

  const metricsByModel: Record<string, GatewaySummaryRow> = {};
  for (const row of gwMetrics?.summary ?? []) {
    if (row.resolved_model) {
      metricsByModel[row.resolved_model] = row;
    }
  }
  const speedOf = (b: Brain) =>
    b.observed_tok_per_sec ?? metricsByModel[b.model]?.avg_tokens_per_sec ?? null;
  const firstWordOf = (b: Brain) => metricsByModel[b.model]?.avg_ttft_ms ?? null;
  // A column in which no model has a value is left out: it would only hold dashes.
  const known = {
    context: (brains ?? []).some((b) => b.context_length != null),
    firstWord: (brains ?? []).some((b) => firstWordOf(b) != null),
    speed: (brains ?? []).some((b) => speedOf(b) != null),
    price: (brains ?? []).some((b) => b.hourly_cost_usd != null),
  };

  async function endRunner(end: (id: string) => Promise<unknown>, id: string) {
    setActionErr("");
    try {
      await end(id);
      refreshRunners();
      refreshBrains();
    } catch (e) {
      setActionErr(e instanceof ApiError ? e.message : String(e));
    }
  }

  function runnerStarted() {
    setRunnerForm(null);
    remember("tab", "models");
    refreshRunners();
    refreshBrains();
  }

  return (
    <div className="space-y-6">
      <Asked
        keep={["tab"]}
        answers={{
          tab: (asked) =>
            setTab(asked === "evals" || asked === "local" ? asked : "models"),
          action: (asked) => {
            if (asked === "deploy") setShowDeploy(true);
            else if (asked === "connect") setConnectModel("");
            else if (asked === "runner") setRunnerForm({});
          },
          model: setDeployModel,
          engine: setDeployWith,
          filesystem: setDeployFrom,
        }}
      />
      <div className="flex flex-wrap items-center justify-between gap-4">
        <PageTitle name="Models">
          Every model you can use: on GPU machines, on this computer, or from a
          company&rsquo;s API.
        </PageTitle>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setConnectModel("")}
            className="rounded border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50"
          >
            Connect Any Agent
          </button>
          <button
            type="button"
            onClick={() => setRunnerForm({})}
            className="rounded border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-800 hover:bg-zinc-50"
          >
            + Run on this computer
          </button>
          <button
            type="button"
            onClick={() => setShowDeploy(true)}
            data-testid="deploy-any-model-btn"
            className="rounded bg-zinc-900 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-zinc-800"
          >
            + Deploy Any Model
          </button>
        </div>
      </div>

      <div className="flex w-fit overflow-hidden rounded border border-zinc-300 bg-white text-xs">
        {(
          [
            ["models", "All models"],
            ["local", "On this computer"],
            ["evals", "Comparisons & run records"],
          ] as [HubTab, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => remember("tab", key)}
            className={`px-4 py-1.5 ${
              tab === key
                ? "bg-zinc-900 text-white"
                : "text-zinc-600 hover:bg-zinc-50"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {actionErr && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
          {actionErr}
        </p>
      )}

      {tab === "models" && (
        <div className="space-y-6">
          <PollErrorBanner
            error={brainsErr}
            stale={brainsStale}
            lastSuccess={brainsLast}
            what="live model inventory"
          />

          <section className="overflow-hidden rounded-lg border border-zinc-200 bg-white">
            <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-50 px-4 py-2.5">
              <h2 className="text-xs font-semibold uppercase tracking-wide text-zinc-600">
                Models you can use now {brains ? `(${brains.length})` : "(—)"}
              </h2>
              <button
                type="button"
                onClick={refreshBrains}
                className="text-xs text-zinc-500 hover:text-zinc-900"
              >
                Refresh
              </button>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="border-b border-zinc-100 bg-zinc-50/50 text-left uppercase tracking-wide text-zinc-500">
                  <tr>
                    <th className="px-4 py-2 font-medium">Model</th>
                    <th className="px-3 py-2 font-medium">Runs on</th>
                    {known.context && (
                      <th className="px-3 py-2 text-right font-medium" title="How many tokens it can read at once">Context</th>
                    )}
                    {known.firstWord && (
                      <th className="px-3 py-2 text-right font-medium" title="Time until the first word of an answer">First word</th>
                    )}
                    {known.speed && (
                      <th className="px-3 py-2 text-right font-medium" title="Tokens written per second">Tokens/s</th>
                    )}
                    {known.price && (
                      <th className="px-3 py-2 text-right font-medium">$/hr</th>
                    )}
                    <th className="px-3 py-2 font-medium">Status</th>
                    <th className="px-4 py-2 text-right font-medium">
                      Actions
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100">
                  {(brains ?? []).map((b: Brain) => {
                    const tps = speedOf(b);
                    const ttft = firstWordOf(b);
                    const instId =
                      b.kind === "instance"
                        ? b.ref.replace(/^instance:/, "").split(":")[0]
                        : null;

                    return (
                      <tr key={b.ref} className="hover:bg-zinc-50">
                        <td className="px-4 py-2.5">
                          <div className="font-mono font-medium text-zinc-900">
                            {b.model}
                          </div>
                          <div className="font-mono text-[10px] text-zinc-400" title={b.ref}>
                            {(b.kind === "instance" && b.detail) || b.ref}
                          </div>
                        </td>
                        <td className="px-3 py-2.5">
                          {b.engine && (
                            <span className="mr-1.5 rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] text-zinc-700">
                              {b.engine}
                            </span>
                          )}
                          <span className="text-[11px] text-zinc-500">{RUNS_ON[b.kind]}</span>
                          {b.quantization && (
                            <span className="ml-1.5 font-mono text-[10px] text-zinc-400">
                              {b.quantization}
                            </span>
                          )}
                          {b.gives_embeddings && (
                            <span className="ml-1.5 text-[11px] text-zinc-500">
                              · gives embeddings only
                            </span>
                          )}
                        </td>
                        {known.context && (
                          <td
                            className="px-3 py-2.5 text-right font-mono text-zinc-600"
                            title={b.raise_context ?? undefined}
                          >
                            {b.context_length != null
                              ? `${Math.round(b.context_length / 1024)}K`
                              : "—"}
                          </td>
                        )}
                        {known.firstWord && (
                          <td className="px-3 py-2.5 text-right font-mono text-zinc-600">
                            {ttft != null ? `${Math.round(ttft)}ms` : "—"}
                          </td>
                        )}
                        {known.speed && (
                          <td className="px-3 py-2.5 text-right font-mono text-zinc-600">
                            {tps != null ? `${tps.toFixed(1)}` : "—"}
                          </td>
                        )}
                        {known.price && (
                          <td className="px-3 py-2.5 text-right font-mono text-zinc-600">
                            {b.hourly_cost_usd != null
                              ? formatMoney(b.hourly_cost_usd)
                              : "—"}
                          </td>
                        )}
                        <td className="px-3 py-2.5">
                          {b.ready ? (
                            <span className="rounded bg-emerald-100 px-1.5 py-0.5 font-mono text-[10px] font-medium text-emerald-800">
                              ready
                            </span>
                          ) : (
                            <span className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-[10px] font-medium text-amber-800">
                              loading
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-2.5 text-right">
                          <div className="flex justify-end gap-1.5">
                            {servesRequests(b) ? (
                              <>
                                {!b.gives_embeddings && (
                                  <>
                                    <button
                                      type="button"
                                      onClick={() => chatWith(b)}
                                      title="Talk to it, below this page"
                                      className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] font-medium text-zinc-800 hover:bg-zinc-100"
                                    >
                                      Chat
                                    </button>
                                    <Link
                                      href={`/workbench?model=${encodeURIComponent(requestName(b))}`}
                                      className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] font-medium text-zinc-800 hover:bg-zinc-100"
                                    >
                                      Workbench
                                    </Link>
                                  </>
                                )}
                                <button
                                  type="button"
                                  onClick={() =>
                                    setConnectModel(
                                      requestName(b),
                                    )
                                  }
                                  className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] text-zinc-700 hover:bg-zinc-100"
                                >
                                  Connect
                                </button>
                                <button
                                  type="button"
                                  onClick={() =>
                                    openModelShell(
                                      requestName(b),
                                    )
                                  }
                                  className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] text-zinc-700 hover:bg-zinc-100"
                                >
                                  Terminal
                                </button>
                              </>
                            ) : (
                              <Link
                                href={`/autopilot?brain=${encodeURIComponent(b.ref)}`}
                                title={
                                  b.kind === "api"
                                    ? "It can drive Autopilot. For agent sessions and other programs, allow it under Settings, Keys for models."
                                    : "It can drive Autopilot with your login. It cannot answer other agents."
                                }
                                className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] font-medium text-zinc-800 hover:bg-zinc-100"
                              >
                                Autopilot
                              </Link>
                            )}
                            {instId && (
                              <button
                                type="button"
                                onClick={() => setExtras({ instanceId: instId, model: b.model })}
                                className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] text-zinc-700 hover:bg-zinc-100"
                              >
                                LoRAs / Endpoints
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                  {notYet.map((t) => (
                    <tr key={t.id} data-testid="server-not-yet">
                      <td className="px-4 py-2.5">
                        <div className="font-mono font-medium text-zinc-900">
                          {t.serves}
                        </div>
                        <div className="font-mono text-[10px] text-zinc-400">
                          {t.template}
                        </div>
                      </td>
                      <td
                        colSpan={1 + Object.values(known).filter(Boolean).length}
                        className={`break-words px-3 py-2.5 ${t.status === "failed" ? "text-red-700" : "text-zinc-600"}`}
                      >
                        {namesJobs((t.status === "failed" ? t.error : t.waiting_reason) ?? "—")}
                      </td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-medium ${
                            t.status === "failed"
                              ? "bg-red-100 text-red-800"
                              : "bg-amber-100 text-amber-800"
                          }`}
                        >
                          {t.status === "failed"
                            ? "ended"
                            : t.status === "queued"
                              ? "waiting"
                              : "running"}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-right">
                        <Link
                          href="/jobs"
                          className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] font-medium text-zinc-800 hover:bg-zinc-100"
                        >
                          Its job
                        </Link>
                      </td>
                    </tr>
                  ))}
                  {brains !== null &&
                    servers !== null &&
                    !notYet.length &&
                    !brains.some(servesRequests) && (
                    <tr>
                      <td
                        colSpan={8}
                        className="px-4 py-8 text-center text-sm text-zinc-500"
                      >
                        No models serving yet. Click &ldquo;+ Deploy Any
                        Model&rdquo; or start one on this computer.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>

          <section className="rounded-lg border border-zinc-200 bg-white p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-zinc-900">
                  Models Manifold runs on this computer
                </h2>
                <p className="text-xs text-zinc-500">
                  Free, with MLX or llama.cpp. Only this computer can reach them.
                </p>
              </div>
              <div className="flex items-center gap-2 text-xs">
                {localRunners &&
                  Object.entries(localRunners.engines).map(([eng, info]) => (
                    <span
                      key={eng}
                      className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                        info.available
                          ? "bg-emerald-50 text-emerald-800"
                          : "bg-zinc-100 text-zinc-400"
                      }`}
                    >
                      {eng}: {info.available ? "ready" : "not installed"}
                    </span>
                  ))}
              </div>
            </div>

            <div className="mt-3">
              <PollErrorBanner
                error={lrErr}
                stale={lrStale}
                lastSuccess={lrLast}
                what="local runners"
              />
            </div>

            {localRunners && localRunners.runners.length === 0 ? (
              <p className="mt-3 text-xs text-zinc-500">
                None is running. Start one with &ldquo;+ Run on this
                computer&rdquo;.
              </p>
            ) : (
              <div className="mt-3 space-y-2">
                {(localRunners?.runners ?? []).map((r) => {
                  const brain = brains?.find((b) => b.ref === r.brain_ref);
                  // Its program runs from the start; it answers later.
                  const state =
                    r.status !== "running"
                      ? r.status
                      : !brain
                        ? "starting"
                        : brain.ready
                          ? "ready"
                          : "loading";
                  return (
                  <div
                    key={r.id}
                    className="flex flex-wrap items-center justify-between gap-3 rounded border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs"
                  >
                    <div>
                      <span className="font-mono font-semibold text-zinc-900">
                        {r.served_model}
                      </span>
                      <span className="ml-2 rounded bg-zinc-200 px-1.5 py-0.5 font-mono text-[10px]">
                        {r.engine}
                      </span>
                      <span className="ml-2 font-mono text-[11px] text-zinc-500">
                        {r.base_url} · {state}
                        {r.no_thinking && " · answers without thinking first"}
                      </span>
                    </div>
                    {r.status === "running" ? (
                      <div className="flex gap-2">
                        {brain?.ready && !brain.gives_embeddings && (
                          <button
                            type="button"
                            onClick={() => chatWith(brain)}
                            title="Talk to it, below this page"
                            className="rounded border border-zinc-300 bg-white px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-50"
                          >
                            Chat
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => endRunner(api.stopLocalRunner, r.id)}
                          className="rounded border border-red-300 bg-white px-2.5 py-1 text-xs text-red-700 hover:bg-red-50"
                        >
                          Stop
                        </button>
                      </div>
                    ) : (
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() =>
                            setRunnerForm({
                              engine: r.engine,
                              model: r.model,
                              ctxSize: r.context_length ?? undefined,
                              noThinking: r.no_thinking,
                            })
                          }
                          className="rounded border border-zinc-300 bg-white px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-50"
                        >
                          Start again
                        </button>
                        <button
                          type="button"
                          title="Take it from this list. The model stays on this computer."
                          onClick={() => endRunner(api.removeLocalRunner, r.id)}
                          className="px-1 text-xs text-zinc-500 underline hover:text-zinc-900"
                        >
                          Remove
                        </button>
                      </div>
                    )}
                    {(state === "starting" || state === "loading") &&
                      r.model.includes("/") && (
                        <p className="w-full text-zinc-500">
                          A model that is not on this computer yet is downloaded
                          first. That can take minutes, and the server does not
                          say how far it is.
                        </p>
                      )}
                    {r.status === "failed" && (
                      <div className="w-full space-y-1">
                        <p className="break-words text-red-700">
                          {r.reason ?? "It ended and printed nothing."}
                        </p>
                        {r.log_tail.length > 0 && (
                          <details className="text-zinc-500">
                            <summary className="cursor-pointer">
                              What it printed last
                            </summary>
                            <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap break-all rounded bg-zinc-950 p-2 font-mono text-[11px] text-zinc-800">
                              {r.log_tail.join("\n")}
                            </pre>
                          </details>
                        )}
                      </div>
                    )}
                  </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      )}

      {tab === "local" && (
        <div className="space-y-4">
          <HubDownload />
          <OwnItLocallyPanel
            instances={instances}
            onModelsPage
            onStarted={runnerStarted}
          />
        </div>
      )}

      {tab === "evals" && <ShootoutCapsulesPanel />}

      {showDeploy && (
        <DeployModelWizard
          asked={deployModel}
          engine={deployWith}
          filesystem={deployFrom}
          onClose={() => {
            setShowDeploy(false);
            setDeployModel("");
            setDeployWith("");
            setDeployFrom("");
          }}
          onDeployed={() => {
            setShowDeploy(false);
            setDeployModel("");
            setDeployWith("");
            setDeployFrom("");
            remember("tab", "models");
            refreshServers();
            refreshBrains();
          }}
        />
      )}

      {connectModel !== null && (
        <ConnectAgentModal
          initialModel={connectModel}
          onClose={() => setConnectModel(null)}
        />
      )}

      {runnerForm && (
        <StartRunner
          choice={runnerForm}
          onClose={() => setRunnerForm(null)}
          onStarted={runnerStarted}
        />
      )}

      {extras && (
        <ModelServersDialog
          {...extras}
          onClose={() => setExtras(null)}
          onChanged={refreshBrains}
        />
      )}
    </div>
  );
}

function candidateRegions(c: ModelPlanCandidate | null | undefined): string[] {
  if (!c) return [];
  const cap = c.regions_with_capacity ?? [];
  if (cap.length > 0) return cap;
  const offered = c.regions_offered ?? [];
  if (offered.length > 0) return offered;
  return c.region ? [c.region] : [];
}

// A machine that is running already: nothing is launched for the model.
const runsAlready = (c: ModelPlanCandidate | null | undefined) =>
  Boolean(c?.instance_id) &&
  (c?.kind === "existing" || c?.source === "connected");

const ENGINE_NAMES: Record<string, string> = {
  vllm: "vLLM",
  sglang: "SGLang",
  llamacpp: "llama.cpp",
};

const SHOWN_MACHINES = 8;

const FIT_WORDS: Record<string, string> = {
  fits: "fits",
  tight: "just fits",
  no: "too small",
  unknown: "cannot tell",
};
const fitWords = (verdict: string | null | undefined) =>
  verdict ? (FIT_WORDS[verdict] ?? verdict) : "no machine chosen";

// What the machine's card and the audit log say, unless another purpose is typed.
const PURPOSES = {
  agent: "Model for a coding agent",
  swarm: "Model for many agents",
  chat: "Model to chat with",
};

function DeployModelWizard({
  asked: askedModel,
  engine: askedEngine,
  filesystem: isOn,
  onClose,
  onDeployed,
}: {
  asked: string;
  engine: string;
  // Where the asked model is, when it is one of one's own.
  filesystem: string;
  onClose: () => void;
  onDeployed: () => void;
}) {
  const where = useWhere();
  const usualCloud = useUsualCloud();
  const [enginePref, setEnginePref] = useState<EngineChoice>(
    askedEngine === "sglang" || askedEngine === "llamacpp" ? askedEngine : "auto",
  );
  // Each program has models of its own (Phase 611): the ones for vLLM stood here
  // also for whoever had chosen llama.cpp, which runs none of them.
  const { data: shelf } = usePolling(() => api.modelShelf(enginePref), ONCE, enginePref);
  // Until somebody types, the first one of the shelf stands in the form.
  const first = shelf?.presets.find((p) => p.recommended);
  const [typed, setModelId] = useState<string | null>(askedModel || null);
  const modelId = typed ?? first?.model_id ?? "";
  const [workload, setWorkload] = useState<"agent" | "swarm" | "chat">("agent");
  const [targetCtx, setTargetCtx] = useState<number>(32768);
  const [providerFilter, setProviderFilter] = useState<
    "all" | "lambda" | "gcp" | "shadeform"
  >("all");
  const [enableLora, setEnableLora] = useState(false);
  // The model whose own code may run. A yes is for that model, not for the next.
  const [codeAllowedFor, setCodeAllowedFor] = useState("");
  const allowCode = codeAllowedFor !== "" && codeAllowedFor === modelName(modelId);
  const [purpose, setPurpose] = useState<string | null>(null);  // null: not typed
  // A plan belongs to what it was asked for, and the launch sends the same.
  // It used to stay when the form was changed: 7B and $1.29 were on the page
  // while another model was sent.
  // It is on one filesystem, and only a machine with that one can read it.
  const own = modelName(modelId).startsWith("/");
  const asked: ModelPlanRequest = {
    model_id: modelName(modelId),
    workload,
    target_context: targetCtx,
    engine_preference: enginePref,
    provider: providerFilter,
    enable_lora: enableLora,
    allow_remote_code: allowCode,
    ...(own && isOn && modelId === askedModel ? { filesystem: isOn } : {}),
  };
  const askedFor = JSON.stringify(asked);
  const [planned, setPlanned] = useState<{
    askedFor: string;
    model: string;
    plan: ModelPlanResponse;
    usual: string | undefined;
  } | null>(null);
  const plan = planned?.askedFor === askedFor ? planned.plan : null;
  // In a small window the machines came up below the edge of the form, and the button
  // seemed to do nothing.
  const found = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (planned) found.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [planned]);
  // Said about the model, so it stays while the rest of the form is changed.
  const repoCode = planned?.model === asked.model_id ? planned.plan : null;
  const [selectedCand, setSelectedCand] = useState<ModelPlanCandidate | null>(
    null,
  );
  const [pickedRegion, setPickedRegion] = useState("");
  // null: nothing chosen, so one of the region is used if there is one.
  const [pickedFs, setPickedFs] = useState<string | null>(null);
  // A cloud is asked only when one of its machines is chosen: for somebody
  // without an account there that is an error, and it was asked again and again.
  const lambda = selectedCand?.provider === "lambda";
  const google = selectedCand?.provider === "gcp";
  const { data: filesystems, error: filesystemsError } = usePolling(
    async () => (lambda ? api.filesystems() : []),
    ONCE,
    lambda ? "lambda" : "",
  );
  const { data: sshKeys, refresh: askForKeys } = usePolling(
    async () => (lambda ? api.sshKeys() : null),
    ONCE,
    lambda ? "lambda" : "",
  );
  const { data: volumes, error: volumesError } = usePolling(
    async () => (google ? (await api.volumes()).volumes : []),
    ONCE,
    google ? "gcp" : "",
  );
  const volumeUnfit = (v: Volume) =>
    volumeBlocker(v) ??
    (candidateRegions(selectedCand).includes(v.zone)
      ? null
      : "this machine is not offered there");
  const storageHere =
    lambda
      ? (filesystems ?? []).filter(
          (fs) => !pickedRegion || fs.region === pickedRegion,
        )
      : [];
  const storage = google
    ? ((volumes ?? []).find(
        (v) =>
          (v.name === pickedFs || (own && pickedFs === null)) &&
          v.zone === pickedRegion &&
          !volumeUnfit(v),
      )?.name ?? "")
    : pickedFs === "" || storageHere.some((fs) => fs.name === pickedFs)
      ? (pickedFs ?? "")
      : (storageHere[0]?.name ?? "");
  const [planning, setPlanning] = useState(false);
  const [deploying, setDeploying] = useState(false);
  const [err, setErr] = useState("");

  function pickCandidate(
    c: ModelPlanCandidate | null,
    usual = planned?.usual,
    found = planned?.plan.model?.filesystem,
  ) {
    setSelectedCand(c);
    const regions = candidateRegions(c);
    // The zone that somebody named for Google (Phase 566). Else: its zones come
    // sorted, and the price is that of one region.
    const priced = regions.find(
      (r) => regionOfZone(r) === c?.price_basis_region,
    );
    setPickedRegion(
      regions.find((r) => c?.provider === "gcp" && r === usual) ??
        priced ??
        regions[0] ??
        "",
    );
    setPickedFs(asked.filesystem ?? found ?? null);
  }

  async function compilePlan() {
    setErr("");
    setPlanning(true);
    setPlanned(null);
    setSelectedCand(null);
    setPickedRegion("");
    setPickedFs(null);
    try {
      const res = await api.planModel(asked);
      const list = res.candidates ?? [];
      const usual = list.some((c) => c.provider === "gcp")
        ? (await api.regions("gcp").catch(() => [])).find((r) => r.usual)?.code
        : undefined;
      setPlanned({ askedFor, model: asked.model_id, plan: res, usual });
      // Without a machine that can do it none is picked: the cheapest one that is
      // too small stood there chosen, with its price on top.
      const best = res.choose_machine ? null : (res.hardware ?? null);
      const listed = list.find(
        (c) =>
          c.provider === best?.provider &&
          c.instance_type === best?.instance_type &&
          c.instance_id === best?.instance_id,
      );
      pickCandidate(best && (listed ?? best), usual, res.model?.filesystem);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally {
      setPlanning(false);
    }
  }

  const chosen = selectedCand ?? (plan?.choose_machine ? null : plan?.hardware);
  // Whether its button can be pressed. A machine that somebody chose counts also when
  // how large the model is could only be guessed.
  const canRun = plan?.choose_machine
    ? selectedCand !== null && selectedCand.verdict !== "no" && !selectedCand.blocked
    : plan?.deployable;
  // What the plan itself warns of is not said a second time about its machine.
  const notes = (chosen?.notes ?? []).filter(
    (note) => !plan?.warnings?.some((warning) => warning.includes(note)),
  );
  // A machine that cannot hold the model is no choice: for a large model such rows
  // filled the list. Counted below it, and listed when there is nothing else.
  const tooSmall = plan?.candidates?.filter((c) => c.verdict === "no") ?? [];
  const holds = plan?.candidates?.filter((c) => c.verdict !== "no") ?? [];
  const listed = holds.length > 0 ? holds : tooSmall;
  const smallAndOn = tooSmall.filter(runsAlready).length;
  // Until they are there, "None" stands in the list: a machine launched then had no
  // filesystem, and one cannot be attached later.
  const askingForStorage =
    lambda && !runsAlready(chosen) && !filesystems && !filesystemsError;
  const withoutItsDisk =
    own && (lambda || google) && !runsAlready(chosen) && !askingForStorage && !storage;

  async function deploy() {
    if (!plan) return;
    setErr("");
    setDeploying(true);
    try {
      const hw = chosen;
      const resolvedRegion =
        pickedRegion || candidateRegions(hw)[0] || undefined;
      await api.deployModel({
        model_id: asked.model_id,
        purpose: purpose?.trim() || PURPOSES[workload],
        workload,
        target_context: targetCtx,
        engine_preference: enginePref,
        enable_lora: enableLora,
        allow_remote_code: allowCode,
        ...(runsAlready(hw)
          ? { target_instance_id: hw?.instance_id ?? undefined }
          : {
              auto_launch: true,
              provider: hw?.provider,
              instance_type: hw?.instance_type,
              ...(resolvedRegion ? { region: resolvedRegion } : {}),
              ...(storage ? { filesystem: storage } : {}),
            }),
      });
      onDeployed();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally {
      setDeploying(false);
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="deploy-wizard-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={onClose} />
      <div className="relative z-10 flex max-h-[88vh] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-zinc-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-50 px-5 py-3.5">
          <div>
            <h2
              id="deploy-wizard-title"
              className="text-sm font-semibold text-zinc-900"
            >
              Deploy Any Model
            </h2>
            <p className="text-xs text-zinc-500">
              Works out how much GPU memory the model needs, picks the program
              that runs it, and lists the machines that fit, best first.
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
          <div className="space-y-1.5">
            <label htmlFor="deploy-model" className="font-medium text-zinc-700">
              Model: its name or link on Hugging Face, or its folder on your storage
            </label>
            <input
              id="deploy-model"
              value={modelId}
              onChange={(e) => setModelId(nameFromLink(e.target.value))}
              // The suggestion came while somebody was already writing here, and both
              // names stood in the field as one (Phase 613).
              onFocus={() => !modelId && setModelId("")}
              placeholder="Qwen/Qwen3.8-27B"
              className="w-full rounded border border-zinc-300 px-3 py-2 font-mono text-sm"
            />
            {shelf && (
              <Shelf
                shelf={shelf}
                engine={enginePref}
                cloud={providerFilter === "all" ? usualCloud : providerFilter}
                machineType=""
                chosen={modelName(modelId)}
                onChoose={(p) => setModelId(p.model_id)}
                onLlamaCpp={(p) => {
                  setEnginePref("llamacpp");
                  setModelId(p.model_id);
                }}
                renting
              />
            )}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <label className="space-y-1">
              <span className="font-medium text-zinc-700">What is it for?</span>
              <select
                value={workload}
                onChange={(e) =>
                  setWorkload(e.target.value as "agent" | "swarm" | "chat")
                }
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
              >
                <option value="agent">A coding agent</option>
                <option value="swarm">Many agents at once</option>
                <option value="chat">Chat</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="font-medium text-zinc-700">Text it can read at once</span>
              <select
                value={targetCtx}
                onChange={(e) => setTargetCtx(Number(e.target.value))}
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
              >
                <option value={32768}>50 pages (32K tokens)</option>
                <option value={65536}>100 pages (64K tokens)</option>
                <option value={131072}>200 pages (128K tokens)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="font-medium text-zinc-700">Program that runs it</span>
              <select
                value={enginePref}
                onChange={(e) =>
                  setEnginePref(e.target.value as EngineChoice)
                }
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
              >
                <option value="auto">Choose for me</option>
                <option value="vllm">vLLM</option>
                <option value="sglang">SGLang</option>
                <option value="llamacpp">llama.cpp</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="font-medium text-zinc-700">Cloud</span>
              <select
                value={providerFilter}
                onChange={(e) =>
                  setProviderFilter(
                    e.target.value as "all" | "lambda" | "gcp" | "shadeform",
                  )
                }
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
              >
                <option value="all">All that are set up</option>
                {["lambda", "gcp", "shadeform"].map((cloud) => (
                  <option key={cloud} value={cloud}>
                    {cloudName(cloud)}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={enableLora}
                onChange={(e) => setEnableLora(e.target.checked)}
              />
              <span>Let me add LoRA adapters while it runs</span>
            </label>
            <button
              type="button"
              disabled={planning || !modelId.trim()}
              onClick={compilePlan}
              data-testid="compile-plan-btn"
              className="rounded bg-teal-600 px-4 py-1.5 font-medium text-white hover:bg-teal-500 disabled:opacity-50"
            >
              {planning ? "Looking for machines..." : "Find machines that fit"}
            </button>
          </div>

          {repoCode &&
            (repoCode.requires_remote_code === true ||
              repoCode.requires_remote_code === null) && (
              <div
                data-testid="repo-code"
                className="space-y-1.5 rounded-lg border border-amber-200 bg-amber-50 p-3 text-amber-900"
              >
                <p>
                  {repoCode.requires_remote_code
                    ? "This model only runs with the Python code from its own repo."
                    : "This model's repo brings its own Python code. Manifold does not know whether the server can do without it."}{" "}
                  Whoever can change the repo decides what that code does on the
                  GPU machine, where it can read your files and your Hugging
                  Face token.
                </p>
                {repoCode.remote_code_refused ? (
                  <p>
                    Your launch policy does not permit it:{" "}
                    {repoCode.remote_code_refused}. The file belongs next to
                    config.yaml in Manifold&apos;s data folder and is read when
                    Manifold starts.
                  </p>
                ) : (
                  <label className="flex items-center gap-2 font-medium">
                    <input
                      type="checkbox"
                      checked={allowCode}
                      onChange={(e) =>
                        setCodeAllowedFor(
                          e.target.checked ? asked.model_id : "",
                        )
                      }
                    />
                    <span>Let the server run the code of {asked.model_id}</span>
                  </label>
                )}
              </div>
            )}

          {planned && !plan && !planning && (
            <p className="text-zinc-500">
              The form has changed. Look again to see the machines and prices
              for it.
            </p>
          )}

          {plan && (
            <div
              ref={found}
              data-testid="serving-plan-preview"
              className="space-y-3 rounded-lg border border-zinc-200 bg-zinc-50 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-semibold text-zinc-900">
                    {chosen
                      ? fitWords(chosen.verdict ?? plan.verdict)
                      : plan.verdict === "no"
                        ? "No machine is large enough"
                        : "No machine can be launched for it now"}
                  </span>
                  {plan.engine && (
                    <span className="ml-2 text-zinc-600">
                      run by {ENGINE_NAMES[plan.engine] ?? plan.engine}
                    </span>
                  )}
                </div>
                <span className="font-mono font-semibold text-zinc-900">
                  {chosen?.price_usd_per_hour != null
                    ? `${formatMoney(chosen.price_usd_per_hour)}/hr`
                    : chosen && "—"}
                  {chosen?.price_basis_region &&
                    regionOfZone(pickedRegion) !== chosen.price_basis_region &&
                    ` in ${chosen.price_basis_region}`}
                  {runsAlready(chosen) && " (running already)"}
                </span>
              </div>

              {plan.warnings && plan.warnings.length > 0 && (
                <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-amber-800">
                  {plan.warnings.map((w, i) => (
                    <li key={i}>
                      <WithLinks text={w} />
                    </li>
                  ))}
                </ul>
              )}

              {notes.length > 0 && (
                <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-zinc-600">
                  {notes.map((n, i) => (
                    <li key={i}>
                      {chosen?.description || chosen?.instance_type}: <WithLinks text={n} />
                    </li>
                  ))}
                </ul>
              )}

              {plan.candidates && plan.candidates.length > 0 && (
                <div className="overflow-x-auto rounded border border-zinc-200 bg-white">
                  <table className="w-full text-[11px]">
                    <thead className="bg-zinc-50 text-left uppercase text-zinc-500">
                      <tr>
                        <th className="px-2.5 py-1.5">Pick</th>
                        <th className="px-2.5 py-1.5">Machine</th>
                        <th className="px-2.5 py-1.5">Region</th>
                        <th className="px-2.5 py-1.5 text-right">$/hr</th>
                        <th className="px-2.5 py-1.5">Fit</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100">
                      {listed.slice(0, SHOWN_MACHINES).map((c, idx) => {
                        const active = selectedCand === c;
                        const capRegions = c.regions_with_capacity ?? [];
                        const offRegions = c.regions_offered ?? [];
                        const regionLabel =
                          capRegions.length > 0
                            ? capRegions.slice(0, 2).map(where).join(", ") +
                              (capRegions.length > 2
                                ? ` +${capRegions.length - 2}`
                                : "")
                            : offRegions.length > 0
                              ? `${where(offRegions[0])}${offRegions.length > 1 ? ` (+${offRegions.length - 1})` : ""}`
                              : c.region
                                ? where(c.region)
                                : "—";
                        return (
                          <tr
                            key={idx}
                            onClick={() => pickCandidate(c)}
                            className={`cursor-pointer ${
                              active ? "bg-teal-50" : "hover:bg-zinc-50"
                            }`}
                          >
                            <td className="px-2.5 py-1.5">
                              <input
                                type="radio"
                                aria-label={`Use ${c.description || c.instance_type || c.instance_id}`}
                                checked={active}
                                onChange={() => pickCandidate(c)}
                              />
                            </td>
                            <td className="px-2.5 py-1.5">
                              {c.description || c.instance_type || c.instance_id || "—"}
                              {runsAlready(c) && (
                                <span className="ml-1.5 text-teal-700">
                                  running already
                                </span>
                              )}
                              <span className="block text-zinc-500">
                                {[c.provider && cloudName(c.provider), c.instance_type]
                                  .filter(Boolean)
                                  .join(" · ")}
                              </span>
                            </td>
                            <td className="px-2.5 py-1.5">{regionLabel}</td>
                            <td className="px-2.5 py-1.5 text-right">
                              {c.price_usd_per_hour != null
                                ? formatMoney(c.price_usd_per_hour)
                                : "—"}
                            </td>
                            <td className="px-2.5 py-1.5">
                              {c.blocked ? (
                                <>
                                  {fitWords(c.verdict)}, but <WithLinks text={c.blocked} />
                                </>
                              ) : (
                                fitWords(c.verdict)
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  {listed.length > SHOWN_MACHINES && (
                    <p className="border-t border-zinc-100 px-2.5 py-1.5 text-zinc-500">
                      {listed.length - SHOWN_MACHINES} more are not shown. They fit
                      less well or cost more.
                    </p>
                  )}
                  {tooSmall.length > 0 && listed !== tooSmall && (
                    <p className="border-t border-zinc-100 px-2.5 py-1.5 text-zinc-500">
                      {tooSmall.length === 1 ? "1 machine is" : `${tooSmall.length} machines are`}{" "}
                      too small for it
                      {smallAndOn > 0 &&
                        `, also ${smallAndOn === 1 ? "the one" : `the ${smallAndOn}`} you have running`}.
                    </p>
                  )}
                </div>
              )}

              {selectedCand &&
                !runsAlready(selectedCand) && (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    {candidateRegions(selectedCand).length > 0 && (
                      <label className="space-y-1">
                        <span className="font-medium text-zinc-700">
                          Region
                        </span>
                        <select
                          value={pickedRegion}
                          onChange={(e) => {
                            setPickedRegion(e.target.value);
                            setPickedFs(null);
                          }}
                          className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono"
                        >
                          {candidateRegions(selectedCand).map((r) => (
                            <option key={r} value={r}>
                              {where(r)}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}
                    {selectedCand.provider === "lambda" && (
                      <label className="space-y-1">
                        <span className="font-medium text-zinc-700">
                          {own ? "Filesystem that the model is on" : "Filesystem (optional)"}
                        </span>
                        <select
                          value={storage}
                          onChange={(e) => setPickedFs(e.target.value)}
                          className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono"
                        >
                          <option value="">
                            {own ? "Choose it" : "None: download the model each time"}
                          </option>
                          {storageHere.map((fs) => (
                            <option key={fs.name} value={fs.name}>
                              {fs.name} ({fs.region})
                            </option>
                          ))}
                        </select>
                        {!filesystems && (
                          <span
                            className={`block ${filesystemsError ? "text-red-700" : "text-zinc-500"}`}
                          >
                            {filesystemsError
                              ? `Your filesystems could not be loaded: ${filesystemsError}`
                              : "Loading your filesystems..."}
                          </span>
                        )}
                      </label>
                    )}
                    {google && (
                      <label className="space-y-1">
                        <span className="font-medium text-zinc-700">
                          {own ? "Google volume that the model is on" : "Google volume (optional)"}
                        </span>
                        <select
                          value={storage}
                          onChange={(e) => {
                            const name = e.target.value;
                            const volume = volumes?.find((v) => v.name === name);
                            setPickedFs(name);
                            if (volume) setPickedRegion(volume.zone);
                          }}
                          className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono"
                        >
                          <option value="">
                            {own ? "Choose it" : "None: download the model each time"}
                          </option>
                          {(volumes ?? []).map((v) => (
                            <option
                              key={v.name}
                              value={v.name}
                              disabled={volumeUnfit(v) !== null}
                            >
                              {v.name} · {v.size_gb} GiB · {v.zone}
                              {volumeUnfit(v) ? ` · ${volumeUnfit(v)}` : ""}
                            </option>
                          ))}
                        </select>
                        <span
                          className={`block ${!volumes && volumesError ? "text-red-700" : "text-zinc-500"}`}
                        >
                          {volumes
                            ? own
                              ? "The zone follows it, because it attaches only there."
                              : "Keeps the model for the next launch. The zone follows it, because it attaches only there."
                            : volumesError
                              ? `Your volumes could not be loaded: ${volumesError}`
                              : "Asking Google for your volumes..."}
                        </span>
                      </label>
                    )}
                  </div>
                )}

              {lambda &&
                !runsAlready(selectedCand) && (
                  <AddThisKey sshKeys={sshKeys} onAdded={askForKeys} />
                )}

              {plan.choose_machine && !selectedCand && (
                <p className="font-medium text-zinc-700">
                  Manifold cannot tell how much memory this model needs, so it picks no
                  machine for it. Choose one in the list.
                </p>
              )}
              <div className="flex flex-wrap items-end gap-3 pt-1">
                <label className="flex-1 space-y-1">
                  <span className="font-medium text-zinc-700">
                    Purpose
                  </span>
                  <input
                    value={purpose ?? PURPOSES[workload]}
                    onChange={(e) => setPurpose(e.target.value)}
                    className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5"
                  />
                </label>
                <button
                  type="button"
                  disabled={deploying || !canRun || askingForStorage || withoutItsDisk}
                  onClick={deploy}
                  className="rounded bg-zinc-900 px-4 py-1.5 font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
                >
                  {deploying
                    ? "Starting..."
                    : runsAlready(chosen)
                      ? "Run it on this machine"
                      : "Launch and run it"}
                </button>
              </div>
            </div>
          )}
        </div>
        {/* Below what scrolls: at its top it was out of view for somebody who
            had scrolled down to the button. */}
        {err && (
          <p
            role="alert"
            className="max-h-40 shrink-0 overflow-y-auto border-t border-red-200 bg-red-50 px-5 py-3 text-xs text-red-800"
          >
            <WithLinks text={err} />
          </p>
        )}
      </div>
    </ModalPortal>
  );
}

function ConnectAgentModal({
  initialModel,
  onClose,
}: {
  initialModel: string;
  onClose: () => void;
}) {
  const [clientTab, setClientTab] = useState<
    ExternalClientName | "manifold-agent"
  >("claude-code");
  const [model, setModel] = useState(initialModel);
  // Each answer belongs to the program and the model it was asked for. The command of the
  // program before stood under the next one until its own came, and for good when none did.
  const { data: cfg, error: err } = usePolling<ExternalClientConfig | null>(
    async () =>
      clientTab === "manifold-agent"
        ? null
        : api.clientConfig(clientTab, modelName(model) || undefined),
    ONCE,
    `${clientTab} ${model}`,
  );

  // The packaged app and a checkout start it differently.
  const { data: setup, error: setupError } = usePolling(
    () => api.settingsStatus(),
    ONCE,
  );
  const effectiveCfg = clientTab === "manifold-agent" ? null : cfg;
  const effectiveErr =
    clientTab === "manifold-agent" ? !setup && setupError : !cfg && err;

  const manifoldAgentCmd =
    setup && modelName(model)
      ? `${setup.agent_command} --model "${modelName(model)}"`
      : (setup?.agent_command ?? "");
  const commandText =
    clientTab === "manifold-agent"
      ? manifoldAgentCmd
      : (effectiveCfg?.command ?? "");

  return (
    <ModalPortal onClose={onClose} labelledBy="connect-agent-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={onClose} />
      <div className="relative z-10 flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-xl border border-zinc-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-50 px-5 py-3.5">
          <h2 id="connect-agent-title" className="text-sm font-semibold">
            Connect Any Coding Agent
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-zinc-200 bg-white px-2.5 py-1 text-xs"
          >
            Close
          </button>
        </div>

        <div className="space-y-4 overflow-y-auto p-5 text-xs">
          <div className="flex flex-wrap gap-1.5">
            {CLIENT_TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setClientTab(t.id)}
                className={`rounded px-2.5 py-1 font-medium ${
                  clientTab === t.id
                    ? "bg-zinc-900 text-white"
                    : "border border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50"
                }`}
              >
                {t.label}
              </button>
            ))}
            <button
              type="button"
              onClick={() => setClientTab("manifold-agent")}
              className={`rounded px-2.5 py-1 font-medium ${
                clientTab === "manifold-agent"
                  ? "bg-teal-600 text-white"
                  : "border border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50"
              }`}
            >
              manifold-agent CLI
            </button>
          </div>

          <label className="block space-y-1">
            <span className="font-medium text-zinc-700">
              Model (optional)
            </span>
            <input
              value={model}
              onChange={(e) => setModel(nameFromLink(e.target.value))}
              placeholder="Empty: a model that is ready"
              className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
            />
          </label>

          {effectiveErr && (
            <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
              {effectiveErr}
            </p>
          )}

          {commandText && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-medium text-zinc-700">
                  Run this in a terminal
                </span>
                {commandText && (
                  <CopyButton
                    text={commandText}
                    className="rounded border border-zinc-300 px-2.5 py-0.5 text-[11px] hover:bg-zinc-50"
                  />
                )}
              </div>
              <pre className="whitespace-pre-wrap break-words rounded border border-zinc-200 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-800">
                {commandText}
              </pre>
            </div>
          )}

          {clientTab === "manifold-agent" && (
            <p className="text-zinc-500">
              Start it in the folder that it is to work in.
            </p>
          )}

          {effectiveCfg?.config_snippet && (
            <div className="space-y-1">
              <span className="font-medium text-zinc-700">
                Or put this into{" "}
                {effectiveCfg.config_path_hint || "its settings file"}
              </span>
              <pre className="overflow-x-auto rounded border border-zinc-200 bg-zinc-50 p-3 font-mono text-[11px] text-zinc-800">
                {effectiveCfg.config_snippet}
              </pre>
            </div>
          )}

          {effectiveCfg?.notes && effectiveCfg.notes.length > 0 && (
            <ul className="list-disc space-y-1 pl-4 text-zinc-500">
              {effectiveCfg.notes.map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </ModalPortal>
  );
}
