"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  api,
  ApiError,
  type Brain,
  type ExternalClientConfig,
  type ExternalClientName,
  type GatewaySummaryRow,
  type Instance,
  type ModelPlanCandidate,
  type ModelPlanRequest,
  type ModelPlanResponse,
  type ModelPreset,
} from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";
import { ModalPortal } from "@/components/ModalPortal";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { HubDownload } from "@/components/HubDownload";
import { OwnItLocallyPanel } from "@/components/OwnItLocallyPanel";
import { StartRunner, type RunnerChoice } from "@/components/StartRunner";
import { ShootoutCapsulesPanel } from "@/components/ShootoutCapsulesPanel";
import { useTerminalDock } from "@/components/TerminalDock";
import { formatMoney } from "@/lib/format";
import { servesRequests } from "@/lib/approvalCard";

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
  const [loraInstanceId, setLoraInstanceId] = useState<string | null>(null);
  // What the form for a new local runner starts with. null: it is closed.
  const [runnerForm, setRunnerForm] = useState<RunnerChoice | null>(null);
  const { openModelShell } = useTerminalDock();

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const q = params.get("tab");
    const action = params.get("action");
    queueMicrotask(() => {
      if (q === "evals" || q === "local" || q === "models") {
        setTab(q);
      }
      if (action === "deploy") setShowDeploy(true);
      else if (action === "connect") setConnectModel("");
      else if (action === "runner") setRunnerForm({});
    });
  }, []);

  const {
    data: brains,
    error: brainsErr,
    stale: brainsStale,
    lastSuccess: brainsLast,
    refresh: refreshBrains,
  } = usePolling(() => api.brains(), 4000);
  const { data: gwMetrics } = usePolling(() => api.gatewayMetrics(100), 6000);
  const { data: instances } = usePolling(() => api.instances(), 6000);
  const {
    data: localRunners,
    error: lrErr,
    stale: lrStale,
    lastSuccess: lrLast,
    refresh: refreshRunners,
  } = usePolling(() => api.localRunners(), 5000);
  const { data: presets } = usePolling(() => api.modelPresets(), 60_000);

  const [actionErr, setActionErr] = useState("");

  const connectedInstances: Instance[] = (instances ?? []).filter(
    (i) => i.connection_state === "connected",
  );

  const metricsByModel: Record<string, GatewaySummaryRow> = {};
  for (const row of gwMetrics?.summary ?? []) {
    if (row.resolved_model) {
      metricsByModel[row.resolved_model] = row;
    }
  }

  async function stopRunner(id: string) {
    setActionErr("");
    try {
      await api.stopLocalRunner(id);
      refreshRunners();
      refreshBrains();
    } catch (e) {
      setActionErr(e instanceof ApiError ? e.message : String(e));
    }
  }

  function runnerStarted() {
    setRunnerForm(null);
    setTab("models");
    refreshRunners();
    refreshBrains();
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-zinc-900">
            Model Hub
          </h1>
          <p className="mt-0.5 text-sm text-zinc-500">
            Unified cloud GPUs, Apple Silicon MLX, llama-server, Ollama, and
            frontier models behind one /v1 gateway.
          </p>
        </div>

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
            + Local MLX / llama.cpp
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
            ["models", "Live Models & Runners"],
            ["local", "Own It Locally & Pulls"],
            ["evals", "Shootouts & Capsules"],
          ] as [HubTab, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setTab(key)}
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
                Unified Live Models {brains ? `(${brains.length})` : "(—)"}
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
                    <th className="px-4 py-2 font-medium">Model / Ref</th>
                    <th className="px-3 py-2 font-medium">Engine / Location</th>
                    <th className="px-3 py-2 text-right font-medium">Ctx</th>
                    <th className="px-3 py-2 text-right font-medium">TTFT</th>
                    <th className="px-3 py-2 text-right font-medium">Tok/s</th>
                    <th className="px-3 py-2 text-right font-medium">$/hr</th>
                    <th className="px-3 py-2 font-medium">Status</th>
                    <th className="px-4 py-2 text-right font-medium">
                      Actions
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100">
                  {(brains ?? []).map((b: Brain) => {
                    const m = metricsByModel[b.model];
                    const tps =
                      b.observed_tok_per_sec ?? m?.avg_tokens_per_sec ?? null;
                    const ttft = m?.avg_ttft_ms ?? null;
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
                          <div className="font-mono text-[10px] text-zinc-400">
                            {b.ref}
                          </div>
                        </td>
                        <td className="px-3 py-2.5">
                          <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] text-zinc-700">
                            {b.engine || b.kind}
                          </span>
                          <span className="ml-1.5 text-[11px] text-zinc-500">
                            {b.location === "cloud_gpu"
                              ? "Cloud GPU"
                              : b.location === "local_machine"
                                ? "Local"
                                : b.location === "frontier_api"
                                  ? "Frontier"
                                  : "—"}
                          </span>
                          {b.quantization && (
                            <span className="ml-1.5 font-mono text-[10px] text-zinc-400">
                              {b.quantization}
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-zinc-600">
                          {b.context_length != null
                            ? `${Math.round(b.context_length / 1024)}K`
                            : "—"}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-zinc-600">
                          {ttft != null ? `${Math.round(ttft)}ms` : "—"}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-zinc-600">
                          {tps != null ? `${tps.toFixed(1)}` : "—"}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-zinc-600">
                          {b.hourly_cost_usd != null
                            ? formatMoney(b.hourly_cost_usd)
                            : "—"}
                        </td>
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
                                <Link
                                  href={`/workbench?model=${encodeURIComponent(b.kind === "local" ? b.ref : b.model)}`}
                                  className="rounded border border-zinc-200 bg-white px-2 py-0.5 text-[11px] font-medium text-zinc-800 hover:bg-zinc-100"
                                >
                                  Workbench
                                </Link>
                                <button
                                  type="button"
                                  onClick={() =>
                                    setConnectModel(
                                      b.kind === "local" ? b.ref : b.model,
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
                                      b.kind === "local" ? b.ref : b.model,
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
                                    ? "It can drive Autopilot. For other agents, give it an alias under Settings that allows paid use."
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
                                onClick={() => setLoraInstanceId(instId)}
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
                  {brains !== null && !brains.some(servesRequests) && (
                    <tr>
                      <td
                        colSpan={8}
                        className="px-4 py-8 text-center text-sm text-zinc-500"
                      >
                        No models serving yet. Click &ldquo;+ Deploy Any
                        Model&rdquo; or start a local MLX / llama-server runner.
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
                  Managed Local Workstation Runners (127.0.0.1)
                </h2>
                <p className="text-xs text-zinc-500">
                  Apple Silicon MLX and llama.cpp servers supervised directly by
                  Manifold.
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
                No managed local runners active. Click &ldquo;+ Local MLX /
                llama.cpp&rdquo; to launch one on loopback.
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
                      </span>
                    </div>
                    {r.status === "running" ? (
                      <button
                        type="button"
                        onClick={() => stopRunner(r.id)}
                        className="rounded border border-red-300 bg-white px-2.5 py-1 text-xs text-red-700 hover:bg-red-50"
                      >
                        Stop
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() =>
                          setRunnerForm({
                            engine: r.engine,
                            model: r.model,
                            ctxSize: r.context_length ?? undefined,
                          })
                        }
                        className="rounded border border-zinc-300 bg-white px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-50"
                      >
                        Start again
                      </button>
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
            connected={connectedInstances}
            startOpen
            onStarted={runnerStarted}
          />
        </div>
      )}

      {tab === "evals" && <ShootoutCapsulesPanel />}

      {showDeploy && (
        <DeployModelWizard
          presets={presets ?? []}
          onClose={() => setShowDeploy(false)}
          onDeployed={() => {
            setShowDeploy(false);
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

      {loraInstanceId && (
        <LoraEndpointsModal
          instanceId={loraInstanceId}
          onClose={() => setLoraInstanceId(null)}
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

function DeployModelWizard({
  presets,
  onClose,
  onDeployed,
}: {
  presets: ModelPreset[];
  onClose: () => void;
  onDeployed: () => void;
}) {
  const [modelId, setModelId] = useState("Qwen/Qwen2.5-7B-Instruct");
  const [workload, setWorkload] = useState<"agent" | "swarm" | "chat">("agent");
  const [targetCtx, setTargetCtx] = useState<number>(32768);
  const [enginePref, setEnginePref] = useState<
    "auto" | "vllm" | "sglang" | "llamacpp"
  >("auto");
  const [providerFilter, setProviderFilter] = useState<
    "all" | "lambda" | "gcp" | "shadeform"
  >("all");
  const [enableLora, setEnableLora] = useState(false);
  const [purpose, setPurpose] = useState("Interactive coding agent serving");
  // A plan belongs to what it was asked for, and the launch sends the same.
  // It used to stay when the form was changed: 7B and $1.29 were on the page
  // while another model was sent.
  const asked: ModelPlanRequest = {
    model_id: modelId.trim(),
    workload,
    target_context: targetCtx,
    engine_preference: enginePref,
    provider: providerFilter,
    enable_lora: enableLora,
  };
  const askedFor = JSON.stringify(asked);
  const [planned, setPlanned] = useState<{
    askedFor: string;
    plan: ModelPlanResponse;
  } | null>(null);
  const plan = planned?.askedFor === askedFor ? planned.plan : null;
  const [selectedCand, setSelectedCand] = useState<ModelPlanCandidate | null>(
    null,
  );
  const [pickedRegion, setPickedRegion] = useState("");
  // null: nothing chosen, so one of the region is used if there is one.
  const [pickedFs, setPickedFs] = useState<string | null>(null);
  const { data: filesystems, error: filesystemsError } = usePolling(
    () => api.filesystems(),
    ONCE,
  );
  const storageHere =
    selectedCand?.provider === "lambda"
      ? (filesystems ?? []).filter(
          (fs) => !pickedRegion || fs.region === pickedRegion,
        )
      : [];
  const storage =
    pickedFs === "" || storageHere.some((fs) => fs.name === pickedFs)
      ? (pickedFs ?? "")
      : (storageHere[0]?.name ?? "");
  const [planning, setPlanning] = useState(false);
  const [deploying, setDeploying] = useState(false);
  const [err, setErr] = useState("");

  function pickCandidate(c: ModelPlanCandidate | null) {
    setSelectedCand(c);
    setPickedRegion(candidateRegions(c)[0] ?? "");
    setPickedFs(null);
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
      setPlanned({ askedFor, plan: res });
      const list = res.candidates ?? [];
      const matched =
        (res.hardware
          ? list.find(
              (c) =>
                c.provider === res.hardware?.provider &&
                c.instance_type === res.hardware?.instance_type &&
                c.instance_id === res.hardware?.instance_id,
            )
          : undefined) ??
        list[0] ??
        res.hardware ??
        null;
      pickCandidate(matched);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally {
      setPlanning(false);
    }
  }

  const chosen = selectedCand ?? plan?.hardware;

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
        purpose: purpose.trim() || "Model Hub deploy",
        workload,
        target_context: targetCtx,
        engine_preference: enginePref,
        enable_lora: enableLora,
        ...(runsAlready(hw)
          ? { target_instance_id: hw?.instance_id }
          : {
              auto_launch: true,
              provider: hw?.provider,
              instance_type: hw?.instance_type,
              ...(resolvedRegion ? { region: resolvedRegion } : {}),
              ...(hw?.provider === "lambda" && storage
                ? { filesystem: storage }
                : {}),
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
              Backend serving compiler computes exact VRAM, KV cache, engine
              parsers, and ranked GPUs across Lambda, GCP & Shadeform.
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
            <label className="font-medium text-zinc-700">
              HuggingFace Model ID or Local Path
            </label>
            <input
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              placeholder="Qwen/Qwen3-32B"
              className="w-full rounded border border-zinc-300 px-3 py-2 font-mono text-sm"
            />
            {presets.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {presets.slice(0, 6).map((p) => (
                  <button
                    key={p.model_id}
                    type="button"
                    onClick={() => setModelId(p.model_id)}
                    className="rounded border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[11px] text-zinc-700 hover:bg-zinc-100"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <label className="space-y-1">
              <span className="font-medium text-zinc-700">Workload</span>
              <select
                value={workload}
                onChange={(e) =>
                  setWorkload(e.target.value as "agent" | "swarm" | "chat")
                }
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
              >
                <option value="agent">Agent (tool + reasoning)</option>
                <option value="swarm">Swarm (high concurrency)</option>
                <option value="chat">Interactive Chat</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="font-medium text-zinc-700">Context Target</span>
              <select
                value={targetCtx}
                onChange={(e) => setTargetCtx(Number(e.target.value))}
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
              >
                <option value={32768}>32K (32,768)</option>
                <option value={65536}>64K (65,536)</option>
                <option value={131072}>128K (131,072)</option>
              </select>
            </label>
            <label className="space-y-1">
              <span className="font-medium text-zinc-700">Engine</span>
              <select
                value={enginePref}
                onChange={(e) =>
                  setEnginePref(
                    e.target.value as "auto" | "vllm" | "sglang" | "llamacpp",
                  )
                }
                className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
              >
                <option value="auto">Auto (recommended)</option>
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
                <option value="all">All configured clouds</option>
                <option value="lambda">Lambda Cloud</option>
                <option value="gcp">Google Cloud</option>
                <option value="shadeform">Shadeform</option>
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
              <span>Enable multi-LoRA adapter hot-loading</span>
            </label>
            <button
              type="button"
              disabled={planning || !modelId.trim()}
              onClick={compilePlan}
              data-testid="compile-plan-btn"
              className="rounded bg-teal-600 px-4 py-1.5 font-medium text-white hover:bg-teal-500 disabled:opacity-50"
            >
              {planning ? "Compiling Plan..." : "Preview Serving Plan"}
            </button>
          </div>

          {planned && !plan && !planning && (
            <p className="text-zinc-500">
              The form has changed since the plan was made. Preview it again to
              see the machines and prices for it.
            </p>
          )}

          {plan && (
            <div
              data-testid="serving-plan-preview"
              className="space-y-3 rounded-lg border border-zinc-200 bg-zinc-50 p-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-semibold text-zinc-900">
                    {chosen?.verdict || plan.verdict || "Compiled plan"}
                  </span>
                  <span className="ml-2 rounded bg-zinc-200 px-1.5 py-0.5 font-mono text-[10px]">
                    {plan.engine || plan.template || "auto"}
                  </span>
                  {plan.prefix_caching && (
                    <span className="ml-1.5 rounded bg-teal-100 px-1.5 py-0.5 font-mono text-[10px] text-teal-800">
                      prefix-cache: {plan.prefix_caching}
                    </span>
                  )}
                </div>
                <span className="font-mono font-semibold text-zinc-900">
                  {chosen?.price_usd_per_hour != null
                    ? `${formatMoney(chosen.price_usd_per_hour)}/hr`
                    : "—"}
                  {runsAlready(chosen) && " (running already)"}
                </span>
              </div>

              {plan.warnings && plan.warnings.length > 0 && (
                <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-amber-800">
                  {plan.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              )}

              {chosen?.notes && chosen.notes.length > 0 && (
                <ul className="list-disc space-y-0.5 pl-4 text-[11px] text-zinc-600">
                  {chosen.notes.map((n, i) => (
                    <li key={i}>
                      {chosen.instance_type}: {n}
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
                        <th className="px-2.5 py-1.5">Provider / Target</th>
                        <th className="px-2.5 py-1.5">Region</th>
                        <th className="px-2.5 py-1.5 text-right">$/hr</th>
                        <th className="px-2.5 py-1.5">Fit</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100 font-mono">
                      {plan.candidates.slice(0, 8).map((c, idx) => {
                        const active = selectedCand === c;
                        const capRegions = c.regions_with_capacity ?? [];
                        const offRegions = c.regions_offered ?? [];
                        const regionLabel =
                          capRegions.length > 0
                            ? capRegions.slice(0, 2).join(", ") +
                              (capRegions.length > 2
                                ? ` +${capRegions.length - 2}`
                                : "")
                            : offRegions.length > 0
                              ? `${offRegions[0]}${offRegions.length > 1 ? ` (+${offRegions.length - 1})` : ""}`
                              : c.region || "—";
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
                                checked={active}
                                onChange={() => pickCandidate(c)}
                              />
                            </td>
                            <td className="px-2.5 py-1.5">
                              {c.provider || "connected"}:{" "}
                              {c.instance_type || c.instance_id || "—"}
                              {runsAlready(c) && (
                                <span className="ml-1.5 font-sans text-teal-700">
                                  running already
                                </span>
                              )}
                            </td>
                            <td className="px-2.5 py-1.5">{regionLabel}</td>
                            <td className="px-2.5 py-1.5 text-right">
                              {c.price_usd_per_hour != null
                                ? formatMoney(c.price_usd_per_hour)
                                : "—"}
                            </td>
                            <td className="px-2.5 py-1.5">
                              {c.blocked ||
                                c.blocked_reason ||
                                c.verdict ||
                                (c.fits ? "fits" : "—")}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {selectedCand &&
                !runsAlready(selectedCand) && (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    {candidateRegions(selectedCand).length > 0 && (
                      <label className="space-y-1">
                        <span className="font-medium text-zinc-700">
                          Target Region / Zone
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
                              {r}
                            </option>
                          ))}
                        </select>
                      </label>
                    )}
                    {selectedCand.provider === "lambda" && (
                      <label className="space-y-1">
                        <span className="font-medium text-zinc-700">
                          Lambda Persistent Filesystem (optional)
                        </span>
                        <select
                          value={storage}
                          onChange={(e) => setPickedFs(e.target.value)}
                          className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono"
                        >
                          <option value="">None (scratch disk)</option>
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
                  </div>
                )}

              <div className="flex flex-wrap items-end gap-3 pt-1">
                <label className="flex-1 space-y-1">
                  <span className="font-medium text-zinc-700">
                    Audit Purpose
                  </span>
                  <input
                    value={purpose}
                    onChange={(e) => setPurpose(e.target.value)}
                    className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5"
                  />
                </label>
                <button
                  type="button"
                  disabled={deploying || !plan.deployable}
                  onClick={deploy}
                  className="rounded bg-zinc-900 px-4 py-1.5 font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
                >
                  {deploying
                    ? "Deploying..."
                    : runsAlready(chosen)
                      ? "Serve on This Machine"
                      : "Launch & Serve Model"}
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
            {err}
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
  const [cfg, setCfg] = useState<ExternalClientConfig | null>(null);
  const [err, setErr] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (clientTab === "manifold-agent") {
      return;
    }
    let cancelled = false;
    api
      .clientConfig(clientTab, model || undefined)
      .then((res) => {
        if (!cancelled) {
          setCfg(res);
          setErr("");
        }
      })
      .catch((e) => {
        if (!cancelled) setErr(e instanceof ApiError ? e.message : String(e));
      });
    return () => {
      cancelled = true;
    };
  }, [clientTab, model]);

  // The packaged app and a checkout start it differently.
  const { data: setup, error: setupError } = usePolling(
    () => api.settingsStatus(),
    ONCE,
  );
  const effectiveCfg = clientTab === "manifold-agent" ? null : cfg;
  const effectiveErr = clientTab === "manifold-agent" ? setupError : err;

  const manifoldAgentCmd =
    setup && model
      ? `${setup.agent_command} --model "${model}"`
      : (setup?.agent_command ?? "");
  const commandText =
    clientTab === "manifold-agent"
      ? manifoldAgentCmd
      : (effectiveCfg?.command ?? "");

  function copyCommand() {
    if (!commandText) return;
    navigator.clipboard?.writeText(commandText);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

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
              Model ID / Alias (optional)
            </span>
            <input
              value={model}
              onChange={(e) => setModel(e.target.value)}
              placeholder="Leave blank to auto-select ready model"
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
                  One-command shell launch
                </span>
                <button
                  type="button"
                  onClick={copyCommand}
                  className="rounded border border-zinc-300 px-2.5 py-0.5 text-[11px] hover:bg-zinc-50"
                >
                  {copied ? "Copied!" : "Copy"}
                </button>
              </div>
              <pre className="overflow-x-auto rounded border border-zinc-200 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-800">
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
                Config snippet ({effectiveCfg.config_path_hint || "optional"})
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

function LoraEndpointsModal({
  instanceId,
  onClose,
  onChanged,
}: {
  instanceId: string;
  onClose: () => void;
  onChanged: () => void;
}) {
  const { data: eps, refresh } = usePolling(
    () => api.instanceEndpoints(instanceId),
    5000,
  );
  const [loraName, setLoraName] = useState("");
  const [loraPath, setLoraPath] = useState("/data/outputs/");
  const [epPort, setEpPort] = useState(8080);
  const [epModel, setEpModel] = useState("");
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  async function loadLora(e: React.FormEvent) {
    e.preventDefault();
    setErr("");
    setMsg("");
    try {
      await api.loadLora(instanceId, {
        lora_name: loraName.trim(),
        lora_path: loraPath.trim(),
      });
      setMsg(`Loaded LoRA adapter '${loraName.trim()}'.`);
      setLoraName("");
      onChanged();
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
    }
  }

  async function registerEp(e: React.FormEvent) {
    e.preventDefault();
    setErr("");
    setMsg("");
    try {
      await api.registerEndpoint(instanceId, {
        port: epPort,
        model_id: epModel.trim(),
      });
      setMsg(`Registered loopback port ${epPort}.`);
      setEpModel("");
      refresh();
      onChanged();
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="lora-ep-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={onClose} />
      <div className="relative z-10 w-full max-w-xl space-y-4 rounded-xl border border-zinc-200 bg-white p-5 text-xs shadow-2xl">
        <div className="flex items-center justify-between">
          <h3 id="lora-ep-title" className="font-mono text-sm font-semibold">
            LoRAs & Registered Endpoints — {instanceId}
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
        {msg && (
          <p className="rounded border border-emerald-200 bg-emerald-50 px-3 py-2 text-emerald-800">
            {msg}
          </p>
        )}

        <form onSubmit={loadLora} className="space-y-2 rounded border border-zinc-200 p-3">
          <p className="font-semibold text-zinc-800">
            Hot-Load LoRA Adapter (/data/outputs or /data/models)
          </p>
          <div className="grid grid-cols-2 gap-2">
            <input
              required
              placeholder="lora_name (e.g. coder-lora)"
              value={loraName}
              onChange={(e) => setLoraName(e.target.value)}
              className="rounded border border-zinc-300 px-2 py-1 font-mono"
            />
            <input
              required
              placeholder="/data/outputs/coder-lora"
              value={loraPath}
              onChange={(e) => setLoraPath(e.target.value)}
              className="rounded border border-zinc-300 px-2 py-1 font-mono"
            />
          </div>
          <button
            type="submit"
            className="rounded bg-zinc-900 px-3 py-1 font-medium text-white"
          >
            Load LoRA
          </button>
        </form>

        <form onSubmit={registerEp} className="space-y-2 rounded border border-zinc-200 p-3">
          <p className="font-semibold text-zinc-800">
            Register Hand-Started Loopback Model Endpoint
          </p>
          <div className="grid grid-cols-3 gap-2">
            <input
              type="number"
              required
              value={epPort}
              onChange={(e) => setEpPort(Number(e.target.value))}
              className="rounded border border-zinc-300 px-2 py-1 font-mono"
            />
            <input
              required
              placeholder="Served model id"
              value={epModel}
              onChange={(e) => setEpModel(e.target.value)}
              className="col-span-2 rounded border border-zinc-300 px-2 py-1 font-mono"
            />
          </div>
          <button
            type="submit"
            className="rounded bg-zinc-900 px-3 py-1 font-medium text-white"
          >
            Register Endpoint
          </button>

          {eps && eps.endpoints.length > 0 && (
            <div className="mt-2 space-y-1 border-t border-zinc-100 pt-2">
              {eps.endpoints.map((ep) => (
                <div
                  key={ep.port}
                  className="flex items-center justify-between font-mono text-[11px]"
                >
                  <span>
                    127.0.0.1:{ep.port} → {ep.model_id}
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      api
                        .deleteEndpoint(instanceId, ep.port)
                        .then(() => {
                          refresh();
                          onChanged();
                        })
                    }
                    className="text-red-600 hover:underline"
                  >
                    Remove
                  </button>
                </div>
              ))}
            </div>
          )}
        </form>
      </div>
    </ModalPortal>
  );
}
