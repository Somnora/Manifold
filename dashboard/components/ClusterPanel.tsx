"use client";

import { useCallback, useState } from "react";
import {
  api,
  ApiError,
  LAMBDA_PROVIDER,
  cheapestGpu,
  machinesByPrice,
  type Cluster,
  type ClusterMeshStatus,
  type ClusterNode,
  type InstanceTypeInfo,
  type HomeFiles,
} from "@/lib/api";
import { endAnyway } from "@/lib/endAnyway";
import { WithLinks } from "@/components/WithLinks";
import { formatBytes } from "@/lib/format";
import { modelName, nameFromLink } from "@/lib/modelName";
import { ask } from "@/components/Ask";
import { whatStops } from "@/components/MachineJobs";
import { LambdaOnlyNote, NeedsCloud } from "@/components/LambdaOnlyNote";
import { ModalPortal } from "@/components/ModalPortal";
import { useGpuWords, useWhere } from "@/lib/gpuWords";
import { useLambda } from "@/lib/useClouds";
import { ONCE, usePolling } from "@/lib/usePolling";
import { motion, AnimatePresence } from "framer-motion";
import { Terminal, Server, Cpu, Database, Network, Power, RefreshCw, Layers, Sparkles } from "lucide-react";
import { useTerminalDock } from "@/components/TerminalDock";

const NO_TYPES: Record<string, InstanceTypeInfo> = {};
const MESH: Record<string, string> = { wireguard: "WireGuard", tailscale: "Tailscale" };
const STATE: Record<string, string> = {
  provisioning: "starting",
  booting: "starting",
  active: "running",
  degraded: "not working fully",
  terminated: "ended",
};
const NETWORK: Record<string, string> = {
  ready: "connected",
  configuring: "being connected",
  degraded: "not all connected",
};

export function ClusterPanel() {
  const where = useWhere();
  const { data: clusters, error, refresh } = usePolling(api.clusters, 5000);
  const gpu = useGpuWords();
  const [showLaunchModal, setShowLaunchModal] = useState(false);
  const [selectedCluster, setSelectedCluster] = useState<Cluster | null>(null);

  const { dockInstance } = useTerminalDock();

  // Form state
  const [name, setName] = useState("gpu-workspace-01");
  const [pickedType, setPickedType] = useState("");
  const [pickedRegion, setPickedRegion] = useState("");
  const [pickedStorage, setPickedStorage] = useState<string | null>(null);
  const [nodeCount, setNodeCount] = useState(1);
  const [meshMode, setMeshMode] = useState<"" | "wireguard" | "tailscale">("");
  const [launching, setLaunching] = useState(false);
  const [formErr, setFormErr] = useState("");
  const [serveTarget, setServeTarget] = useState<Cluster | null>(null);
  const [serveNotice, setServeNotice] = useState("");
  // The launch was admitted, but the spend guard could not list another
  // cloud and counted it from a floor. Only the launch response says so.
  const [launchWarning, setLaunchWarning] = useState("");
  const [termBusy, setTermBusy] = useState<string | null>(null);
  // Set when a teardown did not finish. filesUnsaved: a node's data-rescue
  // could not save every file, so that node kept running (force helps only
  // here: it skips the rescue). Otherwise a node is not known to be down
  // for another reason (an unconfirmed create, an ownership refusal, an
  // error), which no force changes. homeFiles: nothing was touched, because
  // home folders, which are never saved, hold files. Holds the per-node
  // reasons, or those files.
  // A termination whose request failed. It may be going on all the same.
  const [termError, setTermError] = useState<{ clusterId: string; text: string } | null>(null);
  const [termBlocked, setTermBlocked] = useState<{
    clusterId: string;
    filesUnsaved: boolean;
    homeFiles: boolean;
    errors: string[];
  } | null>(null);

  // The launch form is a Lambda form: its storage step is a Lambda
  // filesystem. So the types, regions and price are asked for BY NAME, and
  // handleLaunch names the same cloud. Left to defaults the two disagree:
  // the catalog routes answer for Lambda, the launch route for the account
  // default, and a GCP-default account was offered a list whose every
  // option was refused.
  const lambda = useLambda();
  const { data: offer, error: offerError } = usePolling(
    async () => {
      if (!lambda) return null;
      const [types, regions, filesystems] = await Promise.all([
        api.instanceTypes(LAMBDA_PROVIDER),
        api.regions(LAMBDA_PROVIDER),
        api.filesystems(),
      ]);
      return { types, regions, filesystems };
    },
    ONCE,
    String(lambda),
  );
  const nothingYet = offerError ? "not loaded" : "loading...";
  const types = offer?.types ?? NO_TYPES;
  const regions = offer?.regions ?? [];
  const has = (code: string) => regions.some((r) => r.code === code);

  // What the form shows is what it sends: a pick counts as long as it is
  // offered. A filesystem can only be used in its own region.
  // It was a machine with eight H100, for more than $30 an hour.
  const gpuType = types[pickedType] ? pickedType : cheapestGpu(types);
  const region =
    [pickedRegion, offer?.filesystems[0]?.region ?? "", "us-east-1"].find(has) ??
    regions[0]?.code ??
    "";
  const storageHere = (offer?.filesystems ?? []).filter(
    (f) => f.region === region,
  );
  const filesystem =
    pickedStorage === "" || storageHere.some((f) => f.name === pickedStorage)
      ? (pickedStorage ?? "")
      : (storageHere[0]?.name ?? "");

  async function handleLaunch(e: React.FormEvent) {
    e.preventDefault();
    setLaunching(true);
    setFormErr("");
    setLaunchWarning("");
    try {
      const launched = await api.launchCluster({
        // The cloud every option on this form was read from.
        provider: LAMBDA_PROVIDER,
        name,
        instance_type: gpuType,
        region,
        filesystem,
        node_count: nodeCount,
        ...(nodeCount > 1 && meshMode ? { mesh_mode: meshMode } : {}),
      });
      setLaunchWarning(launched.cross_provider_warning ?? "");
      setShowLaunchModal(false);
      refresh();
    } catch (err) {
      setFormErr(err instanceof ApiError ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  }

  // Termination saves each node's scratch files first (per the data-safety
  // policy), then stops the billing. It only refuses if a file could NOT be
  // saved — and then it says which node and why. force=true is the explicit
  // "lose the files" override, only offered after a blocked rescue.
  // loseHomeFiles answers the question about the home folder's files.
  async function handleTerminate(
    { id: clusterId, name, nodes = [] }: Cluster, force = false, loseHomeFiles = false,
  ) {
    const retrying = termBlocked?.clusterId === clusterId;
    const stops = async () => {
      const machines = nodes.map((n) => n.lambda_instance_id).filter(Boolean);
      try {
        const jobs = await api.tasks();
        return whatStops(jobs.filter((t) => machines.includes(t.instance_id)));
      } catch {
        return "Which jobs run there could not be loaded.";
      }
    };
    if (
      !force &&
      !retrying &&
      !(await ask({
        title: `Terminate the GPU workspace ${name}?`,
        text:
          `${await stops()} `.trimStart() +
          "Its unsaved files are saved first. If one cannot be saved, the " +
          "workspace goes on running.",
        action: "Terminate",
      }))
    )
      return;
    setTermBusy(clusterId);
    setTermError(null);
    try {
      const res = await endAnyway(clusterId, (owner) =>
        api.terminateCluster(clusterId, force, loseHomeFiles, owner),
      );
      if (!res) return;
      if (res.terminated) {
        setTermBlocked(null);
      } else {
        const left = res.reports.filter((r) => r.error);
        const errors = left.map(
          (r) => `${r.instance_id ?? `n${r.node_rank ?? "?"}`}: ${r.error}`,
        );
        setTermBlocked({
          clusterId,
          filesUnsaved: left.some((r) => r.outcome === "blocked"),
          homeFiles: false,
          errors: errors.length ? errors : ["A machine could not be ended safely."],
        });
      }
      refresh();
    } catch (err) {
      const home = err instanceof ApiError
        ? (err.body?.home_files as HomeFiles | undefined) : undefined;
      if (home) {
        const more = home.count - home.files.length;
        setTermBlocked({
          clusterId,
          filesUnsaved: false,
          homeFiles: true,
          errors: [
            ...home.files.map((f) => `${f.path} (${formatBytes(f.size_bytes)})`),
            ...(more > 0 ? [`and ${more} smaller ones`] : []),
            ...(home.others?.count
              ? [`and ${home.others.count} others such as scripts and logs, for example ${home.others.newest.join(", ")}`]
              : []),
          ],
        });
      } else {
        setTermError({
          clusterId,
          text: err instanceof ApiError ? err.message : String(err),
        });
      }
    } finally {
      setTermBusy(null);
    }
  }

  // A node still coming up (the backend's node status). A failed or
  // terminated node with no machine recorded is not provisioning: a create
  // cancelled by a teardown, for one, may never have started anything.
  const nodeComingUp = (n: ClusterNode): boolean =>
    n.status === "booting" || n.status === "provisioning";

  // The head node's REAL cloud instance id, if it has booted. This — not
  // c.head_instance_id (a launch id) — is what the dock terminal needs to
  // open an SSH session. Null while the head is still provisioning.
  const headRealId = (c: Cluster): string | null => {
    const head = c.nodes?.find((n) => n.role === "head");
    return head?.lambda_instance_id ?? null;
  };

  // Over for good: every machine is gone, nothing bills, and no answer about
  // its termination is still on the card.
  const isOver = (c: Cluster): boolean =>
    c.status === "terminated" && c.burn_usd_per_hour === 0 &&
    termError?.clusterId !== c.id && termBlocked?.clusterId !== c.id;
  const current = clusters?.filter((c) => !isOver(c)) ?? [];

  return (
    <div className="relative overflow-hidden rounded-lg border border-zinc-200 bg-white/80 p-4 backdrop-blur-md">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-medium text-zinc-900">GPU Workspaces</h3>
          <p className="text-xs text-zinc-500 mt-0.5">
            For a model or a training that needs several GPUs: one machine, or
            several that work together.
          </p>
        </div>
        {lambda !== false && (
          <button
            onClick={() => {
              setFormErr("");
              setShowLaunchModal(true);
            }}
            className="shrink-0 rounded border border-zinc-300 px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
          >
            + Launch Workspace
          </button>
        )}
      </div>
      {lambda === false && (
        <NeedsCloud what="A new workspace is launched at" className="mt-2" />
      )}

      {error && (
        <div className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800">
          The workspaces could not be loaded: {error}
        </div>
      )}

      {launchWarning && (
        <div className="mt-4 flex items-start justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
          <span>
            Workspace launched, but the spend and concurrency check could not
            see every cloud: {launchWarning}.
          </span>
          <button
            onClick={() => setLaunchWarning("")}
            className="shrink-0 text-amber-700 hover:text-amber-900"
          >
            Dismiss
          </button>
        </div>
      )}

      {serveNotice && (
        <div className="mt-4 flex items-start justify-between gap-3 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-900">
          <span>{serveNotice}</span>
          <button
            onClick={() => setServeNotice("")}
            className="shrink-0 text-emerald-700 hover:text-emerald-900"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Workspace list. Existing multi-node rows remain visible so their
          cost and safe termination controls do not disappear. */}
      {!clusters && (
        <p className="mt-2 text-xs text-zinc-500">
          {error
            ? "Not known: the workspaces could not be loaded."
            : "Loading the workspaces..."}
        </p>
      )}
      <div className={current.length ? "mt-4 space-y-4" : "hidden"}>
        {current.map((c) => {
          const burn = c.burn_usd_per_hour;
          return (
          <motion.div
            key={c.id}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            className="rounded-xl border border-zinc-200 bg-zinc-50 p-5 transition-all hover:border-zinc-300 hover:shadow-md"
          >
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="space-y-2">
                <div className="flex items-center gap-3">
                  <span className="font-semibold text-base text-zinc-900 flex items-center gap-2">
                    <Layers className="w-4 h-4 text-emerald-400" />
                    {c.name || c.id}
                  </span>
                  <span className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium border flex items-center gap-1.5 ${
                    c.status === "active" ? "bg-emerald-100 text-emerald-800 border-emerald-200" :
                    c.status === "provisioning" ? "bg-amber-100 text-amber-800 border-amber-200" :
                    "bg-zinc-100 text-zinc-600 border-zinc-200"
                  }`}>
                    {c.status === "active" && <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />}
                    {c.status === "provisioning" && <RefreshCw className="w-3 h-3 animate-spin" />}
                    {STATE[c.status] ?? c.status}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-500">
                  <div className="flex items-center gap-1.5 bg-white px-2 py-1 rounded-md border border-zinc-200">
                    <Cpu className="w-3.5 h-3.5 text-zinc-400" />
                    <span>
                      {c.node_count === 1 ? "1 machine" : `${c.node_count} machines`}
                      {" · "}<strong className="text-zinc-700">{gpu(c.gpu_type, "lambda")}</strong>
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Server className="w-3.5 h-3.5 text-zinc-400" />
                    <span><strong className="text-zinc-700">{where(c.region)}</strong></span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Database className="w-3.5 h-3.5 text-zinc-400" />
                    <span><strong className="text-zinc-700">{c.filesystem || "no filesystem"}</strong></span>
                  </div>
                  {c.head_ip && (
                    <div className="flex items-center gap-1.5">
                      <span className="text-emerald-700 font-mono bg-emerald-50 px-1.5 py-0.5 rounded border border-emerald-200">
                        {c.head_ip}
                      </span>
                    </div>
                  )}
                </div>
                {/* The backend's own reason for the status: what is not
                    well, or what is still to happen. */}
                {c.status_detail && (
                  <p className="max-w-xl text-xs text-zinc-500">{c.status_detail}</p>
                )}
              </div>

              <div className="flex flex-col items-end gap-2">
                <div className="text-xs font-mono bg-white px-2.5 py-1 rounded-md border border-zinc-200 text-zinc-700 flex items-center gap-2">
                  {burn === 0 ? (
                    <span className="text-zinc-500">Not billing</span>
                  ) : (
                    <>
                      <span className="text-zinc-500">Costs:</span>
                      {burn != null ? (
                        <span className="text-amber-700 font-semibold">${burn.toFixed(2)}/hr</span>
                      ) : (
                        <span className="text-zinc-400">rate unavailable</span>
                      )}
                    </>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  {/* The persisted head opens a dock terminal to the node's
                      REAL cloud instance id. While it is still booting there
                      is nothing to dial, so show a provisioning chip instead
                      of docking a dead terminal. */}
                  {c.status === "active" && headRealId(c) && (
                    <button
                      onClick={() => dockInstance(headRealId(c)!, c.name || c.id)}
                      className="flex items-center gap-1.5 rounded border border-zinc-300 px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-100 transition-colors"
                      title="Open a terminal on its first machine"
                    >
                      <Terminal className="w-3.5 h-3.5" />
                      Terminal
                    </button>
                  )}
                  {c.status === "provisioning" && !headRealId(c) && (
                    <span
                      className="flex items-center gap-1.5 rounded border border-zinc-200 px-2.5 py-1 text-xs text-zinc-400"
                      title="The machine is still starting. The terminal works once it is up."
                    >
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                      Starting...
                    </span>
                  )}
                  {c.status === "active" && c.node_count > 1 && (
                    <button
                      onClick={() => setServeTarget(c)}
                      className="flex items-center gap-1.5 rounded border border-teal-200 bg-teal-50 px-2.5 py-1 text-xs font-medium text-teal-800 hover:bg-teal-100 transition-colors"
                      title="Serve one model with all of these machines together"
                    >
                      <Sparkles className="w-3.5 h-3.5" />
                      Serve a model
                    </button>
                  )}
                  <button
                    onClick={() => setSelectedCluster(selectedCluster?.id === c.id ? null : c)}
                    className={`flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs transition-colors ${
                      selectedCluster?.id === c.id
                        ? "border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100"
                        : "border-zinc-300 text-zinc-700 hover:bg-zinc-100"
                    }`}
                  >
                    <Network className="w-3.5 h-3.5" />
                    {selectedCluster?.id === c.id ? "Hide machines" : "Machines"}
                  </button>
                  {c.status !== "terminated" && (
                    <button
                      onClick={() => handleTerminate(c)}
                      disabled={termBusy === c.id}
                      className="flex items-center gap-1.5 rounded border border-red-200 px-2.5 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50 transition-colors"
                    >
                      <Power className="w-3.5 h-3.5" />
                      {termBusy === c.id ? "Stopping..." : "Terminate"}
                    </button>
                  )}
                </div>
              </div>
            </div>

            {termError?.clusterId === c.id && (
              <p className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800">
                The termination is not confirmed: {termError.text}
              </p>
            )}

            {/* Blocked termination: the data-rescue refused, so nothing was
                destroyed. Same language as InstanceCard's blocked panel. */}
            {termBlocked?.clusterId === c.id && (
              <div className="mt-4 rounded-lg border border-amber-300 bg-amber-50 p-3">
                <p className="text-sm font-medium text-amber-900">
                  {termBlocked.filesUnsaved
                    ? "Kept running: some files could not be saved"
                    : termBlocked.homeFiles
                    ? "Still running: files in the home folder would be deleted"
                    : "Not finished: nobody knows whether every machine is off"}
                </p>
                <p className="mt-1 text-xs text-amber-800">
                  {termBlocked.filesUnsaved ? (
                    <>
                      Manifold tried to save the scratch files of each machine
                      before ending it and could not. It still costs money,
                      because lost files are lost for good and one more hour is not.
                    </>
                  ) : termBlocked.homeFiles ? (
                    <>
                      Manifold does not save the home folder. To keep something,
                      move it to /workspace/ephemeral on the same machine and
                      terminate again. Every machine is still running and costs money.
                    </>
                  ) : (
                    <>
                      Manifold could not confirm that every machine is off. Each line
                      below says why and what to do next.
                    </>
                  )}
                </p>
                <ul className="mt-2 max-h-40 overflow-y-auto font-mono text-xs text-amber-900 space-y-0.5">
                  {termBlocked.errors.map((e) => (
                    <li key={e}>{e}</li>
                  ))}
                </ul>
                <div className="mt-3 flex flex-wrap gap-2">
                  {termBlocked.homeFiles ? (
                    <button
                      onClick={() => handleTerminate(c, false, true)}
                      disabled={termBusy === c.id}
                      className="rounded border border-red-300 px-3 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50 transition-colors"
                    >
                      {termBusy === c.id ? "Stopping..." : "Delete them and terminate"}
                    </button>
                  ) : (
                    <button
                      onClick={() => handleTerminate(c)}
                      disabled={termBusy === c.id}
                      className="rounded bg-zinc-900 px-3 py-1 text-xs font-medium text-white hover:bg-zinc-700 disabled:opacity-50 transition-colors"
                    >
                      {termBusy === c.id
                        ? (termBlocked.filesUnsaved ? "Saving..." : "Stopping...")
                        : (termBlocked.filesUnsaved
                          ? "Try saving them again, then terminate"
                          : "Try to end it again")}
                    </button>
                  )}
                  {termBlocked.filesUnsaved && (
                    <button
                      onClick={() => handleTerminate(c, true)}
                      disabled={termBusy === c.id}
                      className="rounded border border-red-300 px-3 py-1 text-xs font-medium text-red-700 hover:bg-red-50 disabled:opacity-50 transition-colors"
                    >
                      Terminate anyway (lose unsaved files)
                    </button>
                  )}
                  <button
                    onClick={() => setTermBlocked(null)}
                    disabled={termBusy === c.id}
                    className="rounded border border-zinc-300 px-3 py-1 text-xs text-zinc-700 hover:bg-zinc-100 disabled:opacity-50 transition-colors"
                  >
                    {termBlocked.filesUnsaved || termBlocked.homeFiles ? "Keep running" : "Dismiss"}
                  </button>
                </div>
              </div>
            )}

            {/* Node details + live mesh inspection (Phase 118 / 124). */}
            <AnimatePresence>
              {selectedCluster?.id === c.id && c.nodes && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: "auto", opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  className="mt-5 border-t border-zinc-200 pt-4 overflow-hidden"
                >
                  <ClusterMeshDetail
                    clusterId={c.id}
                    nodes={c.nodes}
                    nodeComingUp={nodeComingUp}
                  />
                </motion.div>
              )}
            </AnimatePresence>
          </motion.div>
          );
        })}
      </div>
      <EndedWorkspaces clusters={clusters?.filter(isOver) ?? []} />

      {/* Launch Modal */}
      <AnimatePresence>
        {showLaunchModal && (
          // Through a portal to <body>: this panel is backdrop-blurred and
          // overflow-hidden, which made it the containing block for a
          // `fixed` child and then clipped it to a sliver. See ModalPortal.
          <ModalPortal
            onClose={() => setShowLaunchModal(false)}
            labelledBy="launch-workspace-title"
          >
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 bg-black/60 backdrop-blur-sm"
              onClick={() => setShowLaunchModal(false)}
            />
            <motion.div
              initial={{ opacity: 0, scale: 0.95, y: 10 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.95, y: 10 }}
              // max-h + overflow-y-auto: a tall dialog on a short window
              // must scroll ITSELF rather than run off the screen, which is
              // the other half of "I cannot reach the Launch button".
              className="relative z-10 my-auto max-h-[calc(100vh-2rem)] w-full max-w-lg overflow-y-auto rounded-2xl border border-zinc-200 bg-white p-6 shadow-xl"
            >
              <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-emerald-500 to-teal-400" />
              <h3 id="launch-workspace-title" className="text-lg font-semibold text-zinc-900 mb-1">Launch GPU Workspace</h3>
              <p className="text-xs text-zinc-500">One machine, within your limits for spending.</p>
              <LambdaOnlyNote className="mt-1" />
              <p className="mb-5 mt-2 rounded-lg border border-sky-200 bg-sky-50 p-3 text-xs leading-relaxed text-sky-900">
                For a model or a training on several GPUs of one machine, choose a
                type with several. Several machines that work together need
                clusters.max_nodes in config.yaml raised first.
              </p>

              {formErr && (
                <div className="mb-4 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800">
                  <WithLinks text={formErr} />
                </div>
              )}

              <form onSubmit={handleLaunch} className="space-y-4 text-sm">
                <div>
                  <label htmlFor="ws-name" className="block text-zinc-500 mb-1.5 text-xs font-medium">Name</label>
                  <input
                    id="ws-name"
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2.5 text-zinc-900 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all placeholder-zinc-400"
                    placeholder="e.g. inference-workspace-01"
                    required
                  />
                </div>

                <div>
                  <label htmlFor="ws-gpu" className="block text-zinc-500 mb-1.5 text-xs font-medium">GPU</label>
                  <select
                    id="ws-gpu"
                    value={gpuType}
                    disabled={!offer}
                    onChange={(e) => setPickedType(e.target.value)}
                    className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2.5 text-zinc-900 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all"
                  >
                    {machinesByPrice(types).map(([id, info]) => (
                      <option key={id} value={id}>
                        {info.description} (${info.price_usd_per_hour}/hr)
                      </option>
                    ))}
                    {/* Nothing is offered here that the cloud did not say:
                        machines, regions and a filesystem used to stand in
                        until it answered, and could be launched. */}
                    {!gpuType && <option value="">{nothingYet}</option>}
                  </select>
                </div>

                <div>
                  <label htmlFor="ws-region" className="block text-zinc-500 mb-1.5 text-xs font-medium">Region</label>
                  <select
                    id="ws-region"
                    value={region}
                    disabled={!offer}
                    onChange={(e) => setPickedRegion(e.target.value)}
                    className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2.5 text-zinc-900 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all"
                  >
                    {regions.map((r) => (
                      <option key={r.code} value={r.code}>{r.name}</option>
                    ))}
                    {!region && <option value="">{nothingYet}</option>}
                  </select>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="ws-machines" className="block text-zinc-500 mb-1.5 text-xs font-medium">Machines</label>
                    <select
                    id="ws-machines"
                      value={nodeCount}
                      onChange={(e) => setNodeCount(Number(e.target.value))}
                      className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2.5 text-zinc-900 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all"
                    >
                      {[1, 2, 4, 8].map((n) => (
                        <option key={n} value={n}>
                          {n === 1 ? "1 machine" : `${n} machines, connected privately`}
                        </option>
                      ))}
                    </select>
                  </div>
                  {nodeCount > 1 && (
                    <div>
                      <label htmlFor="ws-network" className="block text-zinc-500 mb-1.5 text-xs font-medium">Connected by</label>
                      <select
                    id="ws-network"
                        value={meshMode}
                        onChange={(e) =>
                          setMeshMode(e.target.value as "" | "wireguard" | "tailscale")
                        }
                        className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2.5 text-zinc-900 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all"
                      >
                        <option value="">Default</option>
                        <option value="wireguard">WireGuard</option>
                        <option value="tailscale">Tailscale</option>
                      </select>
                    </div>
                  )}
                </div>

                <div>
                  <label htmlFor="ws-filesystem" className="block text-zinc-500 mb-1.5 text-xs font-medium">Filesystem</label>
                  <select
                    id="ws-filesystem"
                    value={filesystem}
                    disabled={!offer}
                    onChange={(e) => setPickedStorage(e.target.value)}
                    className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-2.5 text-zinc-900 focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500 transition-all"
                  >
                    {storageHere.map((fs) => (
                      <option key={fs.name} value={fs.name}>{fs.name} ({fs.region})</option>
                    ))}
                    <option value="">
                      {offer ? "None: files are deleted with the machine" : nothingYet}
                    </option>
                  </select>
                  {offer && storageHere.length === 0 && (
                    <p className="mt-1 text-xs text-amber-700">
                      You have no filesystem in this region.
                    </p>
                  )}
                </div>

                {offerError && !offer && (
                  <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
                    What Lambda offers could not be loaded: {offerError} It is
                    asked for again every few seconds.
                  </p>
                )}

                <div className="pt-4 flex justify-between items-center border-t border-zinc-200">
                  <div className="text-xs text-zinc-500 flex flex-col">
                    <span>Costs</span>
                    {/* Catalog rate only. Never invent a number on the
                        screen where the user decides to spend: until the
                        catalog answers, say so. */}
                    {types[gpuType] ? (
                      <span className="text-emerald-700 font-mono font-medium">
                        ${(types[gpuType].price_usd_per_hour * nodeCount).toFixed(2)}/hr
                        {nodeCount > 1 ? ` (${nodeCount}×$${types[gpuType].price_usd_per_hour.toFixed(2)})` : ""}
                      </span>
                    ) : (
                      <span className="font-mono text-zinc-400">
                        rate unavailable
                      </span>
                    )}
                  </div>
                  <div className="flex gap-3">
                    <button
                      type="button"
                      onClick={() => setShowLaunchModal(false)}
                      className="rounded-lg px-4 py-2 text-xs font-medium text-zinc-500 hover:text-zinc-900 hover:bg-zinc-100 transition-colors"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={launching || !gpuType || !region}
                      className="rounded-lg bg-emerald-600 px-5 py-2 text-xs font-medium text-white hover:bg-emerald-500 disabled:opacity-50 transition-colors"
                    >
                      {launching ? "Launching..." : "Launch Workspace"}
                    </button>
                  </div>
                </div>
              </form>
            </motion.div>
          </ModalPortal>
        )}
      </AnimatePresence>
      {/* Serve Model on Cluster Modal (Phase 118 / 124) */}
      {serveTarget && (
        <ServeOnClusterModal
          cluster={serveTarget}
          onClose={() => setServeTarget(null)}
          onQueued={(msg) => {
            setServeNotice(msg);
            setServeTarget(null);
            refresh();
          }}
        />
      )}
    </div>
  );
}

// One line each. Every one kept its whole card for good, and the list only grew.
function EndedWorkspaces({ clusters }: { clusters: Cluster[] }) {
  const where = useWhere();
  const gpu = useGpuWords();
  if (clusters.length === 0) return null;
  return (
    <details className="mt-2 text-xs text-zinc-500">
      <summary className="cursor-pointer">
        {clusters.length === 1 ? "1 ended workspace" : `${clusters.length} ended workspaces`}
      </summary>
      <ul className="mt-2 max-h-60 space-y-1 overflow-y-auto">
        {clusters.map((c) => (
          <li key={c.id}>
            <span className="font-medium text-zinc-700">{c.name || c.id}</span>
            {` · ${c.node_count === 1 ? "1 machine" : `${c.node_count} machines`} ${gpu(c.gpu_type, "lambda")} in ${where(c.region)}`}
            {c.terminated_at && ` · ended ${new Date(c.terminated_at).toLocaleString()}`}
          </li>
        ))}
      </ul>
    </details>
  );
}

function ClusterMeshDetail({
  clusterId,
  nodes,
  nodeComingUp,
}: {
  clusterId: string;
  nodes: ClusterNode[];
  nodeComingUp: (n: ClusterNode) => boolean;
}) {
  const loadMesh = useCallback(() => api.clusterMesh(clusterId), [clusterId]);
  const { data: mesh, error: meshError } = usePolling<ClusterMeshStatus>(
    loadMesh,
    5000,
  );
  const meshByRank = new Map(
    (mesh?.nodes ?? []).map((mn) => [mn.node_rank, mn]),
  );

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <h4 className="text-[11px] font-semibold text-zinc-500 uppercase tracking-widest">
          Machines and the network between them
        </h4>
        {mesh && (
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
            {mesh.mesh_mode && (
              <span className="rounded bg-zinc-100 px-2 py-0.5 text-zinc-700">
                {MESH[mesh.mesh_mode] ?? mesh.mesh_mode}
              </span>
            )}
            {mesh.mesh_state && (
              <span
                className={`rounded px-2 py-0.5 ${
                  mesh.mesh_state === "ready"
                    ? "bg-emerald-100 text-emerald-800"
                    : mesh.mesh_state === "failed"
                      ? "bg-red-100 text-red-800"
                      : "bg-amber-100 text-amber-800"
                }`}
              >
                {NETWORK[mesh.mesh_state] ?? mesh.mesh_state}
              </span>
            )}
            {mesh.mesh_cidr && (
              <span className="text-zinc-500">{mesh.mesh_cidr}</span>
            )}
            {mesh.firewall_ok !== undefined && (
              <span
                className={`rounded px-2 py-0.5 ${
                  mesh.firewall_ok === true
                    ? "bg-emerald-50 text-emerald-700"
                    : mesh.firewall_ok === false
                      ? "bg-red-50 text-red-700"
                      : "bg-zinc-100 text-zinc-500"
                }`}
              >
                firewall: {mesh.firewall_ok === true ? "checked" : mesh.firewall_ok === false ? "failed" : "not checked yet"}
              </span>
            )}
          </div>
        )}
      </div>

      {meshError && (
        <p className="mb-3 rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-xs text-amber-800">
          The state of the network between them could not be read: {meshError}
        </p>
      )}
      {mesh?.mesh_error && (
        <p className="mb-3 rounded border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs text-red-800">
          {mesh.mesh_error}
        </p>
      )}
      {mesh?.detail && !mesh.mesh_mode && (
        <p className="mb-3 text-xs text-zinc-400">{mesh.detail}</p>
      )}

      <div className="relative pl-4 space-y-3">
        <div className="absolute left-6 top-6 bottom-6 w-px bg-gradient-to-b from-zinc-300 via-zinc-200 to-transparent" />
        {[...nodes]
          .sort((a, b) =>
            a.role === b.role ? 0 : a.role === "head" ? -1 : 1,
          )
          .map((node: ClusterNode) => {
            const mNode = meshByRank.get(node.node_index);
            return (
              <div
                key={node.instance_id ?? `${clusterId}-${node.node_index}`}
                className="relative flex items-center gap-3"
              >
                {node.role === "worker" && (
                  <div className="w-4 h-px bg-zinc-300 ml-2" />
                )}
                <div
                  className={`flex-1 flex flex-wrap items-center justify-between gap-2 rounded-lg bg-white p-3 border ${
                    node.role === "head" ? "border-emerald-200" : "border-zinc-200"
                  }`}
                >
                  <div className="flex items-center gap-3">
                    <div
                      className={`p-1.5 rounded-md ${
                        node.role === "head"
                          ? "bg-emerald-50 text-emerald-700"
                          : "bg-sky-50 text-sky-700"
                      }`}
                    >
                      {node.role === "head" ? (
                        <Server className="w-4 h-4" />
                      ) : (
                        <Cpu className="w-4 h-4" />
                      )}
                    </div>
                    <div>
                      <div className="font-mono text-zinc-900 text-xs flex items-center gap-2">
                        {node.role === "head" ? "First machine" : `Machine ${node.node_index + 1}`}
                        <span
                          className={`text-[9px] px-1.5 py-0.5 rounded-sm ${
                            node.status === "active"
                              ? "bg-emerald-100 text-emerald-800"
                              : "bg-zinc-100 text-zinc-600"
                          }`}
                        >
                          {STATE[node.status] ?? node.status}
                        </span>
                        {mNode?.mesh_state && (
                          <span className="text-[9px] px-1.5 py-0.5 rounded-sm bg-sky-50 text-sky-700">
                            {NETWORK[mNode.mesh_state] ?? mNode.mesh_state}
                          </span>
                        )}
                      </div>
                      <div className="text-zinc-500 text-[10px] mt-0.5">
                        ID at its cloud:{" "}
                        {node.lambda_instance_id ? (
                          <span className="font-mono text-zinc-600">
                            {node.lambda_instance_id}
                          </span>
                        ) : nodeComingUp(node) ? (
                          <span className="text-zinc-400">starting...</span>
                        ) : (
                          <span className="text-zinc-400">none recorded</span>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[11px]">
                    {mNode?.mesh_ip && (
                      <span
                        className="rounded border border-sky-200 bg-sky-50 px-2 py-1 text-sky-800"
                        title="Its address in the encrypted network between these machines"
                      >
                        {mNode.mesh_ip}
                      </span>
                    )}
                    <div className="bg-zinc-100 px-2 py-1 rounded border border-zinc-200">
                      {node.ip ? (
                        <span className="text-zinc-700">{node.ip}</span>
                      ) : nodeComingUp(node) ? (
                        <span className="text-zinc-400 flex items-center gap-1.5">
                          <RefreshCw className="w-3 h-3 animate-spin" />
                          Assigning IP...
                        </span>
                      ) : (
                        <span className="text-zinc-400">no IP</span>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
      </div>
    </div>
  );
}

function ServeOnClusterModal({
  cluster,
  onClose,
  onQueued,
}: {
  cluster: Cluster;
  onClose: () => void;
  onQueued: (message: string) => void;
}) {
  const gpu = useGpuWords();
  const [modelId, setModelId] = useState("");
  const [purpose, setPurpose] = useState("A model for agents");
  const [engine, setEngine] = useState<"auto" | "vllm" | "sglang">("auto");
  const [targetContext, setTargetContext] = useState("65536");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      const ctx = Number(targetContext);
      const res = await api.serveOnCluster(cluster.id, {
        model_id: modelName(modelId),
        purpose: purpose.trim(),
        engine_preference: engine,
        ...(Number.isFinite(ctx) && ctx >= 1024 ? { target_context: ctx } : {}),
      });
      const groupId = typeof res.group_id === "string" ? res.group_id : "";
      onQueued(
        `Queued ${modelName(modelId)} on the ${cluster.node_count} machines of ${cluster.name || cluster.id}${groupId ? ` (group ${groupId})` : ""}.`,
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="serve-cluster-title">
      <div className="absolute inset-0 bg-black/50 backdrop-blur-sm" onClick={onClose} />
      <div className="relative z-10 my-auto max-h-[calc(100vh-2rem)] w-full max-w-lg overflow-y-auto rounded-xl border border-zinc-200 bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h3 id="serve-cluster-title" className="text-base font-semibold text-zinc-900">
              Serve a model on this workspace
            </h3>
            <p className="mt-0.5 text-xs text-zinc-500">
              {cluster.name || cluster.id} · {cluster.node_count} machines ({gpu(cluster.gpu_type, "lambda")})
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-xs text-zinc-500 hover:text-zinc-900"
          >
            Close
          </button>
        </div>

        <form onSubmit={submit} className="mt-4 space-y-3 text-sm">
          <div>
            <label htmlFor="serve-model" className="block text-xs font-medium text-zinc-600">
              Model: its name or link on Hugging Face
            </label>
            <input
              id="serve-model"
              type="text"
              value={modelId}
              onChange={(e) => setModelId(nameFromLink(e.target.value))}
              required
              className="mt-1 w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono text-xs"
              placeholder="e.g. zai-org/GLM-5.3-Flash"
            />
          </div>
          <div>
            <label htmlFor="serve-purpose" className="block text-xs font-medium text-zinc-600">
              What it is for
            </label>
            <input
              id="serve-purpose"
              type="text"
              value={purpose}
              onChange={(e) => setPurpose(e.target.value)}
              required
              className="mt-1 w-full rounded border border-zinc-300 px-2.5 py-1.5 text-xs"
              placeholder="A few words for the log"
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="serve-engine" className="block text-xs font-medium text-zinc-600">
                Engine
              </label>
              <select
              id="serve-engine"
                value={engine}
                onChange={(e) =>
                  setEngine(e.target.value as "auto" | "vllm" | "sglang")
                }
                className="mt-1 w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-xs"
              >
                <option value="auto">Chosen by Manifold</option>
                <option value="vllm">vLLM</option>
                <option value="sglang">SGLang</option>
              </select>
            </div>
            <div>
              <label htmlFor="serve-context" className="block text-xs font-medium text-zinc-600">
                Text it can read, in tokens
              </label>
              <input
              id="serve-context"
                type="number"
                min={1024}
                max={1048576}
                step={1024}
                value={targetContext}
                onChange={(e) => setTargetContext(e.target.value)}
                className="mt-1 w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono text-xs"
              />
            </div>
          </div>

          {error && (
            <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
              {error}
            </p>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded border border-zinc-300 px-3 py-1.5 text-xs text-zinc-600 hover:bg-zinc-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy || !modelId.trim() || !purpose.trim()}
              className="rounded bg-zinc-900 px-4 py-1.5 text-xs font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
            >
              {busy ? "Queueing..." : "Serve it"}
            </button>
          </div>
        </form>
      </div>
    </ModalPortal>
  );
}
