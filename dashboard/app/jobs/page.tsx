"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  api,
  isActiveJob,
  TERMINAL_LIFECYCLE,
  ApiError,
  downloadRunCapsule,
  type Instance,
  type NamesFile,
  type ModelFit,
  type ModelPreset,
  type ModelStatus,
  type ShelfEngine,
  type Task,
  type Template,
  type RunCapsule,
} from "@/lib/api";
import { ask } from "@/components/Ask";
import { WithLinks } from "@/components/WithLinks";
import { MachineSelect, useMachine } from "@/components/MachineSelect";
import { ModalPortal } from "@/components/ModalPortal";
import { endAnyway } from "@/lib/endAnyway";
import { useGpuWords } from "@/lib/gpuWords";
import { useUsualCloud } from "@/lib/useClouds";
import { usePointed, usePointedAt, type Pointed } from "@/lib/useIntoView";
import { useNewest } from "@/lib/useNewest";
import { ONCE, usePolling } from "@/lib/usePolling";
import { Badge, StatusBadge } from "@/components/Badge";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { ShowOlder } from "@/components/ShowOlder";
import { modelField, ParameterForm } from "@/components/ParameterForm";
import { Asked } from "@/components/Asked";
import { isText, TextFile } from "@/components/TextFile";
import { ELSEWHERE, AskedModel, useAskedModel } from "@/components/AskedModel";
import { EarlierResults } from "@/components/EarlierResults";
import { EstimateWidget } from "@/components/EstimateWidget";
import { CopyResults, ResultsLine, type ResultsGoTo } from "@/components/JobResults";
import { openInEditor, TemplateEditor } from "@/components/TemplateEditor";
import { chainsOf, VisualTaskGraph } from "@/components/VisualTaskGraph";
import { DistillConfigPanel } from "@/components/DistillConfigPanel";
import { OwnItLocallyPanel } from "@/components/OwnItLocallyPanel";
import {
  AutoManageControls,
  type AutoManageState,
} from "@/components/AutoManageControls";
import { LifecyclePipeline } from "@/components/LifecyclePipeline";
import { deployLink, ModelShelf } from "@/components/ModelShelf";
import { PageTitle } from "@/components/PageTitle";
import { useTerminalDock } from "@/components/TerminalDock";
import { counted, formatBytes, formatDate, formatDuration } from "@/lib/format";
import { forget, keepFiles, type Along, type Picked } from "@/lib/jobFiles";
import { nextSteps, writtenFor, type NextStep } from "@/lib/nextJobs";
import {
  chosenFor,
  fieldTitle,
  jobsByGoal,
  jobTitle,
  namesJobs,
  asksForToken,
  NOT_LATER,
  whereItRan,
  wroteTo,
  inStorage,
} from "@/lib/jobGoals";
import { modelName } from "@/lib/modelName";

// The history and the run records start with the newest ones (Phase 638).
const FEW = 10;
const MORE = 20;

// What somebody may still know of a job: what it did, what it was given, its id.
const inWords = (t: Task): string =>
  [jobTitle(t.template), t.template, t.id, t.status, t.machine, t.created_by, t.error,
   ...Object.values(t.parameters ?? {})].join(" ").toLowerCase();

// The jobs that have models to start with, and the program that each one runs.
const SHELVES: Record<string, ShelfEngine | undefined> = {
  "vllm-serve": "vllm",
  "sglang-serve": "sglang",
  "llamacpp-serve": "llamacpp",
};

export default function JobsPage() {
  const router = useRouter();
  const gpu = useGpuWords();
  const [templates, setTemplates] = useState<Template[]>([]);
  const [templateErrors, setTemplateErrors] = useState<Record<string, string>>({});
  const [selected, setSelected] = useState("");
  const template = templates.find((t) => t.name === selected);
  // What the page knows about a bundled job is true for a copy of it too (Phase 657).
  const job = template?.based_on ?? selected;
  const engine = SHELVES[job];
  const { data: shelf } = usePolling(
    async () => (engine ? api.modelShelf(engine) : null),
    ONCE,
    engine ?? "",
  );
  const [showsScript, setShowsScript] = useState(false);
  // `at`: a preset that is clicked a second time is filled in again.
  const [seed, setSeed] = useState<{ model_id: string; parameters: Record<string, string>; at: number } | null>(null);
  // What a drafted training config fills into the form of axolotl-finetune,
  // and the files that come along with it. `at`: which draft it was.
  const [training, setTraining] = useState<{
    values: Record<string, string>;
    files: { fields: Record<string, Picked>; more: Along[] };
    at: number;
  } | null>(null);
  const formRef = useRef<HTMLHeadingElement>(null);
  const [submitting, setSubmitting] = useState(false);
  // Null: nobody has chosen. A machine that is there for one job is gone after
  // it, and with it the way to the job's results.
  const [resultsTo, setResultsTo] = useState<ResultsGoTo | null>(null);
  const [copyResults, setCopyResults] = useState<boolean | null>(null);
  // How far the files of a job are, and what ends their sending.
  const [sending, setSending] = useState("");
  const stopSending = useRef<AbortController | null>(null);
  const [clearing, setClearing] = useState(false);
  // The panel in which a model writes a training config.
  const [drafting, setDrafting] = useState(false);
  // A text file on a filesystem that is open, from a job's card or from the form.
  const [reading, setReading] = useState<{
    filesystem: string;
    path: string;
    usedAt?: string | null;
    below?: string;
    renamed?: (path: string) => void;
  } | null>(null);
  const draftRef = useRef<HTMLDivElement>(null);
  // What a job that has succeeded left for the next one: a training file or a model for
  // the panels below the form, and the filesystem it is on. `at`: which click it was.
  const [trainsOn, setTrainsOn] = useState({ file: "", at: 0 });
  const [pulls, setPulls] = useState({ file: "", on: "", at: 0 });
  const [filesOn, setFilesOn] = useState("");
  const [showGraph, setShowGraph] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  // The values of a job that was refused because it is not given the token.
  const [refused, setRefused] = useState<Record<string, unknown> | null>(null);
  const [capsule, setCapsule] = useState<RunCapsule | null>(null);
  const [capsuleBusy, setCapsuleBusy] = useState(false);
  const [wanted, setAuto] = useState<AutoManageState>({
    enabled: false,
    provider: "",
    gpu_type: "",
    region: "",
    filesystem: "",
  });

  // Beside the model that it asks there is no question on which machine.
  const asking = useAskedModel(!!template?.needs_model);
  const { asked } = asking;
  const auto = asked ? { ...wanted, enabled: false } : wanted;

  // The cloud whose machines the estimate is about.
  const usual = useUsualCloud();
  const estimatedAt = (auto.enabled && auto.provider) || usual;

  // error/stale are taken, not discarded: `(tasks ?? [])` renders "No active
  // jobs." out of a request that never returned, which is a manufactured
  // claim during exactly the outage where a wrong "nothing is running"
  // costs money. See PollErrorBanner.
  const {
    data: tasks,
    error: tasksError,
    stale: tasksStale,
    lastSuccess: tasksLastSuccess,
    refresh,
  } = usePolling(() => api.tasks(), 2000);
  // Connected instances, for the "Run on" picker (manual jobs, multi-GPU).
  const { data: instances } = usePolling(() => api.instances(), 5000);
  const { data: capsules, refresh: refreshCapsules, more: moreCapsules } = useNewest(
    api.runCapsules, 5000, { first: FEW, step: MORE, most: 500 },
  );
  const [finished, setFinished] = useState(FEW);
  const [find, setFind] = useState("");
  // The job that a notification is about.
  const [pointed, point] = usePointed();
  const machine = useMachine(instances);
  const { connected, picked, lost } = machine;
  const targetInstance = (asked ? asked.instance_id : picked?.id) ?? "";
  // This job may stop a server there that leaves it no GPU memory.
  const [stopServer, setStopServer] = useState(false);

  // "Run after" (Phase 77): parents this job waits on. Only unsettled
  // non-server jobs are offered - a dep on an already-succeeded task is
  // legal in the API but pointless to click (it is already satisfied).
  const [dependsOn, setDependsOn] = useState<string[]>([]);
  // Servers cannot be dependency parents: they never exit on their own, so
  // "after it succeeds" would mean never. The backend refuses one (422) by
  // the role its template declares, so the picker reads the same role
  // instead of keeping a list of names: the list it used to keep offered
  // llamacpp-serve, ray-cluster and vllm-cluster jobs that could only be
  // refused.
  const serverTemplates = new Set(
    templates.filter((t) => t.role === "server").map((t) => t.name),
  );
  // Of those, the ones that publish a port: a model API the backend lists
  // as an endpoint and probes. Those cards get the readiness chip.
  // ray-cluster is a server with no port, so there is nothing to probe.
  const apiServerTemplates = new Set(
    templates
      .filter((t) => t.role === "server" && (t.ports?.length ?? 0) > 0)
      .map((t) => t.name),
  );
  const depCandidates = (tasks ?? []).filter(
    (t) =>
      (t.status === "queued" || t.status === "running") &&
      !serverTemplates.has(t.template),
  );
  // One that was checked stays in the list when it is over, to be unchecked: the backend
  // refuses a job that waits for one that has failed.
  const runsAfter = [...new Set([...depCandidates.map((t) => t.id), ...dependsOn])]
    .map((id) => ({ id, task: tasks?.find((t) => t.id === id) }));
  const waitsForNothing = !!tasks && runsAfter.some(({ id, task }) =>
    dependsOn.includes(id) && (!task || ["failed", "skipped"].includes(task.status)));
  function toggleDep(id: string) {
    setDependsOn((prev) =>
      prev.includes(id) ? prev.filter((d) => d !== id) : [...prev, id],
    );
  }

  // Also called by the template editor after a save/delete, so a new custom
  // template appears in the picker immediately.
  async function toggleFavorite(name: string) {
    const current = templates.filter((t) => t.favorite).map((t) => t.name);
    const next = current.includes(name)
      ? current.filter((n) => n !== name)
      : [...current, name];
    try {
      await api.updatePreferences({ templates: { favorites: next } });
      loadTemplates();
    } catch {
      // A failed toggle keeps the list as it was; the star simply does
      // not change, which is the truthful rendering of "not saved".
    }
  }

  function loadTemplates() {
    api
      .templates()
      .then((r) => {
        setTemplates(r.templates);
        setTemplateErrors(r.errors);
        setResultsTo(r.results);
        // The pinned ones come first. Without one, nobody has said what they want.
        const first = r.templates[0];
        if (first?.favorite) setSelected((v) => v || first.name);
      })
      .catch((e) => setError(e.message));
  }

  useEffect(() => {
    loadTemplates();
  }, []);

  // The backend refuses such a job there; here it is said before.
  const noPlaceFor = (t: Template | undefined, i: Instance) =>
    t?.runs_without_filesystem === false && i.has_filesystem === false;
  const nowhere = (t: Template | undefined) =>
    connected.length > 0 && connected.every((i) => noPlaceFor(t, i));
  const target = machine.machines.find((i) => i.id === targetInstance);
  const label = (t: Template) =>
    nowhere(t) ? `${jobTitle(t.name)} (needs a filesystem)` : jobTitle(t.name);
  // `withToken`: for a model that is only given to the user's own token.
  async function copy(name: string, values: Record<string, unknown>, withToken = false) {
    setError("");
    setNotice("");
    try {
      openInEditor((await api.copyTemplate(name, values, withToken)).yaml);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }
  function choose(name: string) {
    setSelected(name);
    setSeed(null);
    setTraining(null);
    setFilesOn("");
  }
  // A new GPU for the job is looked for anew, where these files are.
  function filesAreOn(filesystem: string) {
    setFilesOn(filesystem);
    setAuto((before) => ({ ...before, region: "", filesystem: "" }));
  }
  const writtenBefore = (job: string) => writtenFor(job, tasks ?? [], templates);
  function goOn(step: NextStep, filesystem: string) {
    const at = Date.now();
    if (step.pulls) setPulls({ file: step.pulls, on: filesystem, at });
    if (!step.job) return;
    setSelected(step.job);
    setSeed(null);
    setTraining({ values: step.fills ?? {}, files: { fields: {}, more: [] }, at });
    filesAreOn(filesystem);
    if (step.trainsOn) {
      setTrainsOn({ file: step.trainsOn, at });
      setDrafting(true);
    } else formRef.current?.scrollIntoView({ behavior: "smooth" });
  }
  // What a job had that is over, to change what was wrong with it (Phase 661). Its
  // record can only run exactly the same once more.
  function fillAgain(t: Task) {
    const its = templates.find((one) => one.name === t.template);
    const fields = its?.parameters ?? [];
    // It asked a model at an address, and not one that happens to run now.
    if (its?.needs_model?.unless && t.parameters[its.needs_model.unless]) asking.pick(ELSEWHERE);
    setSelected(t.template);
    setSeed(null);
    setTraining({
      values: Object.fromEntries(
        fields
          .filter((p) => t.parameters[p.name] != null)
          .map((p) => [p.name, String(t.parameters[p.name])]),
      ),
      files: { fields: {}, more: [] },
      at: Date.now(),
    });
    setFilesOn(t.filesystem || (wroteTo(t.output_paths)[0]?.filesystem ?? ""));
    setAuto({
      enabled: t.auto_manage,
      provider: t.provider ?? "",
      gpu_type: t.gpu_type ?? "",
      region: t.region ?? "",
      filesystem: t.filesystem ?? "",
    });
    machine.setPicked(connected.find((i) => i.id === t.target_instance_id) ?? null);
    setError("");
    // They are put on its filesystem right before it starts, and deleted here after it.
    const lost = t.exit_code === null ? (t.files ?? []).map((f) => f.path) : [];
    setNotice(
      lost.length
        ? `${lost.join(", ")} came from your computer, and the job ended before it started. ` +
          "Choose it again if it is not on the filesystem."
        : "",
    );
    formRef.current?.scrollIntoView({ behavior: "smooth" });
  }
  // A model can come here without its machine only from a filesystem of Lambda.
  const wroteModel = (tasks ?? []).some(
    (t) => t.template === "gguf-quantize" && t.status === "succeeded",
  );
  const { data: lambdaDisks } = usePolling(
    async () => (wroteModel ? api.filesystems() : null),
    ONCE,
    `${wroteModel}`,
  );
  const cardOf = (t: Task) => {
    const template = templates.find((one) => one.name === t.template);
    const disk = wroteTo(t.output_paths)[0]?.filesystem;
    return {
      task: t,
      template,
      pointed,
      machineIsThere: !!instances?.some((i) => i.id === t.instance_id),
      onCopy: copy,
      onAgain: fillAgain,
      onRead: (filesystem: string, path: string) =>
        setReading({ filesystem, path, usedAt: t.started_at }),
      next: nextSteps(
        t,
        template,
        connected.some((i) => i.id === t.instance_id) ||
          !!lambdaDisks?.some((f) => f.name === disk),
      ),
      onNext: goOn,
    };
  };
  const fillIn = (p: ModelPreset) =>
    setSeed((s) => ({
      model_id: p.model_id,
      parameters: Object.fromEntries(
        Object.entries(p.parameters ?? {}).map(([name, value]) => [name, String(value)]),
      ),
      at: (s?.at ?? 0) + 1,
    }));
  const offersToStop =
    !auto.enabled &&
    targetInstance !== "" &&
    !asked &&
    template?.role !== "server" &&
    !!template?.gpu?.min_vram_gib;
  const copiesResults =
    !!resultsTo && template?.role !== "server" && (copyResults ?? auto.enabled);

  // Advisory model-vs-VRAM preflight. The GPU it checks against follows the
  // launch decision: auto-manage's chosen type, else the targeted (or first
  // connected) instance. Never blocks queueing; it just warns before the
  // boot + weight-download tax is paid on a model that cannot fit.
  const [fitModel, setFitModel] = useState("");
  const [fit, setFit] = useState<{ of: string; answer: ModelFit | null }>();
  const fitInstance = auto.enabled
    ? undefined
    : (target ?? connected[0]);
  const fitInstanceType = auto.enabled
    ? auto.gpu_type
    : (fitInstance?.instance_type ?? "");
  // The cloud is always NAMED, never left for the backend to fill in: an
  // omitted provider means the account's default cloud there, and sizing a
  // GPU from a catalog it is not in reads "unknown", which silently drops
  // the "will not fit" warning. A running instance knows its cloud. The
  // auto-manage form's GPUs come from the cloud that is chosen there.
  const fitProvider = auto.enabled ? auto.provider : fitInstance?.provider;
  // Where a model of one's own is read: on the disk of that machine.
  const fitDisk = fitModel.startsWith("/")
    ? (auto.enabled ? auto.filesystem : fitInstance?.filesystems?.[0]) || filesOn
    : "";
  // No cloud to name (an instance row without one) = no check, rather than a
  // check against whichever cloud happens to be the default.
  const fitQuestion =
    fitModel && fitInstanceType && fitProvider
      ? `${fitProvider} ${fitInstanceType} ${fitDisk} ${fitModel}`
      : "";
  useEffect(() => {
    if (!fitQuestion || !fitProvider) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      api
        .modelFit(modelName(fitModel), fitInstanceType, fitProvider, fitDisk)
        .catch(() => null)
        .then((answer) => !cancelled && setFit({ of: fitQuestion, answer }));
    }, 500);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [fitQuestion, fitModel, fitInstanceType, fitProvider, fitDisk]);
  // The wizard that rents a machine for a model, with the one that is typed here.
  const deploy = deployLink(
    modelName(fitModel),
    engine,
    fitModel.startsWith("/") ? filesOn : "",
  );
  // Never the verdict on the model or the GPU before.
  // The filesystem that the job will have, as far as that is known before it is sent.
  const itsDisk =
    (auto.enabled ? auto.filesystem : fitInstance?.filesystems?.[0]) || filesOn;
  const shownFit = fitQuestion && fit?.of === fitQuestion ? fit.answer : null;

  async function enqueue(values: Record<string, unknown>, along: Along[]) {
    const stop = new AbortController();
    stopSending.current = stop;
    setSubmitting(true);
    setError("");
    setNotice("");
    try {
      const autoConfig =
        auto.enabled && auto.gpu_type && auto.region && auto.filesystem
          ? {
              // The cloud the form's GPU, region and filesystem were
              // listed from. Without it the backend resolves the account
              // default and refuses a type from any other cloud.
              provider: auto.provider,
              gpu_type: auto.gpu_type,
              region: auto.region,
              filesystem: auto.filesystem,
            }
          : undefined;
      if (auto.enabled && !autoConfig) {
        setError(
          auto.provider === "gcp"
            ? "A new GPU for this job needs a zone and a data volume. Choose them under Where it runs."
            : "A new GPU for this job needs a region and a filesystem. Choose them under Where it runs.",
        );
        setSubmitting(false);
        return;
      }
      const files = await keepFiles(
        along,
        (sent, total) =>
          setSending(`${formatBytes(sent)} of ${formatBytes(total)} sent`),
        stop.signal,
      );
      setSending("");
      const { task, advice } = await api.enqueueTask(
        selected,
        values,
        autoConfig,
        !autoConfig && targetInstance ? targetInstance : undefined,
        dependsOn,
        offersToStop && stopServer,
        files,
        copiesResults,
      );
      const chained = dependsOn.length
        ? `; runs after ${dependsOn.length} job${dependsOn.length === 1 ? "" : "s"}`
        : "";
      setNotice(
        (autoConfig
          ? `Queued “${jobTitle(task.template)}” (${task.id}): Manifold will rent a ${gpu(autoConfig.gpu_type, autoConfig.provider)} for it${chained}`
          : `Queued “${jobTitle(task.template)}” (${task.id})${chained}`) +
          (files.length
            ? `. ${files.length === 1 ? files[0].path : `${files.length} files`} will be put on its filesystem before it starts`
            : "") +
          (advice ? `. ${advice}` : ""),
      );
      setDependsOn([]);
      setStopServer(false);
      // They are deleted with this job, so another one gets its own.
      forget(along);
      refresh();
    } catch (err) {
      // Not kept any more: the next try sends them again.
      if (err instanceof ApiError && err.status === 409) forget(along);
      if (err instanceof ApiError && asksForToken(err.message)) setRefused(values);
      setError(
        stop.signal.aborted
          ? "Stopped. Nothing was queued."
          : err instanceof ApiError ? err.message : String(err),
      );
    } finally {
      setSending("");
      setSubmitting(false);
    }
  }

  async function clearHistory() {
    // Confirmation is load-bearing, not politeness. This deletes operational
    // task_logs AND the succeeded-task rows that db.task_durations() reads
    // (the immutable capsule copy survives), so one
    // click silently flips the EstimateWidget on this same page from
    // "measured · N runs" back to "rough · no history yet". "Up to":
    // finished jobs a queued job still depends on are spared.
    if (
      !(await ask({
        title: `Clear up to ${counted(history.length, "finished job")}?`,
        text:
          `This removes operational task history and the rows that make cost ` +
          `estimates "measured" rather than "rough". Run records stay, with their ` +
          `logs; jobs from before there were records have none.`,
        action: "Clear",
      }))
    )
      return;
    setClearing(true);
    setError("");
    try {
      const { cleared } = await api.clearFinishedTasks();
      setNotice(`Cleared ${counted(cleared, "finished job")}; their run records stay`);
      refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setClearing(false);
    }
  }

  async function removeTask(id: string) {
    if (
      !(await ask({
        title: `Remove job ${id}?`,
        text:
          `Its operational logs are removed, and if it succeeded it no ` +
          `longer feeds the cost estimate for its template. Its run ` +
          `record, if there is one, stays.`,
        action: "Remove",
      }))
    )
      return;
    setError("");
    try {
      await api.deleteTask(id);
      refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  async function cancelTask(id: string) {
    setError("");
    setNotice("");
    try {
      const cancelled = await endAnyway(id, (owner) => api.cancelTask(id, owner));
      if (!cancelled) return;
      const { launch } = cancelled;
      refresh();
      if (!launch) return;
      const asking = launch.status === "launching" || launch.status === "retrying";
      if (
        asking &&
        (await ask({
          title: "Stop its launch too?",
          text:
            `The job is cancelled. Manifold is still asking for the GPU that ` +
            `was meant for it, and would pay for it until the idle timeout.`,
          action: "Stop launch",
          no: "Let it go on",
        })) &&
        (await endAnyway(launch.id, (owner) => api.cancelLaunch(launch.id, owner)))
      ) {
        setNotice("The job is cancelled, and its launch is stopped.");
        return;
      }
      setNotice(
        `The job is cancelled. The GPU launched for it ` +
          (asking ? "is still being asked for. " : "goes on and costs money. ") +
          `End it under Machines, or the idle timeout does.`,
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  async function openCapsule(id: string) {
    setCapsuleBusy(true);
    setError("");
    try {
      setCapsule(await api.runCapsule(id));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setCapsuleBusy(false);
    }
  }

  async function replayCapsule(id: string) {
    setCapsuleBusy(true);
    setError("");
    try {
      const replay = await api.replayRunCapsule(id);
      setNotice(`Queued “${jobTitle(replay.task.template)}” once more (${replay.task.id}).`);
      setCapsule(replay.capsule);
      refresh();
      refreshCapsules();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setCapsuleBusy(false);
    }
  }

  const said = (
    <>
      {notice && <p className="mt-3 text-xs text-emerald-700">{notice}</p>}
      {error && <p className="mt-3 text-xs text-red-700"><WithLinks text={namesJobs(error)} /></p>}
      {refused && template && asksForToken(error) && (
        <CopyWithToken onCopy={() => copy(template.name, refused, true)} />
      )}
    </>
  );
  const active = (tasks ?? []).filter(isActiveJob);
  const chains = useMemo(() => chainsOf(tasks ?? []), [tasks]);
  const history = (tasks ?? []).filter((t) => !isActiveJob(t));
  const words = find.toLowerCase().split(/\s+/).filter(Boolean);
  const found = words.length
    ? history.filter((t) => words.every((word) => inWords(t).includes(word)))
    : history;

  return (
    // Columns that may be narrower than what stands in them (Phase 525).
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(360px,460px)_minmax(0,1fr)]">
      {/* Once the jobs are there: then it is known whether this one is among
          those that are shown. An older one is looked for by its id. */}
      {tasks && (
        <Asked
          answers={{
            job: (id) => {
              setFind(history.findIndex((t) => t.id === id) >= finished ? id : "");
              point(id);
            },
          }}
        />
      )}
      {reading && (
        <TextFile
          key={`${reading.filesystem}:${reading.path}`}
          filesystem={reading.filesystem}
          path={reading.path}
          below={reading.below}
          usedAt={reading.usedAt}
          onClose={() => setReading(null)}
          onSaved={reading.renamed}
        />
      )}
      <div className="lg:col-span-2">
        <PageTitle name="Jobs">
          Work that a GPU machine does for you: run a model, make training data, train.
          What it writes to your storage stays when the machine ends.
        </PageTitle>
      </div>
      <section>
        <h2
          ref={formRef}
          className="mb-3 scroll-mt-20 text-sm font-semibold uppercase tracking-wide text-zinc-500"
        >
          Queue a job
        </h2>
        <div className="space-y-4 rounded-lg border border-zinc-200 bg-white p-5">
          <div className="block text-xs font-medium text-zinc-600">
            <div className="flex items-center justify-between">
              <span>What do you want to do?</span>
              {/* One star, acting on the SELECTED template. The backend
                  sorts favorites first, so the reward for starring is
                  immediate: your job stops hiding in a 20-entry list. */}
              {template && (
                <button
                  type="button"
                  onClick={() => void toggleFavorite(template.name)}
                  title={
                    template.favorite
                      ? "Remove from favorites"
                      : "Pin to the top of this list"
                  }
                  className={
                    template.favorite
                      ? "text-amber-500 hover:text-amber-600"
                      : "text-zinc-400 hover:text-amber-500"
                  }
                >
                  {template.favorite ? "\u2605 favorite" : "\u2606 favorite"}
                </button>
              )}
            </div>
            <select
              aria-label="Template"
              className="mt-1 w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
              value={selected}
              onChange={(e) => choose(e.target.value)}
            >
              <option value="">Choose one</option>
              {jobsByGoal(templates).map(([goal, jobs]) => (
                <optgroup key={goal} label={goal}>
                  {jobs.map((t) => (
                    <option key={t.name} value={t.name}>
                      {label(t)}
                      {jobTitle(t.name) !== t.name && ` · ${t.name}`}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>
          {!template &&
            jobsByGoal(templates).map(([goal, jobs]) => (
              <div key={goal}>
                <p className="text-xs font-medium text-zinc-500">{goal}</p>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {jobs.map((t) => (
                    <button
                      key={t.name}
                      type="button"
                      onClick={() => choose(t.name)}
                      title={`${t.name}: ${t.description}`}
                      className="max-w-full rounded border border-zinc-300 bg-zinc-50 px-2.5 py-1.5 text-left text-xs font-medium text-zinc-800 hover:border-zinc-900"
                    >
                      {label(t)}
                    </button>
                  ))}
                </div>
              </div>
            ))}
          {template && (
            <>
              {/* The launch decision is made here: what this job does and
                  what GPU it needs, in a callout right under the picker. */}
              <div className="rounded border border-zinc-200 bg-zinc-50 p-3 text-xs text-zinc-600">
                <p>{template.description}</p>
                {template.gpu?.min_vram_gib ? (
                  <p className="mt-1 font-medium text-zinc-700">
                    Needs a GPU with {template.gpu.min_vram_gib} GiB of memory or more.
                  </p>
                ) : null}
                {template.runs_without_filesystem === false && (
                  <p className="mt-1">Keeps its files on a filesystem.</p>
                )}
                {/* Only whoever wrote a template can do something about it. */}
                {template.warnings?.map((w) => (
                  <p
                    key={w}
                    className={`mt-1 ${template.custom ? "text-amber-700" : "text-zinc-500"}`}
                  >
                    {template.custom ? "Warning" : "Good to know"}: {w}
                  </p>
                ))}
              </div>

              {engine && shelf && (
                <ModelShelf
                  key={engine}
                  shelf={shelf}
                  engine={engine}
                  cloud={fitProvider || usual}
                  machineType={fitInstanceType}
                  // What stands in the form: typing another name chooses none of them.
                  chosen={seed && fitModel === seed.model_id ? seed.model_id : ""}
                  onChoose={fillIn}
                  onLlamaCpp={(p) => {
                    choose("llamacpp-serve");
                    fillIn(p);
                  }}
                />
              )}

              <ParameterForm
                key={`${template.name}:${seed?.at ?? ""}:${training?.at ?? ""}`}
                template={template}
                onSubmit={enqueue}
                submitting={submitting}
                progress={sending}
                onStop={() => stopSending.current?.abort()}
                onModelChange={setFitModel}
                initialFiles={training?.files}
                suggested={engine && shownFit?.parsers?.[engine]}
                initialValues={
                  engine && seed
                    ? { [modelField(template)]: seed.model_id, ...seed.parameters }
                    : training?.values
                }
                said={said}
                showsScript={showsScript}
                onShowScript={setShowsScript}
                onCopy={(values) => copy(template.name, values)}
                onRead={itsDisk ? (path, below, renamed) =>
                  setReading({ filesystem: itsDisk, path, below, renamed }) : undefined}
                whenEmpty={{
                  ...Object.fromEntries(Object.entries(writtenBefore(job)).map(([field, results]) => [
                    field,
                    (fill: (values: Record<string, string>) => void) => (
                      <EarlierResults
                        results={results}
                        onChoose={(r) => {
                          fill(r.fills);
                          if (r.filesystem) filesAreOn(r.filesystem);
                        }}
                      />
                    ),
                  ])),
                  // A training needs this file, and the way to one was in a card at the
                  // end of the page.
                  ...(job === "axolotl-finetune" && { config_path: () => (
                    <p className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
                      <button
                        type="button"
                        className="rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-100"
                        onClick={() => {
                          setDrafting(true);
                          draftRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
                        }}
                      >
                        Have a model write one
                      </button>
                      <span>if you have none. You say what to teach.</span>
                    </p>
                  ) }),
                  // Nobody can hold rows back after the training, but new ones do as well.
                  ...(job === "llm-eval" && tasks && !("eval_name" in writtenBefore(job)) && { eval_name: () => (
                    <p className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
                      <span>No job in the history held rows back.</span>
                      <button
                        type="button"
                        className="rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-100"
                        onClick={() => {
                          choose("llm-synthesize");
                          formRef.current?.scrollIntoView({ behavior: "smooth" });
                        }}
                      >
                        Have the teacher answer new rows
                      </button>
                      <span>that your model was not trained on, and write the name of that file here.</span>
                    </p>
                  ) }),
                }}
                decided={asked && template.needs_model ? {
                  [template.needs_model.port]: String(asked.port),
                  ...(template.needs_model.unless && { [template.needs_model.unless]: "" }),
                } : undefined}
                front={[
                  ...(template.needs_model?.unless && !asking.looking ? [template.needs_model.unless] : []),
                  ...(NOT_LATER[job] ?? []),
                ]}
              >
                {template.needs_model && (
                  <AskedModel
                    of={asking}
                    addressField={template.needs_model.unless ? fieldTitle(template.needs_model.unless) : ""}
                    machineIsThere={connected.length > 0}
                    onServe={() => {
                      choose("vllm-serve");
                      formRef.current?.scrollIntoView({ behavior: "smooth" });
                    }}
                  />
                )}
                {/* What it does comes first. Then where, and what that
                    costs: right above the button that starts it. */}
                {/* Rent a GPU just for this job (launch -> run -> sync ->
                    terminate), or leave off to run on a connected instance. */}
                {!asked && !asking.looking && (
                  <AutoManageControls
                    value={auto}
                    template={selected}
                    filesOn={filesOn}
                    isServer={serverTemplates.has(selected)}
                    deploy={deploy}
                    onChange={setAuto}
                  />
                )}

                {/* Manual jobs: which running instance takes this job. With
                    one instance this is informational; with several it is the
                    multi-GPU router. */}
                {!auto.enabled && !asked && machine.machines.length > 0 && (
                  <label className="block text-xs font-medium text-zinc-600">
                    Run on
                    <MachineSelect
                      of={machine}
                      none={`first free machine (${connected.length} connected)`}
                      blocked={(i) => (noPlaceFor(template, i) ? "no filesystem" : "")}
                      className="mt-1 w-full min-w-0 rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
                    />
                  </label>
                )}
                {!auto.enabled && !asked && picked && lost && (
                  <p className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                    {lost === "gone"
                      ? `${picked.name} is gone. Choose another machine, or the first free one.`
                      : `${picked.name} is not connected at the moment. The job waits until it is.`}
                  </p>
                )}
                {!auto.enabled &&
                  (target ? noPlaceFor(template, target) : nowhere(template)) && (
                    <p className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                      {target
                        ? `${target.name} has no filesystem, so this job cannot run there.`
                        : "No connected machine has a filesystem, so this job cannot run on them. It waits if one that has a filesystem is starting, and fails otherwise."}{" "}
                      A filesystem cannot be attached later: launch a machine
                      with one
                      {template.role === "server"
                        ? "."
                        : ", or choose a new GPU for this job above."}
                    </p>
                  )}
                {/* Gated on instances != null: before /instances has answered
                    (or if it never does), "no machine is connected" is a
                    guess - and one that steers toward renting a SECOND GPU
                    while the first may be running fine. */}
                {!auto.enabled && !asked && !picked && instances != null && connected.length === 0 && (
                  <p className="rounded border border-zinc-200 bg-zinc-100 px-3 py-2 text-xs text-zinc-500">
                    No machine is connected: this job will wait in the queue
                    until one is (launch one on Machines)
                    {serverTemplates.has(selected) ? (
                      <>
                        . Or{" "}
                        <Link href={deploy} className="font-medium text-teal-600 hover:underline">
                          deploy the model from the Models page
                        </Link>
                        , which can rent the GPU too.
                      </>
                    ) : (
                      ", or choose a new GPU for this job above."
                    )}
                  </p>
                )}
                {shownFit && (shownFit.verdict === "no" || shownFit.verdict === "tight") && (
                  <p
                    className={`rounded border px-3 py-2 text-xs ${
                      shownFit.verdict === "no"
                        ? "border-red-200 bg-red-50 text-red-700"
                        : "border-amber-200 bg-amber-50 text-amber-700"
                    }`}
                  >
                    <WithLinks text={shownFit.note} />
                    {shownFit.verdict === "no" && serverTemplates.has(selected) && (
                      <>
                        {" "}
                        <Link href={deploy} className="font-medium underline">
                          Rent a machine that fits
                        </Link>
                      </>
                    )}
                  </p>
                )}
                {offersToStop && (
                  <label className="flex items-start gap-2 text-xs text-zinc-600">
                    <input
                      type="checkbox"
                      checked={stopServer}
                      onChange={(e) => setStopServer(e.target.checked)}
                      className="mt-0.5 rounded border-zinc-300"
                    />
                    <span>
                      Stop a model server there if it leaves no GPU memory for
                      this job. It is stopped when it is this job&apos;s turn, even
                      if somebody is chatting with it. Otherwise the job waits
                      until you stop it.
                    </span>
                  </label>
                )}
                {/* Run after (Phase 77): chain this job behind others. It
                    stays queued until every checked job succeeds, and settles
                    as "skipped" if one of them fails. A GPU that is
                    only for this job is not rented until the parents finish. */}
                {runsAfter.length > 0 && (
                  <div className="rounded border border-zinc-200 bg-zinc-50 p-3">
                    <p className="text-xs font-medium text-zinc-600">
                      Run after
                    </p>
                    <p className="mt-0.5 text-[11px] text-zinc-500">
                      Waits until every checked job succeeds; if one fails,
                      this job is skipped instead of run.
                      {auto.enabled &&
                        " The GPU is not rented until they finish."}
                    </p>
                    <div className="mt-2 space-y-1">
                      {runsAfter.map(({ id, task }) => (
                        <label
                          key={id}
                          className="flex items-center gap-2 text-xs text-zinc-700"
                        >
                          <input
                            type="checkbox"
                            checked={dependsOn.includes(id)}
                            onChange={() => toggleDep(id)}
                            className="rounded border-zinc-300"
                          />
                          {task && <span className="font-medium">{jobTitle(task.template)}</span>}
                          <span className="font-mono text-zinc-400">{id}</span>
                          <StatusBadge status={task?.status ?? "removed"} />
                        </label>
                      ))}
                    </div>
                    {waitsForNothing && (
                      <p className="mt-2 text-xs text-amber-800">
                        A job that you checked has not succeeded, so this one would never
                        run. Uncheck it.
                      </p>
                    )}
                  </div>
                )}
                <CopyResults
                  template={template}
                  to={resultsTo}
                  ownMachine={auto.enabled}
                  checked={copiesResults}
                  onChange={setCopyResults}
                />
                {/* Advisory pre-launch estimate: what a run of this template is
                    likely to cost. With a GPU of its own it is about that one. */}
                {estimatedAt && (
                  <EstimateWidget
                    template={template.name}
                    instanceType={
                      auto.enabled && auto.gpu_type ? auto.gpu_type : undefined
                    }
                    provider={estimatedAt}
                  />
                )}
              </ParameterForm>
            </>
          )}
          {!template && said}
          {Object.entries(templateErrors).map(([file, message]) => (
            <p key={file} className="mt-3 text-xs text-amber-700">
              {file}: {message}
            </p>
          ))}
        </div>

        <h2 className="mb-3 mt-8 text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Before and after a job
        </h2>
        {/* The config a fine-tune reads, drafted from a plain-words spec
            (Phase 84). It sits beside the queue because the config is what
            axolotl-finetune above takes as its config_path. */}
        <div className="space-y-3">
          <div ref={draftRef}>
            <DistillConfigPanel
              key={trainsOn.at}
              trainsOn={trainsOn.file}
              written={writtenBefore("axolotl-finetune").trainsOn}
              open={drafting}
              onOpen={setDrafting}
              connected={connected}
              onTrain={(values, files) => {
                // A copy of it that somebody chose is filled in as well.
                if (job !== "axolotl-finetune") setSelected("axolotl-finetune");
                setSeed(null);
                setTraining({ values, files, at: Date.now() });
                formRef.current?.scrollIntoView({ behavior: "smooth" });
              }}
            />
          </div>
          <OwnItLocallyPanel
            key={pulls.at}
            pulls={pulls.file}
            pullsFrom={pulls.on}
            instances={instances}
            onStarted={() => router.push("/models")}
          />
          <TemplateEditor
            templates={templates}
            onChanged={loadTemplates}
            onUse={(name) => {
              choose(name);
              formRef.current?.scrollIntoView({ behavior: "smooth" });
            }}
          />
        </div>
      </section>

      <section className="min-w-0 space-y-6">
        <PollErrorBanner
          error={tasksError}
          stale={tasksStale}
          lastSuccess={tasksLastSuccess}
          what="job list"
        />
        {/* Stale = the poll is failing but old data exists: grey it and block
            interaction, same as the home page's instance cards, so a
            snapshot cannot be cancelled/removed as if it were live. */}
        <div
          className={`space-y-6 ${tasksStale ? "pointer-events-none opacity-40" : ""}`}
        >
        {showGraph && chains.length > 0 && <VisualTaskGraph chains={chains} />}
        <div>
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
              Active {active.length > 0 && `(${active.length})`}
            </h2>
            {chains.length > 0 && (
              <button
                onClick={() => setShowGraph((shown) => !shown)}
                className="rounded border border-zinc-300 px-2 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
              >
                {showGraph ? "Hide the graph" : "Show as a graph"}
              </button>
            )}
          </div>
          <div className="space-y-3">
            {active.map((t) => (
              <TaskCard
                key={t.id}
                {...cardOf(t)}
                servesApi={apiServerTemplates.has(t.template)}
                onRemove={removeTask}
                onCancel={cancelTask}
                onCapsule={openCapsule}
              />
            ))}
            {/* "No active jobs." only once the list has actually loaded:
                before that it is not a fact, it is a hope. */}
            {active.length === 0 && tasks != null && (
              <p className="rounded-lg border border-dashed border-zinc-300 p-6 text-center text-sm text-zinc-500">
                No active jobs.
              </p>
            )}
          </div>
        </div>

        <div>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
              History {history.length > 0 && `(${history.length})`}
            </h2>
            {(history.length > FEW || find) && (
              <input
                type="search"
                value={find}
                onChange={(e) => {
                  setFind(e.target.value);
                  setFinished(FEW);
                }}
                placeholder="Find a job, a model, a file…"
                aria-label="Find in the history"
                className="ml-auto w-56 rounded border border-zinc-300 bg-white px-2 py-1 text-xs"
              />
            )}
            {history.length > 0 && (
              <button
                onClick={clearHistory}
                disabled={clearing}
                className="rounded border border-zinc-300 px-2 py-1 text-xs text-zinc-600 hover:bg-zinc-50 disabled:opacity-50"
              >
                {clearing ? "Clearing..." : "Clear history"}
              </button>
            )}
          </div>
          <div className="space-y-3">
            {found.slice(0, finished).map((t) => (
              <TaskCard
                key={t.id}
                {...cardOf(t)}
                servesApi={apiServerTemplates.has(t.template)}
                onRemove={removeTask}
                onCancel={cancelTask}
                onCapsule={openCapsule}
              />
            ))}
            {history.length === 0 && tasks != null && (
              <p className="rounded-lg border border-dashed border-zinc-300 p-6 text-center text-sm text-zinc-500">
                No finished jobs yet.
              </p>
            )}
            {history.length > 0 && found.length === 0 && (
              <p className="rounded-lg border border-dashed border-zinc-300 p-6 text-center text-sm text-zinc-500">
                No finished job has “{find.trim()}” in it.
              </p>
            )}
          </div>
          <ShowOlder
            shown={Math.min(finished, found.length)}
            of={found.length}
            what={words.length ? "jobs found" : "finished jobs"}
            onMore={() => setFinished((n) => n + MORE)}
          />
        </div>
        {/* Every job has a record, so without one there is nothing to say. */}
        {capsules && capsules.total > 0 && (
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
            Run records ({capsules.total})
          </h2>
          <p className="mb-3 mt-1 text-xs text-zinc-500">
            What each job was sent with and what came of it. They stay when the history is
            cleared, and a job can be run again from its record.
          </p>
          <div className="space-y-2">
            {capsules.capsules.map((c) => (
              <button
                key={c.id}
                onClick={() => void openCapsule(c.id)}
                className="flex w-full flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-200 bg-white p-3 text-left text-xs hover:border-violet-300"
              >
                <span className="flex items-center gap-2">
                  <Badge label={c.status} tone={c.status === "succeeded" ? "green" : "zinc"} />
                  <span className="font-medium text-zinc-700">{jobTitle(c.template_name)}</span>
                  <span className="font-mono text-violet-600">{c.id}</span>
                  {/* "removed" already says the task row is gone. */}
                  {!c.task_present && c.status !== "removed" && (
                    <span className="text-zinc-400">history cleared</span>
                  )}
                </span>
                {/* The submission's hash only. The result has its own, and
                    checking it means reading the run's whole log, so the
                    list does not: the capsule panel does, one at a time. */}
                <span
                  className="font-mono text-zinc-400"
                  title="Compared by SHA-256. Open the record to compare its result too."
                >
                  {c.integrity_verified
                    ? "unchanged since it was sent"
                    : "changed since it was sent"}
                </span>
              </button>
            ))}
          </div>
          <ShowOlder
            shown={capsules.capsules.length}
            of={capsules.total}
            what="records"
            onMore={moreCapsules}
          />
        </div>
        )}
        </div>
      </section>
      {capsule && (
        <CapsulePanel
          capsule={capsule}
          busy={capsuleBusy}
          onClose={() => setCapsule(null)}
          onReplay={replayCapsule}
        />
      )}
    </div>
  );
}

const UNCHANGED = "Unchanged since then (SHA-256 compared)";
const CHANGED = "Changed since then: its SHA-256 does not match";

function CapsulePanel({
  capsule,
  busy,
  onClose,
  onReplay,
}: {
  capsule: RunCapsule;
  busy: boolean;
  onClose: () => void;
  onReplay: (id: string) => void;
}) {
  const result = capsule.result;
  // No result AND no task row: nothing is left that could run or settle,
  // so "pending" would be a promise nobody can keep. Only when the backend
  // says the task is gone (false); an absent field is not that.
  const removed = !result && capsule.task_present === false;
  const [exportError, setExportError] = useState("");
  async function download(format: "json" | "markdown") {
    setExportError("");
    try {
      await downloadRunCapsule(capsule.id, format);
    } catch (err) {
      setExportError(err instanceof ApiError ? err.message : String(err));
    }
  }
  return (
    <ModalPortal onClose={onClose} labelledBy="capsule-title">
      <div className="absolute inset-0 bg-black/40" onClick={onClose} />
      <div className="relative z-10 max-h-[90vh] w-full max-w-3xl overflow-y-auto rounded-xl bg-white p-6 shadow-xl">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-xs font-medium uppercase tracking-wide text-violet-600">
              Run record
            </p>
            <h2 id="capsule-title" className="mt-1 text-lg font-semibold text-zinc-900">
              {jobTitle(capsule.snapshot.template.name)}
            </h2>
            <p className="font-mono text-xs text-zinc-500">{capsule.id}</p>
          </div>
          <button onClick={onClose} className="text-sm text-zinc-500 hover:text-zinc-900">
            Close
          </button>
        </div>

        <div className="mt-4 grid gap-3 text-xs sm:grid-cols-2">
          <div className="rounded border border-zinc-200 p-3">
            <p className="font-medium text-zinc-700">What was sent</p>
            <p className={capsule.integrity_verified ? "text-emerald-700" : "text-red-700"}>
              {capsule.integrity_verified ? UNCHANGED : CHANGED}
            </p>
            <p className="mt-1 break-all font-mono text-zinc-400">{capsule.capsule_sha256}</p>
          </div>
          <div className="rounded border border-zinc-200 p-3">
            <p className="font-medium text-zinc-700">Result</p>
            <p>{result ? result.status : removed ? "removed" : "pending"}</p>
            {removed && (
              <p className="mt-1 text-zinc-500">
                The job was removed before its result was written down. What
                happened to it is not known, and will not be.
              </p>
            )}
            {/* The result's own hash check, beside the submission's. null =
                no result to check, which is not a pass and prints nothing. */}
            {capsule.result_integrity_verified === true && (
              <p className="text-emerald-700">{UNCHANGED}</p>
            )}
            {capsule.result_integrity_verified === false && (
              <p className="text-red-700">{CHANGED}</p>
            )}
            {capsule.result_sha256 && (
              <p className="mt-1 break-all font-mono text-zinc-400">{capsule.result_sha256}</p>
            )}
            {/* Only a known mismatch is said. null and absent print nothing. */}
            {capsule.summary_matches_result === false && (
              <p className="mt-1 text-red-700">
                The list shows a status, runtime or cost for this run that
                does not match this record. Trust this record.
              </p>
            )}
          </div>
        </div>

        <dl className="mt-4 grid gap-x-5 gap-y-2 text-xs sm:grid-cols-[9rem_1fr]">
          <dt className="text-zinc-500">Repeats</dt>
          <dd className="font-mono">{capsule.parent_capsule_id ?? "no earlier run"}</dd>
          <dt className="text-zinc-500">Image</dt>
          <dd className="break-all font-mono">{capsule.snapshot.template.image_ref}</dd>
          <dt className="text-zinc-500">Image digest</dt>
          <dd className="break-all font-mono">{result?.resolved_image_digest ?? "unknown"}</dd>
          <dt className="text-zinc-500">{result ? "Where it ran" : "Where it is to run"}</dt>
          <dd className="break-words">{whereItRan(capsule)}</dd>
          <dt className="text-zinc-500">Settings</dt>
          <dd className="space-y-0.5">
            {/* All of them: the template's own values may be others today. */}
            {chosenFor(capsule.snapshot.parameters, undefined).map(([name, value]) => (
              <span key={name} className="block break-words">
                {fieldTitle(name)}: <span className="break-all font-mono">{value}</span>
              </span>
            ))}
          </dd>
          {capsule.snapshot.files && (
            <>
              <dt className="text-zinc-500">Came with it</dt>
              <dd className="break-all">
                {capsule.snapshot.files.map((f) => (
                  <span key={f.path} className="block" title={`SHA-256 ${f.sha256}`}>
                    <span className="font-mono">{f.path}</span>{" "}
                    ({f.folder ? "a folder, " : ""}{formatBytes(f.bytes)})
                  </span>
                ))}
              </dd>
            </>
          )}
          <dt className="text-zinc-500">Runtime / cost</dt>
          <dd>
            {result?.runtime_seconds == null ? "unknown" : formatDuration(result.runtime_seconds)}
            {result?.actual_cost_cents != null && ` · $${(result.actual_cost_cents / 100).toFixed(2)}`}
          </dd>
          <dt className="text-zinc-500">Outputs</dt>
          <dd className="break-all font-mono">{result?.output_paths.join(", ") || "none recorded"}</dd>
        </dl>

        <details className="mt-4 rounded border border-zinc-200 p-3 text-xs">
          <summary className="cursor-pointer font-medium text-zinc-700">The job as it was sent</summary>
          <pre className="mt-3 overflow-x-auto whitespace-pre-wrap rounded border border-zinc-200 bg-zinc-950 p-3 font-mono text-zinc-800">
            {capsule.snapshot.template.rendered_yaml}
          </pre>
        </details>
        {result?.logs?.length ? (
          <details className="mt-3 rounded border border-zinc-200 p-3 text-xs">
            <summary className="cursor-pointer font-medium text-zinc-700">
              Log ({result.logs.length} {result.logs.length === 1 ? "line" : "lines"})
            </summary>
            <pre className="mt-3 max-h-64 overflow-y-auto whitespace-pre-wrap rounded border border-zinc-200 bg-zinc-950 p-3 font-mono text-zinc-800">
              {result.logs.map((l) => l.line).join("\n")}
            </pre>
          </details>
        ) : null}

        <div className="mt-5 flex flex-wrap gap-2">
          <button
            onClick={() => onReplay(capsule.id)}
            disabled={busy || !capsule.integrity_verified}
            className="rounded bg-violet-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-violet-700 disabled:opacity-50"
          >
            {busy ? "Working..." : "Run it again"}
          </button>
          <button onClick={() => void download("json")} className="rounded border px-3 py-1.5 text-xs">
            Export JSON
          </button>
          <button onClick={() => void download("markdown")} className="rounded border px-3 py-1.5 text-xs">
            Export Markdown
          </button>
          {exportError && <p className="w-full text-xs text-red-700">{exportError}</p>}
          <p className="w-full text-[11px] text-zinc-400">
            It runs the same job once more, as it was sent then, and that run gets a record of its own. It does not wait for the jobs that the first one waited for.
            {capsule.snapshot.files &&
              " The files that came with it have to be on the filesystem still. If one has changed, it does not start and says so; what is in a folder is not compared."}
          </p>
        </div>
      </div>
    </ModalPortal>
  );
}

// For a job whose model is only given to people with a token, which the job does not get.
function CopyWithToken({ onCopy }: { onCopy: () => void }) {
  return (
    <button
      type="button"
      onClick={onCopy}
      title="Opens the editor below with a job of your own that is given your token. Nothing is saved until you save it."
      className="mt-2 rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-100"
    >
      Make a copy that gets my token
    </button>
  );
}

const CANCELLABLE = ["queued", "waiting", "launching", "ready"];

// A value of a job. One that names a text file on the job's filesystem opens it.
function ItsFile({
  names,
  value,
  filesystem,
  onRead,
}: {
  names?: NamesFile;
  value: string;
  filesystem?: string;
  onRead: (filesystem: string, path: string) => void;
}) {
  if (!names || names.folder || !filesystem || !isText(value))
    return <span className="font-mono text-zinc-600">{value}</span>;
  return (
    <button
      type="button"
      onClick={() => onRead(filesystem, `${names.below}${value}`)}
      title="Read it, or change it"
      className="break-all text-left font-mono text-teal-700 hover:underline"
    >
      {value}
    </button>
  );
}

function TaskCard({
  task,
  template,
  pointed,
  machineIsThere,
  next,
  onNext,
  onCopy,
  onAgain,
  onRead,
  servesApi,
  onRemove,
  onCancel,
  onCapsule,
}: {
  task: Task;
  // Undefined: it is not loaded yet, or somebody deleted it.
  template: Template | undefined;
  // The job that a link to the page asked for.
  pointed: Pointed;
  // Its machine has a card on the Machines page.
  machineIsThere: boolean;
  // What can be done with what it wrote.
  next: NextStep[];
  onNext: (step: NextStep, filesystem: string) => void;
  onCopy: (name: string, values: Record<string, unknown>, withToken: boolean) => void;
  onAgain: (task: Task) => void;
  onRead: (filesystem: string, path: string) => void;
  // This job's template is a server that publishes a model API.
  servesApi: boolean;
  onRemove: (id: string) => void;
  onCancel: (id: string) => void;
  onCapsule: (id: string) => void;
}) {
  const gpu = useGpuWords();
  const { ref, ring } = usePointedAt<HTMLDivElement>(task.id, pointed);
  const [showLogs, setShowLogs] = useState(false);
  const [failTail, setFailTail] = useState<string[] | null>(null);

  // A running server job is reachable at the local OpenAI proxy; ServeStatus
  // (below) probes readiness and renders the chip + terminal button. Any
  // server template with a port qualifies (llamacpp-serve and custom ones
  // included), not a fixed pair of names.
  const probeServe = task.status === "running" && servesApi;
  // What to call the model until the backend has named it. Only for the
  // tooltip: the terminal button uses the name the backend serves it under.
  const modelHint =
    typeof task.parameters?.model_id === "string"
      ? task.parameters.model_id
      : task.template;
  const instanceId = task.instance_id;

  // Stopping a job on purpose is not a failure. The backend deliberately
  // writes error="cancelled by user" so the card would NOT show "a baffling
  // container exited 137" (dispatcher.py) - but its completion funnel still
  // settles the row as status="failed" with the container's real exit code,
  // so without this gate a click on Stop produced a red failed badge, a red
  // error line, an auto-opened post-mortem, and "exit 137".
  const wasCancelled =
    task.status === "failed" && task.error === "cancelled by user";

  const chosen = chosenFor(task.parameters, template);
  const auto = task.auto_manage;
  const lc = task.lifecycle;
  // In-flight auto-managed jobs must not be removed (their instance is still
  // being managed); they can be cancelled instead while pre-run.
  const inFlightAuto = auto && !!lc && !TERMINAL_LIFECYCLE.includes(lc);
  // Any job that has not settled can be stopped: queued jobs settle as
  // cancelled; running jobs (servers included, which never exit on their
  // own) get their container stopped on the instance.
  const canCancel = auto
    ? !!lc && (CANCELLABLE.includes(lc) || lc === "running")
    : task.status === "queued" || task.status === "running";

  // A failed job must show WHY inline, not just its exit code: pull the last 10
  // lines of its retained log automatically. Not for a cancel - the user
  // stopped it; there is no mystery to post-mortem.
  useEffect(() => {
    if (task.status !== "failed" || task.error === "cancelled by user") return;
    let cancelled = false;
    api
      .taskLogs(task.id, 10)
      .then((l) => {
        if (!cancelled) setFailTail(l.map((x) => x.line));
      })
      .catch(() => {
        if (!cancelled) setFailTail([]);
      });
    return () => {
      cancelled = true;
    };
  }, [task.id, task.status, task.error]);

  const finished = task.status !== "running" && task.status !== "queued";

  return (
    <div ref={ref} className={`rounded-lg border border-zinc-200 bg-white p-4 ${ring}`}>
      {/* flex-wrap + min-w-0/shrink-0: this row packs badges, id, cost,
          buttons - wider than the column at every real window size. Without
          wrap the labels broke mid-word (the pattern to copy is the run
          card header on the Autopilot page). */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          {wasCancelled ? (
            <Badge label="cancelled" tone="zinc" />
          ) : (
            <StatusBadge status={task.status} />
          )}
          {auto && (
            <span
              className="rounded bg-sky-100 px-1.5 py-0.5 text-[11px] font-medium text-sky-800"
              title="Manifold rents a GPU only for this job and ends it afterwards"
            >
              own GPU
            </span>
          )}
          <span className="text-sm font-medium">{jobTitle(task.template)}</span>
          {jobTitle(task.template) !== task.template && (
            <span className="font-mono text-xs text-zinc-500">{task.template}</span>
          )}
          <span className="font-mono text-xs text-zinc-400">{task.id}</span>
          {task.created_by && (
            <span
              className="rounded bg-zinc-100 px-1.5 py-0.5 text-[11px] text-zinc-500"
              title="Whose token queued this job. Older jobs do not say."
            >
              by {task.created_by}
            </span>
          )}
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-3 text-xs text-zinc-500">
          {finished && task.runtime_seconds !== null && (
            <span
              className="font-mono text-zinc-400"
              title={
                task.actual_cost_cents !== null
                  ? "What this job actually cost: run time at the machine's hourly rate. Compare against the pre-launch estimate."
                  : "Run time. No cost shown: this machine was not launched by Manifold, so its rate is unknown."
              }
            >
              {formatDuration(task.runtime_seconds)}
              {task.actual_cost_cents !== null &&
                ` · $${(task.actual_cost_cents / 100).toFixed(2)}`}
            </span>
          )}
          {/* No exit code on a cancel: 137 is just what SIGKILL looks like,
              and rendering it red re-frames the user's own click as a
              crash. The code is still in Logs for anyone who wants it. */}
          {/* Nor on a success, which says the same. */}
          {task.exit_code !== null && task.exit_code !== 0 && finished && !wasCancelled && (
            <span
              className="font-mono text-red-600"
              title="Container exit code (the honest signal; see Logs)"
            >
              exit {task.exit_code}
            </span>
          )}
          {task.machine &&
            (machineIsThere && task.instance_id ? (
              <Link
                href={`/?machine=${encodeURIComponent(task.instance_id)}`}
                title="Show the machine"
                className="break-all text-teal-700 hover:underline"
              >
                on {gpu(task.machine)}
              </Link>
            ) : (
              <span className="break-all">on {gpu(task.machine)}</span>
            ))}
          <span>{formatDate(task.created_at)}</span>
          {probeServe && instanceId && (
            <ServeStatus
              modelHint={modelHint}
              instanceId={instanceId}
              taskId={task.id}
            />
          )}
          <button
            onClick={() => setShowLogs((s) => !s)}
            className="rounded border border-zinc-300 px-2 py-0.5 hover:bg-zinc-50"
          >
            {showLogs ? "Hide logs" : "Logs"}
          </button>
          {task.capsule_id && (
            <button
              onClick={() => onCapsule(task.capsule_id!)}
              title="What was sent, what came out, and its whole log"
              className="rounded border border-violet-200 px-2 py-0.5 text-violet-700 hover:bg-violet-50"
            >
              Record
            </button>
          )}
          {canCancel && (
            <button
              onClick={() => onCancel(task.id)}
              title={
                task.status === "running"
                  ? "Stop it on its machine"
                  : task.auto_manage
                    ? "Cancel it and end the machine that was launched for it"
                    : "Take it out of the queue"
              }
              className="rounded border border-amber-200 px-2 py-0.5 text-amber-700 hover:bg-amber-50"
            >
              {task.status === "running" ? "Stop" : "Cancel"}
            </button>
          )}
          {/* One of a workspace was queued with the others, from the workspace's card. */}
          {template && finished && !inFlightAuto && !task.group_id && (
            <button
              onClick={() => onAgain(task)}
              title="Puts its values into the form, to change them and queue it once more"
              className="rounded border border-zinc-300 px-2 py-0.5 hover:bg-zinc-50"
            >
              Fill in the form again
            </button>
          )}
          {/* A queued job is cancelled first: that also says what goes on. */}
          {!canCancel && task.status !== "running" && !inFlightAuto && (
            <button
              onClick={() => onRemove(task.id)}
              title="Remove from history"
              className="rounded border border-zinc-200 px-2 py-0.5 text-zinc-400 hover:bg-red-50 hover:text-red-600"
            >
              Remove
            </button>
          )}
        </div>
      </div>

      {auto && <LifecyclePipeline task={task} />}

      {/* The pipeline above shows its own lifecycle_detail. */}
      {task.waiting_reason && task.waiting_reason !== task.lifecycle_detail && (
        <p
          className={`mt-2 break-words text-xs ${
            task.status === "running" ? "text-amber-700" : "text-zinc-500"
          }`}
        >
          {task.status === "running" ? "" : "Waiting: "}
          {namesJobs(task.waiting_reason)}
        </p>
      )}
      {/* The server's own Stop is on its card, behind all jobs that wait for it. */}
      {(task.stop_to_start ?? []).map((server) => (
        <button
          key={server.id}
          onClick={() => onCancel(server.id)}
          title="It no longer answers then, and what waits for its GPU memory starts"
          className="mr-2 mt-2 max-w-full rounded border border-amber-200 px-2 py-0.5 text-left text-xs text-amber-700 hover:bg-amber-50"
        >
          Stop “{jobTitle(server.template)}” on {server.machine}
        </button>
      ))}

      {/* Dependency chips: which jobs this one runs after, with each edge's
          live status. */}
      {(task.deps ?? []).length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5 text-xs">
          <span className="text-zinc-400">after:</span>
          {(task.deps ?? []).map((dep) => (
            <span
              key={dep.id}
              className="inline-flex items-center gap-1.5 rounded border border-zinc-200 bg-zinc-50 px-1.5 py-0.5"
              title={
                dep.status === "missing"
                  ? "This dependency's record was removed."
                  : `Runs after ${dep.template ? jobTitle(dep.template) : "a job"} (${dep.id}) succeeds.`
              }
            >
              <span className="font-medium text-zinc-700">
                {dep.template ? jobTitle(dep.template) : "(removed)"}
              </span>
              <span className="font-mono text-zinc-400">{dep.id}</span>
              <StatusBadge status={dep.status} />
            </span>
          ))}
        </div>
      )}

      {chosen.length > 0 && (
        /* break-words: model ids and paths have no spaces to wrap at. */
        <p className="mt-1 flex flex-wrap gap-x-4 gap-y-0.5 text-xs text-zinc-500">
          {chosen.map(([name, value]) => (
            <span key={name} title={name} className="min-w-0 break-words">
              {fieldTitle(name)}:{" "}
              <ItsFile
                names={template?.parameters.find((p) => p.name === name)?.names_file}
                value={value}
                filesystem={task.filesystem ?? wroteTo(task.output_paths)[0]?.filesystem}
                onRead={onRead}
              />
            </span>
          ))}
        </p>
      )}
      {task.error && (
        /* A skipped job's "error" is an explanation, not a failure of this
           job: render it calm, not red. The red belongs on the parent.
           Same for a cancel: the user did it; red would call it a fault. */
        <p
          className={`mt-2 break-words text-xs ${
            task.status === "skipped" || wasCancelled
              ? "text-zinc-500"
              : "text-red-700"
          }`}
        >
          <WithLinks text={task.error} />
        </p>
      )}
      {template && asksForToken(task.error) && (
        <CopyWithToken onCopy={() => onCopy(template.name, task.parameters, true)} />
      )}
      {task.status === "failed" && !wasCancelled && failTail !== null && (
        <div className="mt-2">
          <p className="mb-1 text-[11px] font-medium uppercase tracking-wide text-zinc-400">
            Last log lines
          </p>
          {failTail.length > 0 ? (
            <pre className="max-h-40 overflow-y-auto whitespace-pre-wrap break-words rounded bg-zinc-950 p-2.5 font-mono text-[11px] leading-relaxed text-zinc-800">
              {failTail.join("\n")}
            </pre>
          ) : (
            <p className="text-xs text-zinc-500">
              No log output was captured for this job.
            </p>
          )}
        </div>
      )}
      {task.files && (
        <p className="mt-2 text-xs text-zinc-500">
          Came with it:{" "}
          <span className="break-all font-mono">
            {task.files
              .slice(0, 5)
              .map((f) => `${f.path}${f.folder ? "/" : ""} (${formatBytes(f.bytes)})`)
              .join(", ")}
          </span>
          {task.files.length > 5 && ` and ${task.files.length - 5} more`}
        </p>
      )}
      {task.status === "succeeded" &&
        wroteTo(task.output_paths).map(({ filesystem, folders }) => (
          <p
            key={filesystem}
            className="mt-2 break-words text-xs text-zinc-500"
            title={task.output_paths.join("\n")}
          >
            Its files are on{" "}
            {folders.length === 0 && (
              <Link href={inStorage(filesystem)} className="text-teal-700 hover:underline">
                {filesystem}
              </Link>
            )}
            {folders.length > 0 && `${filesystem}, in `}
            {folders.map((folder, i) => (
              <span key={folder}>
                {i > 0 && ", "}
                <Link
                  href={inStorage(filesystem, folder)}
                  title="Show it on the Storage page"
                  className="font-mono text-teal-700 hover:underline"
                >
                  {folder}
                </Link>
              </span>
            ))}
            .
          </p>
        ))}
      {next.length > 0 && (
        <p className="mt-2 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
          <span>What next:</span>
          {next.map((step) => (
            <button
              key={step.label}
              type="button"
              onClick={() => onNext(step, wroteTo(task.output_paths)[0]?.filesystem ?? "")}
              className="rounded border border-zinc-300 px-2 py-0.5 text-zinc-700 hover:bg-zinc-100"
            >
              {step.label}
            </button>
          ))}
        </p>
      )}
      {task.results && <ResultsLine results={task.results} status={task.status} />}

      {showLogs && (
        <TaskLogs
          taskId={task.id}
          live={task.status === "running" || task.status === "queued"}
        />
      )}
    </div>
  );
}

// The log tail, as its own component so it only exists while the panel is
// open. This replaces a raw setInterval(load, 1500) with no in-flight guard
// and no document.hidden check - the exact pattern usePolling was written
// to end (a 400-line payload every 1.5s piling up behind a 30s timeout is
// the freeze recipe). Mounting on expand also gives us usePolling's
// immediate first tick, so logs appear at once rather than an interval
// later. A finished job still gets that first fetch; the absurd interval
// just never fires meaningfully again.
function TaskLogs({ taskId, live }: { taskId: string; live: boolean }) {
  const { data, error } = usePolling(
    () => api.taskLogs(taskId, 400),
    live ? 1500 : 3_600_000,
  );
  const lines = data === null ? null : data.map((x) => x.line);
  return (
    /* pre-wrap + break-words: long docker/pip lines wrap instead of
       forcing the whole card into horizontal scroll; height stays capped. */
    <pre className="mt-3 max-h-72 overflow-y-auto whitespace-pre-wrap break-words rounded bg-zinc-950 p-3 font-mono text-xs leading-relaxed text-zinc-800">
      {lines === null
        ? // Not "(no output yet)": that is a claim the job produced nothing,
          // and before the first fetch lands (or if it fails) we do not know.
          error
          ? `(logs unavailable: ${error})`
          : "(loading logs...)"
        : lines.length > 0
          ? lines.join("\n")
          : "(no output yet)"}
    </pre>
  );
}

// The model status of ONE job's server, not of "the instance".
//
// An instance can run several servers on different ports (Phase 114), and
// the status route describes only one of them per request: the first to
// come up, unless a port is named. So a card first finds its own task in
// the route's `endpoints` list and then asks about that port. Asking with
// no port and hoping the answer was about this card left every server but
// the first showing "model loading" for as long as the first one ran.
//
// `own` is only ever an answer that names THIS task. It is null when the
// backend does not list the task as an endpoint at all (nothing there to
// probe), or when the port changed hands between the two requests.
async function modelStatusForTask(
  instanceId: string,
  taskId: string,
): Promise<{ own: ModelStatus | null }> {
  const first = await api.modelStatus(instanceId);
  if (first.serving && first.task_id === taskId) return { own: first };
  const endpoint = first.endpoints?.find((e) => e.task_id === taskId);
  if (!endpoint) return { own: null };
  const byPort = await api.modelStatus(instanceId, endpoint.port);
  const mine = byPort.serving && byPort.task_id === taskId;
  return { own: mine ? byPort : null };
}

// Readiness chip + "Open in terminal" for a running serve job. Its own
// component for the same reason as TaskLogs: it polls, so it goes through
// usePolling, and it only exists while there is a served model to probe.
// "running" only means the container is up; the model API answers minutes
// later, once the weights finish downloading and loading.
function ServeStatus({
  modelHint,
  instanceId,
  taskId,
}: {
  modelHint: string;
  instanceId: string;
  taskId: string;
}) {
  const { openModelShell } = useTerminalDock();
  const load = useCallback(
    () => modelStatusForTask(instanceId, taskId),
    [instanceId, taskId],
  );
  const { data } = usePolling(load, 5000);
  // The backend answered, and this job is not one of the instance's model
  // endpoints: there is no readiness to report, so no chip. "Loading" would
  // be a claim about a probe nobody is running.
  if (data != null && data.own == null) return null;
  // No answer yet (data null, also after a first poll that failed) reads as
  // "loading", never as "ready".
  const own = data?.own ?? null;
  const ready = own != null && own.ready;
  const detail = own?.status_detail || "";
  // The name the backend serves the model under, which is the one the
  // proxy routes by. It can differ from the job's parameters (a served
  // alias; llamacpp-serve has no model_id parameter at all).
  const model = own?.model_id || modelHint;
  return (
    <>
      <span
        className={`flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium ${
          ready
            ? "bg-emerald-100 text-emerald-800"
            : "bg-amber-100 text-amber-800"
        }`}
        title={
          ready
            ? `${model} is answering. The terminal button and the chat of its machine use it.`
            : `${model} is still starting on the GPU (downloading and loading the weights). The terminal button works once it answers.${
                detail ? ` The last look: ${detail}.` : ""
              }`
        }
      >
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            ready ? "bg-emerald-500" : "bg-amber-500 motion-safe:animate-pulse"
          }`}
        />
        {ready ? "model ready" : "model loading"}
      </span>
      <button
        onClick={() => ready && openModelShell(model)}
        disabled={!ready}
        title={
          ready
            ? `Open a shell on this computer in which programs use ${model}: OPENAI_BASE_URL is set to it`
            : `${model} is still loading. This works once the model answers.`
        }
        className={`rounded border px-2 py-0.5 ${
          ready
            ? "border-teal-300 text-teal-700 hover:bg-teal-50"
            : "cursor-not-allowed border-zinc-200 text-zinc-400"
        }`}
      >
        Open in terminal
      </button>
    </>
  );
}
