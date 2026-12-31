"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  ApiError,
  type Filesystem,
  type GcpQuota,
  type GcpQuotaRow,
  cheapestGpu,
  LAMBDA_PROVIDER,
  launchRegions,
  machineName,
  machinesByPrice,
  priceIn,
  reportsCapacity,
  type InstanceTypeInfo,
  type Region,
  type Volume,
} from "@/lib/api";
import { cloudName, formatMoney } from "@/lib/format";
import { ONCE, usePolling } from "@/lib/usePolling";
import { regionOfZone, volumeBlocker } from "@/lib/volumes";
import { AddThisKey } from "@/components/AddThisKey";
import { ConnectCloud } from "@/components/CloudLogin";
import { GoogleSignIn } from "@/components/GoogleSignIn";
import { WithLinks } from "@/components/WithLinks";
import { useSetUp } from "@/lib/useClouds";
import { HardwareGuide } from "@/components/HardwareGuide";
import { NewVolumeHere } from "@/components/NewVolumeHere";
import {
  ACTIVE_TIMES,
  IDLE_TIMES,
  LIFETIMES,
  TimeSelect,
} from "@/components/TimeSelect";
import { useWhere } from "@/lib/gpuWords";

// Guided order of operations, mirroring Lambda's own console:
//   1. Pick a GPU — available types first, cheapest to priciest; the ones
//      that are out of capacity are greyed out and unselectable.
//   2. Pick a region — only the regions where that GPU is available are
//      selectable; the rest are greyed with "none free now".
//   3. Filesystem narrows to the chosen region (they are region-locked) —
//      or "scratch only": no filesystem at all, launchable in ANY region
//      with capacity. Everything on a scratch-only instance dies with it,
//      so the form says so in amber before the click, and the data-safety
//      rescue is the only net (download-to-this-machine, Settings).
//      A launch may ALSO attach extra filesystems from the same region.
//      That stays deliberately subordinate: one filesystem is the common
//      case, and the extras row only appears once a primary is chosen.
// Under the GCP toggle step 3 is a DATA VOLUME instead (Phase 112). Same
// slot, same meaning once mounted (/lambda/nfs/<name>), three differences
// the copy has to make plain: a volume is zonal, so picking one LOCKS the
// zone above it; only one attaches per box; and a volume bills from the
// moment it exists, by provisioned size, attached or not.
// The form only collects input; every rule (region match, budget,
// concurrency, whether the disk is free) is still enforced by the backend
// and its rejection shown verbatim.

// Sentinel for "launch without a filesystem" ("" = nothing chosen yet).
const SCRATCH_ONLY = "__scratch_only__";

const CLOUDS = ["lambda", "gcp", "shadeform"];

// Shadeform rents out the machines of many clouds, and the same GPU from several
// of them at several prices: "hyperstack:A4000" is Hyperstack's.
const whose = (machine: string) =>
  machine.includes(":") ? ` · ${machine.split(":")[0]}` : "";

// How many filesystems may ride along beside the primary. The backend owns
// the real cap and refuses past it; this only keeps the form from offering
// a fifth pick that would be rejected on submit.
const MAX_EXTRA_FILESYSTEMS = 4;

// GCE's project-wide GPU cap. It counts every region at once, so it gates a
// launch no matter which zone is chosen.
const GLOBAL_GPU_METRIC = "GPUS_ALL_REGIONS";

// What the quota rows say about launching THIS shape here. Five outcomes,
// and keeping them apart is the whole point: "your project has room",
// "your project does not", and "Manifold could not tell" must never render
// as one another.
type QuotaGate =
  | { state: "unreadable" }                        // nothing was read at all
  | { state: "no-metric" }                         // shape is not on the shelf
  | { state: "missing-rows"; missing: string[] }   // the gating row is absent
  | { state: "blocked"; row: GcpQuotaRow; global: boolean }
  | { state: "healthy"; regional: GcpQuotaRow; globalRow: GcpQuotaRow };

// The backend returns EVERY GPU quota row Google sent, unfiltered, because
// an agent asking that question wants the whole answer. Only two of them
// can gate a launch this form produces, and these are they:
//   - the selected GPU family's regional metric (NVIDIA_T4_GPUS etc.)
//   - the global GPUS_ALL_REGIONS cap
// PREEMPTIBLE_* cannot: the GCE launch path sets no provisioning model, so
// every Manifold launch is on-demand. COMMITTED_* cannot either: Manifold
// buys no commitments, and Google fills those rows with the int64 "no limit
// configured" sentinel, which lands in JavaScript as 9223372036854776000 -
// a number that was being printed at the user. If spot launches ever ship,
// PREEMPTIBLE_* becomes gating and this is the function to change.
function readQuotaGate(
  quota: GcpQuota | null,
  type: InstanceTypeInfo | undefined,
): QuotaGate {
  if (!quota || !type) return { state: "unreadable" };
  const need = type.specs.gpus;
  const metric = type.quota_metric;
  if (!metric) return { state: "no-metric" };
  const globalRow = quota.quotas.find(
    (q) => q.metric === GLOBAL_GPU_METRIC && q.scope === "global",
  );
  // One region's rows come back per request, so scope alone identifies the
  // regional row - and the row's own scope is the region name to print,
  // rather than one this form derived.
  const regional = quota.quotas.find(
    (q) => q.metric === metric && q.scope !== "global",
  );
  // A multi-GPU shape needs its whole count: a2-highgpu-8g wants 8, and
  // "limit above zero" says nothing about whether 8 are free.
  if (globalRow && globalRow.limit - globalRow.usage < need)
    return { state: "blocked", row: globalRow, global: true };
  if (regional && regional.limit - regional.usage < need)
    return { state: "blocked", row: regional, global: false };
  if (!globalRow || !regional)
    return {
      state: "missing-rows",
      missing: [
        ...(globalRow ? [] : [GLOBAL_GPU_METRIC]),
        ...(regional ? [] : [metric]),
      ],
    };
  return { state: "healthy", regional, globalRow };
}

// What Google's console calls a quota: its list says "NVIDIA T4 GPUs" and
// "GPUs (all regions)", where the API says NVIDIA_T4_GPUS and GPUS_ALL_REGIONS.
function quotaName(metric: string): string {
  if (metric === GLOBAL_GPU_METRIC) return "GPUs (all regions)";
  return metric.replaceAll("_", " ").replace(/ GPUS$/, " GPUs");
}

// Google's own numbers: never rounded, never a percentage, never a verdict.
function quotaSnapshot(row: GcpQuotaRow): string {
  const where = row.scope === "global" ? "" : ` in ${row.scope}`;
  // A limit of zero is the fresh-project case: "0 of 0 in use" is true but
  // says the wrong thing about why there is no room.
  if (row.limit <= 0) return `${quotaName(row.metric)}${where}: none allowed yet`;
  return `${quotaName(row.metric)}${where}: ${row.usage} of ${row.limit} in use`;
}

const QUOTA_AMBER =
  "rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] leading-relaxed text-amber-800";
const QUOTA_NEUTRAL =
  "rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-2 text-[11px] leading-relaxed text-zinc-600";

/** The GCP quota note under the provider toggle.
 *
 * It reports what Google said and nothing else. It never predicts the
 * launch in either direction: not "this will fail" (an instance
 * terminating right now hands the quota back), and not "this will
 * succeed" (quota is permission to ask - RESOURCE_POOL_EXHAUSTED is a
 * separate answer Google gives at insert time, with quota to spare).
 */
function GcpQuotaNote({
  gate,
  failed,
  typeName,
  need,
  requestUrl,
}: {
  gate: QuotaGate;
  failed: boolean;
  typeName: string;
  need: number;
  requestUrl?: string;
}) {
  // No project id, no link: a quotas URL without one opens whichever
  // project the browser used last, which is not the one being described.
  const consoleLink = (label: string) =>
    requestUrl ? (
      <a className="underline" href={requestUrl} target="_blank" rel="noreferrer">
        {label}
      </a>
    ) : (
      <span>{label} in the Google Cloud console</span>
    );
  const answerTime = " Google usually answers small requests in minutes to hours.";

  if (gate.state === "unreadable") {
    // Silence unless the read actually failed. Amber here was the original
    // bug: an unasked question rendered as a problem with the project.
    if (!failed) return null;
    return (
      <p className={QUOTA_NEUTRAL}>
        Manifold could not read this project&rsquo;s GPU quota just now, so it
        is not saying anything about it either way. Google still checks quota
        when it creates the machine.
      </p>
    );
  }

  if (gate.state === "no-metric") {
    return (
      <p className={QUOTA_NEUTRAL}>
        Manifold does not know which of Google&rsquo;s quotas counts for{" "}
        {typeName}, so it cannot say whether there is room for it.{" "}
        {consoleLink("See your quotas")}.
      </p>
    );
  }

  if (gate.state === "missing-rows") {
    return (
      <p className={QUOTA_NEUTRAL}>
        Google&rsquo;s quota answer did not include{" "}
        {gate.missing.map(quotaName).join(" or ")}, so Manifold cannot say whether there is
        room for {typeName}. The number is missing, not zero.{" "}
        {consoleLink("See your quotas")}.
      </p>
    );
  }

  // Usage above zero is the remedy nobody thinks of: some of it is very
  // likely this project's own running instances, and terminating one frees
  // the same room a bigger quota would. Said only when there IS usage -
  // offering it against a limit of zero would be advice that does nothing.
  const usageIsYours = (row: GcpQuotaRow) =>
    row.usage > 0 ? (
      <>
        {" "}
        That can be your own running machines: when one ends, its room is
        free again.
      </>
    ) : null;

  if (gate.state === "blocked" && gate.global) {
    return (
      <p className={QUOTA_AMBER}>
        Your project&rsquo;s quota has no room for this. {quotaSnapshot(gate.row)},
        and this machine needs {need}. This quota counts all regions together, so
        another region does not help.{usageIsYours(gate.row)}{" "}
        {consoleLink("Request an increase")}.{answerTime}
      </p>
    );
  }

  if (gate.state === "blocked") {
    return (
      <p className={QUOTA_AMBER}>
        Your project&rsquo;s quota has no room for this. {quotaSnapshot(gate.row)},
        and this machine needs {need}. Each region has a quota of its own, so
        another one can have room.{usageIsYours(gate.row)}{" "}
        {consoleLink("Request an increase")}.{answerTime}
      </p>
    );
  }

  return (
    <p className={QUOTA_NEUTRAL}>
      Your project&rsquo;s quota has room for this. {quotaSnapshot(gate.regional)},{" "}
      {quotaSnapshot(gate.globalRow)}. Google may still have none free in this
      zone. {consoleLink("Request an increase")}.
    </p>
  );
}

const NO_TYPES: Record<string, InstanceTypeInfo> = {};
const NO_REGIONS: Region[] = [];
const NO_FILESYSTEMS: Filesystem[] = [];
const NO_VOLUMES: Volume[] = [];

async function offersOf(provider: string) {
  const [types, regions, filesystems] = await Promise.all([
    api.instanceTypes(provider),
    api.regions(provider),
    // Filesystems are Lambda's. Another cloud's form has no use for them,
    // and must not wait for Lambda or fail with it.
    provider === LAMBDA_PROVIDER ? api.filesystems() : [],
  ]);
  return { cloud: provider, types, regions, filesystems };
}
// GPUs come and go within minutes, and the app stays open for days.
const OFFERS_MS = 60_000;

// What somebody chose elsewhere on the page: what a watch found, or a launch
// that failed.
export type Choice = {
  provider: string;
  type: string;
  // "": wherever it is free.
  region: string;
  // "": none. null: nobody said, and the form proposes one.
  filesystem: string | null;
};
// The region that stands in the form, and for which GPU.
const NOWHERE = { type: "", code: "" };

export function LaunchForm({
  machines,
  noneFree = "",
  first,
  choice,
  onLaunched,
  onConnected,
  onWatch,
}: {
  // Which machines there are, and in what state: a volume that one has is not
  // free, and it uses the quota.
  machines: string;
  // The launches that failed because no such GPU was free.
  noneFree?: string;
  // The cloud to begin with. Without one it is the default cloud.
  first?: string;
  // A new one fills the form in; what else was typed stays.
  choice?: Choice | null;
  onLaunched: () => void;
  // A cloud was set up here, and let Manifold in.
  onConnected: (cloud: string) => void;
  // Somebody wants a GPU that is not free: which one is not known here,
  // because the list does not let them choose it.
  onWatch: () => void;
}) {
  const where = useWhere();
  const [instanceType, setInstanceType] = useState("");
  // The region a human picked, and on which cloud ("": nobody has).
  const [regionPick, setRegionPick] = useState({ of: "", code: "" });
  // It stays when a newer list says that the GPU is gone there: a launch must
  // not move to another region, away from its files, while somebody reads.
  const [held, setHeld] = useState(NOWHERE);
  function chooseType(name: string) {
    setInstanceType(name);
    setHeld(NOWHERE);
  }
  // The storage a human picked, and on which cloud. null: nobody has, and the
  // form proposes one (see `filesystem` below).
  const [storagePick, setStoragePick] = useState<{
    of: string;
    name: string;
  } | null>(null);
  const [extraPicks, setExtraPicks] = useState<string[]>([]);
  const [keyPick, setKeyPick] = useState("");
  const [mode, setMode] = useState("direct-ssh");
  const [idleTimeout, setIdleTimeout] = useState("");
  const [maxLifetime, setMaxLifetime] = useState("");
  const [maxActive, setMaxActive] = useState("");
  const [purpose, setPurpose] = useState("");
  const [bootstrap, setBootstrap] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  // Set when the launch was ADMITTED but the spend guard could not list
  // another cloud and counted it from a floor (the instances Manifold
  // itself started there). The backend says so on the launch response and
  // nowhere else, so if the form drops it the person spending never sees
  // that the check was partial.
  const [launchWarning, setLaunchWarning] = useState("");
  const [provider, setProvider] = useState(first ?? "lambda");
  // Whether a human has picked a provider on this form. A click always
  // wins: the account default below only SEEDS the tab, and it arrives
  // asynchronously, so without this a preference landing a moment after
  // the click would silently move the launch to another cloud.
  const providerPicked = useRef(!!first);
  // Whether that default was read, or could not be. Until then no cloud is
  // asked: it was always Lambda first, also for somebody without a key for it.
  const [settled, setSettled] = useState(false);
  // A cloud without a login is not asked: its refusal stood here as an error.
  // Nor is one of which that is not known yet (Phase 617).
  const isSetUp = useSetUp(provider);
  const asks = settled && isSetUp === true;
  // null: Google has not answered yet. An error is not an empty list either:
  // the picker says "could not ask Google", never "you have none". A request of
  // its own, so that a slow or unconfigured project cannot take the form down.
  const {
    data: volumeAnswer,
    error: volumesError,
    refresh: askForVolumes,
  } = usePolling(
    async () => (provider === "gcp" ? await api.volumes() : null),
    ONCE,
    provider === "gcp" ? "gcp" : "",
  );
  const volumesFailed = volumeAnswer === null && volumesError !== "";
  // One that was just made here counts before Google's list has it.
  const [madeVolumes, setMadeVolumes] = useState<Volume[]>([]);
  const volumes = useMemo(() => {
    const listed = volumeAnswer?.volumes ?? NO_VOLUMES;
    const names = listed.map((v) => v.name);
    return [...listed, ...madeVolumes.filter((v) => !names.includes(v.name))];
  }, [volumeAnswer, madeVolumes]);
  // The form only shows and launches what the chosen cloud answered: Google can
  // take seconds, and until then Lambda's machines and prices would stand under
  // its name. Asked until there is an answer: a new user's form is there before
  // their key is, and it went on saying that there is none.
  const {
    data: loaded,
    error: loadError,
    stale: offersOld,
    lastSuccess: offersAt,
    refresh: loadAgain,
  } = usePolling(
    async () => (asks ? offersOf(provider) : null),
    ONCE,
    asks ? provider : "",
  );
  // Then once a minute, and when somebody comes back to the page.
  usePolling(async () => {
    if (loaded) await loadAgain();
  }, OFFERS_MS);
  const [askingAgain, setAskingAgain] = useState(false);
  // The list that the form shows. A newer one is taken below, where it is known
  // what stands in the form now.
  const [taken, setTaken] = useState<typeof loaded>(null);
  const shown = loaded ? taken : null;
  const types = shown?.types ?? NO_TYPES;
  const regions = shown?.regions ?? NO_REGIONS;
  // One that was just made here counts before the list has it.
  const [madeFilesystems, setMadeFilesystems] = useState<Filesystem[]>([]);
  const filesystems = useMemo(() => {
    const listed = shown?.filesystems ?? NO_FILESYSTEMS;
    const names = listed.map((f) => f.name);
    return [...listed, ...madeFilesystems.filter((f) => !names.includes(f.name))];
  }, [shown, madeFilesystems]);

  const [chosen, setChosen] = useState<Choice | null>(null);
  if (choice && choice !== chosen) {
    setChosen(choice);
    setAskingAgain(true);
    setProvider(choice.provider);
    setInstanceType(choice.type);
    setRegionPick({ of: choice.provider, code: choice.region });
    setHeld(choice.region ? { type: choice.type, code: choice.region } : NOWHERE);
    setStoragePick(
      choice.filesystem === null
        ? null
        : { of: choice.provider, name: choice.filesystem || SCRATCH_ONLY },
    );
  }
  useEffect(() => {
    if (!choice) return;
    providerPicked.current = true;
    // It was free when the watch looked. The list here is older than that.
    loadAgain().finally(() => setAskingAgain(false));
  }, [choice, loadAgain]);

  // Lambda takes the name of a key. The other clouds get this computer's own
  // and make no use of a choice, so there is none to show.
  const namesAKey = settled && provider === LAMBDA_PROVIDER;
  // null: not known (yet). The backend then uses its default key.
  const { data: sshKeys, refresh: askForKeys } = usePolling(
    async () => (namesAKey ? api.sshKeys() : null),
    ONCE,
    String(namesAKey),
  );
  const proposedKey =
    sshKeys?.default && sshKeys.ssh_keys.includes(sshKeys.default)
      ? sshKeys.default
      : (sshKeys?.ssh_keys[0] ?? "");
  const sshKey = keyPick || proposedKey;
  // A launch that names no key takes the default one. It is not named here, so that
  // the request is the same before and after the list of keys is there: pressed again
  // when the answer was lost, it went out as a new one and bought a second machine.
  const keyToName = keyPick || (proposedKey === sshKeys?.default ? "" : proposedKey);
  // The tab opens on the account's default cloud (Settings, Default
  // cloud), so the form agrees with what an agent launching right now
  // would get. The form always SENDS the provider explicitly, so what is
  // on screen is what launches, whatever the default does later.
  useEffect(() => {
    let cancelled = false;
    api
      .preferences()
      .then((r) => {
        const preferred = r.preferences.providers.default_provider;
        if (cancelled || providerPicked.current || !preferred) return;
        setProvider(preferred);
      })
      .catch(() => {
        // A preferences read that fails leaves the tab where it is. The
        // launch still carries whatever the tab shows, so nothing is
        // silently redirected.
      })
      .finally(() => !cancelled && setSettled(true));
    return () => {
      cancelled = true;
    };
  }, []);

  const selectedType = types[instanceType];
  const fsRegions = useMemo(
    () => new Set(filesystems.map((f) => f.region)),
    [filesystems],
  );

  // Step 3 is provider-scoped. On Lambda it is a filesystem, filtered BY the
  // chosen region. On GCP it is a data volume, which MOVES the chosen zone -
  // the opposite direction.
  const isGcp = provider === "gcp";
  const picked = storagePick?.of === provider ? storagePick.name : null;
  const selectedVolume = useMemo(
    () => (isGcp ? (volumes.find((v) => v.name === picked) ?? null) : null),
    [isGcp, volumes, picked],
  );

  // GPUs: available first (cheapest -> priciest), then the rest by price.
  const typeOptions = useMemo(() => {
    return machinesByPrice(types)
      .map(([name, t]) => ({
        name,
        t,
        available: launchRegions(t).length > 0,
      }))
      .sort((a, b) => Number(b.available) - Number(a.available));
  }, [types]);

  // Regions: those with capacity for the chosen GPU first (a region where
  // you already have a filesystem wins ties), then the unavailable rest.
  const availableForType = useMemo(
    () => new Set(launchRegions(selectedType)),
    [selectedType],
  );
  const regionOptions = useMemo(() => {
    return regions
      // The places of the machine's own cloud, of the many behind Shadeform.
      .filter((r) => whose(r.code) === whose(instanceType))
      .map((r) => ({
        ...r,
        available: availableForType.has(r.code),
        hasFs: fsRegions.has(r.code),
      }))
      .sort((a, b) => {
        if (a.available !== b.available) return a.available ? -1 : 1;
        if (a.available && a.hasFs !== b.hasFs) return a.hasFs ? -1 : 1;
        return a.name.localeCompare(b.name);
      });
  }, [regions, instanceType, availableForType, fsRegions]);

  // What the launch gets. A chosen volume owns the zone: it attaches nowhere
  // else, and if its zone has no capacity the blocker below says so. Then a
  // human's pick, as long as the GPU is there. Otherwise a region where a
  // filesystem already lives, then the usual zone (Phase 566), then the region
  // the listed prices are quoted in.
  //
  // Those last two steps are GCP's: its zones arrive alphabetically, so the raw
  // first pick was asia-east1-a sitting beside a us-central1 price. It keys
  // on price_basis_region, a field only GCP entries carry, so Lambda keeps
  // exactly the behaviour it had. Nothing is hidden either way: the default
  // only ever picks from launchRegions (capacity on Lambda, offered zones
  // on GCP), and the dropdown still lists every region.
  const region = useMemo(() => {
    if (selectedVolume) return selectedVolume.zone;
    const avail = launchRegions(selectedType);
    const wanted = regionPick.of === provider ? regionPick.code : "";
    if (avail.includes(wanted)) return wanted;
    if (held.type === instanceType && held.code) return held.code;
    // Nowhere to ask: Launch stays disabled.
    if (avail.length === 0) return wanted || regionOptions[0]?.code || "";
    const priced = selectedType?.price_basis_region;
    return (
      avail.find((r) => fsRegions.has(r)) ??
      regionOptions.find((r) => r.usual && r.available)?.code ??
      avail.find((r) => !!priced && regionOfZone(r) === priced) ??
      avail[0]
    );
  }, [selectedVolume, selectedType, regionPick, held, instanceType, provider, regionOptions, fsRegions]);

  if (loaded && loaded !== taken) {
    setTaken(loaded);
    // Another cloud's list says nothing about what stood here.
    const wasFree =
      taken?.cloud === loaded.cloud && availableForType.has(region);
    if (wasFree) setHeld({ type: instanceType, code: region });
    if (!loaded.types[instanceType]) setInstanceType(cheapestGpu(loaded.types));
  }

  // The GCP quota read is separate from the catalog load: it can be slow or
  // 503 (no ADC yet) without taking the form down, and it only matters
  // under the GCP toggle.
  // A read that failed is its own state: "nobody could ask Google" and "Google
  // said none" are different answers.
  const {
    data: quotaAnswer,
    error: quotaError,
    refresh: askForQuota,
  } = usePolling(
    async () =>
      provider === "gcp" ? await api.gcpQuota(region || undefined) : null,
    ONCE,
    provider === "gcp" ? `gcp ${region}` : "",
  );
  const gcpQuotaFailed = quotaError !== "";
  const gcpQuota = gcpQuotaFailed ? null : quotaAnswer;
  // The cloud had none for a launch: what the form calls free is out of date.
  const noneFreeThen = useRef(noneFree);
  useEffect(() => {
    if (noneFreeThen.current === noneFree) return;
    noneFreeThen.current = noneFree;
    loadAgain();
  }, [noneFree, loadAgain]);
  // A machine came, went or changed: the form went on saying "0 of 1 in use".
  const machinesThen = useRef(machines);
  useEffect(() => {
    if (machinesThen.current === machines) return;
    machinesThen.current = machines;
    askForVolumes();
    askForQuota();
  }, [machines, askForVolumes, askForQuota]);

  // Filesystems are region-locked: keep the choice inside the chosen region.
  const filesystemsInRegion = useMemo(
    () => filesystems.filter((f) => f.region === region),
    [filesystems, region],
  );
  // What the launch gets. A human's pick counts as long as it exists here:
  // "none" always does, a filesystem only in its region, a volume until it is
  // deleted. Otherwise a filesystem of the region, because without one
  // everything on the machine is deleted with it, and "none" where there is
  // none, so that the region can still be launched in.
  const pickExists =
    picked === SCRATCH_ONLY ||
    (isGcp
      ? selectedVolume !== null
      : filesystemsInRegion.some((f) => f.name === picked));
  const filesystem =
    picked !== null && pickExists
      ? picked
      : ((isGcp ? undefined : filesystemsInRegion[0]?.name) ?? SCRATCH_ONLY);

  // Without one, few jobs run on the machine, and none can be attached later.
  const [makingFs, setMakingFs] = useState(false);
  const [fsNote, setFsNote] = useState("");
  async function makeFilesystem() {
    setMakingFs(true);
    setFsNote("");
    try {
      const made = await api.createFilesystem(`manifold-${region}`, region);
      setMadeFilesystems((all) => [...all, { ...made, saved_copies: null }]);
      setStoragePick({ of: provider, name: made.name });
    } catch (err) {
      setFsNote(err instanceof ApiError ? err.message : String(err));
    } finally {
      setMakingFs(false);
    }
  }

  // Extras are region-locked too, and an extra can never be the primary. The
  // ones that make no sense now are left out rather than sent and refused.
  const extraFilesystems = useMemo(
    () =>
      extraPicks.filter(
        (n) =>
          n !== filesystem && filesystemsInRegion.some((f) => f.name === n),
      ),
    [extraPicks, filesystem, filesystemsInRegion],
  );

  const attachableFilesystems = useMemo(
    () =>
      filesystemsInRegion.filter(
        (f) => f.name !== filesystem && !extraFilesystems.includes(f.name),
      ),
    [filesystemsInRegion, filesystem, extraFilesystems],
  );

  // Read against the SELECTED GPU (its whole GPU count) and the selected
  // zone's region - a quota answer about some other shape or some other
  // place is not an answer about this launch.
  const quotaGate = useMemo(
    () => readQuotaGate(gcpQuota, selectedType),
    [gcpQuota, selectedType],
  );

  // The prices are those of the chosen zone. Google names none for some GPUs
  // outside us-central1: then that one shows, because relative price is how a
  // GPU gets picked, with a sentence that says so.
  const priceUnknownHere =
    !!selectedType && !priceIn(selectedType, region).known;

  // Nowhere to launch the chosen GPU. On a cloud that reports capacity
  // that means "out of capacity"; on one that does not (GCP) it can only
  // mean "not offered anywhere", and the copy below says which.
  const outOfCapacity =
    !!selectedType && launchRegions(selectedType).length === 0;
  const capacityKnown = reportsCapacity(selectedType);
  const scratchOnly = filesystem === SCRATCH_ONLY;
  // The zone trap, and the reason the docs lead with it: a volume can only
  // attach in its own zone, and GPU capacity varies by zone - so data can
  // sit in a zone where the GPU you want is unavailable. Neither side is
  // moved silently; the user picks which one to change.
  const volumeZoneHasNoCapacity =
    !!selectedVolume &&
    !!selectedType &&
    !launchRegions(selectedType).includes(selectedVolume.zone);
  const goneHere =
    !!selectedType && !!region && !outOfCapacity && !availableForType.has(region);
  const setInMore = [
    namesAKey && keyPick && keyPick !== proposedKey,
    mode !== "direct-ssh",
    idleTimeout,
    maxLifetime,
    maxActive,
    extraFilesystems.length > 0,
    bootstrap.trim(),
  ].filter(Boolean).length;
  const canLaunch =
    !!selectedType &&
    !!region &&
    !askingAgain &&
    !outOfCapacity &&
    !goneHere;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setSubmitting(true);
    setError("");
    setLaunchWarning("");
    try {
      const launch = await api.launch({
        provider,
        instance_type: instanceType,
        region,
        filesystem: scratchOnly ? "" : filesystem,
        // Extras only travel with a primary; the backend refuses them
        // without one, so the form never sends that combination.
        extra_filesystems:
          scratchOnly || extraFilesystems.length === 0
            ? undefined
            : extraFilesystems,
        connection_mode: mode,
        ssh_key_name: (namesAKey && keyToName) || undefined,
        idle_timeout_seconds: idleTimeout ? parseFloat(idleTimeout) : undefined,
        max_lifetime_seconds: maxLifetime ? parseFloat(maxLifetime) : undefined,
        max_active_seconds: maxActive ? parseFloat(maxActive) : undefined,
        purpose: purpose.trim() || undefined,
        // Sent verbatim (it is code), but a blank one is not sent at all.
        bootstrap: bootstrap.trim() ? bootstrap : undefined,
      });
      setLaunchWarning(launch.cross_provider_warning ?? "");
      onLaunched();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  const field =
    "w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm";

  const cloudSwitch = (
    <div className="mb-4 flex items-center gap-4 border-b border-zinc-200 pb-4">
      <label className="text-xs font-medium text-zinc-600 mr-2">Provider</label>
      <div className="flex bg-zinc-100 p-1 rounded-md">
        {CLOUDS.map((name) => (
          <button
            key={name}
            type="button"
            aria-pressed={provider === name}
            className={`px-3 py-1 text-xs font-medium rounded-sm ${provider === name ? "bg-white shadow-sm text-zinc-900" : "text-zinc-500 hover:text-zinc-700"}`}
            onClick={() => {
              providerPicked.current = true;
              setProvider(name);
              setHeld(NOWHERE);
            }}
          >
            {cloudName(name)}
          </button>
        ))}
      </div>
    </div>
  );

  if (settled && isSetUp === false) {
    return (
      <div className="rounded-lg border border-zinc-200 bg-white p-4">
        {cloudSwitch}
        <ConnectCloud
          key={provider}
          cloud={provider}
          onSaved={(works) => works && onConnected(provider)}
        />
      </div>
    );
  }

  if (loadError && !loaded) {
    return (
      <div className="rounded-lg border border-zinc-200 bg-white p-4">
        {/* The other cloud may well answer. */}
        {cloudSwitch}
        <div className="rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          <p className="break-words">
            <WithLinks text={loadError} />
          </p>
          {provider === "gcp" && (
            <div className="mt-2">
              <GoogleSignIn onDone={loadAgain} />
            </div>
          )}
          <button
            type="button"
            className="mt-2 rounded border border-red-300 px-3 py-1 text-xs font-medium hover:bg-red-100 disabled:opacity-50"
            disabled={askingAgain}
            onClick={async () => {
              setAskingAgain(true);
              await loadAgain();
              setAskingAgain(false);
            }}
          >
            {askingAgain ? "Asking…" : "Try again"}
          </button>
        </div>
      </div>
    );
  }

  return (
    <form
      onSubmit={submit}
      className="rounded-lg border border-zinc-200 bg-white p-4"
    >
      {cloudSwitch}

      {provider === "gcp" && Object.keys(types).length > 0 && (
        <div className="mb-4 space-y-2">
          <p className={QUOTA_NEUTRAL}>
            {Object.values(types).find((t) => t.price_basis)?.price_basis}
            {priceUnknownHere ? (
              <>
                {" "}Google names no price for this GPU in{" "}
                {regionOfZone(region)}: the one shown is for{" "}
                {selectedType?.price_basis_region}.
              </>
            ) : null}
          </p>
          {volumesFailed ? (
            <p className={QUOTA_NEUTRAL}>
              This project&rsquo;s data volumes could not be read just now, so
              you may have some. Without one, everything on the machine is
              deleted when it ends.
            </p>
          ) : null}
          <GcpQuotaNote
            gate={quotaGate}
            failed={gcpQuotaFailed}
            typeName={selectedType?.description ?? instanceType}
            need={selectedType?.specs.gpus ?? 0}
            requestUrl={gcpQuota?.request_url}
          />
        </div>
      )}

      {provider === "gcp" && loaded && Object.keys(types).length === 0 && (
        <p className="mb-4 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800">
          Google Cloud offered no GPUs. If you have not named a project yet,
          do that under Settings, Google Cloud Configuration.
        </p>
      )}

      {/* GPU gets its own full-width row: price is the primary decision
          variable and must never be truncated. Each option LEADS with the
          full $/hr, then the GPU name + VRAM, so even a narrow closed control
          shows the price first. */}
      <label className="block text-xs font-medium text-zinc-600">
        1. GPU
        <select
          className={`${field} mt-1`}
          value={instanceType}
          onChange={(e) => chooseType(e.target.value)}
        >
          {!loaded && <option value={instanceType}>Loading...</option>}
          {typeOptions.map(({ name, t, available }) => (
            <option key={name} value={name} disabled={!available}>
              {formatMoney(priceIn(t, region).usd)}/hr ·{" "}
              {machineName(t)}
              {whose(name)}
              {available
                ? ""
                : reportsCapacity(t)
                  ? " · out of capacity"
                  : " · not offered"}
            </option>
          ))}
        </select>
        <HardwareGuide
          current={instanceType}
          onPick={chooseType}
          provider={provider}
        />
      </label>
      {offersOld && offersAt && (
        <p className="mt-1 text-xs text-amber-700">
          What is free here is from {offersAt.toLocaleTimeString()}:{" "}
          {cloudName(provider)} has not answered since.
        </p>
      )}
      {provider === LAMBDA_PROVIDER &&
        typeOptions.some(({ available }) => !available) && (
          <button
            type="button"
            onClick={onWatch}
            className="mt-1 text-[11px] text-zinc-500 underline decoration-dotted underline-offset-2 hover:text-zinc-900"
          >
            The one I need is out of capacity: tell me when it is free
          </button>
        )}

      <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-3">
        <label className="block text-xs font-medium text-zinc-600">
          2. Region
          <select
            className={`${field} mt-1`}
            value={region}
            disabled={!!selectedVolume}
            onChange={(e) =>
              setRegionPick({ of: provider, code: e.target.value })
            }
          >
            {!loaded && <option value={region}>Loading...</option>}
            {loaded && region && !regions.some((r) => r.code === region) && (
              <option value={region}>{region}</option>
            )}
            {regionOptions.map((r) => (
              <option key={r.code} value={r.code} disabled={!r.available}>
                {r.name === r.code ? r.code : `${r.name} (${r.code})`}
                {r.available
                  ? r.hasFs
                    ? " · has filesystem"
                    : ""
                  : capacityKnown
                    ? " (none free now)"
                    : " (not offered there)"}
              </option>
            ))}
          </select>
        </label>
        <label className="block text-xs font-medium text-zinc-600">
          {isGcp ? "3. Data volume" : "3. Filesystem"}
          <select
            className={`${field} mt-1`}
            value={filesystem}
            onChange={(e) =>
              setStoragePick({ of: provider, name: e.target.value })
            }
          >
            {isGcp
              ? volumes.map((v) => {
                  const blocked = volumeBlocker(v);
                  return (
                    <option key={v.name} value={v.name} disabled={!!blocked}>
                      {v.name} · {v.size_gb} GiB · {v.zone}
                      {blocked ? ` · ${blocked}` : ""}
                    </option>
                  );
                })
              : filesystemsInRegion.map((f) => (
                  <option key={f.name} value={f.name}>
                    {f.name}
                  </option>
                ))}
            <option value={SCRATCH_ONLY}>
              {/* Short enough for the field: the reason was cut off (Phase 565). */}
              {isGcp && volumeAnswer === null
                ? "None (asking Google for your volumes...)"
                : isGcp && volumes.length === 0 && !volumesFailed
                  ? "None (no volumes in this project)"
                  : !isGcp && provider !== LAMBDA_PROVIDER
                    ? `None (${cloudName(provider)} machines have none)`
                    : !isGcp && loaded && filesystemsInRegion.length === 0
                      ? "None (no filesystem in this region)"
                      : "None, only the machine\u2019s own disk"}
            </option>
          </select>
        </label>
        <label className="block text-xs font-medium text-zinc-600">
          Purpose
          <input
            className={`${field} mt-1`}
            placeholder='e.g. "fine-tune batch for the crop set"'
            maxLength={200}
            value={purpose}
            onChange={(e) => setPurpose(e.target.value)}
          />
          <span className="mt-1 block text-[11px] font-normal text-zinc-400">
            Shown wherever the machine is listed, so that agents and other
            people leave it alone.
          </span>
        </label>
      </div>

      {/* The three things about a volume that are not true of a filesystem,
          said where the choice is made rather than in a doc. */}
      {selectedVolume && volumeBlocker(selectedVolume) ? (
        <p className="mt-2 text-[11px] text-amber-700">
          {selectedVolume.name} is {volumeBlocker(selectedVolume)}, and only one
          machine at a time can have it. For another machine choose another
          volume, or none.
        </p>
      ) : selectedVolume ? (
        <p className="mt-2 text-[11px] text-zinc-500">
          {selectedVolume.name} is the folder {selectedVolume.mount_point} on the
          machine, and stays when the machine ends. It can only be used in its own
          zone, {selectedVolume.zone}. All of its {selectedVolume.size_gb} GiB cost
          money, also while no machine uses it: about $
          {selectedVolume.list_price_usd_per_month.toFixed(2)} a month at
          Google&rsquo;s list price.
          {selectedVolume.formatted_at
            ? ""
            : " It is new, so Manifold formats it while the machine starts."}
        </p>
      ) : null}

      {provider === LAMBDA_PROVIDER && (
        <AddThisKey
          sshKeys={sshKeys}
          onAdded={(name) => {
            setKeyPick(name);
            askForKeys();
          }}
        />
      )}

      {/* What most launches leave as it is. Something set in here is counted
          in the title, so that it is not sent unseen. */}
      <details className="mt-3">
        <summary className="cursor-pointer text-xs font-medium text-zinc-600">
          More options
          <span className="ml-2 font-normal text-zinc-400">
            {setInMore
              ? `${setInMore} set`
              : `${namesAKey ? "SSH key, " : ""}connection, time limits, setup script`}
          </span>
        </summary>
        <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-3">
          {provider === LAMBDA_PROVIDER && (
            <label className="block text-xs font-medium text-zinc-600">
              SSH key
              <select
                className={`${field} mt-1`}
                value={sshKey}
                onChange={(e) => setKeyPick(e.target.value)}
              >
                {!sshKeys?.ssh_keys.length && (
                  <option value="">
                    {sshKeys ? "No keys registered" : "The default key"}
                  </option>
                )}
                {sshKeys?.ssh_keys.map((k) => (
                  <option key={k} value={k}>
                    {k}
                    {sshKeys.opens[k] === false && " (not on this computer)"}
                  </option>
                ))}
              </select>
            </label>
          )}
          <label className="block text-xs font-medium text-zinc-600">
            Reached by
            <select
              className={`${field} mt-1`}
              value={mode}
              onChange={(e) => setMode(e.target.value)}
            >
              <option value="direct-ssh">its public address</option>
              <option value="tailscale">Tailscale</option>
            </select>
          </label>
          <label className="block text-xs font-medium text-zinc-600">
            Idle timeout
            <TimeSelect
              className={`${field} mt-1`}
              value={idleTimeout}
              onChange={setIdleTimeout}
              times={IDLE_TIMES}
              none="Default"
            />
            <span className="mt-1 block text-[11px] font-normal text-zinc-400">
              Ends the machine when nothing used it for this long.
            </span>
          </label>
          <label className="block text-xs font-medium text-zinc-600">
            Time limit from the launch
            <TimeSelect
              className={`${field} mt-1`}
              value={maxLifetime}
              onChange={setMaxLifetime}
              times={LIFETIMES}
              none="None"
            />
            <span className="mt-1 block text-[11px] font-normal text-zinc-400">
              Ends it also while it is in use. Starting counts, 5 to 40 minutes.
            </span>
          </label>
          <label className="block text-xs font-medium text-zinc-600">
            Time limit once it is ready
            <TimeSelect
              className={`${field} mt-1`}
              value={maxActive}
              onChange={setMaxActive}
              times={ACTIVE_TIMES}
              none="None"
            />
            <span className="mt-1 block text-[11px] font-normal text-zinc-400">
              The same, without the time it takes to start.
            </span>
          </label>
        </div>
        {maxLifetime || maxActive ? (
          <p className="mt-2 text-xs text-zinc-500">
            At the limit Manifold ends the machine, also one that serves a model or
            runs your commands, if it can reach it and save its files first. A job
            that is running may finish.
          </p>
        ) : null}
        {/* Extra filesystems: deliberately quiet and below the main grid. One
            filesystem is the normal launch; this row exists for the run that
            reads one dataset and writes another. */}
        {filesystem &&
        !scratchOnly &&
        (extraFilesystems.length > 0 || attachableFilesystems.length > 0) ? (
          <div className="mt-3 border-t border-zinc-100 pt-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs font-medium text-zinc-600">
                More filesystems
              </span>
              {extraFilesystems.map((name) => (
                <span
                  key={name}
                  className="flex items-center gap-1 rounded-full border border-zinc-200 bg-zinc-100 px-2 py-0.5 text-[11px] text-zinc-700"
                >
                  {name}
                  <button
                    type="button"
                    className="text-zinc-400 hover:text-zinc-700"
                    aria-label={`Do not attach ${name}`}
                    onClick={() =>
                      setExtraPicks(extraFilesystems.filter((n) => n !== name))
                    }
                  >
                    ×
                  </button>
                </span>
              ))}
              {extraFilesystems.length === 0 && (
                <span className="text-[11px] text-zinc-400">
                  only {filesystem}
                </span>
              )}
              {attachableFilesystems.length > 0 &&
              extraFilesystems.length < MAX_EXTRA_FILESYSTEMS ? (
                <select
                  aria-label="Another filesystem"
                  className="rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] text-zinc-600"
                  value=""
                  onChange={(e) => {
                    const picked = e.target.value;
                    if (!picked) return;
                    setExtraPicks([...extraFilesystems, picked]);
                  }}
                >
                  <option value="">+ attach another filesystem</option>
                  {attachableFilesystems.map((f) => (
                    <option key={f.name} value={f.name}>
                      {f.name}
                    </option>
                  ))}
                </select>
              ) : null}
            </div>
            <p className="mt-1 text-[11px] text-zinc-400">
              {extraFilesystems.length >= MAX_EXTRA_FILESYSTEMS
                ? `More than ${MAX_EXTRA_FILESYSTEMS} are not possible. `
                : ""}
              Each is the folder /lambda/nfs/&lt;name&gt; on the machine. Jobs keep
              using {filesystem}, chosen above. One cannot be added later.
            </p>
          </div>
        ) : null}
        <label className="mt-3 block text-xs font-medium text-zinc-600">
          Setup script
          <textarea
            className={`${field} mt-2 font-mono`}
            rows={6}
            maxLength={16384}
            placeholder={"git clone https://github.com/me/project ~/project\ncd ~/project && pip install -r requirements.txt"}
            value={bootstrap}
            onChange={(e) => setBootstrap(e.target.value)}
          />
        </label>
        <p className="mt-1 text-[11px] text-zinc-500">
          Bash, run once when the machine is ready, also with this page closed.
          The idle timeout waits for it. If it fails, the machine runs on and you
          get a notification. Up to 16 KiB.
        </p>
      </details>

      <p className="mt-2 text-xs text-zinc-500">
        Manifold ends machines, not the cloud. While Manifold is closed or this
        computer sleeps, a machine runs on and costs money.
      </p>

      <div className="mt-3 flex items-center justify-between gap-4">
        <p className="text-xs text-zinc-500">
          {askingAgain ? (
            "Asking what is free now…"
          ) : outOfCapacity && capacityKnown ? (
            <span className="text-amber-700">
              {selectedType.description} is out of capacity everywhere right
              now. Pick another GPU, or be told when one is free.
            </span>
          ) : outOfCapacity ? (
            <span className="text-amber-700">
              {selectedType.description} is not offered in any zone right
              now. Pick another GPU.
            </span>
          ) : volumeZoneHasNoCapacity ? (
            <span className="text-amber-700">
              {selectedVolume!.name} is in {where(selectedVolume!.zone)}, where{" "}
              {selectedType?.description ?? instanceType} is not offered. A volume can only be used in its own
              zone: choose a GPU that this zone has, or launch without the
              volume.
            </span>
          ) : goneHere ? (
            <span className="text-amber-700">
              {selectedType.description} is not free in {where(region)} any more. Pick
              another region or another GPU.
            </span>
          ) : loaded && scratchOnly ? (
            <span className="text-amber-700">
              Without a {isGcp ? "data volume" : "filesystem"}, everything on the
              machine is deleted when it ends. Copy your files before that, or turn on
              &ldquo;Download to this computer&rdquo; under Settings,
              &ldquo;When a machine shuts down&rdquo;, and Manifold saves them by
              itself. Models can
              be served on it, but trainings, scripts and most other jobs keep
              their files on a {isGcp ? "data volume" : "filesystem"} and do not run
              there. One cannot be attached later
              {provider === LAMBDA_PROVIDER || isGcp
                ? "."
                : `; ${cloudName("lambda")} and ${cloudName("gcp")} machines can have one.`}
              {provider === LAMBDA_PROVIDER &&
                region &&
                filesystemsInRegion.length === 0 && (
                  <span className="mt-1 block">
                    <button
                      type="button"
                      onClick={makeFilesystem}
                      disabled={makingFs}
                      className="mr-1 rounded border border-amber-300 bg-white px-2 py-0.5 font-medium hover:bg-amber-100 disabled:opacity-50"
                    >
                      {makingFs
                        ? "Creating..."
                        : `Create a filesystem in ${region}`}
                    </button>
                    It costs nothing until files are on it.
                  </span>
                )}
              {isGcp &&
                region &&
                volumeAnswer !== null &&
                volumes.every((v) => v.zone !== region) && (
                  <NewVolumeHere
                    key={region}
                    zone={region}
                    taken={volumes.map((v) => v.name)}
                    pricePerGb={volumeAnswer.list_price_usd_per_gb_month}
                    onMade={(made) => {
                      setMadeVolumes((all) => [...all, made]);
                      setStoragePick({ of: provider, name: made.name });
                    }}
                  />
                )}
              {fsNote && (
                <span className="mt-1 block text-red-700">{fsNote}</span>
              )}
            </span>
          ) : selectedType ? (
            <span>
              <span className="font-medium text-zinc-700">
                {formatMoney(priceIn(selectedType, region).usd)}/hr
              </span>{" "}
              {machineName(selectedType)} · {selectedType.specs.memory_gib} GiB RAM
            </span>
          ) : (
            ""
          )}
        </p>
        <button
          type="submit"
          disabled={submitting || !canLaunch}
          className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          {submitting ? "Launching..." : "Launch"}
        </button>
      </div>

      {error && (
        <p className="mt-3 rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
          <WithLinks text={error} />
        </p>
      )}
      {launchWarning && (
        <p className="mt-3 rounded border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900">
          Launch started, but the spend and concurrency check could not see
          every cloud: {launchWarning}.
        </p>
      )}
    </form>
  );
}
