// Typed client for the local Manifold backend. The dashboard is a thin
// consumer: no business logic here, just fetch + types + error surfacing.

import { API_BASE } from "./backend";
import { authHeaders, notifyUnauthorized } from "./token";
import { regionOfZone } from "./volumes";

export class ApiError extends Error {
  status: number;
  body?: Record<string, unknown>;
  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
  }
}

// Requests that ride the SSH connection to an instance (GPU readings,
// file listings) can be slow when the instance is struggling; a timeout
// turns a silent hang into an honest error that names the real culprit.
const DEFAULT_TIMEOUT_MS = 30_000;

// Coalesce concurrent identical default GETs (for example BurnChip in the
// layout header and JobsPage both polling /instances) so duplicate polls never
// consume an extra HTTP/1.1 socket toward the browser's ~6-connection limit.
// Cleared on every non-GET request so a post-mutation refresh() always issues
// a fresh fetch; each caller parses its own JSON copy to avoid shared mutation.
const inFlightGets = new Map<string, Promise<string>>();

// What starts something that costs money. Pressed again because no answer came,
// it goes out under the same name, and the backend gives the answer of the first
// instead of doing it twice (backend/app/once.py). After 15 minutes, or once
// there was an answer, the same request is a new one.
const STARTS_SOMETHING =
  /^\/(instances|tasks|models\/deploy|clusters\/launch|clusters\/[^/]+\/(serve|jobs)|run-capsules\/[^/]+\/replay)$/;
const SAME_REQUEST_MS = 15 * 60_000;
const unanswered = new Map<string, { name: string; at: number }>();

function nameOfRequest(what: string): string {
  const before = unanswered.get(what);
  unanswered.delete(what);
  if (before && Date.now() - before.at < SAME_REQUEST_MS) return before.name;
  // Not randomUUID: a page that came over plain http has none.
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) =>
    n.toString(16).padStart(2, "0"),
  ).join("");
}

function parseJsonBody<T>(raw: string): T {
  try {
    return JSON.parse(raw) as T;
  } catch {
    return {} as T;
  }
}

async function request<T>(
  path: string,
  init?: RequestInit & { timeoutMs?: number },
): Promise<T> {
  const method = (init?.method ?? "GET").toUpperCase();
  if (method !== "GET") {
    inFlightGets.clear();
  }
  const canCoalesce = method === "GET" && init === undefined;
  const what =
    method === "POST" && STARTS_SOMETHING.test(path)
      ? `${path} ${typeof init?.body === "string" ? init.body : ""}`
      : "";
  const name = what && nameOfRequest(what);

  async function doFetchText(): Promise<string> {
    const timeoutMs = init?.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);
    let resp: Response;
    try {
      resp = await fetch(`${API_BASE}${path}`, {
        ...init,
        signal: ctrl.signal,
        headers: {
          "content-type": "application/json",
          ...authHeaders(),
          ...(name ? { "idempotency-key": name } : {}),
          ...init?.headers,
        },
      });
    } catch {
      if (name) unanswered.set(what, { name, at: Date.now() });
      if (ctrl.signal.aborted) {
        // Connected, and no answer in time. A launch that was sent may
        // still happen, and whoever presses the button again pays twice.
        throw new ApiError(
          0,
          `No answer after ${Math.round(timeoutMs / 1000)}s (${path}). ` +
            (method === "GET"
              ? "Manifold, or the machine it asked, is slow."
              : "What you asked for may still happen: look before you try again."),
        );
      }
      // Name the address it actually tried, not a hardcoded ":8000": with
      // NEXT_PUBLIC_API_URL set, or served same-origin by the desktop app,
      // this message pointed at a port nothing was using.
      throw new ApiError(
        0,
        `Backend unreachable at ${API_BASE || window.location.origin}. ` +
          "Is the Manifold app running?" +
          (method === "GET"
            ? ""
            : " If it has just stopped, what you asked for may have happened: " +
              "look before you try again."),
      );
    } finally {
      clearTimeout(timer);
    }
    const raw = await resp.text().catch(() => "");
    if (!resp.ok) {
      // 401 means the backend enforces its API token and this browser does
      // not hold it (or holds a stale one): raise the TokenGate.
      if (resp.status === 401) notifyUnauthorized();
      // FastAPI answers a request-model violation with detail as an ARRAY of
      // {loc, msg, type} objects, and handing that straight to ApiError put a
      // stringified array on screen ("[object Object]" territory) instead of a
      // sentence. Every route that takes a body can produce this shape, so it
      // is flattened here rather than at one call site. Found by the Phase 84
      // verifier on 2026-08-14.
      const body = parseJsonBody<Record<string, unknown>>(raw);
      const err = new ApiError(resp.status, detailToMessage(body.detail, resp.status));
      err.body = body;
      throw err;
    }
    return raw;
  }

  if (canCoalesce) {
    let pending = inFlightGets.get(path);
    if (!pending) {
      pending = doFetchText().finally(() => {
        if (inFlightGets.get(path) === pending) inFlightGets.delete(path);
      });
      inFlightGets.set(path, pending);
    }
    return parseJsonBody<T>(await pending);
  }
  return parseJsonBody<T>(await doFetchText());
}

export async function downloadRunCapsule(
  capsuleId: string,
  format: "json" | "markdown",
): Promise<void> {
  const resp = await fetch(
    `${API_BASE}/run-capsules/${capsuleId}/export?format=${format}`,
    { headers: authHeaders() },
  );
  if (!resp.ok) {
    if (resp.status === 401) notifyUnauthorized();
    const body = await resp.json().catch(() => ({}));
    throw new ApiError(resp.status, detailToMessage(body.detail, resp.status));
  }
  const blob = await resp.blob();
  const href = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = href;
  link.download = `${capsuleId}.${format === "json" ? "json" : "md"}`;
  link.click();
  URL.revokeObjectURL(href);
}

// A FastAPI error detail is either a plain string (everything Manifold
// raises by hand) or a validation array. Both have to read as one sentence.
function detailToMessage(detail: unknown, status: number): string {
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail)) {
    const parts = detail.map((d) => {
      const item = d as { loc?: unknown[]; msg?: string };
      // loc is ["body", "<field>"]; the field name is what the user needs.
      const field = Array.isArray(item.loc)
        ? item.loc.filter((x) => x !== "body").join(".")
        : "";
      const msg = item.msg ?? "is invalid";
      return field ? `${field}: ${msg}` : msg;
    });
    if (parts.length) return parts.join("; ");
  }
  return `HTTP ${status}`;
}

export type FoundFile = {
  path: string;
  size_bytes: number;
  modified: string;
};

// Or a place on the scratch disk that nobody could look into.
export type UnpersistedFile =
  | FoundFile
  | { path: string; size_bytes: null; modified: null; unread: true };

// Files in an instance's home folder, which is never saved. `files` names the
// biggest ones, `count` counts them all.
export type HomeFiles = {
  count: number;
  size_bytes: number;
  files: FoundFile[];
  // Logs, scripts and the like, which nobody is asked about. null: not known.
  others: { count: number; size_bytes: number; newest: string[] } | null;
  check_error: string;
};

export type InstanceTypeInfo = {
  description: string;
  gpu_description: string;
  price_usd_per_hour: number;
  // Present when the price is a dated list price rather than a live meter
  // (GCP v1). The string IS the honesty label; show it near the number.
  price_basis?: string;
  // The region that price is for ("us-central1"), and what the others ask,
  // where Google names a price for them. GCP only. Read them with priceIn().
  price_basis_region?: string;
  price_usd_by_region?: Record<string, number>;
  // The provider quota metric a launch of this shape is gated on
  // ("NVIDIA_T4_GPUS"). GCP only, and absent for a shape whose gating
  // metric is unknown - never guessed from the GPU name.
  quota_metric?: string;
  specs: { vcpus: number; memory_gib: number; storage_gib: number | null; gpus: number };
  // Regions with capacity RIGHT NOW, from a cloud whose catalog reports it
  // (Lambda). null = this cloud does not report capacity (GCP): that is
  // "unknown", never "none". Read it through launchRegions() below.
  regions_with_capacity: string[] | null;
  // Where the type is SOLD. Sent only by a cloud that cannot say where it
  // is in stock; a launch there may still be turned away for capacity.
  regions_offered?: string[];
  // Why a job of the template that was asked about is refused this machine.
  unsuitable?: string;
};

// What this GPU costs in that region or zone. `known` is false when the cloud
// names no price for it there: then it is the one of price_basis_region.
export function priceIn(
  t: InstanceTypeInfo,
  zone: string,
): { usd: number; known: boolean } {
  const usd = t.price_usd_by_region?.[regionOfZone(zone)];
  return {
    usd: usd ?? t.price_usd_per_hour,
    known: usd !== undefined || !zone || !t.price_basis_region,
  };
}

// Where a type can be asked for: the regions with capacity when the cloud
// reports that, else the regions it is offered in. Empty means there is
// nowhere to ask, on either kind of cloud.
export function launchRegions(t: InstanceTypeInfo | undefined): string[] {
  if (!t) return [];
  return t.regions_with_capacity ?? t.regions_offered ?? [];
}

// Does this entry's cloud report live capacity. When it does not, a region
// in launchRegions() is "sold here", and no screen may call it "available
// now" or call its absence "out of capacity".
export function reportsCapacity(t: InstanceTypeInfo | undefined): boolean {
  return !!t && t.regions_with_capacity !== null;
}

// The machines as a form lists them: with a GPU before without, then by price.
export function machinesByPrice(
  types: Record<string, InstanceTypeInfo>,
): [string, InstanceTypeInfo][] {
  const rank = (t: InstanceTypeInfo) => (t.specs.gpus === 0 ? 1 : 0);
  return Object.entries(types).sort(
    ([, a], [, b]) =>
      rank(a) - rank(b) || a.price_usd_per_hour - b.price_usd_per_hour,
  );
}

// "8x A100 (80 GB) · 124 vCPUs". Google sells one GPU with more or fewer CPUs,
// at several prices. Lambda calls the GPU of a machine that has none "N/A".
export function machineName(t: InstanceTypeInfo): string {
  if (t.specs.gpus === 0 || !t.gpu_description) return t.description;
  const count = t.specs.gpus > 1 ? `${t.specs.gpus}x ` : "";
  return `${count}${t.gpu_description} · ${t.specs.vcpus} vCPUs`;
}

// What a form proposes until somebody chooses: the cheapest GPU that can be
// asked for somewhere and suits the job. Lambda also sells a machine without a
// GPU, and by price alone every form proposed that one while it was in stock.
export function cheapestGpu(types: Record<string, InstanceTypeInfo>): string {
  const machines = machinesByPrice(types);
  const suited = machines.filter(([, t]) => !t.unsuitable);
  const free = suited.find(
    ([, t]) => t.specs.gpus !== 0 && launchRegions(t).length > 0,
  );
  return (free ?? suited[0] ?? machines[0])?.[0] ?? "";
}

export type MachineWords = {
  machine_types: Record<string, Record<string, string>>;
  regions: Record<string, string>;
};

export type Region = {
  code: string;
  name: string;
  // The zone that somebody named when they connected Google.
  usual?: true;
};

// The cloud the capacity-watch and GPU-workspace forms work with, and one of
// the two that the auto-manage form offers (Phase 319). Their storage step is a Lambda filesystem (region-locked, listed by
// /filesystems, which answers for Lambda alone), so they are Lambda forms:
// they read Lambda's catalog BY NAME and name Lambda again on submit.
//
// Both halves use this one constant because the backend answers an omitted
// provider two different ways. /instance-types and /regions fall back to
// Lambda; POST /tasks (auto-manage), /watches and /clusters/launch fall
// back to the account's default cloud (Phase 114). A form that omitted it
// on both sides offered a GCP-default account Lambda's list and then had
// every option on it refused as an unknown type at Google. That is why
// `provider` is a required argument on every call below that takes one:
// leaving it out is a build error, not a refusal found by the user.
export const LAMBDA_PROVIDER = "lambda";

// One provider quota row, verbatim: `scope` is "global" or the region
// Google reported it for, and limit/usage are Google's own numbers.
export type GcpQuotaRow = {
  metric: string;
  limit: number;
  usage: number;
  scope: string;
};

export type GcpQuota = {
  quotas: GcpQuotaRow[];
  project: string;
  // Absent when the backend has no project id to name in the link. A quota
  // console URL without one opens whichever project the browser used last,
  // which is not the project these rows describe.
  request_url?: string;
  mock?: boolean;
};

export type ModelPreset = {
  label: string;
  model_id: string;
  vram_gib: number;
  // Its group: a ShelfSize has the same.
  tier: string;
  note: string;
  // The month in which its files were published, "2026-11".
  released: string;
  license: string;
  // The one to begin with in its group.
  recommended?: boolean;
  // Extra vllm-serve parameters the preset needs (e.g. tensor_parallel: 8
  // for models that shard across all GPUs in one 8-GPU node).
  parameters?: Record<string, unknown>;
};

// A model that runs on this computer.
export type LocalPreset = {
  label: string;
  engine: "mlx" | "llamacpp";
  model: string; // for llama.cpp with the file: "owner/repo:Q4_K_M"
  size_gb: number; // what is downloaded
  memory_gb: number; // what the computer needs at least
  released: string;
  note: string;
};
export type ShelfSize = { tier: string; gpus: number; gpu_gb: number; like: string };
// The programs that have models to start with, each one its own.
export type ShelfEngine = "vllm" | "sglang" | "llamacpp";
// "auto": Manifold is to choose the program for the model.
export type EngineChoice = ShelfEngine | "auto";
export type ModelShelf = {
  presets: ModelPreset[];
  sizes: ShelfSize[];
  // What this program does not run, and llama.cpp does.
  only_llamacpp: ModelPreset[];
};
// What one cloud has for the shelf: the cheapest machine for each group, and the
// largest group that each of its machines can run.
export type PresetMachines = {
  cheapest: Record<
    string,
    {
      instance_type: string;
      price_usd_per_hour: number;
      over_limit: string | null; // why a launch at this price would be refused
    }
  >;
  largest: Record<string, string>;
};

export type Filesystem = {
  name: string;
  region: string;
  mount_point: string;
  is_in_use: boolean;
  bytes_used: number | null; // Lambda's count, hours behind. null: it gave none
  // Files of ended machines, in ephemeral-backup/ on it. null: never measured.
  saved_copies: { size_bytes: number; measured_at: string } | null;
};

// A GCP data volume (Phase 112): a Persistent Disk that outlives the
// instance it is attached to, mounted at /lambda/nfs/<name>.
//
// Deliberately NOT a Filesystem. There is no bytes_used and there never
// will be one from this route: nothing outside the instance can read a
// detached disk, and a 0 here would claim it is empty. `size_gb` is what
// was provisioned, which is also what bills. `zone` is not `region` because
// a Persistent Disk is zonal: it can only attach from its own zone.
export type Volume = {
  name: string;
  zone: string;
  size_gb: number;
  status: string | null;
  // Instance ids GCE reports as holding this disk. A PD attaches to ONE
  // instance at a time, so a non-empty list means a launch will be refused.
  attached_to: string[];
  // The same machines by the names on their cards.
  used_by: string[];
  mount_point: string;
  list_price_usd_per_month: number;
  // Whether Manifold holds its own row for this disk. False means it was
  // created outside Manifold (or the data dir was replaced): it will not be
  // formatted and will not be mounted, because neither is safe on a disk
  // whose history is unknown.
  known_to_manifold: boolean;
  // A sentence: how full it was when a machine last looked, and what of ended
  // machines was saved there. null: nothing is known.
  last_known_contents: string | null;
  // Present only when known_to_manifold. formatted_at null = never
  // formatted, which is what permits exactly one format.
  created_at?: string;
  formatted_at?: string | null;
  fstype?: string | null;
};

// Signing in to Google from here. `needed` is Google's last word on it, null
// while it has not answered; `why_not` says why it cannot be done here.
export type GoogleLogin = {
  state: "idle" | "waiting" | "done" | "failed";
  problem: string | null;
  needed: boolean | null;
  why_not: string | null;
};

// A cloud that did not say what it is running. Its boxes in the list are the
// ones it listed last, and on_record are launches there that may be running
// as well. Neither may be read as "nothing is running".
export type SilentCloud = {
  provider: string;
  problem: string;
  last_answer_at: string | null; // null: not since Manifold started
  on_record: {
    id: string;
    instance_type: string;
    region: string;
    hourly_rate_usd: number | null;
    launch_id: string;
  }[];
};

export type Fleet = {
  instances: Instance[];
  clouds_not_answering: SilentCloud[];
  // Not running and not deleted: the disk still costs money, and the files
  // are on it. null: the cloud did not say how large it is.
  turned_off: {
    id: string;
    provider: string;
    name: string;
    instance_type: string;
    region: string;
    disk_gb: number | null;
    disk_usd_per_month: number | null;
    created_by: string | null;
    purpose: string | null;
  }[];
};

export type Instance = {
  // Only on a box whose cloud did not answer: when that cloud last listed it.
  as_of?: string;
  id: string;
  provider?: string;
  name: string;
  cloud_name?: string; // what its cloud calls it, in its console
  status: string;
  ip: string | null;
  region: string;
  instance_type: string;
  gpu_description: string;
  hourly_rate_usd: number;
  filesystems: string[];
  // Jobs that keep their files on one do not run without. null: nobody knows.
  has_filesystem: boolean | null;
  connection_mode: string | null;
  connection_state: string;
  connection_error: string;
  // When its cloud was asked to restart it; null once it answers again.
  restart_asked_at: string | null;
  // How far its launch is, null once that is over.
  starting?: string | null;
  // It runs, but its setup did not finish: jobs may fail there.
  setup_problem: string | null;
  saving_files: boolean;
  launch_id: string | null;
  idle: {
    idle_seconds: number;
    timeout_seconds: number;
    keep_alive: boolean;
  } | null;
  // The max-lifetime ceiling. Deliberately NOT inside `idle`, which is null
  // whenever the instance is not connected — a box that has dropped off SSH
  // past its ceiling is exactly the one whose limit needs showing.
  // All three are null when no ceiling is set (the default).
  max_lifetime_seconds: number | null;
  ceiling_seconds_remaining: number | null;
  // The ACTIVE-anchored ceiling (Phase 97): the bound on run time, boot
  // excluded. active_seconds_remaining is null until the box is active -
  // "no clock yet" is a different fact from "0 seconds left".
  max_active_seconds: number | null;
  active_seconds_remaining: number | null;
  // Why the ceiling fired without terminating: a running batch job, an
  // auto-managed teardown, or an unreachable instance.
  ceiling_deferred_by: string | null;
  // WHOSE box, and WHAT FOR. Several agents share one account and this list
  // was their only view of it; an instance another session was mid-way
  // through using read as "unexplained" and got terminated. Both are null for
  // an adopted box and for anything launched before they shipped — rendered
  // as unattributed, never guessed.
  created_by: string | null;
  purpose: string | null;
  // The idle sweep's own verdict. `busy` is the FACTUAL question (is work
  // loaded and running here), and is null — never false — when the sweep
  // could not tell. "No evidence of work" is not "evidence of no work", and
  // conflating them is what destroyed a model server that was still loading.
  activity: {
    state:
      | "up"
      | "loading"
      | "serving"
      | "gpu_busy"
      | "cpu_busy"
      | "batch_running"
      | "auto_managed"
      | "keep_alive"
      | "harness_running"
      | "detached_running"
      | "idle_countdown"
      | "booting"
      | "unreachable"
      | "never_answered"
      | "unknown";
    busy: boolean | null;
    reason: string;
    age_seconds: number | null;
  };
  // The last GPU sample the dispatcher recorded (every ~30s), served from
  // SQLite. null when this box has never been sampled — not a row of zeroes,
  // because "never measured" and "measured, idle" are different facts. `at`
  // is here so a stale reading is never drawn as a live one.
  telemetry: {
    at: string;
    gpu_name: string | null;
    vram_used_mib: number | null;
    vram_total_mib: number | null;
    // Busiest card on the box. util_pct_mean is the average across cards.
    util_pct: number | null;
    util_pct_mean: number | null;
    gpu_count: number | null;
  } | null;
  // What runs on it and what waits for it. Absent: nothing.
  jobs?: { id: string; template: string; status: "running" | "queued" }[];
  // Disks that are nearly full. Absent: none is known to be.
  low_disks?: { path: string; total_bytes: number; free_bytes: number }[];
  // The launch's bootstrap script, if it was given one AND has started.
  // Absent means either no script or not started yet - the field appears
  // the moment there is something real to say, and never guesses a state.
  // A nonzero exit never terminates the box; it is reported and left alone.
  bootstrap?: ScriptState;
};

export type ScriptState = {
  state: "running" | "exited" | "vanished" | "unreachable";
  // Present only for "exited". Absent is not zero.
  exit_code?: number;
  // Which of the detached commands it is.
  handle: string;
  // What the end of its log said, when it failed and somebody could read it.
  reason?: string;
};

export type AuditEntry = {
  id: number;
  at: string;
  actor: string;
  action: string;
  detail: string;
  // The same in words, and what the machines are called whose ids are in it.
  who: string;
  said: string;
  machines: string[];
};

/** What a launch has cost; the totals of the spend page are their sum. */
export type LaunchCost = {
  state: "never_started" | "billed" | "billing" | "orphaned" | "unresolved" | "rate_unknown";
  // Null when it is not known. Then there are two bounds, or no price at all.
  usd: number | null;
  usd_low: number | null;
  usd_high: number | null;
};

export type Launch = {
  id: string;
  cost: LaunchCost;
  purpose?: string | null; // what whoever launched it wrote there
  provider?: string;
  // Only on the response to the POST that created the launch, and only
  // when the spend guard could not list another cloud and counted it from
  // a floor instead (Phase 114). Absent = every cloud answered. No later
  // read carries it, so the form that launched has to show it.
  cross_provider_warning?: string;
  created_at: string;
  name?: string; // the machine's, as on its card; absent while there is none
  requested_type: string;
  launched_type: string | null;
  region: string;
  filesystem: string | null;
  connection_mode: string;
  hourly_rate_cents: number | null;
  status: string;
  attempts: number;
  error: string | null;
  lambda_instance_id: string | null;
  launched_at: string | null;
  // Phase 110: the first moment SSH answered. Not the same fact as
  // active_at - a stock-Ubuntu GCE box is reachable minutes before its
  // drivers and runtime are installed. Null means we never saw it connect.
  connected_at?: string | null;
  active_at: string | null;
  terminated_at: string | null;
  // Null on a launch that failed before this was kept, and on all others.
  failed_at?: string | null;
  // Only on one that failed: the launch that got such a machine since.
  launched_since?: string;
  // How the launch's script stands, also when its machine is gone. Never the
  // script itself. Absent: there was none, or it never started.
  bootstrap?: ScriptState;
  // Structured progress (backend-computed; see launch_progress).
  phase?: string;
  phase_detail?: string;
  settled?: boolean;
  // Only when it failed because no such machine was free.
  found_no_gpu?: true;
  // The boot countdown, present only while the instance is still coming up
  // on the provider. Once connected_at is set that deadline is past and
  // these stop being sent; phase_detail carries the setup step instead.
  boot_elapsed_seconds?: number;
  boot_timeout_seconds?: number;
  boot_remaining_seconds?: number;
  // Phase 79: the principal this launch is attributed to. Null on rows
  // from before attribution existed - shown as unattributed, not guessed.
  created_by?: string | null;
};

// Phase 79: a named API credential. The token value exists only in the
// mint response; list rows carry liveness, never secrets.
// Phase 80: each carries a role - viewer observes, operator works,
// admin governs. The .env token is always admin.
export type PrincipalRole = "viewer" | "operator" | "admin";

// Phase 82: one block of launch-policy rules; empty lists / zeros mean
// no opinion.
export type PolicyRules = {
  allowed_instance_types: string[];
  allowed_regions: string[];
  max_hourly_rate_usd: number;
  require_max_lifetime: boolean;
  // Refused unless the launch block says true. null: the block says nothing.
  allow_remote_code: boolean | null;
};

export type PolicyDoc = {
  active: boolean;
  source: string;
  launch: PolicyRules;
  roles: Record<string, PolicyRules>;
};

export type Principal = {
  id: string;
  name: string;
  role: PrincipalRole;
  created_at: string;
  created_by: string;
  last_used_at: string | null;
  revoked_at: string | null;
  // Phase 81: enforced hourly ceiling on this principal's attributed
  // burn. null = unlimited. A rate guard, not the advisory wallet.
  max_hourly_spend_usd: number | null;
};

export type StoredFolder = {
  folder: string;
  // null: it has more files than are counted.
  folders: {
    name: string;
    files: number | null;
    size_bytes: number | null;
    last_modified: string | null;
    machine?: string; // in ephemeral-backup/: whose files these were
  }[];
  files: StoredFile[];
  only_first?: number; // there are more than these
};

// `mark`: there when the text is all of the file. Whoever changes it gives it back.
export type StoredText = {
  key: string;
  text: string;
  size_bytes: number;
  last_modified?: string; // as it was read
  mark?: string;
  shown_bytes?: number;
};

export type StoredFile = {
  key: string;
  size_bytes: number;
  last_modified: string;
};

export type LaunchRequest = {
  provider?: string;
  instance_type: string;
  region: string;
  filesystem: string;
  // More filesystems to mount beside the primary one, for a run that reads
  // one dataset and writes another. Attach-only: jobs still mount the
  // primary, extras are reached at /lambda/nfs/<name>. Same region as the
  // launch, max 4; the backend enforces both.
  extra_filesystems?: string[];
  connection_mode: string;
  ssh_key_name?: string;
  name?: string;
  idle_timeout_seconds?: number;
  // Hard ceiling on total lifetime, from launch acceptance (boot included).
  // Omit for no ceiling, which is the default.
  max_lifetime_seconds?: number;
  // Ceiling on ACTIVE time, anchored at health-check pass: budget the run,
  // not the boot. The absolute ceiling above remains the outer bound.
  max_active_seconds?: number;
  // What this box is FOR, shown to every agent and page that lists
  // instances. An unattributed box is how someone else's loading model got
  // terminated as a stray.
  purpose?: string;
  // A setup script the instance runs once when it comes up. Omit for none.
  bootstrap?: string;
};

// What a job's field names on the filesystem: the folder its value lies in, and
// whether it is a folder itself.
export type NamesFile = { below: string; folder: boolean };

// A file that Manifold keeps for a job, and where the job wants it.
export type JobFile = { id: string; path: string; folder?: boolean };

export type TemplateParameter = {
  name: string;
  type: "string" | "integer" | "number" | "boolean";
  description: string;
  default: string | number | boolean | null;
  required: boolean;
  // The values it takes; the backend refuses the others.
  choices?: (string | number)[];
  or_repo?: boolean;            // and beside them any HuggingFace repo
  min?: number;
  max?: number;
  names_file?: NamesFile;
  names_model?: boolean;        // the name of a model on Hugging Face
};

export type Template = {
  name: string;
  description: string;
  image: string;
  command: string;
  parameters: TemplateParameter[];
  gpu: { min_vram_gib?: number; recommended_types?: string[]; not_for?: string[] };
  // "server" = runs until stopped (vllm-serve, llamacpp-serve, ray-cluster);
  // "batch" = exits on its own. Declared by the template and decided by the
  // backend (Phase 114), so the Jobs page asks this instead of keeping its
  // own list of server names, which went stale the day llamacpp-serve
  // shipped. Optional: absent means "not told", never "batch".
  role?: "server" | "batch";
  // false: it keeps its files on a filesystem, and the backend refuses it on a
  // machine that has none.
  runs_without_filesystem?: boolean;
  // It asks a model on its own machine, at the port in the field `port`, unless the
  // field `unless` has the address of one elsewhere.
  needs_model?: { port: string; unless?: string };
  // Published loopback ports. A server with none (ray-cluster) has no API
  // to probe, so it gets no readiness chip. host/container may still be
  // unrendered "{{port}}" placeholders here; only the count is used.
  ports?: { host: number | string; container: number | string }[];
  // Non-fatal advisories (e.g. a floating image tag that may drift).
  warnings?: string[];
  // User-authored template (editable/deletable); yaml is its raw source.
  custom?: boolean;
  yaml?: string;
  // The bundled job that this one is a copy of.
  based_on?: string;
  // Pinned by the user; the backend already sorts favorites first.
  favorite?: boolean;
};

// A model that a job on the same machine can ask.
export type AskableModel = {
  model_id: string;
  port: number;
  task_id: string;
  // null: its server is in the queue, and nobody has said for which machine.
  instance_id: string | null;
  machine: string | null;
  running: boolean;
  // true: known to answer no questions.
  gives_embeddings: true | null;
};

export type Lifecycle =
  | "queued"
  | "waiting"
  | "launching"
  | "ready"
  | "running"
  | "syncing"
  | "terminating"
  | "done"
  | "failed"
  | "cancelled"
  | "skipped";

// A dependency edge, resolved by the backend so cards can render chips
// without re-joining. status "missing" = the parent row was deleted.
export type TaskDep = {
  id: string;
  template: string | null;
  status: Task["status"] | "missing";
};

export type Task = {
  id: string;
  created_at: string;
  template: string;
  parameters: Record<string, unknown>;
  // "skipped": never ran and never will - a task it depends on did not
  // succeed. Distinct from "failed" (which means the job ran and broke).
  status: "queued" | "running" | "succeeded" | "failed" | "skipped";
  instance_id: string | null;
  // What that machine is called, or its type when it never had a name. null: no
  // machine, or one that Manifold did not launch.
  machine?: string | null;
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  error: string | null;
  output_paths: string[];
  // Auto-manage (Phase 24): Manifold owns this job's instance lifecycle.
  auto_manage: boolean;
  provider?: string | null;
  gpu_type: string | null;
  region: string | null;
  filesystem: string | null;
  launch_id: string | null;
  target_instance_id: string | null;
  lifecycle: Lifecycle | null;
  lifecycle_detail: string | null;
  lifecycle_events: Record<string, string>;
  launch_to_ready_seconds: number | null;
  // Set on finished tasks: wall time and its cost at the launch's hourly
  // rate (null on adopted instances where the rate is unknown).
  runtime_seconds: number | null;
  actual_cost_cents: number | null;
  // Phase 77: task ids this job runs after, plus the backend's resolution
  // of each edge. deps is absent on some payloads (single-task fetch older
  // than the list call) - treat undefined as [].
  depends_on: string[];
  deps?: TaskDep[];
  // The name that the model of a server job answers to. null: no such server.
  serves: string | null;
  // Why a queued job has not started, or that the machine of a running one
  // does not answer. null: neither, or the queue has not looked at it yet.
  waiting_reason?: string | null;
  // The servers in its way that only a person stops: it starts when one of them ends.
  // Absent: none, or it goes on by itself.
  stop_to_start?: { id: string; template: string; machine: string }[];
  // One of the jobs that run together across the machines of a workspace.
  group_id?: string | null;
  // Phase 79: who enqueued this job (null on pre-attribution rows).
  created_by?: string | null;
  capsule_id?: string | null;
  // What came with it from somebody's computer (Phase 491).
  files?: { path: string; bytes: number; sha256: string; folder?: boolean }[];
  // How the copy of what it wrote went (Phase 492). Absent: nobody asked for one.
  results?: JobResults;
};

// A job is still "active" while its auto-managed lifecycle is in flight, even
// after the container itself has exited (it is still syncing/terminating).
export const TERMINAL_LIFECYCLE = ["done", "failed", "cancelled", "skipped"];

export function isActiveJob(t: Task): boolean {
  if (t.status === "queued" || t.status === "running") return true;
  return (
    t.auto_manage &&
    !!t.lifecycle &&
    !TERMINAL_LIFECYCLE.includes(t.lifecycle)
  );
}

export type JobResults = {
  state: "wanted" | "copying" | "here" | "partly" | "none" | "failed";
  files?: number;
  bytes?: number;
  of_files?: number;
  of_bytes?: number;
  folder?: string;
  left?: { files: number; bytes: number; why: string; named: string[] };
  error?: string;
};

export type RunCapsuleSummary = {
  id: string;
  task_id: string;
  parent_capsule_id: string | null;
  created_at: string;
  template_name: string;
  capsule_sha256: string;
  // Covers the SUBMISSION snapshot only. The list carries no verdict on
  // the result: checking a result against its hash means reading the
  // run's whole log, which a list polled every 5 s cannot afford. Open the
  // capsule (RunCapsule.result_integrity_verified) for that.
  integrity_verified: boolean;
  // The recorded result's status, else the live task's. "removed" = the
  // task row is gone and no result was ever written: nothing is left that
  // could run or settle.
  status: string;
  result_recorded_at: string | null;
  task_present: boolean;
  created_by: string | null;
  environment: Record<string, unknown>;
  image_ref: string | null;
  runtime_seconds: number | null;
  actual_cost_cents: number | null;
};

export type RunCapsule = {
  id: string;
  // What people call the machine that was chosen for it. Only when asked for one.
  chosen_machine?: string | null;
  task_id: string;
  parent_capsule_id: string | null;
  created_at: string;
  template_name: string;
  capsule_sha256: string;
  integrity_verified: boolean;
  template_sha256: string;
  snapshot: {
    template: {
      name: string;
      rendered_yaml: string;
      rendered_sha256: string;
      image_ref: string;
      image_digest: string | null;
    };
    parameters: Record<string, unknown>;
    dependency_graph: Record<string, unknown>[];
    environment: Record<string, unknown>;
    code_revision: string | null;
    input_artifacts: Record<string, unknown>[];
    // Only when files came with the job, and when its results were wanted here.
    files?: { path: string; sha256: string; bytes: number; folder?: true }[];
    copy_results?: true;
    created_by: string | null;
  };
  result: null | {
    status: string;
    started_at: string | null;
    finished_at: string | null;
    instance_id: string | null;
    exit_code: number | null;
    error: string | null;
    output_paths: string[];
    logs: { seq: number; at: string; line: string }[];
    logs_sha256: string;
    runtime_seconds: number | null;
    actual_cost_cents: number | null;
    resolved_image_digest: string | null;
    actual_environment: Record<string, unknown>;
  };
  result_sha256: string | null;
  result_integrity_verified: boolean | null;
  // The archive list shows status, runtime and cost from a small copy made
  // when the result was recorded. false = that copy no longer agrees with
  // the verified record shown here. null = no result yet; absent = a
  // backend that does not say.
  summary_matches_result?: boolean | null;
  result_recorded_at: string | null;
  // Is the task row this capsule froze still there. false with no result
  // means the run can never settle (it is "removed", not "pending").
  // Absent = a backend that does not say, which the panel treats as
  // unknown and renders as before.
  task_present?: boolean;
};

// One live model server on an instance: a running server job, or a
// hand-started server the user registered (template null, task_id
// "ep:<instance>:<port>"). `port` is unique per instance, so it is the
// selector the model-status and chat routes take.
export type ServingEndpoint = {
  instance_id: string;
  port: number;
  model_id: string;
  task_id: string;
  template: string | null;
  registered: boolean;
  since: string | null;
};

// GET /instances/{id}/model. `serving` = a server is running; `ready` = its
// API answers. Everything after `ready` describes the ONE endpoint the
// request selected and is absent when nothing is serving.
export type ModelStatus = {
  serving: boolean;
  ready: boolean;
  status_detail?: string | null;
  task_id?: string;
  template?: string | null;
  registered?: boolean;
  model_id?: string;
  port?: number;
  // What its job lacks, going by the model's name: a parser.
  advice?: string;
  // Every endpoint on the instance, whichever one was selected.
  endpoints?: ServingEndpoint[];
};

export type AutoManageConfig = {
  // The cloud gpu_type, region and filesystem belong to. Required: left
  // out, the backend resolves the account default, which need not be the
  // cloud whose catalog the form listed.
  provider: string;
  gpu_type: string;
  region: string;
  filesystem: string;
};

export type Watch = {
  id: string;
  created_at: string;
  instance_type: string;
  // null: any region.
  region: string | null;
  // Where it was free when it was found.
  free_in?: string[] | null;
  filesystem: string | null;
  // The cloud whose catalog is watched, recorded at creation (Phase 114).
  // null on a watch created before the column existed.
  provider?: string | null;
  auto_launch: number;
  status:
    | "watching"
    | "available"
    | "launching"
    | "launched"
    | "failed"
    | "cancelled"
    | "unanswerable";
  last_checked: string | null;
  // When it was free. On a watch that goes on: when its last launch lost.
  triggered_at: string | null;
  // Only on one that found it: the launch that got such a machine since.
  launched_since?: string;
  // Why it was not launched, or why the watch goes on.
  detail: string | null;
};

export type Estimate = {
  template: string;
  instance_type: string;
  minutes: number | null;
  cost_usd: number | null;
  confidence: "measured" | "rough" | "none";
  basis: string;
  sample_size: number;
  // The cloud whose catalog priced the type (Phase 114).
  provider?: string;
};

export type ModelFit = {
  model: string;
  instance_type: string;
  // The cloud whose catalog sized the GPU (Phase 114).
  provider?: string;
  params_b: number | null;
  vram_gb: number | null;
  est_weights_gb: number | null;
  verdict: "fits" | "tight" | "no" | "unknown";
  note: string;
  basis: string;
  // What each engine's template takes for a model of this family, going by the
  // name, or by its files for a model of one's own. null: nobody can tell.
  parsers?: Partial<Record<ShelfEngine, Record<string, string>>> | null;
};

export type Utilization = {
  available: boolean;
  reason?: string;
  gpu_description?: string;
  runtime_seconds?: number | null;
  peak_vram_used_mib?: number;
  vram_total_mib?: number;
  avg_util_pct?: number;
  sample_count?: number;
  right_size_hint?: boolean;
  verdict?: string;
  hint?: string;
};

// Spend accounting, computed entirely by the backend (backend/app/spend.py).
// The dashboard never re-derives cost. Every launch resolves to one of six
// states there, and the two that cannot be priced arrive here separately:
// `unresolved` as a count plus a range (the instance stopped at a time nobody
// observed), `rate_unknown_count` as a count (duration known, price not).
// Neither is ever folded into a total, because a fabricated $0 or a
// confident-looking point cost is the one thing a spend page must not show.
export type SpendSummary = {
  today_usd: number;
  week_usd: number;
  month_to_date_usd: number;
  all_time_usd: number;
  live_burn_usd_per_hour: number;
  unresolved: {
    count: number;
    usd_low: number;
    usd_high: number;
    launch_ids: string[];
  };
  // Alive on the cloud behind a launch row that reads as failed: money
  // burning right now that nothing in Manifold is going to stop.
  orphaned: { count: number; launch_ids: string[] };
  rate_unknown_count: number;
  // Totals only cover launches Manifold started; instances adopted from the
  // Lambda console have no launch row and no cost here.
  lower_bound: boolean;
  timezone_offset_minutes: number;
  timezone_label: string;
  disclaimer: string;
  mock: boolean;
  budget: BudgetStatus;
};

// The monthly wallet. Advisory: it never blocks a launch, because
// month_to_date only counts launches Manifold started and refusing work on
// a number we know is short would cost you a launch without saving money.
export type BudgetStatus = {
  state: "unset" | "ok" | "warn" | "over";
  monthly_budget_usd: number;
  month_to_date_usd: number;
  // All null when state is "unset".
  remaining_usd: number | null;
  used_pct: number | null;
  // Both read "at the CURRENT burn rate", not a forecast of what you might
  // launch next. exhausted_on is null when the cap is not reached this month.
  projected_month_end_usd: number | null;
  exhausted_on: string | null;
  hours_left_in_month: number | null;
};

export type SpendBucket = {
  bucket: string;        // "2026-08-11" | "2026-W32" | "2026-08"
  start_iso: string;
  usd: number;
  seconds: number;
  launches: number;
};

export type SpendBreakdownRow = {
  key: string;
  usd: number;
  seconds: number;
  count: number;
};

export type Brain = {
  ref: string; // "instance:<id>" | "local:<endpoint>/<model>" | "api:<name>"
  kind: "instance" | "local" | "server" | "api" | "cli";
  label: string;
  model: string;
  detail: string;
  ready: boolean;
  // Phase 121: enriched truthful nullable metadata (null when unknown).
  context_length?: number | null;
  // How to raise it, when the engine sets it and not the model.
  raise_context?: string | null;
  supports_tools?: boolean | null;
  supports_reasoning?: boolean | null;
  supports_vision?: boolean | null;
  quantization?: string | null;
  engine?: string | null;
  location?: string | null;
  hourly_cost_usd?: number | null;
  observed_tok_per_sec?: number | null;
  // true: known to give embeddings only, so there is no talking to it.
  gives_embeddings?: true | null;
};

// A model server of somebody's own. `models` null: it does not answer now.
export type OwnServer = {
  name: string;
  address: string;
  has_key: boolean;
  added_by: string | null;
  added_at: string;
  models: string[] | null;
  warning: string;
};

// Phase 84: a draft training config, written by a brain from a plain-words
// spec and checked by the backend before it comes back. It is text for the
// user to read: Manifold never saves it and never trains from it.
// These field names are the BACKEND's, verbatim (main.py returns
// {"config": {...}} and distill.validate_config builds the inner object).
// They were invented here once - config_yaml/student/notes - and every one
// of them read as undefined at runtime, so the YAML pane rendered empty and
// Copy copied "undefined" while the tests stayed green. Found by the Phase
// 84 verifier on 2026-08-14; if these ever drift again, the panel goes
// blank, not red.
export type DistillConfig = {
  yaml: string;
  // The base model the brain settled on (its own pick when the user left
  // the student field empty).
  base_model: string;
  dataset_path: string;
  output_dir: string;
  // Things worth knowing that are not refusals (a missing val_set_size, a
  // base the training template does not mount).
  advisories: string[];
  brain: string;
  suggested_path: string;
};

// Phase 85: a model that lives on THIS machine, in DATA_ROOT/models.
export type LocalModel = {
  name: string;
  path: string;
  size_bytes: number;
  suggested_ollama_name: string;
  installed: boolean | null; // null: Ollama did not say
};

export type LocalModelLibrary = {
  models: LocalModel[];
  library_path: string;
  ollama_available: boolean;
  ollama_models: string[] | null; // null: Ollama did not say
};

// Phase 86: one rung of the hardware ladder. Numbers are the provider's
// (or arithmetic on them, with the formula in fits_basis); prose is the
// backend's curated teaching layer.
export type GpuRung = {
  instance_type: string;
  label: string;
  family: string;
  era: string;
  gpu_count: number;
  vram_per_gpu_gib: number | null;
  vram_total_gib: number | null;
  price_usd_per_hour: number;
  // null on both = the cloud does not report live capacity (GCP). Unknown
  // is not "out of capacity"; regions_offered then says where it is sold.
  regions_with_capacity: string[] | null;
  available_now: boolean | null;
  regions_offered?: string[];
  price_per_gib_hour: number | null;
  good_for: string;
  step_up_when: string;
  note: string;
  fits: {
    serve_fp16_b: number;
    serve_4bit_b: number;
    lora_bf16_b: number;
    qlora_4bit_b: number;
  } | null;
};

export type GpuGuide = { rungs: GpuRung[]; fits_basis: string };

export type StudentPreset = {
  model_id: string;
  label: string;
  params_b: number;
  vram_gib: number;
  tier: string;
  license: string;
  note: string;
};

export type Approval = {
  id: string;
  run_id: string;
  run_goal: string | null;
  seq: number;
  action: string;
  args: Record<string, unknown>;
  status: "pending" | "approved" | "denied" | "expired";
  created_at: string;
};

export type AgentRun = {
  id: string;
  created_at: string;
  goal: string;
  brain_instance_id: string;
  brain_model: string | null;
  status: "running" | "succeeded" | "failed" | "cancelled" | "exhausted";
  max_steps: number;
  steps_taken: number;
  token_budget: number | null;
  tokens_used: number | null; // null: a run from before they were counted
  tokens_estimated: boolean;
  summary: string | null;
  error: string | null;
  finished_at: string | null;
  // Which actions this run pauses on (frozen when the run started).
  approval_policy: GateableAction[];
  // What the run actually DID, derived by the backend from its own steps
  // (agent.run_effect). "no_effect" means every action it completed was a
  // read: a summary from such a run is the model talking, not a result.
  effect?: "acted" | "no_effect";
  launched?: boolean;
  terminated?: boolean;
  // The machines it launched that have not ended yet, by whoever.
  still_on?: {
    launch_id: string;
    instance_id: string | null;
    instance_type: string;
    hourly_rate_usd: number | null;
  }[];
};

export type GateableAction = "launch_gpu" | "run_job" | "terminate_instance";

export type NotificationKind =
  | "approval_requested"
  | "job_succeeded"
  | "job_failed"
  | "job_waiting"
  | "run_finished"
  | "data_transferred"
  | "capacity_available"
  | "instance_idle"
  | "disk_nearly_full"
  | "ran_unwatched"
  | "instance_gone"
  | "instance_unreachable"
  | "instance_ceiling"
  | "budget_threshold"
  | "terminal_reaped"
  | "session_stopped"
  | "undo_cut_short"
  | "setup_incomplete"
  | "bootstrap_failed"
  | "update_available"
  | "setting_ignored"
  | "other_port";

// `newer` and `latest` are null when the newest version is not known.
export type UpdateState = {
  current: string;
  latest: string | null;
  newer: boolean | null;
  asks: boolean;
  page: string;
};

export type Preferences = {
  approvals: Record<GateableAction, boolean>;
  notifications: Record<NotificationKind, boolean> & { desktop: boolean };
  data_safety: {
    to_filesystem: boolean;
    to_local: boolean;
    scope: "all" | "outputs";
    local_dir: string;
    max_local_gib: number;
    if_unsaveable: "block" | "terminate";
  };
  // 0 = "use the config.yaml default" (shown as the placeholder).
  guardrails: {
    max_concurrent_instances: number;
    max_hourly_spend_usd: number;
    // A cumulative monthly wallet. Reported, never enforced. 0 = unset.
    monthly_budget_usd: number;
  };
  // Which cloud a launch that names no provider lands on. Agents and the
  // MCP bridge follow it, so one choice here moves the whole project.
  providers: {
    default_provider: string;
  };
  // Mirror every worklog entry into this folder (Obsidian vault, repo).
  worklog: {
    mirror_dir: string;
  };
  // First-run walkthrough state. Server-side rather than localStorage, so
  // the desktop shell and a browser on the same backend agree.
  onboarding: {
    completed: boolean;
    dismissed_at: string;
  };
  templates: { favorites: string[] };
};

export type PreferencesPatch = {
  approvals?: Partial<Record<GateableAction, boolean>>;
  notifications?: Partial<Record<NotificationKind | "desktop", boolean>>;
  data_safety?: Partial<Preferences["data_safety"]>;
  guardrails?: Partial<Preferences["guardrails"]>;
  providers?: Partial<Preferences["providers"]>;
  templates?: { favorites?: string[] };
  worklog?: Partial<Preferences["worklog"]>;
  onboarding?: Partial<Preferences["onboarding"]>;
};

export type Notification = {
  id: string;
  at: string;
  kind: NotificationKind;
  title: string;
  body: string;
  ref: string | null;
  // What it is about, while that can be opened: no ended machine, no removed job.
  // `files`: the folder that they were saved in, "/lambda/nfs/<filesystem>/...".
  about: Partial<
    Record<"comparison" | "files" | "job" | "machine" | "run" | "session" | "watch", string>
  > | null;
  read: boolean;
};

// What a rescue actually did. `unsaved` is the load-bearing field: it is only
// empty when the data is genuinely safe, and it is what a block keys on.
// Whether the key of a service with models is saved, never the key itself.
export type ModelKey = {
  name: string; // as it is called in .env
  title: string;
  configured: boolean;
  models: Record<string, string>; // what it opens: the model of `api:<name>`
};

export type CloudSaved = {
  valid: boolean;
  applied_live: boolean;
  // The cloud that launches go to from now on when they name none. null: that
  // did not change.
  new_default: string | null;
};

export type RescueReport = {
  instance_id: string;
  attempted: boolean;
  files_found: number | null; // null: nobody could look, see check_error
  check_error: string;
  // Logs, scripts, JSON: saved with the rest when there is a filesystem, and
  // no reason to refuse when there is none. `newest` names five. null: not
  // counted.
  other_files: { count: number; size_bytes: number; newest?: string[] } | null;
  synced_to: string | null;
  sync_error: string;
  // All saved copies on that filesystem, this one included. null: not known.
  saved_copies: { filesystem: string; size_bytes: number } | null;
  downloaded: {
    path: string;
    size_bytes: number;
    bytes_written: number;
    // Where it is, when this computer already had a file of "the same" name.
    saved_as?: string;
  }[];
  downloaded_bytes: number;
  skipped: { path: string; size_bytes: number; reason: string }[];
  unsaved: UnpersistedFile[];
  // Made or changed in the last seconds by something that still ran.
  too_late: UnpersistedFile[];
  local_dir: string | null;
};

export type AgentStep = {
  seq: number;
  at: string;
  thought: string | null;
  action: string;
  args: Record<string, unknown>;
  result: Record<string, unknown>;
};

export const api = {
  // provider is required on both catalog reads. The routes still answer
  // without one (for Lambda), but every submit route now treats a missing
  // provider as the account default, so a caller that omits it here can be
  // listing one cloud and submitting to another. See LAMBDA_PROVIDER.
  // With a template, the machines that a job of it is refused say why.
  // What each cloud calls its machine types, and where its regions are; see
  // lib/gpuWords.tsx.
  machineTypes: () => request<MachineWords>("/machine-types"),

  instanceTypes: (provider: string, template = "") =>
    request<Record<string, InstanceTypeInfo>>(
      `/instance-types?provider=${encodeURIComponent(provider)}` +
        (template ? `&template=${encodeURIComponent(template)}` : ""),
    ),

  regions: (provider: string) =>
    request<{ regions: Region[] }>(
      `/regions?provider=${encodeURIComponent(provider)}`,
    ).then((r) => r.regions),

  // Phase 87: the number that actually gates a first GCP launch. Fresh
  // projects hold ZERO GPU quota, so the form shows it before the click.
  // Every row the provider returned, unfiltered; the caller decides which
  // of them can gate the launch it is about to make.
  gcpQuota: (region?: string) =>
    request<GcpQuota>(`/gcp/quota${region ? `?region=${region}` : ""}`),

  createFilesystem: (name: string, region: string) =>
    request<Omit<Filesystem, "saved_copies">>("/filesystems", {
      method: "POST",
      body: JSON.stringify({ name, region }),
    }),

  // Lambda's filesystems, always: this route has no provider parameter.
  // GCP's equivalent is volumes(), below.
  filesystems: () =>
    request<{ filesystems: Filesystem[] }>("/filesystems").then(
      (r) => r.filesystems,
    ),

  // Sourced from Google, with Manifold's own row as an overlay: a disk
  // bills for its provisioned size whether attached or not, so a list built
  // from local state would let one bill invisibly forever.
  volumes: () =>
    request<{
      volumes: Volume[];
      price_basis: string;
      list_price_usd_per_gb_month: number;
    }>("/volumes"),

  createVolume: (name: string, zone: string, sizeGb: number) =>
    request<Volume>("/volumes", {
      method: "POST",
      body: JSON.stringify({ name, zone, size_gb: sizeGb }),
    }),

  // confirm_name is the whole safety mechanism: there is no rescue path for
  // a volume, and Manifold cannot read a detached disk to say what is lost.
  deleteVolume: (name: string, confirmName: string) =>
    request<{ deleted: string; zone: string; size_gb: number }>(
      `/volumes/${encodeURIComponent(name)}?confirm_name=${encodeURIComponent(confirmName)}`,
      { method: "DELETE" },
    ),

  deleteFilesystem: (name: string, confirmName: string) =>
    request<{ deleted: string; region: string; }>(
      `/filesystems/${encodeURIComponent(name)}?confirm_name=${encodeURIComponent(confirmName)}`,
      { method: "DELETE" },
    ),

  sshKeys: () =>
    // opens: is the private half on the backend's computer? null: nobody can tell.
    request<{
      ssh_keys: string[];
      default: string;
      opens: Record<string, boolean | null>;
    }>("/ssh-keys"),
  addSshKey: () =>
    request<{ name: string; added: boolean; made: boolean }>("/ssh-keys", {
      method: "POST",
    }),

  fleet: () => request<Fleet>("/instances"),

  // For a list to choose from. Anything that says how much runs or bills
  // needs fleet(): it names the clouds that did not answer.
  instances: () => request<Fleet>("/instances").then((r) => r.instances),

  launches: () =>
    request<{ launches: Launch[] }>("/launches").then((r) => r.launches),

  launch: (body: LaunchRequest) =>
    request<{ launch: Launch }>("/instances", {
      method: "POST",
      body: JSON.stringify(body),
    }).then((r) => r.launch),

  // Only while there is no machine yet. The backend waits up to 20 seconds
  // for a cloud that is answering the request just then.
  // `confirmOwner`, here and below: see lib/endAnyway.ts.
  cancelLaunch: (launchId: string, confirmOwner = "") =>
    request<{ cancelled: string }>(
      `/launches/${launchId}/cancel?confirm_owner=${encodeURIComponent(confirmOwner)}`,
      { method: "POST" },
    ),

  // Termination rescues the instance's data first (sync to the persistent
  // volume and/or download here). That can move real bytes, so it gets a far
  // longer leash than an ordinary call - a 30s abort mid-rescue would look
  // like a failure while the transfer was still going fine.
  // loseHomeFiles is the answer to a 409 with `home_files`.
  terminate: (
    instanceId: string,
    force = false,
    loseHomeFiles = false,
    confirmOwner = "",
    saveHere = false,
  ) =>
    request<{ terminated: boolean; rescue: RescueReport | null }>(
      `/instances/${instanceId}?force=${force}&lose_home_files=${loseHomeFiles}` +
        `&save_here=${saveHere}` +
        `&confirm_owner=${encodeURIComponent(confirmOwner)}`,
      { method: "DELETE", timeoutMs: force ? 30_000 : 15 * 60_000 },
    ),

  restart: (instanceId: string, confirmOwner = "") =>
    request<{ restarting: boolean }>(
      `/instances/${instanceId}/restart?confirm_owner=${encodeURIComponent(confirmOwner)}`,
      { method: "POST", timeoutMs: 4 * 60_000 },
    ),

  rescue: (instanceId: string) =>
    request<{ rescue: RescueReport }>(`/instances/${instanceId}/rescue`, {
      method: "POST",
      timeoutMs: 15 * 60_000,
    }),

  syncEphemeral: (instanceId: string) =>
    request<{ synced_to: string }>(`/instances/${instanceId}/sync`, {
      method: "POST",
      timeoutMs: 10 * 60_000,
    }),

  attachIDE: (instanceId: string) =>
    request<{
      vscode_url: string;
      cursor_url: string;
      ssh_alias: string;
      ssh_command: string;
    }>(`/instances/${instanceId}/ide-attach`, {
      method: "POST",
    }),

  renameInstance: (instanceId: string, name: string) =>
    request<{ name: string }>(`/instances/${instanceId}/name`, {
      method: "POST",
      body: JSON.stringify({ name }),
    }),

  setKeepAlive: (instanceId: string, enabled: boolean) =>
    request<{ keep_alive: boolean }>(`/instances/${instanceId}/keep-alive`, {
      method: "POST",
      body: JSON.stringify({ enabled }),
    }),

  setIdleTimeout: (instanceId: string, timeoutSeconds: number | null) =>
    request<{ idle_timeout_seconds: number | null }>(`/instances/${instanceId}/idle-timeout`, {
      method: "POST",
      body: JSON.stringify({ idle_timeout_seconds: timeoutSeconds }),
    }),

  // Null clears the ceiling. The backend REJECTS a value below its minimum
  // rather than clamping it, so surface the error text rather than assuming
  // the request took.
  setMaxLifetime: (instanceId: string, maxLifetimeSeconds: number | null) =>
    request<{ max_lifetime_seconds: number | null }>(`/instances/${instanceId}/max-lifetime`, {
      method: "POST",
      body: JSON.stringify({ max_lifetime_seconds: maxLifetimeSeconds }),
    }),

  // The limit that counts from when it was ready.
  setMaxActive: (instanceId: string, maxActiveSeconds: number | null) =>
    request<{ max_active_seconds: number | null }>(`/instances/${instanceId}/max-active`, {
      method: "POST",
      body: JSON.stringify({ max_active_seconds: maxActiveSeconds }),
    }),

  templates: () =>
    request<{
      templates: Template[];
      errors: Record<string, string>;
      // Where a job's results go on this computer, and how much of them.
      results: { folder: string; max_gb: number; max_minutes: number };
    }>("/templates"),

  tasks: () => request<{ tasks: Task[] }>("/tasks").then((r) => r.tasks),

  enqueueTask: (
    template: string,
    parameters: Record<string, unknown>,
    auto?: AutoManageConfig,
    targetInstanceId?: string,
    dependsOn?: string[],
    stopServer?: boolean,
    files?: JobFile[],
    copyResults?: boolean,
  ) =>
    request<{
      // What it cost is only in the list.
      task: Omit<Task, "runtime_seconds" | "actual_cost_cents">;
      advice?: string;
    }>("/tasks", {
      method: "POST",
      body: JSON.stringify({
        template,
        parameters,
        ...(auto ? { auto_manage: true, ...auto } : {}),
        ...(!auto && targetInstanceId
          ? { target_instance_id: targetInstanceId }
          : {}),
        ...(dependsOn && dependsOn.length ? { depends_on: dependsOn } : {}),
        ...(stopServer ? { stop_server: true } : {}),
        ...(files && files.length ? { files } : {}),
        ...(copyResults ? { copy_results: true } : {}),
      }),
    }),

  // Sending it is in lib/jobFiles.ts.
  jobFilePath: (total: number) => `/job-files?total=${total}`,

  // `launch`: the machine that a deploy launched for this job, which goes on.
  cancelTask: (taskId: string, confirmOwner = "") =>
    request<{
      cancelled: string;
      launch?: { id: string; status: string; instance_id: string | null };
    }>(`/tasks/${taskId}/cancel?confirm_owner=${encodeURIComponent(confirmOwner)}`,
       { method: "POST" }),

  taskLogs: (taskId: string, tail?: number) =>
    request<{ lines: { seq: number; at: string; line: string }[] }>(
      `/tasks/${taskId}/logs${tail ? `?tail=${tail}` : ""}`,
    ).then((r) => r.lines),

  deleteTask: (taskId: string) =>
    request<{ deleted: string }>(`/tasks/${taskId}`, { method: "DELETE" }),

  clearFinishedTasks: () =>
    request<{ cleared: number }>("/tasks/finished", { method: "DELETE" }),

  runCapsules: (limit = 100) =>
    request<{ capsules: RunCapsuleSummary[]; total: number }>(
      `/run-capsules?limit=${limit}`,
    ),

  runCapsule: (capsuleId: string) =>
    request<{ capsule: RunCapsule }>(`/run-capsules/${capsuleId}`)
      .then((r) => r.capsule),

  replayRunCapsule: (capsuleId: string) =>
    request<{ task: Task; capsule: RunCapsule }>(
      `/run-capsules/${capsuleId}/replay`, { method: "POST" },
    ),

  // -- api principals (Phase 79) ---------------------------------------------

  principals: () =>
    request<{ principals: Principal[]; auth_enabled: boolean }>("/principals"),

  createPrincipal: (
    name: string,
    role: PrincipalRole = "operator",
    maxHourlyUsd?: number,
  ) =>
    request<{ name: string; role: PrincipalRole; token: string; note: string }>(
      "/principals",
      {
        method: "POST",
        body: JSON.stringify({
          name,
          role,
          ...(maxHourlyUsd ? { max_hourly_spend_usd: maxHourlyUsd } : {}),
        }),
      },
    ),

  revokePrincipal: (name: string) =>
    request<{ revoked: string }>(`/principals/${name}`, { method: "DELETE" }),

  // Phase 82: the launch policy as ENFORCED. Read-only by design; the
  // policy changes by editing policy.yaml and restarting.
  policy: () => request<PolicyDoc>("/policy"),

  modelShelf: (engine: EngineChoice) =>
    request<ModelShelf>(`/model-presets?engine=${engine}`),
  localPresets: () =>
    request<{ presets: LocalPreset[]; memory_gb: number | null }>("/local-presets"),
  presetMachines: (provider: string, engine: EngineChoice) =>
    request<PresetMachines>(
      `/model-presets/machines?provider=${encodeURIComponent(provider)}&engine=${engine}`,
    ),

  // provider: the cloud whose catalog the type comes from, and required
  // for the same reason as on instanceTypes. The backend would fill in the
  // account's default cloud, and a type priced or sized against a catalog
  // it is not in comes back with no dollar figure and verdict "unknown".
  estimate: (template: string, instanceType: string, provider: string) =>
    request<Estimate>(
      `/estimate?template=${encodeURIComponent(template)}` +
        `&instance_type=${encodeURIComponent(instanceType)}` +
        `&provider=${encodeURIComponent(provider)}`,
    ),

  // filesystem: where a model of one's own is. "": the backend looks for it.
  modelFit: (
    model: string,
    instanceType: string,
    provider: string,
    filesystem: string,
  ) =>
    request<ModelFit>(
      `/estimate/model-fit?model=${encodeURIComponent(model)}` +
        `&instance_type=${encodeURIComponent(instanceType)}` +
        `&provider=${encodeURIComponent(provider)}` +
        (filesystem ? `&filesystem=${encodeURIComponent(filesystem)}` : ""),
    ),

  launchUtilization: (launchId: string) =>
    request<Utilization>(`/launches/${launchId}/utilization`),

  // tzOffsetMinutes is minutes EAST of UTC, so the backend knows where the
  // user's "today" starts. A locale fact the browser owns, not a policy.
  spendSummary: (tzOffsetMinutes: number) =>
    request<SpendSummary>(
      `/spend/summary?tz_offset_minutes=${Math.round(tzOffsetMinutes)}`,
    ),

  spendSeries: (tzOffsetMinutes: number, bucket = "day", days = 30) =>
    request<{ series: SpendBucket[]; mock: boolean }>(
      `/spend/series?bucket=${bucket}&days=${days}` +
        `&tz_offset_minutes=${Math.round(tzOffsetMinutes)}`,
    ),

  spendBreakdown: (tzOffsetMinutes: number, by = "instance_type", days = 30) =>
    request<{ breakdown: SpendBreakdownRow[]; mock: boolean }>(
      `/spend/breakdown?by=${by}&days=${days}` +
        `&tz_offset_minutes=${Math.round(tzOffsetMinutes)}`,
    ),

  settingsStatus: () =>
    request<{
      mock: boolean;
      // Mock mode as the packaged app's --demo starts it.
      demo: boolean;
      // Starts that demo; null in a checkout.
      demo_command: string | null;
      // The demo started from here, while it runs.
      demo_url: string | null;
      // In the demo: the app started it, and not a terminal.
      demo_of_the_app: boolean;
      // Starts the terminal agent of this install.
      agent_command: string;
      // Connects Claude Code to this install, and checks the connection.
      connect_command: string;
      doctor_command: string;
      lambda_configured: boolean;
      s3_configured: boolean;
      model_keys: ModelKey[];
      gcp_configured: boolean;
      shadeform_configured?: boolean;
      tailscale_available: boolean;
      // Presence only: IS a token enforced, never the token itself.
      auth_required: boolean;
      // Phase 82: is a policy.yaml loaded and enforcing.
      policy_active: boolean;
      env_path: string;
      // Bounds for the max-lifetime ceiling, so the launch form can state
      // the real minimum instead of letting the user discover it as a 400.
      max_lifetime_min_seconds: number;
      max_lifetime_max_seconds: number;
      boot_timeout_seconds: number;
    }>("/settings/status"),

  googleLogin: () => request<GoogleLogin>("/google-login"),

  signInToGoogle: () => request<GoogleLogin>("/google-login", { method: "POST" }),

  // null: nothing there shows a folder, or this browser is on another computer.
  thisComputer: () => request<{ shows_folders_in: string | null }>("/this-computer"),

  showFolder: (path: string) =>
    request<{ shown: string }>("/this-computer/show", {
      method: "POST",
      body: JSON.stringify({ path }),
    }),

  // The first start of a packaged program can take a minute or more.
  startDemo: () =>
    request<{ demo_url: string }>("/demo", { method: "POST", timeoutMs: 130_000 }),

  endDemo: () => request<{ demo_url: null }>("/demo", { method: "DELETE" }),

  listResearchKeys: () =>
    request<{ keys: ResearchKey[] }>("/research-keys"),

  setResearchKey: (name: string, value: string, note: string) =>
    request<ResearchKey>(`/research-keys/${encodeURIComponent(name)}`, {
      method: "PUT",
      body: JSON.stringify({ value, note }),
    }),

  deleteResearchKey: (name: string) =>
    request<{ deleted: string }>(`/research-keys/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),

  // leaveRunning: yes to a refusal with left_running (CloudLogin.tsx).
  setLambdaKey: (apiKey: string, leaveRunning: boolean) =>
    request<CloudSaved & { instance_types_visible: number }>(
      "/settings/lambda-key",
      { method: "POST", body: JSON.stringify({ api_key: apiKey, leave_running: leaveRunning }) },
    ),

  setShadeformKey: (apiKey: string, leaveRunning: boolean) =>
    request<CloudSaved & { instances_visible?: number }>(
      "/settings/shadeform-key",
      { method: "POST", body: JSON.stringify({ api_key: apiKey, leave_running: leaveRunning }) },
    ),

  setGcpConfig: (projectId: string, zone: string, credentialsPath: string, leaveRunning: boolean) =>
    request<CloudSaved & { problem: string | null; note: string | null }>("/settings/gcp-config", {
      method: "POST",
      body: JSON.stringify({
        project_id: projectId,
        default_zone: zone,
        credentials_file: credentialsPath,
        leave_running: leaveRunning,
      }),
    }),

  setS3Keys: (accessKeyId: string, secretAccessKey: string) =>
    request<{ saved: boolean; validated: boolean; note: string }>("/settings/s3-keys", {
      method: "POST",
      body: JSON.stringify({
        access_key_id: accessKeyId,
        secret_access_key: secretAccessKey,
      }),
    }),

  // `works` null: saved, and nobody knows yet whether it works; `note` says why.
  setModelKey: (name: string, key: string) =>
    request<{ saved: boolean; works: true | null; note: string }>("/settings/model-key", {
      method: "POST",
      body: JSON.stringify({ name, key }),
    }),

  removeModelKey: (name: string) =>
    request<{ removed: string }>(`/settings/model-key/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),

  ownServers: () =>
    request<{ servers: OwnServer[] }>("/model-servers").then((r) => r.servers),

  addOwnServer: (server: { name: string; address: string; key: string }) =>
    request<{ name: string; address: string; models: string[]; warning: string }>(
      "/model-servers",
      { method: "POST", body: JSON.stringify(server) },
    ),

  removeOwnServer: (name: string) =>
    request<{ removed: string }>(`/model-servers/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),

  brains: () => request<{ brains: Brain[] }>("/brains").then((r) => r.brains),

  // A CLI brain (claude/codex/gemini) is given several minutes to answer, so
  // the default 30s abort would report a client failure while the backend was
  // still working, and the user would ask again and pay twice.
  // `dataset` is REQUIRED by the backend (Field(min_length=1)) and
  // `student_model` is its name for the pinned student - not `student`,
  // which the backend silently ignored while the UI thought it had pinned
  // one. Both spellings are the backend's; keep them in step with
  // DistillConfigRequest in main.py.
  distillConfig: (body: {
    spec: string;
    brain: string;
    dataset: string;
    student_model?: string;
  }) =>
    request<{ config: DistillConfig }>("/distill/config", {
      method: "POST",
      body: JSON.stringify(body),
      timeoutMs: 15 * 60_000,
    }).then((r) => r.config),

  // What closing a terminal would end. null: nobody can tell.
  terminalRuns: (session: string, instanceId?: string) =>
    request<{ running: boolean | null; program: string | null }>(
      (instanceId
        ? `/instances/${encodeURIComponent(instanceId)}`
        : "/local") + `/terminal/running?session=${encodeURIComponent(session)}`,
      { timeoutMs: 3000 },
    ),
  askableModels: () => request<{ models: AskableModel[] }>("/models/askable"),
  localModels: () => request<LocalModelLibrary>("/models/local"),

  // Moves a whole model, so it gets a generous budget: the
  // default 30s would report a failure while the transfer was still
  // running, and the user would start it again.
  pullModel: (from: PullFrom, name: string) =>
    request<{
      name: string;
      path: string;
      bytes: number;
      earlier_kept_as: string | null;
      suggested_ollama_name: string;
    }>("/models/pull", {
      method: "POST",
      body: JSON.stringify({ ...from, name }),
      // Four hours, not 30 minutes. The old budget happened to equal the
      // default idle timeout, so a big model hit the client abort and the
      // instance teardown at the same moment and the failure looked like a
      // network problem. Transfers measure ~9.7 MB/s over the managed
      // connection (SFTP_CHUNK_BYTES in connections.py), and a slow home line
      // can be a tenth of that; a budget that cannot fit the largest model on
      // the shelf is a budget that reports a false failure while the backend
      // is still working.
      timeoutMs: 4 * 60 * 60_000,
    }),

  installModel: (body: {
    name: string;
    ollama_name?: string;
    overwrite?: boolean;
    num_ctx?: number | null;
    temperature?: number | null;
    system_prompt?: string | null;
  }) =>
    request<{ name: string; ollama_name: string; brain_ref: string }>(
      "/models/install",
      { method: "POST", body: JSON.stringify(body), timeoutMs: 10 * 60_000 },
    ),

  gpuGuide: (provider?: string) =>
    request<GpuGuide>(`/gpu-guide${provider ? `?provider=${provider}` : ""}`),

  studentPresets: () =>
    request<{ presets: StudentPreset[] }>("/student-presets").then(
      (r) => r.presets,
    ),

  autopilotRuns: (limit = 50) =>
    request<{ runs: AgentRun[]; total: number }>(`/autopilot/runs?limit=${limit}`),

  autopilotRun: (runId: string) =>
    request<AgentRun & { steps: AgentStep[] }>(`/autopilot/runs/${runId}`),

  startAutopilot: (body: {
    goal: string;
    brain?: string; // full brain ref (instance:/local:/api:)
    brain_instance_id?: string; // legacy spelling for instance brains
    max_steps?: number;
    // No step cap (stored as max_steps 0): the run ends only via
    // done/cancel/failure. Guards and approval gates still bound the spend.
    unlimited_steps?: boolean;
    token_budget?: number; // ends the run once its model calls used this many
    // Which actions pause for approval. Omit to inherit the Settings policy.
    approve_actions?: GateableAction[];
  }) =>
    request<{ run: AgentRun }>("/autopilot/runs", {
      method: "POST",
      body: JSON.stringify(body),
    }).then((r) => r.run),

  projectBrief: () =>
    request<{ content: string; updated_at: string | null; updated_by?: string | null; updated_by_role?: string | null }>("/project-brief"),

  setProjectBrief: (content: string) =>
    request<{ content: string; updated_at: string | null; updated_by?: string | null; updated_by_role?: string | null }>("/project-brief", {
      method: "PUT",
      body: JSON.stringify({ content }),
    }),

  preferences: () =>
    request<{
      preferences: Preferences;
      gateable_actions: GateableAction[];
      notification_kinds: NotificationKind[];
      // The clouds this backend registered: the legal values for
      // providers.default_provider, so the control never offers one the
      // launch path would refuse.
      registered_providers: string[];
      guardrail_defaults: {
        max_concurrent_instances: number;
        max_hourly_spend_usd: number;
      };
    }>("/preferences"),

  saveCustomTemplate: (yaml: string) =>
    request<{ template: Template }>("/templates/custom", {
      method: "POST",
      body: JSON.stringify({ yaml }),
    }).then((r) => r.template),

  // A template's YAML under a free name, with these values as defaults. Nothing is saved.
  copyTemplate: (name: string, parameters: Record<string, unknown>, with_token = false) =>
    request<{ name: string; yaml: string }>(`/templates/${encodeURIComponent(name)}/copy`, {
      method: "POST",
      body: JSON.stringify({ parameters, with_token }),
    }),

  deleteCustomTemplate: (name: string) =>
    request<{ deleted: string }>(`/templates/custom/${name}`, {
      method: "DELETE",
    }),

  renderTemplate: (
    name: string,
    parameters: Record<string, unknown>,
  ) =>
    request<{
      template_name: string;
      rendered: string;
      param_line_mapping: Record<string, number[]>;
    }>(`/templates/${encodeURIComponent(name)}/render`, {
      method: "POST",
      body: JSON.stringify(parameters),
    }),

  updatePreferences: (patch: PreferencesPatch) =>
    request<{ preferences: Preferences }>("/preferences", {
      method: "PUT",
      body: JSON.stringify(patch),
    }).then((r) => r.preferences),

  updates: () => request<UpdateState>("/updates"),
  notifications: (limit = 30) =>
    request<{ notifications: Notification[]; total: number; unread: number }>(
      `/notifications?limit=${limit}`,
    ),

  markNotificationsRead: (ids?: string[]) =>
    request<{ marked: number }>("/notifications/read", {
      method: "POST",
      body: JSON.stringify({ ids: ids ?? null }),
    }),

  clearNotifications: () =>
    request<{ cleared: number }>("/notifications", { method: "DELETE" }),

  resumeAutopilot: (
    runId: string,
    body: { brain?: string; more_steps?: number; more_tokens?: number },
  ) =>
    request<{ run: AgentRun }>(`/autopilot/runs/${runId}/resume`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  cancelAutopilot: (runId: string) =>
    request<{ cancelling: boolean }>(`/autopilot/runs/${runId}/cancel`, {
      method: "POST",
    }),

  audit: (actor?: string, limit = 200) =>
    request<{
      entries: {
        id: number;
        at: string;
        actor: string;
        action: string;
        detail: string;
      }[];
    }>(
      `/audit?limit=${limit}${actor ? `&actor=${encodeURIComponent(actor)}` : ""}`,
    ).then((r) => r.entries),

  // The newest `limit` entries of one kind, and whether there are older ones.
  auditTrail: (kind: "agent" | "system" | null, limit: number, text = "") =>
    request<{ entries: AuditEntry[]; older: boolean }>(
      `/audit?limit=${limit}${kind ? `&kind=${kind}` : ""}${text ? `&text=${encodeURIComponent(text)}` : ""}`,
    ),

  // An instance can serve several models, one per loopback port (Phase
  // 114). With no `port` the top-level fields describe the FIRST endpoint;
  // pass a port (from `endpoints`) to ask about that one instead.
  modelStatus: (instanceId: string, port?: number) =>
    request<ModelStatus>(
      `/instances/${instanceId}/model${port != null ? `?port=${port}` : ""}`,
    ),

  listDir: (instanceId: string, rootName: string, path: string) =>
    request<{
      root: string;
      path: string;
      entries: {
        name: string;
        is_dir: boolean;
        size_bytes: number | null; // null: a folder, its size is not counted here
        modified: string;
      }[];
    }>(
      `/instances/${instanceId}/files/list?root_name=${rootName}&path=${encodeURIComponent(path)}`,
    ),

  dirUsage: (instanceId: string, rootName: string, path: string) =>
    request<{
      children: {
        name: string;
        is_dir: boolean;
        total_bytes: number;
        file_count: number;
      }[];
      truncated: boolean;
    }>(
      `/instances/${instanceId}/files/usage?root_name=${rootName}&path=${encodeURIComponent(path)}`,
    ),

  deletePath: (
    instanceId: string,
    rootName: string,
    path: string,
    recursive: boolean,
  ) =>
    request<{ deleted: string }>(
      `/instances/${instanceId}/files?root_name=${rootName}&path=${encodeURIComponent(path)}&recursive=${recursive}`,
      { method: "DELETE" },
    ),

  archiveUrl: (instanceId: string, absolutePath: string) =>
    `${API_BASE}/instances/${instanceId}/files/archive?path=${encodeURIComponent(absolutePath)}`,

  // Uploading itself is in lib/uploads.ts.
  uploadPath: (instanceId: string, path: string, total: number) =>
    `/instances/${instanceId}/files/upload?path=${encodeURIComponent(path)}&total=${total}`,

  uploadArrived: (instanceId: string, path: string, total: number) =>
    request<{ path: string; arrived_bytes: number }>(
      api.uploadPath(instanceId, path, total),
      { timeoutMs: 90_000 },
    ),

  uploadDiscard: (instanceId: string, path: string) =>
    request<{ path: string; removed: boolean }>(
      `/instances/${instanceId}/files/upload?path=${encodeURIComponent(path)}`,
      { method: "DELETE" },
    ),

  downloadUrl: (instanceId: string, absolutePath: string) =>
    `${API_BASE}/instances/${instanceId}/files/download?path=${encodeURIComponent(absolutePath)}`,

  // Browser downloads are plain <a>/location navigations that cannot carry
  // the Authorization header, and the long-lived token must stay out of
  // query strings (the backend's access log records the request line). So
  // a download click first mints a single-use ~60s nonce over the authed
  // channel, then navigates to the nonce URL. Against an open backend the
  // nonce is minted but never checked - one code path either way.
  //
  // It asks first whether the file can be had. A refusal of the download
  // itself took the place of the page, and the desktop app has no way back.
  // The frame is for one that is refused after all.
  startDownload: async (url: string) => {
    await request(`${url.slice(API_BASE.length)}&check=true`, {
      timeoutMs: 150_000,
    });
    const { nonce } = await request<{
      nonce: string;
      expires_in_seconds: number;
    }>("/downloads/token", { method: "POST" });
    const frame = document.createElement("iframe");
    frame.hidden = true;
    frame.src = `${url}&nonce=${encodeURIComponent(nonce)}`;
    document.body.append(frame);
  },

  recentFiles: (instanceId: string, hours = 24, limit = 50) =>
    request<{
      files: { root: string; path: string; size_bytes: number; modified: string }[];
      truncated: boolean;
      hours: number;
      // Folders that neither the login user nor root may look into.
      unreadable_folders: number;
    }>(`/instances/${instanceId}/files/recent?hours=${hours}&limit=${limit}`),

  watches: () =>
    request<{ watches: Watch[]; auto_launch_enabled: boolean }>("/watches"),

  createWatch: (body: {
    // Required: see LAMBDA_PROVIDER. Left out, the watch is validated
    // against the account default's catalog, whatever the form listed.
    provider: string;
    instance_type: string;
    region?: string;        // left out: any region
    filesystem?: string;
    auto_launch?: boolean;
  }) =>
    request<{ watch: Watch }>("/watches", {
      method: "POST",
      body: JSON.stringify(body),
    }).then((r) => r.watch),

  cancelWatch: (watchId: string) =>
    request<{ watch: Watch }>(`/watches/${watchId}`, { method: "DELETE" }),

  storageFiles: (filesystem: string, prefix = "") =>
    // only_first: the filesystem holds more than the backend reads.
    request<{ files: StoredFile[]; only_first?: number }>(
      `/storage/files?filesystem=${encodeURIComponent(filesystem)}&prefix=${encodeURIComponent(prefix)}`,
    ),

  // What lies in one folder ("" or a name with a / at its end). With `text`:
  // the files below it that have that in their name, and no folders.
  storageFolder: (filesystem: string, folder = "", text = "") =>
    request<StoredFolder>(
      `/storage/folder?${new URLSearchParams({ filesystem, folder, text })}`,
    ),

  storedText: (filesystem: string, path: string) =>
    request<StoredText>(`/storage/text?${new URLSearchParams({ filesystem, path })}`),

  // `wrong`: why a program will not be able to read what was saved.
  saveStoredText: (file: { filesystem: string; path: string; text: string; mark?: string }) =>
    request<{ key: string; mark: string; size_bytes: number; wrong?: string }>("/storage/text", {
      method: "PUT",
      body: JSON.stringify(file),
    }),

  storageFolderPath: (filesystem: string, folder: string) =>
    `/storage/folder/archive?${new URLSearchParams({ filesystem, folder })}`,

  // `files` is how many a person was told. Nothing is deleted when it has others.
  deleteStorageFolder: (filesystem: string, folder: string, files: number) =>
    request<{ deleted: string; files: number; size_bytes: number }>(
      `/storage/folder?${new URLSearchParams({ filesystem, folder, files: String(files) })}`,
      { method: "DELETE" },
    ),

  // Uploading there is in lib/uploads.ts.
  storageFilePath: (filesystem: string, key: string) =>
    // Piece by piece: encodeURI leaves # and ? alone, which end a path.
    `/storage/files/${key.split("/").map(encodeURIComponent).join("/")}?filesystem=${encodeURIComponent(filesystem)}`,

  deleteFile: (filesystem: string, key: string) =>
    request<{ deleted: string }>(api.storageFilePath(filesystem, key), {
      method: "DELETE",
    }),

  clusters: () =>
    request<{ clusters: Cluster[] }>("/clusters").then((r) => r.clusters),

  cluster: (clusterId: string) =>
    request<Cluster>(`/clusters/${clusterId}`),

  launchCluster: (body: ClusterLaunchRequest) =>
    request<Cluster>("/clusters/launch", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  // Safe by default: force=false runs the rescue-before-destroy hook on every
  // persisted node (normally one; old records may contain more). A blocked
  // rescue comes back as terminated=false with the reason in that node's
  // report `error` — the workspace keeps running and billing.
  // Files in a node's home folder are asked about first, for the whole
  // workspace: a 409 with `home_files`, answered with loseHomeFiles.
  terminateCluster: (clusterId: string, force = false, loseHomeFiles = false, confirmOwner = "") =>
    request<{
      cluster_id: string;
      terminated: boolean;
      // outcome: terminated | already_terminated | not_running | blocked
      // (unsaved files) | refused | create_unconfirmed | error. Only
      // "blocked" is about files, so only it is helped by force.
      reports: {
        instance_id?: string | null;
        node_rank?: number;
        outcome?: string;
        terminated?: boolean;
        error?: string;
      }[];
    }>(
      `/clusters/${clusterId}/terminate?force=${force}&lose_home_files=${loseHomeFiles}` +
        `&confirm_owner=${encodeURIComponent(confirmOwner)}`,
      { method: "POST" },
    ),

  // -- Phase 114-123: Global approvals, Gateway, Model Hub, Harness, Swarm,
  //    Local Runners, Agent Capsules, Shootout Evals, Detached, Worklog ------

  pendingApprovals: () =>
    request<{ approvals: Approval[]; timeout_seconds?: number }>(
      "/approvals/pending",
    ),

  // allowForSession (Phase 126): approve, and stop asking for this exact
  // command in this session. Only for a card the backend marked
  // (`args.session_allow`); it refuses the rest with a 422.
  decideGlobalApproval: (
    id: string,
    approve: boolean,
    allowForSession = false,
  ) =>
    request<{ approval: Approval; command_allow?: HarnessCommandAllow }>(
      `/approvals/${id}`,
      {
        method: "POST",
        body: JSON.stringify(
          allowForSession ? { approve, allow_for_session: true } : { approve },
        ),
      },
    ),

  v1Models: () =>
    request<{ object: string; data: V1ModelEntry[] }>("/v1/models"),

  gatewayMetrics: (limit = 100) =>
    request<GatewayMetrics>(`/gateway/metrics?limit=${limit}`),

  gatewayAliases: () => request<GatewayAliasesConfig>("/gateway/aliases"),

  // Only what is named changes; null takes an alias away.
  changeGatewayAliases: (body: {
    aliases?: Record<string, { targets: string[]; allow_paid?: boolean } | null>;
    include_local_engines?: boolean;
  }) =>
    request<GatewayAliasesConfig>("/gateway/aliases", {
      method: "PATCH",
      body: JSON.stringify(body),
    }),

  autowakeAliases: () =>
    request<{ aliases: AutowakeAlias[]; enabled?: boolean }>(
      "/gateway/autowake-aliases",
    ),

  createAutowakeAlias: (body: Record<string, unknown>) =>
    request<{ alias: AutowakeAlias }>("/gateway/autowake-aliases", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  deleteAutowakeAlias: (name: string) =>
    request<{ deleted: string }>(
      `/gateway/autowake-aliases/${encodeURIComponent(name)}`,
      { method: "DELETE" },
    ),

  clientConfig: (client: ExternalClientName, model?: string) =>
    request<ExternalClientConfig>(
      `/gateway/client-config?client=${encodeURIComponent(client)}` +
        (model ? `&model=${encodeURIComponent(model)}` : ""),
    ),

  planModel: (body: ModelPlanRequest) =>
    request<ModelPlanResponse>("/models/plan", {
      method: "POST",
      body: JSON.stringify(body),
      timeoutMs: 60_000,
    }),

  deployModel: (body: ModelDeployRequest) =>
    request<Record<string, unknown>>("/models/deploy", {
      method: "POST",
      body: JSON.stringify(body),
      timeoutMs: 60_000,
    }),

  instanceEndpoints: (instanceId: string) =>
    request<{
      endpoints: RegisteredEndpoint[];
      // null while there is no connection to the instance.
      servers: ModelServer[] | null;
    }>(`/instances/${instanceId}/endpoints`),

  registerEndpoint: (
    instanceId: string,
    body: { port: number; model_id: string; note?: string },
  ) =>
    request<{ instance_id: string; port: number; model_id: string }>(
      `/instances/${instanceId}/endpoints`,
      { method: "POST", body: JSON.stringify(body) },
    ),

  deleteEndpoint: (instanceId: string, port: number) =>
    request<{ deleted: boolean }>(
      `/instances/${instanceId}/endpoints/${port}`,
      { method: "DELETE" },
    ),

  loadLora: (
    instanceId: string,
    body: { lora_name: string; lora_path: string; port?: number },
  ) =>
    request<Record<string, unknown>>(`/instances/${instanceId}/loras/load`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  unloadLora: (
    instanceId: string,
    body: { lora_name: string; port?: number },
  ) =>
    request<Record<string, unknown>>(`/instances/${instanceId}/loras/unload`, {
      method: "POST",
      body: JSON.stringify(body),
    }),

  localRunners: () => request<LocalRunnersResponse>("/local-runners"),

  startLocalRunner: (body: {
    engine: "mlx" | "llamacpp";
    model: string;
    port?: number;
    ctx_size?: number;
    n_gpu_layers?: number;
    parallel?: number;
    cache_type_k?: string;
    cache_type_v?: string;
    flash_attn?: boolean;
    no_thinking?: boolean;
  }) =>
    request<{ runner: ManagedLocalRunner }>("/local-runners/start", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  stopLocalRunner: (runnerId: string) =>
    request<{ runner: ManagedLocalRunner }>(`/local-runners/${runnerId}/stop`, {
      method: "POST",
    }),

  removeLocalRunner: (runnerId: string) =>
    request<{ removed: string }>(`/local-runners/${runnerId}`, { method: "DELETE" }),

  modelPulls: () =>
    request<{ pulls: ModelPullJob[] }>("/models/pulls").then((r) => r.pulls),

  hubFiles: (repo: string) =>
    request<HubFiles>(`/models/hub-files?repo=${encodeURIComponent(repo)}`),

  pullModelResumable: (body: {
    instance_id?: string;
    filesystem?: string;
    name?: string;
    hf_repo?: string;
    hf_filename?: string;
    expected_sha256?: string;
    background?: boolean;
  }) =>
    request<Record<string, unknown>>("/models/pull", {
      method: "POST",
      body: JSON.stringify(body),
      timeoutMs: body.background ? 30_000 : 4 * 60 * 60_000,
    }),

  cancelModelPull: (pullId: string, discardPartial = false) =>
    request<{ pull: ModelPullJob }>(`/models/pulls/${pullId}/cancel`, {
      method: "POST",
      body: JSON.stringify({ discard_partial: discardPartial }),
    }),

  deleteLocalModel: (name: string) =>
    request<{ deleted: string; freed_bytes: number }>(
      `/models/local/${encodeURIComponent(name)}`,
      { method: "DELETE" },
    ),

  harnessSessions: (limit = 100) =>
    request<{ sessions: HarnessSessionSummary[]; total: number }>(
      `/harness/sessions?limit=${limit}`,
    ),

  harnessSession: (sessionId: string) =>
    request<HarnessSessionView>(`/harness/sessions/${sessionId}`),

  createHarnessSession: (body: HarnessSessionCreateBody) =>
    request<HarnessSessionView>("/harness/sessions", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  sendHarnessMessage: (sessionId: string, content: string) =>
    request<{ session_id: string; inbox_id: number; started: boolean }>(
      `/harness/sessions/${sessionId}/messages`,
      { method: "POST", body: JSON.stringify({ content }) },
    ),

  interruptHarnessSession: (sessionId: string, cancel = false) =>
    request<HarnessSessionView>(`/harness/sessions/${sessionId}/interrupt`, {
      method: "POST",
      body: JSON.stringify({ cancel }),
    }),

  resumeHarnessSession: (
    sessionId: string,
  ) =>
    request<HarnessSessionView>(`/harness/sessions/${sessionId}/resume`, {
      method: "POST",
      body: JSON.stringify({}),
    }),

  // What is left out stays as it is; null takes a limit away.
  setHarnessSessionLimits: (
    sessionId: string,
    limits: { token_budget?: number | null; spend_limit_usd?: number | null },
  ) =>
    request<{ session_id: string }>(`/harness/sessions/${sessionId}/limits`, {
      method: "PUT",
      body: JSON.stringify(limits),
    }),

  setHarnessSessionModel: (sessionId: string, model: string) =>
    request<{ model_ref: string; previous_model_ref: string }>(
      `/harness/sessions/${sessionId}/model`,
      { method: "PUT", body: JSON.stringify({ model }) },
    ),

  forkHarnessSession: (
    sessionId: string,
    body: { from_step: number; title?: string; rollback?: boolean },
  ) =>
    request<{ session: HarnessSessionView; effective_step: number }>(
      `/harness/sessions/${sessionId}/fork`,
      {
        method: "POST",
        body: JSON.stringify(body),
      },
    ).then((r) => r.session),

  rollbackHarnessSession: (sessionId: string, checkpointId: string) =>
    request<RollbackAnswer>(
      `/harness/sessions/${sessionId}/rollback`,
      { method: "POST", body: JSON.stringify({ checkpoint_id: checkpointId }) },
    ),

  revokeHarnessCommandAllow: (sessionId: string, allowId: string) =>
    request<{
      session_id: string;
      revoked: string;
      command_allows: HarnessCommandAllow[];
    }>(
      `/harness/sessions/${encodeURIComponent(sessionId)}/command-allows/${encodeURIComponent(allowId)}`,
      { method: "DELETE" },
    ),

  harnessEventsUrl: (sessionId: string, after = 0) =>
    `${API_BASE}/harness/sessions/${encodeURIComponent(sessionId)}/events?stream=true&after=${after}`,

  harnessLocalFolders: () =>
    request<HarnessLocalFolders>("/harness/local-folders"),

  allowHarnessLocalFolder: (path: string) =>
    request<HarnessLocalFolders & { folder: HarnessLocalFolder }>(
      "/harness/local-folders",
      { method: "POST", body: JSON.stringify({ path }) },
    ),

  removeHarnessLocalFolder: (folderId: string) =>
    request<HarnessLocalFolders & { removed: string }>(
      `/harness/local-folders/${encodeURIComponent(folderId)}`,
      { method: "DELETE" },
    ),

  harnessSandbox: () => request<HarnessSandboxOptions>("/harness/sandbox"),

  harnessMcpServers: (refresh = false) =>
    request<{
      config_path?: string | null;
      config_error?: string | null;
      servers: HarnessMcpServer[];
    }>(`/harness/mcp-servers?refresh=${refresh}`),

  harnessSwarm: (sessionId: string) =>
    request<SwarmTreeResponse>(`/harness/sessions/${sessionId}/swarm`),

  spawnHarnessSubagent: (
    sessionId: string,
    body: {
      role: string;
      goal: string;
      model_ref?: string;
      lora_name?: string;
      workspace_mode?: string;
      max_steps?: number;
    },
  ) =>
    request<Record<string, unknown>>(
      `/harness/sessions/${sessionId}/subagents`,
      { method: "POST", body: JSON.stringify(body) },
    ),

  // A conflict arrives as an ApiError (409) whose body is a SubagentMerge.
  // Both calls copy files, on a GPU instance over SSH: they may take longer
  // than other requests, and the backend finishes them either way.
  integrateSubagentDiff: (subagentId: string) =>
    request<SubagentMerge>(`/harness/subagents/${subagentId}/integrate`, {
      method: "POST",
      body: "{}",
      timeoutMs: 180_000,
    }),

  cancelHarnessSubagent: (subagentId: string, cleanupWorktree = true) =>
    request<{
      subagent_id: string;
      status: string;
      cancelled_sessions: string[];
      copies: SubagentCopy[];
    }>(`/harness/subagents/${subagentId}/cancel`, {
      method: "POST",
      body: JSON.stringify({ cleanup_worktree: cleanupWorktree }),
      timeoutMs: 180_000,
    }),

  getTierPolicy: (sessionId: string) =>
    request<{
      session_id: string;
      fast_model: string;
      policy: HarnessTierPolicy | null;
    }>(`/harness/sessions/${sessionId}/tier-policy`),

  setTierPolicy: (
    sessionId: string,
    body: {
      deep_model?: string | null;
      auto_escalate_after_failures?: number;
      max_escalations?: number;
      require_approval?: boolean;
      escalate_next_turn?: boolean;
      reason?: string;
      clear?: boolean;
    },
  ) =>
    request<{
      session_id: string;
      fast_model: string;
      policy: HarnessTierPolicy | null;
    }>(`/harness/sessions/${sessionId}/tier-policy`, {
      method: "PUT",
      body: JSON.stringify(body),
    }),

  sealAgentCapsule: (
    sessionId: string,
    body?: {
      verification_command?: string;
      verification_passed?: boolean;
    },
  ) =>
    request<{ capsule: AgentCapsuleSummary }>(
      `/harness/sessions/${sessionId}/seal-capsule`,
      { method: "POST", body: JSON.stringify(body ?? {}) },
    ).then((r) => r.capsule),

  agentCapsules: (params?: { session_id?: string; eval_id?: string; limit?: number }) => {
    const q = new URLSearchParams();
    if (params?.session_id) q.set("session_id", params.session_id);
    if (params?.eval_id) q.set("eval_id", params.eval_id);
    if (params?.limit) q.set("limit", String(params.limit));
    const qs = q.toString();
    return request<{ capsules: AgentCapsuleSummary[]; total: number }>(
      `/agent-capsules${qs ? `?${qs}` : ""}`,
    );
  },

  agentCapsule: (capsuleId: string) =>
    request<{ capsule: AgentCapsule }>(`/agent-capsules/${capsuleId}`).then(
      (r) => r.capsule,
    ),

  exportCapsulesDataset: (body: {
    capsule_ids: string[];
    format: "sharegpt_tools" | "openai_messages" | "dpo_pairs";
    only_verified_passing?: boolean;
    include_reasoning?: boolean;
    destination: "local" | "remote";
    dataset_name: string;
    instance_id?: string;
    student_base_model?: string;
  }) =>
    request<DatasetExportResponse>("/agent-capsules/export-dataset", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  harnessEvals: (limit = 50) =>
    request<{ evals: HarnessEval[]; total: number }>(`/harness/evals?limit=${limit}`),

  harnessEval: (evalId: string) =>
    request<HarnessEval>(`/harness/evals/${evalId}`),

  createHarnessEval: (body: {
    name: string;
    workspace_root: string;
    source_capsule_ids?: string[];
    tasks?: { task_id?: string; goal: string; verification_command?: string; base_commit?: string }[];
    candidates: {
      label: string;
      model_ref: string;
      lora_name?: string;
      lora_path?: string;
      system_prompt_override?: string;
    }[];
    max_steps_per_task?: number;
    budget_usd_cap?: number;
  }) =>
    request<HarnessEval>("/harness/evals", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  cancelHarnessEval: (evalId: string) =>
    request<HarnessEval>(`/harness/evals/${evalId}/cancel`, { method: "POST" }),

  detachedCommands: (instanceId: string) =>
    request<{ detached: DetachedCommandRow[] }>(
      `/instances/${instanceId}/detached`,
    ).then((r) => r.detached),

  detachedCommandStatus: (instanceId: string, handle: string) =>
    request<DetachedCommandStatus>(
      `/instances/${instanceId}/detached/${encodeURIComponent(handle)}`,
    ),

  worklog: (limit = 40) =>
    request<{ entries: string[]; total: number; path: string }>(`/worklog?limit=${limit}`),

  clusterMesh: (clusterId: string) =>
    request<ClusterMeshStatus>(`/clusters/${clusterId}/mesh`),

  serveOnCluster: (
    clusterId: string,
    body: {
      model_id: string;
      purpose: string;
      engine_preference?: "auto" | "vllm" | "sglang";
      target_context?: number;
    },
  ) =>
    request<Record<string, unknown>>(`/clusters/${clusterId}/serve`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

export type ClusterNode = {
  cluster_id: string;
  // The stable key: a launch id, present from the moment the node is queued.
  instance_id: string;
  // The REAL cloud instance id, resolved once the node boots (null until
  // then). Everything that dials the node — telemetry stream, SSH, the dock
  // terminal — needs THIS, never instance_id. Optional so the UI can code
  // defensively while the backend enrichment rolls out.
  lambda_instance_id?: string | null;
  role: "head" | "worker";
  node_index: number;
  ip?: string | null;
  status: string;
};

export type Cluster = {
  id: string;
  name: string;
  gpu_type: string;
  region: string;
  filesystem: string;
  node_count: number;
  // null until the head has them.
  head_instance_id?: string | null;
  head_ip?: string | null;
  status: string;
  // Why the cluster has this status (one reason per node that is not
  // well), or null when there is nothing to add. Written by the backend's
  // cluster sweep.
  status_detail?: string | null;
  created_at: string;
  terminated_at?: string | null;
  // What its machines cost now. 0: none is billing. null: one that may be
  // running has no price on record. Not in the answer to a launch.
  burn_usd_per_hour?: number | null;
  nodes?: ClusterNode[];
  // Launch response only; see Launch.cross_provider_warning.
  cross_provider_warning?: string;
};

export type ClusterLaunchRequest = {
  instance_type: string;
  region: string;
  filesystem: string;
  node_count: number;
  mesh_mode?: string;
  connection_mode?: string;
  ssh_key_name?: string;
  name?: string;
  provider: string;
};


// Phase 100: research-key vault metadata. The value itself never reaches
// the dashboard; `length` is null (not 0) when the value is absent.
export type ResearchKey = {
  name: string;
  present: boolean;
  length: number | null;
  note: string;
  created_by: string | null;
  created_at: string | null;
  updated_at: string | null;
  last_used_at: string | null;
  last_used_by: string | null;
};

// -- Phase 114-123 typed contracts -------------------------------------------

export type V1ModelEntry = {
  id: string;
  object: string;
  owned_by: string;
  parent?: string;
  created?: number;
};

export type GatewaySummaryRow = {
  protocol: string;
  resolved_model: string | null;
  requests: number;
  failed: number;
  prompt_tokens: number | null;
  cached_tokens: number | null;
  completion_tokens: number | null;
  avg_ttft_ms: number | null;
  ttft_measured: number;
  avg_tokens_per_sec: number | null;
  speed_measured: number;
  tool_calls: number | null;
  tool_repairs: number | null;
};

export type GatewayReplicaSnapshot = {
  load: {
    running?: number | null;
    waiting?: number | null;
    kv_usage?: number | null; // the part of the KV cache in use, 0 to 1
  } | null;
  age_seconds?: number | null;
};

export type GatewayMetrics = {
  requests: Record<string, unknown>[];
  summary: GatewaySummaryRow[];
  replicas: Record<string, GatewayReplicaSnapshot>;
};

export type GatewayAliasesConfig = {
  aliases: Record<string, { targets: string[]; allow_paid: boolean }>;
  include_local_engines: boolean;
  invalid?: Record<string, string>;
  answering?: string[]; // those with a target that can be used right now
};

export type AutowakeAlias = {
  name: string;
  model_id: string;
  provider: string;
  instance_type: string;
  region: string;
  filesystem: string;
  max_active_seconds: number;
  idle_timeout_seconds: number;
  max_lifetime_seconds: number | null;
  require_approval: boolean;
  options: Record<string, unknown>;
  state: string;
  // Two wakes in a row paid for a machine on which the model did not work.
  // Requests wake it no more until a person saves it again.
  gave_up: boolean;
  last_refusal?: { reason: string; code: string | null; at: string | null };
};

export type ExternalClientName =
  | "claude-code"
  | "codex"
  | "opencode"
  | "aider"
  | "cursor"
  | "curl";

export type ExternalClientConfig = {
  client: ExternalClientName;
  protocol: string;
  base_url: string;
  openai_base_url: string;
  anthropic_base_url: string;
  model: string;
  model_resolved: boolean;
  auth_mode: "proxy_key" | "api_token" | "open";
  env: Record<string, string>;
  command: string;
  config_path_hint: string | null;
  config_snippet: string | null;
  extra_commands: Record<string, string>;
  notes: string[];
  supported_clients: ExternalClientName[];
};

export type ModelPlanRequest = {
  model_id: string;
  workload?: "agent" | "chat" | "swarm";
  target_context?: number;
  engine_preference?: "auto" | "vllm" | "sglang" | "llamacpp";
  provider?: string;
  persistent?: boolean;
  enable_lora?: boolean;
  allow_remote_code?: boolean;
  // The one that a model in /data/models is on.
  filesystem?: string;
};

export type ModelPlanCandidate = {
  source?: string;
  kind?: string;
  provider?: string;
  instance_type?: string;
  instance_id?: string | null;
  description?: string;
  region?: string;
  regions_with_capacity?: string[];
  regions_offered?: string[];
  capacity?: string;
  gpus?: number | null;
  vram_per_gpu_gb?: number | null;
  price_usd_per_hour?: number | null;
  price_basis_region?: string;
  disk_gb?: number | null;
  fits?: boolean;
  verdict?: string;
  blocked?: string;
  storage?: string | null;
  memory?: Record<string, unknown> | null;
  notes?: string[];
};

export type ModelPlanResponse = {
  model_id?: string;
  engine?: string;
  template?: string;
  parameters?: Record<string, unknown>;
  hardware?: ModelPlanCandidate | null;
  memory?: Record<string, unknown> | null;
  verdict?: string | null; // null: there is no machine to judge
  deployable?: boolean;
  // How much memory the model needs nobody can tell, so a person names the machine.
  choose_machine?: boolean;
  // `filesystem`: where a model of one's own was found.
  model?: { filesystem?: string | null };
  // Whether the server needs the Python from the model's repo. null: the repo
  // brings some, and Manifold does not know.
  requires_remote_code?: boolean | null;
  // Why policy.yaml does not permit that. null: it does, or nobody asks.
  remote_code_refused?: string | null;
  hourly_cost_usd?: number | null;
  target_context?: number | null;
  prefix_caching?: string;
  warnings?: string[];
  candidates?: ModelPlanCandidate[];
  unavailable_providers?: Record<string, string>; // cloud -> why it could not be read
};

export type ModelDeployRequest = {
  model_id?: string;
  plan?: Record<string, unknown>;
  purpose: string;
  workload?: "agent" | "chat" | "swarm";
  target_context?: number;
  engine_preference?: "auto" | "vllm" | "sglang" | "llamacpp";
  enable_lora?: boolean;
  allow_remote_code?: boolean;
  target_instance_id?: string;
  auto_launch?: boolean;
  provider?: string;
  instance_type?: string;
  region?: string;
  filesystem?: string;
};

export type RegisteredEndpoint = {
  instance_id: string;
  port: number;
  model_id: string;
  note?: string;
  created_at?: string;
};

export type ModelServer = {
  port: number;
  model: string;
  ready: boolean;
  // Names of the loaded adapters. null: the server did not say.
  loras: string[] | null;
  // Whether it takes adapters while it runs. null: Manifold cannot tell.
  takes_loras: boolean | null;
};

export type ManagedLocalRunner = {
  id: string;
  engine: "mlx" | "llamacpp";
  model: string;
  served_model: string;
  endpoint_name: string;
  host: string;
  port: number;
  base_url: string;
  brain_ref: string;
  context_length: number | null;
  no_thinking: boolean; // told to answer without thinking first
  // What its program brings from Hugging Face. Both the same: all of it is here.
  // null: a file of our own library, or nobody can tell.
  download: { bytes_done: number; total_bytes: number } | null;
  status: "running" | "stopped" | "failed";
  pid: number | null;
  exit_code: number | null;
  reason: string | null; // why it failed, in its own words
  started_at: string;
  stopped_at: string | null;
  log_tail: string[];
};

export type LocalRunnersResponse = {
  engines: Record<
    string,
    { available: boolean; apple_silicon?: boolean; command: string[] | null; note?: string }
  >;
  runners: ManagedLocalRunner[];
};

// The .gguf files of a HuggingFace repository.
export type HubFiles = {
  repo: string;
  asked: string | null; // the file that the pasted link leads to
  reachable: boolean; // false: `files` says nothing, `error` says why
  error: string | null;
  files: {
    quant: string;
    file: string | null; // null: the model is in several parts
    parts: number;
    size_gb: number | null;
    in_library: boolean;
  }[];
  cannot_run: string | null; // why llama.cpp cannot load any of them
  memory_gb: number | null; // of this computer
};

// Where a model that a job wrote is taken from: a machine, or its filesystem.
export type PullFrom = { instance_id: string } | { filesystem: string };

export type ModelPullJob = {
  pull_id: string;
  name: string;
  // Null: of an older Manifold, which did not write it down.
  source: "sftp" | "huggingface" | "storage" | null;
  // "unfinished": Manifold was closed while it ran.
  status: "running" | "succeeded" | "failed" | "cancelled" | "unfinished";
  bytes_done: number;
  total_bytes: number | null;
  resumed_from_bytes: number;
  speed_mbps: number | null;
  sha256: string | null;
  path: string | null;
  // The new name of another model that had this one until now.
  earlier_kept_as: string | null;
  suggested_ollama_name: string;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
  // What has arrived of one that does not run, while it is still there. The
  // same pull goes on from it: from the Hub, that machine or that filesystem.
  kept_bytes: number | null;
  hf_repo: string | null;
  hf_filename: string | null;
  instance_id: string | null;
  filesystem: string | null;
};

export type HarnessTierPolicy = {
  session_id: string;
  fast_model: string;
  deep_model: string;
  auto_escalate_after_failures: number;
  max_escalations: number;
  require_approval: boolean;
  escalations_used: number;
  consecutive_failures: number;
  next_turn_escalated: boolean;
  pending_reason: string | null;
  updated_at: string;
};

export type HarnessTurn = {
  id?: number;
  step_index: number;
  role: "user" | "assistant" | "tool" | "compaction";
  content: string | null;
  reasoning_content?: string | null;
  tool_calls?: { id: string; name: string; arguments: string }[] | null;
  tool_call_id?: string | null;
  tool_name?: string | null;
  usage?: Record<string, unknown> | null;
  cached_tokens?: number | null;
  latency_ms?: number | null;
  meta?: Record<string, unknown> | null;
  created_at?: string;
};

export type HarnessCheckpoint = {
  id: string;
  step_index: number;
  kind: string;
  files_changed?: { status: string; path: string }[];
  created_at?: string;
};

export type RollbackAnswer = {
  checkpoint_id: string;
  // false: no file was changed, for certain.
  performed: boolean;
  ok: boolean;
  incomplete: boolean;
  restored_files?: string[] | null;
  removed_files?: string[] | null;
  uncertain_files?: string[] | null;
  kept_ignored?: string[] | null;
  skipped_nested?: string[] | null;
  errors?: { path: string | null; error: string }[] | null;
  // The state before it, saved first: going back there takes it back.
  safety_checkpoint_id: string | null;
};

export type HarnessSessionSummary = {
  id: string;
  title: string;
  created_by: string | null;
  parent_session_id?: string | null;
  forked_from_step?: number | null;
  workspace_kind: "local" | "remote_gpu" | "none";
  workspace_root: string | null;
  instance_id: string | null;
  model_ref: string;
  status: string;
  status_reason?: string | null;
  created_at: string;
  updated_at: string;
};

// A command a person allowed for the rest of one session (Phase 126). It is
// compared exactly: this text, this folder, this sandbox.
export type HarnessCommandAllow = {
  id: string;
  session_id: string;
  command: string;
  cwd: string;
  sandbox: string;
  approval_id: string;
  granted_by: string;
  granted_at: string;
};

// A folder on the backend's machine local sessions may work in (Phase 127).
export type HarnessLocalFolder = {
  // null for one listed in config.yaml: it is removed there, not here.
  id: string | null;
  path: string;
  source: "config" | "added";
  added_by: string | null;
  added_at: string | null;
  // Why this entry does not count now. null = nothing is wrong with it.
  problem: string | null;
};

export type HarnessLocalFolders = {
  folders: HarnessLocalFolder[];
  // Why no local session can start whatever is listed. null = one can.
  off_reason: string | null;
  // This browser is on the backend's own machine, which adding needs.
  can_add: boolean;
};

// Where the commands of a new local session can run (Phase 129).
export type HarnessSandboxOptions = {
  // What a session gets when nothing is picked. null = none can start.
  default: "docker" | "host" | null;
  options: {
    id: "docker" | "host";
    available: boolean;
    // Why it cannot be picked now. null = it can.
    reason: string | null;
  }[];
  // The Docker image used when none is named.
  image: string;
};

export type HarnessSessionView = HarnessSessionSummary & {
  sandbox: string;
  // The image a docker session's commands run in, null for any other.
  // Absent from a backend older than Phase 129.
  sandbox_image?: string | null;
  mcp_servers?: string[];
  tool_mode: string;
  tool_names: string[];
  turns: HarnessTurn[];
  checkpoints: HarnessCheckpoint[];
  pending_approvals: Approval[];
  // Commands that run without asking in this session now. Absent from a
  // backend older than Phase 126.
  command_allows?: HarnessCommandAllow[];
  // The newest stop that needed explaining. Read it through describeStop
  // (lib/sessionStatus.ts): a later run does not clear it.
  last_error?: string | null;
  // What the latest run did, read from its tool results. null: no folder to
  // work in, or nothing was asked yet.
  did?: {
    files_written: string[];
    failed_edits: string[];
    commands_run: number;
    check: { command: string | null; passed: boolean | null } | null;
    text: string; // all of it in words
  } | null;
  running: boolean;
  spend_usd?: number | null;
  spend_usd_upper?: number | null;
  token_budget?: number | null;
  spend_limit_usd?: number | null;
  // The one token total the backend keeps: prompt plus completion of every
  // model call. It does not keep input and output apart.
  tokens_used?: number | null;
  // Truthy once any call's count was estimated (the server reported no usage).
  tokens_estimated?: boolean | number | null;
  // tokens_used plus those of every helper below this session: what its
  // token_budget covers. Absent from a backend older than Phase 134.
  tokens_used_with_helpers?: number | null;
  context?: {
    tokens: number | null;
    exact: boolean;
    window: number | null;
    window_source: string | null;
    effective_window: number | null;
    percent: number | null;
  };
  cache?: {
    last_cached_tokens: number | null;
    last_prompt_tokens: number | null;
  };
  tier_policy?: HarnessTierPolicy | null;
};

export type HarnessSessionCreateBody = {
  title?: string;
  model: string;
  workspace_kind?: "local" | "remote_gpu" | "none";
  workspace_root?: string;
  instance_id?: string;
  sandbox?: "docker" | "host";
  sandbox_image?: string;
  mcp_servers?: string[];
  message?: string;
  gated_classes?: string[];
  token_budget?: number;
  spend_limit_usd?: number;
  swarm?: boolean;
  model_tier_policy?: {
    deep_model: string;
    auto_escalate_after_failures?: number;
    max_escalations?: number;
    require_approval?: boolean;
  };
};

export type HarnessMcpServer = {
  name: string;
  transport: string;
  enabled?: boolean;
  valid?: boolean;
  operators?: boolean;
  auto_approve?: string[];
  connected?: boolean | null;
  connect_error?: string | null;
  tools?: { name: string }[] | null;
  // About how many tokens they add to every request; null: not listed yet.
  tools_tokens?: number | null;
  error?: string | null;
};

export type SwarmNode = {
  session_id: string;
  parent_session_id?: string | null;
  role: string;
  title?: string;
  model_ref: string;
  lora_name?: string | null;
  status: string;
  status_reason?: string | null;
  last_error?: string | null;
  workspace_mode?: string;
  // none | active | integrated | conflict | cleaned: what became of the
  // helper's private copy at the last merge.
  worktree_state?: string;
  diff_stat?: string | null;
  // How many files a merge would bring over now. Null: the helper has no
  // copy, or it could not be read, and then diff_error says why.
  unmerged_files?: number | null;
  diff_error?: string | null;
  // The commit that keeps work which was never merged, once the copy is gone.
  saved_commit?: string | null;
  tokens_used?: number | null;
  observed_tok_per_sec?: number | null;
  // What the helper's own launches cost. Null: it launched nothing, or the
  // price is not known.
  estimated_cost_usd?: number | null;
  children?: SwarmNode[];
};

export type SwarmTreeResponse = {
  root_session_id: string;
  queried_session_id?: string;
  active_subagents?: number;
  total_subagents?: number;
  max_concurrent_subagents?: number;
  // The coordinator and every helper together, which its budget covers.
  tokens_used_total?: number | null;
  tokens_estimated?: boolean;
  token_budget?: number | null;
  tree: SwarmNode;
};

export type SubagentMerge = {
  subagent_id: string;
  applied: boolean;
  // done | nothing | conflict | unchanged | partial | unknown
  outcome: string;
  files_changed_count: number;
  checkpoint_id: string | null;
  conflicts: string[];
  conflict_diff: string | null;
  // What happened, in sentences, one per line.
  detail: string;
};

export type SubagentCopy = {
  subagent_id: string;
  copy: "deleted" | "kept";
  saved_commit: string | null;
  // Why it was kept.
  reason: string | null;
};

// A capsule as the list has it: without its two big parts, whose sizes are
// given instead. One capsule read by its id (AgentCapsule) has them.
export type AgentCapsuleSummary = {
  id: string;
  schema_version: number;
  created_at: string;
  created_by: string | null;
  session_id: string;
  parent_capsule_id: string | null;
  eval_id: string | null;
  candidate_label: string | null;
  workspace_kind: string;
  workspace_git_commit: string | null;
  goal_prompt: string;
  model_ref: string;
  resolved_model: string | null;
  hf_commit_sha: string | null;
  serving_recipe: Record<string, unknown>;
  verification_command: string | null;
  verification_passed: boolean | null;
  metrics: {
    turns?: number | null;
    prompt_tokens?: number | null;
    cached_tokens?: number | null;
    completion_tokens?: number | null;
    cache_hit_ratio?: number | null;
    avg_ttft_ms?: number | null;
    avg_tok_per_sec?: number | null;
    tool_calls_total?: number | null;
    tool_calls_failed?: number | null;
    tool_call_error_rate?: number | null;
    wall_seconds?: number | null;
    estimated_cost_usd?: number | null;
    // Why a check that ran gives no verdict (files changed after it, ...).
    verification_note?: string | null;
    // True: the check already passed before the model did anything.
    baseline_passed?: boolean | null;
  };
  capsule_sha256: string;
  integrity_ok: boolean;
  integrity_error?: string;
  trajectory_turns: number;
  final_git_patch_chars: number | null;
};

export type AgentCapsule = Omit<
  AgentCapsuleSummary,
  "trajectory_turns" | "final_git_patch_chars"
> & {
  // What a tool printed may be cut: then `original_chars` says how long it was.
  trajectory: (HarnessTurn & { truncated?: boolean; original_chars?: number })[];
  final_git_patch: string | null;
};

export type EvalScorecardRow = {
  label: string;
  model_ref: string;
  lora_name: string | null;
  total_tasks: number;
  completed_tasks: number;
  verified_count: number;
  failed_count: number;
  unverified_count: number;
  // Runs whose check passed, but had passed before any work too. They are
  // in neither verified_count nor pass_rate.
  already_passing_count?: number;
  pass_rate: number | null;
  tool_validity_rate: number | null;
  median_turns: number | null;
  avg_ttft_ms: number | null;
  avg_tok_per_sec: number | null;
  cache_hit_ratio: number | null;
  total_cost_usd: number | null;
  cost_per_solved_task: number | null;
};

export type EvalRunRow = {
  id: string;
  eval_id: string;
  task_index: number;
  task_id: string;
  candidate_label: string;
  model_ref: string;
  lora_name: string | null;
  session_id: string | null;
  capsule_id: string | null;
  status: string;
  verification_passed: boolean | null;
  turns: number | null;
  wall_seconds: number | null;
  estimated_cost_usd: number | null;
  error: string | null;
  // The check's own output, its end when it was long.
  check_output?: string | null;
  // Whether the task's check passed before any model worked on it.
  baseline_passed?: boolean | null;
};

export type HarnessEval = {
  id: string;
  name: string;
  created_at: string;
  created_by: string | null;
  status: string;
  running?: boolean;
  workspace_root: string;
  max_steps_per_task: number;
  budget_usd_cap: number | null;
  tasks: { task_id: string; goal: string; verification_command?: string | null }[];
  candidates: { label: string; model_ref: string; lora_name?: string | null }[];
  runs: EvalRunRow[];
  scorecard: EvalScorecardRow[];
  // The commit every run started from: the folder as it was at the start,
  // unsaved work included.
  base_commit?: string | null;
  // Files that start does not hold, each with the reason.
  not_copied?: { path: string; reason: string }[];
  // Each task's check, run once before any model worked. passed is null when
  // it gave no verdict.
  baselines?: { task_index: number; passed: boolean | null; output: string | null }[];
  error?: string | null;
  finished_at?: string | null;
};

export type DatasetExportResponse = {
  destination: "local" | "remote";
  path: string;
  bytes: number;
  // What a file that had the name already is called now.
  earlier?: string;
  format: string;
  redactions: number;
  stats: {
    input_capsules: number;
    exported_rows: number;
    skipped_capsules: number;
    left_out: { why: string; runs: number }[];
    redactions: number;
  };
  recipe: {
    auto_enqueued: boolean;
    note: string;
    student_base_model: string;
    stages: {
      stage: number;
      template: string;
      suggested_config_path?: string;
      axolotl_config_yaml?: string;
      parameters: Record<string, unknown>;
      note?: string;
    }[];
  };
};

export type DetachedCommandRow = {
  handle: string;
  instance_id: string;
  // Absent: a launch's script, which a viewer does not get to read.
  command?: string;
  // What the end of its log said, when it failed and somebody could read it.
  reason?: string | null;
  note?: string;
  created_by?: string;
  started_at: string;
  exited_at?: string | null;
  exit_code?: number | null;
};

export type DetachedCommandStatus = {
  handle: string;
  instance_id: string;
  state: "running" | "exited" | "vanished" | "unreachable" | "unknown";
  exit_code: number | null;
  started_at: string;
  command?: string;
  reason?: string;
  note?: string;
  created_by?: string;
  log_tail: string | null;
};

export type ClusterMeshStatus = {
  cluster_id: string;
  status?: string | null;
  node_count?: number | null;
  mesh_mode?: string | null;
  mesh_interface?: string | null;
  mesh_cidr?: string | null;
  mesh_port?: number | null;
  mesh_state?: string | null;
  mesh_error?: string | null;
  detail?: string | null;
  firewall_ok?: boolean | null;
  listeners_read?: boolean | null;
  nodes?: {
    node_rank?: number;
    role?: string;
    instance_id?: string | null;
    public_ip?: string | null;
    mesh_ip?: string | null;
    status?: string | null;
    mesh_state?: string | null;
    mesh_error?: string | null;
    firewall?: { state?: string; detail?: string } | null;
  }[];
};
