"use client";

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import {
  api,
  ApiError,
  LAMBDA_PROVIDER,
  launchRegions,
  machinesByPrice,
  type Filesystem,
  type InstanceTypeInfo,
  type Region,
  type Watch,
} from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";
import { WithLinks } from "@/components/WithLinks";
import { Badge, StatusBadge } from "@/components/Badge";
import { LambdaOnlyNote, NeedsCloud } from "@/components/LambdaOnlyNote";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { cloudName, formatDate } from "@/lib/format";
import { useLambda } from "@/lib/useClouds";
import { useWhere } from "@/lib/gpuWords";
import { usePointedAt, type Pointed } from "@/lib/useIntoView";

const NOTHING: [Record<string, InstanceTypeInfo>, Filesystem[], Region[]] = [{}, [], []];

// Capacity watches: "tell me when 1x H100 shows up in us-east-3."
// The backend polls the catalog; a watch flips to `available` (and, if
// enabled in config.yaml AND requested on the watch, auto-launches through
// the same guarded pipeline as every other launch).
// The form opens when somebody asks for it: here, or where a GPU was not free.
// `want` is that GPU and its region, when they are known.
export type Wanted = { type: string; region: string };

function Row({ id, pointed, children }: { id: string; pointed?: Pointed; children: ReactNode }) {
  const { ref, ring } = usePointedAt<HTMLLIElement>(id, pointed);
  return (
    <li
      ref={ref}
      className={`flex flex-wrap items-center justify-between gap-x-3 rounded py-2 ${ring}`}
    >
      {children}
    </li>
  );
}

export function WatchPanel({
  want,
  pointed,
  onLaunch,
}: {
  want?: Wanted | null;
  // The watch that a notification is about.
  pointed?: Pointed;
  // Somebody wants the GPU that a watch found.
  onLaunch: (found: Watch) => void;
}) {
  const where = useWhere();
  const [open, setOpen] = useState(!!want);
  const [pickedType, setPickedType] = useState(want?.type ?? "");
  // "" is "any region", null is not chosen yet.
  const [pickedRegion, setPickedRegion] = useState<string | null>(
    want?.region || null,
  );
  const panel = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (want) panel.current?.scrollIntoView({ block: "center" });
  }, [want]);
  const [autoLaunch, setAutoLaunch] = useState(false);
  const [pickedStorage, setPickedStorage] = useState("");
  const [error, setError] = useState("");

  const {
    data,
    refresh,
    error: listError,
    stale,
    lastSuccess,
  } = usePolling(() => api.watches(), 5000);
  // Two clicks made two watches, and with auto-launch two machines.
  const [busy, setBusy] = useState(false);
  const watches = (data?.watches ?? []).filter(
    (w) => w.status !== "cancelled",
  );

  // This form creates Lambda watches: the auto-launch step attaches a
  // Lambda filesystem. The types and regions are asked for BY NAME and
  // create() names the same cloud, because left to defaults the two
  // disagree (catalog routes: Lambda; POST /watches: the account default)
  // and a GCP-default account had every option here refused.
  const lambda = useLambda();
  const asks = !!lambda && (open || watches.length > 0);
  const { data: offer, error: offerError } = usePolling(
    async () =>
      asks
        ? await Promise.all([
            api.instanceTypes(LAMBDA_PROVIDER),
            api.filesystems(),
            api.regions(LAMBDA_PROVIDER),
          ])
        : null,
    ONCE,
    String(asks),
  );
  const [types, filesystems, regions] = offer ?? NOTHING;
  const machines = useMemo(() => machinesByPrice(types), [types]);
  // One watches for what cannot be had now.
  const instanceType =
    pickedType ||
    (machines.find(([, t]) => launchRegions(t).length === 0) ?? machines[0])?.[0] ||
    "";
  // Where your files are, until something else is picked. Without files it
  // does not matter where.
  const region = pickedRegion ?? filesystems[0]?.region ?? "";
  // A filesystem can only be attached in its own region.
  const storageHere = filesystems.filter((f) => f.region === region);
  const filesystem =
    storageHere.find((f) => f.name === pickedStorage)?.name ??
    storageHere[0]?.name ??
    "";

  // A watch is usually for a region where the type has NO capacity right
  // now, so the picker offers EVERY known region (the old list only showed
  // regions with current capacity, which hid most of the map). Each option
  // says whether the chosen GPU has capacity there at this moment; Lambda
  // publishes no per-type region roster beyond that, so a watch in a region
  // that never carries the type will simply never fire.
  const hasCapacityNow = useMemo(
    () => new Set(types[instanceType]?.regions_with_capacity ?? []),
    [types, instanceType],
  );

  async function create(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      await api.createWatch({
        // The cloud every option on this form was read from.
        provider: LAMBDA_PROVIDER,
        instance_type: instanceType,
        region: region || undefined,
        filesystem: autoLaunch ? filesystem : undefined,
        auto_launch: autoLaunch,
      });
      await refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function cancel(id: string) {
    setError("");
    try {
      await api.cancelWatch(id);
      refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  const field =
    "rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm";

  return (
    <div ref={panel} className="rounded-lg border border-zinc-200 bg-white p-4">
      <div className="flex items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-medium text-zinc-900">Capacity watches</h3>
          <p className="mt-0.5 text-xs text-zinc-500">
            Be told when a GPU that is not free now becomes free, or have it
            launched at once.
          </p>
        </div>
        {lambda !== false && !open && (
          <button
            type="button"
            onClick={() => setOpen(true)}
            className="shrink-0 rounded border border-zinc-300 px-3 py-1.5 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
          >
            Watch for a GPU
          </button>
        )}
      </div>
      {lambda === false && (
        <NeedsCloud what="Capacity watches work with" className="mt-2" />
      )}
      <form
        onSubmit={create}
        hidden={lambda === false || !open}
        className="mt-4 flex flex-wrap items-end gap-3"
      >
        <label className="block text-xs font-medium text-zinc-600">
          GPU to watch for
          <select
            className={`${field} mt-1 block`}
            value={instanceType}
            onChange={(e) => setPickedType(e.target.value)}
          >
            {machines.map(([name, t]) => (
              <option key={name} value={name}>
                {t.description} (${t.price_usd_per_hour}/hr)
              </option>
            ))}
          </select>
        </label>
        <label className="block text-xs font-medium text-zinc-600">
          Region
          <select
            className={`${field} mt-1 block`}
            value={region}
            onChange={(e) => setPickedRegion(e.target.value)}
          >
            <option value="">
              Any region{hasCapacityNow.size > 0 ? " · has capacity now" : ""}
            </option>
            {regions.map((r) => (
              <option key={r.code} value={r.code}>
                {r.name} ({r.code})
                {hasCapacityNow.has(r.code)
                  ? " · has capacity now"
                  : ""}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-1.5 pb-2 text-xs font-medium text-zinc-600">
          <input
            type="checkbox"
            checked={autoLaunch}
            onChange={(e) => setAutoLaunch(e.target.checked)}
          />
          Launch it at once
        </label>
        {autoLaunch && (
          <label className="block text-xs font-medium text-zinc-600">
            Filesystem
            <select
              className={`${field} mt-1 block`}
              value={filesystem}
              onChange={(e) => setPickedStorage(e.target.value)}
            >
              {storageHere.length === 0 && (
                <option value="">
                  {region ? "None in this region" : "Choose a region first"}
                </option>
              )}
              {storageHere.map((f) => (
                <option key={f.name} value={f.name}>
                  {f.name}
                </option>
              ))}
            </select>
          </label>
        )}
        <button
          type="submit"
          disabled={busy || !offer || (autoLaunch && !filesystem)}
          className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          Watch
        </button>
      </form>
      {lambda !== false && open && <LambdaOnlyNote className="mt-2" />}
      {offer && autoLaunch && !filesystem && (
        <p className="mt-2 text-xs text-amber-700">
          A machine launched this way gets a filesystem, and{" "}
          {region
            ? `you have none in ${where(region)}. Pick another region, or create one there on the Storage page.`
            : "a filesystem belongs to one region. Choose the region to watch."}
        </p>
      )}
      {autoLaunch && data && !data.auto_launch_enabled && (
        <p className="mt-2 text-xs text-amber-700">
          Launching at once is switched off in config.yaml
          (watches.auto_launch_enabled), so this watch will only tell you.
        </p>
      )}
      {(error || (!offer && offerError)) && (
        <p className="mt-2 text-xs text-red-700">{error || offerError}</p>
      )}

      <PollErrorBanner
        error={listError}
        stale={stale}
        lastSuccess={lastSuccess}
        what="capacity watches"
      />
      {watches.length > 0 && (
        <ul className="mt-4 divide-y divide-zinc-100">
          {watches.map((w) => (
            <Row key={w.id} id={w.id} pointed={pointed}>
              <div className="flex items-center gap-2 text-sm">
                <StatusBadge status={w.launched_since ? "launched" : w.status} />
                <span>
                  {types[w.instance_type]?.description ?? w.instance_type} in{" "}
                  {w.region ? where(w.region) : "any region"}
                </span>
                {/* The list shows every watch, including one an agent
                    created on another cloud. The form above is Lambda's,
                    so a watch that is not says whose it is. */}
                {w.provider && w.provider !== LAMBDA_PROVIDER && (
                  <Badge label={cloudName(w.provider)} tone="zinc" />
                )}
                {w.auto_launch === 1 && (
                  <Badge label="launches at once" tone="zinc" />
                )}
              </div>
              <div className="flex items-center gap-3 text-xs text-zinc-500">
                {w.status === "available" && w.triggered_at && !w.launched_since && (
                  <span className="font-medium text-emerald-700">
                    free on {formatDate(w.triggered_at)}
                    {!w.region && w.free_in && ` in ${w.free_in.map(where).join(", ")}`}
                  </span>
                )}
                {w.status === "available" && !w.launched_since && (
                  <button
                    onClick={() => onLaunch(w)}
                    className="rounded bg-zinc-900 px-2 py-0.5 font-medium text-white hover:bg-zinc-700"
                  >
                    Launch it
                  </button>
                )}
                {w.status !== "launching" && (
                  <button
                    onClick={() => cancel(w.id)}
                    className="rounded border border-zinc-300 px-2 py-0.5 hover:bg-zinc-50"
                  >
                    {w.status === "watching" ? "Cancel" : "Remove"}
                  </button>
                )}
              </div>
              {w.detail && (
                <p className="w-full break-words text-xs text-amber-700">
                  {w.status === "watching" ? "Still watching" : "Not launched"}:{" "}
                  <WithLinks text={w.detail} />
                </p>
              )}
            </Row>
          ))}
        </ul>
      )}
    </div>
  );
}
