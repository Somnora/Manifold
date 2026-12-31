"use client";

import { useEffect, useMemo } from "react";
import Link from "next/link";
import {
  api,
  cheapestGpu,
  LAMBDA_PROVIDER,
  launchRegions,
  machineName,
  machinesByPrice,
  priceIn,
  type InstanceTypeInfo,
  type Region,
} from "@/lib/api";
import { cloudName, formatMoney } from "@/lib/format";
import { regionOfZone } from "@/lib/volumes";
import { ONCE, usePolling } from "@/lib/usePolling";

// The clouds that have storage which outlives the machine. A job's files have
// to be somewhere when its machine is gone.
const CLOUDS = [LAMBDA_PROVIDER, "gcp"];

// A Lambda filesystem or a Google data volume. A job waits for a volume that
// another machine has, so that one can be chosen; one that Manifold did not
// make is never mounted.
type Storage = { name: string; region: string; label: string; usable: boolean };

const NO_TYPES: Record<string, InstanceTypeInfo> = {};
const NOTHING: [Region[], Storage[]] = [[], []];

async function storageOf(cloud: string): Promise<Storage[]> {
  if (cloud === LAMBDA_PROVIDER)
    return (await api.filesystems()).map((f) => ({
      name: f.name,
      region: f.region,
      label: f.name,
      usable: true,
    }));
  return (await api.volumes()).volumes.map((v) => ({
    name: v.name,
    region: v.zone,
    label:
      `${v.name} · ${v.size_gb} GiB` +
      (!v.known_to_manifold
        ? " · Manifold has no record of it"
        : v.used_by.length > 0
          ? ` · in use by ${v.used_by[0]}, the job waits for it`
          : ""),
    usable: v.known_to_manifold,
  }));
}

export type AutoManageState = {
  enabled: boolean;
  // The cloud that the other three belong to, "" until it is known. The Jobs
  // page names it when it queues the job, sizes the model and prices the run:
  // left out, some routes answer for Lambda and others for the default cloud.
  provider: string;
  gpu_type: string;
  region: string;
  filesystem: string;
};

// Where a job runs: on a machine that is there, or on one that is rented just
// for it (`auto_manage` in the API). Then Manifold
// launches a dedicated instance (through the same guarded path as the launch
// form), runs the job, syncs outputs, and terminates it — so nothing bills
// while there is no work. The GPU/region/filesystem cascade mirrors the
// launch form: available GPUs first, regions with capacity for that GPU, then
// the region-locked filesystems. At Google a data volume is the filesystem, and
// it is locked to a zone.
export function AutoManageControls({
  value,
  template,
  filesOn = "",
  isServer,
  deploy,
  onChange,
}: {
  value: AutoManageState;
  // The chosen job: not every machine is large enough for it.
  template: string;
  // The filesystem with the files of the job before, when this one goes on from it.
  filesOn?: string;
  // The chosen job runs until it is stopped. The backend refuses one here:
  // its machine would never be given back. Said before it is sent.
  isServer: boolean;
  // Where a server gets a machine of its own.
  deploy: string;
  onChange: (next: AutoManageState) => void;
}) {
  const { data: settings, error: settingsError } = usePolling(
    () => api.preferences(),
    ONCE,
  );
  const usual = settings?.preferences.providers.default_provider;
  const cloud =
    value.provider ||
    (usual && CLOUDS.includes(usual)
      ? usual
      : usual || settingsError
        ? LAMBDA_PROVIDER
        : "");
  const ask = value.enabled && cloud !== "";
  const { data: offered, error: typesError } = usePolling(
    async () => (ask ? api.instanceTypes(cloud, template) : NO_TYPES),
    ONCE,
    `${ask} ${cloud} ${template}`,
  );
  const { data: places, error: placesError } = usePolling(
    async () =>
      ask ? Promise.all([api.regions(cloud), storageOf(cloud)]) : NOTHING,
    ONCE,
    `${ask} ${cloud}`,
  );
  const loadError = typesError || placesError;
  const types = offered ?? NO_TYPES;
  const [regions, filesystems] = places ?? NOTHING;
  const google = cloud === "gcp";

  const set = (patch: Partial<AutoManageState>) =>
    onChange({ ...value, ...patch });

  const typeOptions = useMemo(
    () =>
      machinesByPrice(types)
        .map(([name, t]) => ({
          name,
          t,
          available: launchRegions(t).length > 0,
        }))
        .sort(
          (a, b) =>
            Number(!!a.t.unsuitable) - Number(!!b.t.unsuitable) ||
            Number(b.available) - Number(a.available),
        ),
    [types],
  );

  const selectedType = types[value.gpu_type];
  const fsRegions = useMemo(
    () => new Set(filesystems.filter((f) => f.usable).map((f) => f.region)),
    [filesystems],
  );
  const regionOptions = useMemo(() => {
    const avail = new Set(launchRegions(selectedType));
    return regions
      .map((r) => ({
        ...r,
        available: avail.has(r.code),
        hasFs: fsRegions.has(r.code),
      }))
      .sort((a, b) => {
        if (a.available !== b.available) return a.available ? -1 : 1;
        if (a.available && a.hasFs !== b.hasFs) return a.hasFs ? -1 : 1;
        return a.name.localeCompare(b.name);
      });
  }, [regions, selectedType, fsRegions]);
  const fsInRegion = useMemo(
    () => filesystems.filter((f) => f.region === value.region),
    [filesystems, value.region],
  );

  // What the four start with, and what they become when one of them changes:
  // the cheapest GPU to be had that suits the job, a region that has it (one where a filesystem
  // is, if there is one) and a filesystem in that region. All at once, so that
  // no step works with what the one before has just replaced.
  useEffect(() => {
    if (!value.enabled || !cloud || !offered || !places) return;
    const chosen = types[value.gpu_type];
    const gpu_type =
      chosen && !chosen.unsuitable ? value.gpu_type : cheapestGpu(types);
    const avail = launchRegions(types[gpu_type]);
    const priced = types[gpu_type]?.price_basis_region;
    const before = filesystems.find((f) => f.usable && f.name === filesOn);
    const region =
      avail.length === 0 || avail.includes(value.region)
        ? value.region
        : (avail.find((r) => r === before?.region) ??
          avail.find((r) => fsRegions.has(r)) ??
          regions.find((r) => r.usual && avail.includes(r.code))?.code ??
          avail.find((r) => regionOfZone(r) === priced) ??
          avail[0]);
    const usable = filesystems.filter((f) => f.region === region && f.usable);
    const filesystem = usable.some((f) => f.name === value.filesystem)
      ? value.filesystem
      : ((usable.find((f) => f.name === filesOn) ?? usable[0])?.name ?? "");
    const next = { enabled: true, provider: cloud, gpu_type, region, filesystem };
    if (
      cloud !== value.provider ||
      gpu_type !== value.gpu_type ||
      region !== value.region ||
      filesystem !== value.filesystem
    )
      onChange(next);
  }, [value, cloud, offered, places, types, regions, filesystems, fsRegions, filesOn, onChange]);

  const field =
    "w-full min-w-0 max-w-full rounded border border-zinc-300 bg-white px-2 py-1 text-xs";
  const outOfCapacity =
    !!selectedType && launchRegions(selectedType).length === 0;
  const noFs =
    places !== null && value.region !== "" && !fsInRegion.some((f) => f.usable);
  const place = google ? "zone" : "region";
  const storage = google ? "data volume" : "filesystem";
  const problem = selectedType?.unsuitable
    ? `No machine there suits this job: ${selectedType.unsuitable}.`
    : outOfCapacity
      ? "That GPU is out of capacity everywhere right now. Manifold will keep waiting for a slot, or pick another GPU."
      : noFs && fsRegions.size > 0
        ? `No ${storage} in this ${place}. Pick a ${place} where you have one.`
        : noFs
          ? `You have no ${storage} there yet. Make one on the Storage page: the job's files have to be somewhere when its machine is gone.`
          : filesOn && value.filesystem && value.filesystem !== filesOn
            ? `The job before wrote its files to ${filesOn}. A machine only sees the ${storage} that is chosen here.`
            : "";

  return (
    <fieldset className="rounded border border-sky-200 bg-sky-50/60 p-3">
      <legend className="px-1 text-xs font-medium text-sky-900">
        Where it runs
      </legend>
      <div className="space-y-2">
        <Place
          chosen={!value.enabled}
          onChoose={() => set({ enabled: false })}
          name="On a machine that is running"
          about="It waits in the queue until one has room for it."
        />
        <Place
          chosen={value.enabled}
          onChoose={() => set({ enabled: true })}
          name="On a new GPU, only for this job"
          about="Manifold rents it, runs the job, saves its files to your filesystem and ends the machine. You pay for that time, its start included."
        />
      </div>

      {value.enabled && (
        <>
          {isServer && (
            <p className="mt-2 text-xs text-amber-700">
              This job is a server and never ends by itself, so it cannot have a
              GPU just for itself: it would cost money until you cancel it.
              <Link href={deploy} className="font-medium underline">
                Deploy the model from the Models page
              </Link>
              , where the idle timeout applies, or launch a machine and run it
              there.
            </p>
          )}
          {loadError && (
            <p className="mt-2 text-xs text-red-700">{loadError}</p>
          )}
          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
            <label className="block min-w-0 text-[11px] font-medium text-sky-900">
              Cloud
              <select
                className={`${field} mt-0.5`}
                value={cloud}
                onChange={(e) =>
                  set({
                    provider: e.target.value,
                    gpu_type: "",
                    region: "",
                    filesystem: "",
                  })
                }
              >
                {CLOUDS.map((name) => (
                  <option key={name} value={name}>
                    {cloudName(name)}
                  </option>
                ))}
              </select>
            </label>
            <label className="block min-w-0 text-[11px] font-medium text-sky-900">
              GPU
              <select
                className={`${field} mt-0.5`}
                value={value.gpu_type}
                onChange={(e) => set({ gpu_type: e.target.value })}
              >
                {typeOptions.map(({ name, t, available }) => (
                  <option
                    key={name}
                    value={name}
                    title={t.unsuitable}
                    disabled={!available || !!t.unsuitable}
                  >
                    {formatMoney(priceIn(t, value.region).usd)}/hr ·{" "}
                    {machineName(t)}
                    {t.unsuitable
                      ? " · not for this job"
                      : available
                        ? ""
                        : " · out of capacity"}
                  </option>
                ))}
              </select>
            </label>
            <label className="block min-w-0 text-[11px] font-medium text-sky-900">
              {google ? "Zone" : "Region"}
              <select
                className={`${field} mt-0.5`}
                value={value.region}
                onChange={(e) => set({ region: e.target.value })}
              >
                {regionOptions.map((r) => (
                  <option key={r.code} value={r.code} disabled={!r.available}>
                    {r.name === r.code ? r.code : `${r.name} (${r.code})`}
                    {r.available
                      ? r.hasFs
                        ? ` · has a ${storage}`
                        : ""
                      : " (n/a for this GPU)"}
                  </option>
                ))}
              </select>
            </label>
            <label className="block min-w-0 text-[11px] font-medium text-sky-900">
              {google ? "Data volume" : "Filesystem"}
              <select
                className={`${field} mt-0.5`}
                value={value.filesystem}
                onChange={(e) => set({ filesystem: e.target.value })}
                disabled={fsInRegion.length === 0}
              >
                {!value.filesystem && (
                  <option value="">none in this {place}</option>
                )}
                {fsInRegion.map((f) => (
                  <option key={f.name} value={f.name} disabled={!f.usable}>
                    {f.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {problem && <p className="mt-2 text-xs text-amber-700">{problem}</p>}
          {selectedType?.price_basis && (
            <p className="mt-2 text-xs text-zinc-500">
              {selectedType.price_basis}
              {!priceIn(selectedType, value.region).known &&
                ` Google names no price for this GPU in ${regionOfZone(value.region)}: the one shown is for ${selectedType.price_basis_region}.`}
            </p>
          )}
          {usual && !CLOUDS.includes(usual) && (
            <p className="mt-2 text-xs text-zinc-500">
              Your default cloud, {cloudName(usual)}, has no storage where a
              job&rsquo;s files could stay.
            </p>
          )}
        </>
      )}
    </fieldset>
  );
}

function Place({
  chosen,
  onChoose,
  name,
  about,
}: {
  chosen: boolean;
  onChoose: () => void;
  name: string;
  about: string;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-2">
      <input
        type="radio"
        name="where_it_runs"
        className="mt-0.5"
        checked={chosen}
        onChange={onChoose}
      />
      <span className="text-xs">
        <span className="font-medium text-sky-900">{name}</span>
        <span className="mt-0.5 block text-sky-800/80">{about}</span>
      </span>
    </label>
  );
}
