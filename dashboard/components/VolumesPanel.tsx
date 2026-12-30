"use client";

import { useState } from "react";
import { api, ApiError, type Volume } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";
import { useWhere } from "@/lib/gpuWords";

// GCP data volumes: create, see, delete. Deliberately NOT a browser.
//
// A Lambda filesystem can be browsed with no instance running, because it
// is backed by an S3-compatible API. A Persistent Disk cannot: nothing
// outside the instance can read it, which is also why there is no
// bytes_used column here and never a "0 GiB used". What a detached disk CAN
// tell you is its provisioned size, its zone, and who is holding it - and
// those are exactly the three things that decide a launch. What a machine that
// had it last saw on it comes from Manifold's own notes, with the day.
//
// Three facts this panel exists to put in front of someone before they
// create one: a volume is zonal (so it pins where you can launch), it
// attaches to one instance at a time, and it bills for its provisioned size
// from creation whether anything is attached or not.

const DEFAULT_SIZE_GB = 200;

// What state this volume is in, in the words a reader needs. Never
// collapsed into a single "ready" - "attached to a box" and "Manifold has
// no record of it" lead to completely different next actions.
function volumeState(v: Volume): string {
  if (v.used_by.length > 0) return `in use by ${v.used_by[0]}`;
  if (!v.known_to_manifold) return "not made by Manifold, cannot be used here";
  if (!v.formatted_at) return "new, formatted at its first launch";
  return `ready (${v.fstype ?? "formatted"})`;
}

export function VolumesPanel() {
  const where = useWhere();
  // "could not read" is its own state, never an empty list: a disk bills
  // whether or not anyone could list it, so silence here must not read as
  // "you have none".
  const { data, error: loadError, refresh } = usePolling(() => api.volumes(), ONCE);
  const volumes = data?.volumes ?? [];
  const priceBasis = data?.price_basis ?? "";
  const [newName, setNewName] = useState("");
  const [pickedZone, setPickedZone] = useState("");
  // The zone list is the GCP catalog's own: a volume in a zone with no GPUs on
  // the shelf is data you cannot reach from a GPU.
  const { data: zones, error: zonesError } = usePolling(
    () => api.regions("gcp"),
    ONCE,
  );
  // The usual one, not the first in the alphabet: that is Taiwan, and a volume
  // is of use in its own zone only (Phase 566).
  const newZone =
    pickedZone || ((zones?.find((z) => z.usual) ?? zones?.[0])?.code ?? "");
  const [newSize, setNewSize] = useState(String(DEFAULT_SIZE_GB));
  const [creating, setCreating] = useState(false);
  const [note, setNote] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null);
  const [deleteTyped, setDeleteTyped] = useState("");
  const [deleting, setDeleting] = useState(false);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    const size = parseInt(newSize, 10);
    if (!newName.trim() || !newZone || !Number.isFinite(size)) return;
    setCreating(true);
    setNote("");
    try {
      const v = await api.createVolume(newName.trim(), newZone, size);
      setNewName("");
      setNote(
        `Created ${v.name}: ${v.size_gb} GiB in ${where(v.zone)}. It costs money from ` +
          `now on. Manifold formats it when the first machine uses it.`,
      );
      refresh();
    } catch (err) {
      setNote(err instanceof ApiError ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  }

  async function remove() {
    if (!deleteTarget || deleteTyped !== deleteTarget) return;
    setDeleting(true);
    setNote("");
    try {
      const r = await api.deleteVolume(deleteTarget, deleteTyped);
      setNote(`Deleted ${r.deleted} (${r.size_gb} GiB in ${where(r.zone)}).`);
      setDeleteTarget(null);
      setDeleteTyped("");
      refresh();
    } catch (err) {
      setNote(err instanceof ApiError ? err.message : String(err));
    } finally {
      setDeleting(false);
    }
  }

  return (
    <div className="space-y-3 rounded-lg border border-zinc-200 bg-white p-4">
      <div>
        <h2 className="text-sm font-medium text-zinc-800">
          Google Cloud data volumes
        </h2>
        <p className="mt-1 text-xs text-zinc-500">
          A disk for a Google machine. On the machine it is the folder
          /lambda/nfs/&lt;name&gt;, and it stays when the machine ends. It works
          only in its own zone, so choose the zone where you will launch. A
          machine takes one. Its files cannot be listed here: only a machine that
          has the disk can read it.
        </p>
      </div>

      {loadError ? (
        <p className="rounded border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-600">
          {loadError}
        </p>
      ) : null}

      <div className="overflow-x-auto rounded border border-zinc-200">
        <table className="w-full text-sm">
          <thead className="bg-zinc-50 text-left text-xs uppercase tracking-wide text-zinc-500">
            <tr>
              <th className="px-3 py-2 font-medium">Name</th>
              <th className="px-3 py-2 font-medium">Zone</th>
              <th className="px-3 py-2 font-medium">Size</th>
              <th className="px-3 py-2 font-medium">Costs</th>
              <th className="px-3 py-2 font-medium">State</th>
              <th className="px-3 py-2" />
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {volumes.map((v) => (
              <tr key={v.name}>
                <td className="break-all px-3 py-2 font-mono text-xs">
                  {v.name}
                </td>
                <td className="px-3 py-2 whitespace-nowrap text-zinc-600">
                  {where(v.zone)}
                </td>
                <td className="px-3 py-2 whitespace-nowrap text-zinc-600">
                  {v.size_gb} GiB
                </td>
                <td className="px-3 py-2 whitespace-nowrap text-zinc-600">
                  about ${v.list_price_usd_per_month.toFixed(2)} a month
                </td>
                <td className="px-3 py-2 text-zinc-600">
                  {volumeState(v)}
                  {v.last_known_contents && (
                    <span className="block text-xs text-zinc-500">
                      {v.last_known_contents}
                    </span>
                  )}
                </td>
                <td className="px-3 py-2 text-right">
                  <button
                    onClick={() => {
                      setDeleteTarget(v.name);
                      setDeleteTyped("");
                      setNote("");
                    }}
                    disabled={v.attached_to.length > 0}
                    title={
                      v.attached_to.length > 0
                        ? "A machine uses it. End the machine first."
                        : `Delete ${v.name} and everything on it`
                    }
                    className="rounded border border-red-200 px-2 py-0.5 text-xs text-red-700 hover:bg-red-50 disabled:opacity-40"
                  >
                    Delete
                  </button>
                </td>
              </tr>
            ))}
            {volumes.length === 0 && (
              <tr>
                <td
                  colSpan={6}
                  className="px-3 py-6 text-center text-sm text-zinc-500"
                >
                  {/* Loading, empty, and unreadable are different facts and
                      only one of them is bad news. */}
                  {loadError
                    ? "The volumes could not be read, so you may have some."
                    : data
                      ? "No data volumes yet."
                      : "Loading volumes..."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {deleteTarget ? (
        <div className="flex flex-wrap items-end gap-3 rounded border border-red-200 bg-red-50 p-3">
          <label className="block text-xs font-medium text-red-700">
            Type {deleteTarget} to confirm. This destroys the whole disk, and
            Manifold cannot read a detached one.{" "}
            {volumes.find((v) => v.name === deleteTarget)
              ?.last_known_contents ?? "What is on it is not known."}
            <input
              autoFocus
              className="mt-1 block w-64 rounded border border-red-300 bg-white px-2.5 py-1.5 font-mono text-sm"
              value={deleteTyped}
              onChange={(e) => setDeleteTyped(e.target.value)}
            />
          </label>
          <button
            onClick={remove}
            disabled={deleting || deleteTyped !== deleteTarget}
            className="rounded bg-red-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-red-500 disabled:opacity-40"
          >
            {deleting ? "Deleting..." : "Delete forever"}
          </button>
          <button
            onClick={() => setDeleteTarget(null)}
            className="rounded border border-zinc-300 px-3 py-1.5 text-sm text-zinc-600 hover:bg-zinc-50"
          >
            Cancel
          </button>
        </div>
      ) : null}

      <form onSubmit={create} className="flex flex-wrap items-end gap-3">
        <label className="block text-xs font-medium text-zinc-600">
          New volume
          <input
            className="mt-1 block rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
            placeholder="e.g. training-disk"
            value={newName}
            readOnly={creating}
            onChange={(e) => setNewName(e.target.value)}
          />
        </label>
        <label className="block min-w-0 max-w-full text-xs font-medium text-zinc-600">
          Zone
          <select
            className="mt-1 block max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
            value={newZone}
            onChange={(e) => setPickedZone(e.target.value)}
          >
            {!zones && (
              <option value="">
                {zonesError ? "Zones not loaded" : "Loading zones..."}
              </option>
            )}
            {zones?.length === 0 && <option value="">No zones available</option>}
            {zones?.map((z) => (
              <option key={z.code} value={z.code}>
                {z.name === z.code ? z.code : `${z.name} (${z.code})`}
              </option>
            ))}
          </select>
        </label>
        <label className="block text-xs font-medium text-zinc-600">
          Size (GiB)
          <input
            type="number"
            required
            min={10}
            max={4096}
            className="mt-1 block w-24 rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
            value={newSize}
            onChange={(e) => setNewSize(e.target.value)}
          />
        </label>
        <button
          type="submit"
          disabled={creating || !newName.trim() || !newZone}
          className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          {creating ? "Creating..." : "Create"}
        </button>
        <p className="pb-1.5 text-xs text-zinc-500">
          For the name: lowercase letters, digits and dashes, 2 to 63
          characters.{priceBasis ? ` ${priceBasis}` : ""}
        </p>
      </form>

      {note && <p className="text-xs text-zinc-600">{note}</p>}
    </div>
  );
}
