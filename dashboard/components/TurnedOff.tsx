"use client";

import { useState } from "react";

import { ask } from "@/components/Ask";
import { api, ApiError, type Fleet } from "@/lib/api";
import { endAnyway } from "@/lib/endAnyway";
import { cloudName, formatMoney } from "@/lib/format";
import { useGpuWords, useWhere } from "@/lib/gpuWords";

// Machines that were turned off and not deleted, above the list of instances.
//
// `sudo shutdown` on a Google machine does that. It used to leave the page as
// if it were gone, while its disk went on costing money with the files on it.
export function TurnedOff({
  fleet,
  onChanged,
}: {
  fleet: Fleet;
  onChanged: () => void;
}) {
  return fleet.turned_off.map((box) => (
    <Machine key={box.id} box={box} onChanged={onChanged} />
  ));
}

function Machine({
  box,
  onChanged,
}: {
  box: Fleet["turned_off"][number];
  onChanged: () => void;
}) {
  const where = useWhere();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const name = box.name || box.id;
  const gpu = useGpuWords();

  async function remove() {
    const yes = await ask({
      title: `Delete ${name} with its files?`,
      text:
        "It is turned off, so Manifold cannot save anything from it first. " +
        "Everything on its own disk is lost. A data volume is kept.",
      action: "Delete it",
      no: "Keep it",
    });
    if (!yes) return;
    setBusy(true);
    setError("");
    try {
      await endAnyway(box.id, (owner) =>
        api.terminate(box.id, true, false, owner),
      );
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      role="status"
      data-testid="turned-off"
      className="space-y-2 rounded border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900"
    >
      <p>
        <span className="font-medium">{name} is turned off, not deleted.</span>{" "}
        Its GPU costs nothing now, but its{" "}
        {box.disk_gb ? `${box.disk_gb} GB disk` : "disk"} still does
        {box.disk_usd_per_month
          ? `, about ${formatMoney(box.disk_usd_per_month)} a month`
          : ""}
        . Its files are on that disk. To get them, start it in the{" "}
        {cloudName(box.provider)} console: Manifold connects to it again by
        itself.
      </p>
      {box.purpose && (
        <p className="text-xs">
          {gpu(box.instance_type, box.provider)} in {where(box.region)}
          {box.created_by ? `, started by ${box.created_by}` : ""}:{" "}
          {box.purpose}
        </p>
      )}
      <button
        onClick={remove}
        disabled={busy}
        className="rounded border border-amber-400 px-2.5 py-1 text-xs font-medium hover:bg-amber-100 disabled:opacity-50"
      >
        {busy ? "Deleting..." : "Delete it with its files"}
      </button>
      {error && <p className="text-xs text-red-700">{error}</p>}
    </div>
  );
}
