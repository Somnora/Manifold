"use client";

import { useState } from "react";
import { api, ApiError, type Volume } from "@/lib/api";
import { readAmount } from "@/lib/amount";

// A data volume for the machine that is about to be launched. Most jobs need
// one, none can be attached later, and it had to be made on another page. It
// costs money from the click on, so the price stands beside the button.
export function NewVolumeHere({
  zone,
  taken,
  pricePerGb,
  onMade,
}: {
  zone: string;
  taken: string[]; // names that are in use
  pricePerGb?: number;
  onMade: (volume: Volume) => void;
}) {
  const [size, setSize] = useState("100");
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const amount = readAmount(size, { whole: true });

  let name = `manifold-${zone}`;
  for (let n = 2; taken.includes(name); n++) name = `manifold-${zone}-${n}`;

  async function make() {
    if (typeof amount === "string") return setProblem(amount);
    setBusy(true);
    setProblem("");
    try {
      onMade(await api.createVolume(name, zone, amount));
    } catch (err) {
      setProblem(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <span className="mt-1 block">
      <button
        type="button"
        onClick={make}
        disabled={busy}
        className="mr-1 rounded border border-amber-300 bg-white px-2 py-0.5 font-medium hover:bg-amber-100 disabled:opacity-50"
      >
        {busy ? "Creating..." : `Create a data volume in ${zone}`}
      </button>
      with{" "}
      <input
        aria-label="Size of the data volume in GiB"
        inputMode="numeric"
        className="w-14 rounded border border-amber-300 bg-white px-1.5 py-0.5 text-right"
        value={size}
        readOnly={busy}
        onChange={(e) => setSize(e.target.value)}
        onKeyDown={(e) => {
          // This field stands in the launch form, where Enter would launch.
          if (e.key !== "Enter") return;
          e.preventDefault();
          if (!busy) make();
        }}
      />{" "}
      GiB.{" "}
      {typeof amount === "number" && pricePerGb
        ? `It costs about $${(amount * pricePerGb).toFixed(2)} a month at Google’s list price, from now until you delete it, also while no machine uses it.`
        : "It costs money from now until you delete it, also while no machine uses it."}
      {problem && <span className="mt-1 block text-red-700">{problem}</span>}
    </span>
  );
}
