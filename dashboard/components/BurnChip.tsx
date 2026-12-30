"use client";

import Link from "next/link";
import { api } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";
import { knownBurn, knownRunning } from "@/lib/fleet";
import { cloudName, formatMoney } from "@/lib/format";

// The one number that matters, on every page: what running instances cost
// per hour RIGHT NOW. It used to live only on the Instances page, which
// meant a user deep in the Jobs or Autopilot page had no ambient signal
// that two H100s were burning. Click-through lands on Instances, where the
// terminate buttons are.
export function BurnChip() {
  const { data: fleet } = usePolling(() => api.fleet(), 10000);
  // Backend unreachable or still loading: show nothing rather than a
  // reassuring-but-unknown $0.
  if (!fleet) return null;

  const count = knownRunning(fleet).length;
  // While a cloud does not answer, the number is only the known part: "+ ?".
  const silent = fleet.clouds_not_answering.map((c) => cloudName(c.provider));
  const title =
    (silent.length > 0
      ? `${silent.join(" and ")} did not say what is running there. `
      : "") +
    (count > 0
      ? `${count} instance${count === 1 ? "" : "s"} running. Click to see them`
      : silent.length > 0
        ? "Nothing is known to be running"
        : "No instances running");
  const dot =
    count > 0
      ? "animate-pulse bg-amber-500"
      : silent.length > 0
        ? "bg-amber-500"
        : "bg-emerald-500";

  return (
    <Link
      href="/"
      data-testid="burn-chip"
      title={title}
      className={`flex h-8 items-center gap-1.5 rounded border px-2.5 font-mono text-xs transition-colors ${
        count === 0
          ? "border-zinc-200 text-zinc-400 hover:border-zinc-300 hover:text-zinc-600"
          : "border-amber-300/60 bg-amber-50 text-amber-800 hover:border-amber-400"
      }`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {formatMoney(knownBurn(fleet))}/hr{silent.length > 0 && " + ?"}
    </Link>
  );
}
