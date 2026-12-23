import { type Fleet } from "@/lib/api";

// Everything known to run now: what the clouds list, what a cloud that did
// not answer listed last, and what was launched there and not seen to end.
export function knownRunning(fleet: Fleet) {
  return [
    ...fleet.instances,
    ...fleet.clouds_not_answering.flatMap((cloud) => cloud.on_record),
  ];
}

// What that costs per hour. While a cloud is silent this is only the known
// part, and whoever shows it says so.
export function knownBurn(fleet: Fleet): number {
  return knownRunning(fleet).reduce(
    (sum, box) => sum + (box.hourly_rate_usd ?? 0),
    0,
  );
}
