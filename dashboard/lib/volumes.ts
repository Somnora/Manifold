import type { Volume } from "@/lib/api";

// us-central1-a -> us-central1. A GCE zone is its region plus one trailing
// letter; anything not shaped that way (Lambda's region codes) is already a
// region and passes through untouched. Mirrors gcp_catalog.zone_to_region.
export function regionOfZone(zone: string): string {
  return zone.replace(/-[a-z]$/, "");
}

// Why this volume cannot be attached right now, or null when it can.
// Rendered on a DISABLED option rather than hidden: a volume missing from
// the list reads as "you do not have one", and both reasons below are
// things the user can act on (terminate the holder; create one here).
export function volumeBlocker(v: Volume): string | null {
  if (v.attached_to.length > 0) return `in use by ${v.attached_to[0]}`;
  if (!v.known_to_manifold) return "Manifold has no record of it";
  return null;
}
