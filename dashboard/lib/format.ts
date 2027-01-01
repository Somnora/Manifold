import type { LaunchCost } from "@/lib/api";

/** "1 file", "2 files": for words that take an s. */
export const counted = (n: number, what: string) => `${n} ${what}${n === 1 ? "" : "s"}`;

export function formatBytes(n: number): string {
  if (n === 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  const i = Math.min(Math.floor(Math.log2(n) / 10), units.length - 1);
  const value = n / 2 ** (10 * i);
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[i]}`;
}

export function formatMoney(usd: number): string {
  return `$${usd.toFixed(2)}`;
}

/** "$4.20", "$4.20 so far", "$0.00 to $1.33", "not known", or "-" without a machine. */
export function costWords({ state, usd, usd_low, usd_high }: LaunchCost): string {
  if (state === "never_started") return "-";
  if (usd !== null) return formatMoney(usd) + (state === "billed" ? "" : " so far");
  return usd_low !== null && usd_high !== null
    ? `${formatMoney(usd_low)} to ${formatMoney(usd_high)}`
    : "not known";
}

/** With the year where it is another one: in January most of a list is from last year. */
function dateParts(date: Date): Intl.DateTimeFormatOptions {
  return {
    year: date.getFullYear() === new Date().getFullYear() ? undefined : "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  };
}

export function formatDate(iso: string): string {
  const date = new Date(iso);
  return date.toLocaleString(undefined, dateParts(date));
}

/** "Aug 14, 5:46 – 5:59 PM": what both ends share is said once. */
export function formatDateRange(from: string, to: string): string {
  const first = new Date(from);
  return new Intl.DateTimeFormat(undefined, dateParts(first)).formatRange(first, new Date(to));
}

export function formatDuration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const minutes = Math.round(seconds / 60);
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  return [h && `${h}h`, m && `${m}m`].filter(Boolean).join(" ");
}

// How Manifold reaches a machine, for the modes "direct-ssh" and "tailscale".
export function reachedBy(mode: string | null): string {
  if (mode === "direct-ssh") return "public address";
  return mode === "tailscale" ? "Tailscale" : (mode ?? "not known");
}

const CLOUD_NAMES: Record<string, string> = {
  lambda: "Lambda AI",
  gcp: "Google Cloud",
  shadeform: "Shadeform",
};

// The name of a cloud, as Settings and the launch form write it.
export function cloudName(provider: string): string {
  return CLOUD_NAMES[provider] ?? provider;
}

// There is deliberately no cost formula in this file. Spend is accounting,
// not formatting: the backend owns the single implementation (see
// /spend/summary and backend/app/spend.py), because a launch whose instance
// existed but whose end time was never observed has no point cost at all,
// and a client that substitutes "now" for the missing end grows that number
// forever. The dashboard renders what the backend answers.

// "3 files and 1 place that cannot be read": what a rescue could not save.
export function whatIsLeft(files: { size_bytes: number | null }[]): string {
  const count = (n: number, thing: string) => `${n} ${thing}${n === 1 ? "" : "s"}`;
  const closed = files.filter((f) => f.size_bytes === null).length;
  const parts = [];
  if (files.length > closed) parts.push(count(files.length - closed, "file"));
  if (closed) parts.push(`${count(closed, "place")} that cannot be read`);
  return parts.join(" and ");
}
