import type { Instance } from "@/lib/api";

// What a machine is doing, and whose it is and what for: one line on its card.
// The backend's own verdict (liveness.py) in the user's words. "Busy",
// "protected" and "we cannot tell" are different situations and stay so.

type StateStyle = { label: string; dot: string; text: string };

// The idle sweep's vocabulary, in the user's words. Deliberately mirrors the
// backend's own reasoning rather than collapsing it: "busy" and "protected"
// and "we cannot tell" are three different situations and the whole point of
// the activity field is that they stopped being one.
const STATES: Record<string, StateStyle> = {
  gpu_busy: { label: "working", dot: "bg-emerald-500", text: "text-emerald-700" },
  cpu_busy: { label: "working (CPU)", dot: "bg-emerald-500", text: "text-emerald-700" },
  serving: { label: "serving", dot: "bg-emerald-500", text: "text-emerald-700" },
  batch_running: { label: "job running", dot: "bg-emerald-500", text: "text-emerald-700" },
  auto_managed: { label: "started for a job", dot: "bg-emerald-500", text: "text-emerald-700" },
  loading: { label: "loading", dot: "bg-sky-500", text: "text-sky-700" },
  booting: { label: "booting", dot: "bg-sky-500", text: "text-sky-700" },
  keep_alive: { label: "kept alive", dot: "bg-sky-500", text: "text-sky-700" },
  harness_running: { label: "agent running", dot: "bg-emerald-500", text: "text-emerald-700" },
  detached_running: { label: "background run", dot: "bg-emerald-500", text: "text-emerald-700" },
  idle_countdown: { label: "idle", dot: "bg-zinc-400", text: "text-zinc-500" },
  unreachable: { label: "unreachable", dot: "bg-amber-500", text: "text-amber-700" },
  never_answered: { label: "never answered", dot: "bg-amber-500", text: "text-amber-700" },
  // "unknown" covers both "nobody has looked yet", which says nothing here (it
  // has no age), and "could not tell" (for example the harness could not be
  // asked), which is said with the reason (review round 21).
  unknown: { label: "cannot tell what it is doing", dot: "bg-zinc-400", text: "text-zinc-500" },
};

export function ActivityLine({
  instance,
  starting,
}: {
  instance: Instance;
  // Then how far it is stands right below, in more words.
  starting: boolean;
}) {
  const { activity, purpose, created_by } = instance;
  const style = STATES[activity?.state ?? "unknown"] ?? STATES.unknown;
  const known = style !== STATES.unknown;
  return (
    <p className="mt-1 flex flex-wrap items-center gap-x-2 text-xs text-zinc-500">
      {activity && !starting && (known || activity.age_seconds !== null) && (
        <span
          className={`flex items-center gap-1.5 ${style.text}`}
          title={activity.reason || undefined}
        >
          <span className={`h-1.5 w-1.5 rounded-full ${style.dot}`} />
          {style.label}
          {!known && activity.reason && ` (${activity.reason})`}
        </span>
      )}
      <span>
        {purpose ? `for: ${purpose}` : "no purpose given"}
        {created_by ? ` · launched by ${created_by}` : ""}
      </span>
    </p>
  );
}
