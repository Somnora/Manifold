"use client";

import { formatDuration } from "@/lib/format";

const HOUR = 3600;
export const IDLE_TIMES = [HOUR / 2, HOUR, 2 * HOUR, 4 * HOUR, 8 * HOUR];
export const LIFETIMES = [2 * HOUR, 4 * HOUR, 8 * HOUR, 24 * HOUR, 72 * HOUR];
export const ACTIVE_TIMES = [HOUR, 2 * HOUR, 4 * HOUR, 8 * HOUR, 24 * HOUR];

function words(seconds: number): string {
  if (seconds % HOUR) return formatDuration(seconds);
  const hours = seconds / HOUR;
  if (hours > 24 && hours % 24 === 0) return `${hours / 24} days`;
  return hours === 1 ? "1 hour" : `${hours} hours`;
}

// A time that is chosen from a list, "" for none. An agent can have set one that the
// list does not have, 3 hours for example. The field then showed "None", and Save kept
// the 3 hours (Phase 516): what is set is always one of the choices.
export function TimeSelect({
  value,
  onChange,
  times,
  none,
  className,
  autoFocus,
  name,
}: {
  // Of the field, where no <label> says it.
  name?: string;
  value: string;
  onChange: (value: string) => void;
  times: number[];
  none: string;
  className?: string;
  autoFocus?: boolean;
}) {
  const set = value ? Number(value) : null;
  const all = set === null || times.includes(set)
    ? times
    : [...times, set].sort((a, b) => a - b);
  return (
    <select
      aria-label={name}
      autoFocus={autoFocus}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className={className}
    >
      <option value="">{none}</option>
      {all.map((seconds) => (
        <option key={seconds} value={String(seconds)}>
          {words(seconds)}
        </option>
      ))}
    </select>
  );
}

// "Change" beside a limit, and the form that it opens.
export function ChangeTime({
  what,
  seconds,
  times,
  none,
  save,
  open,
  setOpen,
}: {
  what: string;
  seconds: number | null;
  times: number[];
  none: string;
  save: (seconds: number | null) => Promise<void>;
  // What is typed in the open form, null while it is closed.
  open: string | null;
  setOpen: (value: string | null) => void;
}) {
  if (open === null) {
    return (
      <button
        onClick={() => setOpen(seconds ? String(Math.round(seconds)) : "")}
        className="text-zinc-400 hover:text-zinc-700"
        aria-label={`Change ${what}`}
      >
        Change
      </button>
    );
  }
  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault();
        await save(open ? Number(open) : null);
      }}
      className="flex items-center gap-1.5"
    >
      <TimeSelect
        autoFocus
        name={`Change ${what}`}
        value={open}
        onChange={setOpen}
        times={times}
        none={none}
        className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-xs"
      />
      <button
        type="submit"
        className="rounded bg-zinc-900 px-2 py-0.5 text-xs text-white"
      >
        Save
      </button>
      <button
        type="button"
        onClick={() => setOpen(null)}
        className="text-zinc-500"
      >
        Cancel
      </button>
    </form>
  );
}
