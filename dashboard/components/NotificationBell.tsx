"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { ShowOlder } from "@/components/ShowOlder";
import { WithLinks } from "@/components/WithLinks";
import { api, type Notification, type NotificationKind } from "@/lib/api";
import { inStorage, wroteTo } from "@/lib/jobGoals";
import { useNewest } from "@/lib/useNewest";
import { formatDate } from "@/lib/format";

// The OS-level ping is raised by the BACKEND (macOS Notification Center,
// notify-send on Linux) so it reaches you with the window in the background,
// which is the whole point. This bell is the in-app record of the same
// events: what happened, when, and what is still unread.
const TONE: Record<NotificationKind, string> = {
  approval_requested: "text-amber-400",
  job_succeeded: "text-emerald-400",
  job_failed: "text-red-400",
  job_waiting: "text-amber-400",
  run_finished: "text-sky-400",
  data_transferred: "text-teal-400",
  capacity_available: "text-emerald-400",
  instance_idle: "text-amber-400",
  disk_nearly_full: "text-amber-400",
  ran_unwatched: "text-amber-400",
  instance_gone: "text-amber-400",
  instance_unreachable: "text-amber-400",
  instance_ceiling: "text-orange-400",
  budget_threshold: "text-amber-400",
  // A shell was ended with whatever was inside it. Amber, not red: it is
  // the grace period doing its job, but it is never good news.
  terminal_reaped: "text-amber-400",
  session_stopped: "text-sky-400",
  undo_cut_short: "text-amber-400",
  setup_incomplete: "text-red-400",
  // The setup script failed. Red, but the box is still there: nothing was
  // destroyed over it.
  bootstrap_failed: "text-red-400",
  update_available: "text-sky-400",
  setting_ignored: "text-amber-400",
  other_port: "text-amber-400",
};

const LABEL: Record<NotificationKind, string> = {
  approval_requested: "approval",
  job_succeeded: "job",
  job_failed: "job",
  job_waiting: "job",
  run_finished: "autopilot",
  data_transferred: "data",
  capacity_available: "capacity",
  instance_idle: "idle spend",
  disk_nearly_full: "disk",
  ran_unwatched: "unwatched",
  instance_gone: "machine gone",
  instance_unreachable: "not reachable",
  instance_ceiling: "time limit",
  budget_threshold: "budget",
  terminal_reaped: "terminal",
  session_stopped: "agent",
  undo_cut_short: "files",
  setup_incomplete: "setup",
  bootstrap_failed: "setup script",
  update_available: "update",
  setting_ignored: "settings",
  other_port: "address",
};

// Where a notification leads, and what the link says.
function leadsTo({ about }: Notification): { href: string; says: string } | null {
  const to = (page: string, id: string) => `${page}=${encodeURIComponent(id)}`;
  const [saved] = wroteTo(about?.files ? [about.files] : []);
  if (saved)
    return { href: inStorage(saved.filesystem, saved.folders[0]), says: "Show the files" };
  if (about?.job) return { href: to("/jobs?job", about.job), says: "Show the job" };
  if (about?.machine) return { href: to("/?machine", about.machine), says: "Show the machine" };
  if (about?.watch) return { href: to("/?watch", about.watch), says: "Show the watch" };
  if (about?.run) return { href: to("/autopilot?run", about.run), says: "Show the run" };
  if (about?.comparison)
    return { href: "/workbench?tab=evals", says: "Open the comparisons" };
  if (about?.session)
    return { href: to("/workbench?session", about.session), says: "Open the session" };
  return null;
}

export function NotificationBell() {
  const [open, setOpen] = useState(false);
  const panel = useRef<HTMLDivElement>(null);
  const { data, error, refresh, more } = useNewest(api.notifications, 4000, {
    first: 30,
    step: 50,
    most: 1000,
  });
  const [refused, setRefused] = useState("");
  const items: Notification[] = data?.notifications ?? [];
  const unread = data?.unread ?? 0;

  // Click-away and Escape close it, like every other menu on the planet.
  useEffect(() => {
    if (!open) return;
    function onDown(e: MouseEvent) {
      if (!panel.current?.contains(e.target as Node)) setOpen(false);
    }
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") setOpen(false);
    }
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  async function change(what: () => Promise<unknown>) {
    setRefused("");
    try {
      await what();
      refresh();
    } catch (err) {
      setRefused(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <div className="relative" ref={panel}>
      <button
        onClick={() => setOpen((s) => !s)}
        aria-label={`Notifications${unread ? ` (${unread} unread)` : ""}`}
        className="relative flex h-8 w-8 items-center justify-center rounded border border-zinc-200 text-zinc-500 transition-colors hover:border-zinc-300 hover:text-zinc-800"
      >
        <svg
          viewBox="0 0 16 16"
          className="h-4 w-4"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.3"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d="M8 1.8a3.7 3.7 0 0 0-3.7 3.7c0 3-1.1 4-1.6 4.5h10.6c-.5-.5-1.6-1.5-1.6-4.5A3.7 3.7 0 0 0 8 1.8Z" />
          <path d="M6.6 12.4a1.5 1.5 0 0 0 2.8 0" />
        </svg>
        {unread > 0 && (
          <span className="absolute -right-1 -top-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-teal-400 px-1 font-mono text-[10px] font-semibold leading-none text-zinc-950">
            {unread > 9 ? "9+" : unread}
          </span>
        )}
      </button>

      {open && (
        <div className="absolute right-0 z-50 mt-2 w-[22rem] overflow-hidden rounded-lg border border-zinc-200 bg-white shadow-xl shadow-black/40">
          <div className="flex items-center justify-between border-b border-zinc-200 px-3 py-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-zinc-500">
              Notifications
            </span>
            <div className="flex gap-2 text-xs">
              {unread > 0 && (
                <button
                  onClick={() => change(api.markNotificationsRead)}
                  className="text-zinc-500 hover:text-zinc-800"
                >
                  Mark read
                </button>
              )}
              {items.length > 0 && (
                <button
                  onClick={() => change(api.clearNotifications)}
                  className="text-zinc-400 hover:text-zinc-700"
                >
                  Clear
                </button>
              )}
            </div>
          </div>

          {(refused || error) && (
            <p className="break-words border-b border-zinc-200 px-3 py-2 text-xs text-red-700">
              {refused || `The newest could not be loaded: ${error}`}
            </p>
          )}
          <div className="max-h-96 overflow-y-auto">
            {items.map((n) => {
              const link = leadsTo(n);
              return (
              <div
                key={n.id}
                className={`border-b border-zinc-100 px-3 py-2.5 last:border-0 ${
                  n.read ? "" : "bg-zinc-50"
                }`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <p className="flex items-baseline gap-1.5 text-sm">
                    <span
                      className={`font-mono text-[10px] uppercase ${TONE[n.kind]}`}
                    >
                      {LABEL[n.kind]}
                    </span>
                    <span className="font-medium text-zinc-800">{n.title}</span>
                  </p>
                  <span className="shrink-0 font-mono text-[10px] text-zinc-400">
                    {formatDate(n.at)}
                  </span>
                </div>
                {n.body && (
                  <p className="mt-0.5 whitespace-pre-wrap break-words text-xs text-zinc-500">
                    <WithLinks text={n.body} />
                  </p>
                )}
                {link && (
                  <Link
                    href={link.href}
                    onClick={() => setOpen(false)}
                    className="mt-1 inline-block text-xs text-teal-400 hover:underline"
                  >
                    {link.says}
                  </Link>
                )}
              </div>
              );
            })}
            {items.length === 0 && (data || !error) && (
              <p className="px-3 py-8 text-center text-xs text-zinc-400">
                {data
                  ? "Nothing yet. Approvals, finished jobs and saved files are listed here."
                  : "Loading..."}
              </p>
            )}
            {data && (
              <div className="px-3 pb-3">
                <ShowOlder shown={items.length} of={data.total} what="notifications" onMore={more} />
              </div>
            )}
          </div>

          <p className="border-t border-zinc-200 px-3 py-2 text-[11px] text-zinc-400">
            Choose what pings you in{" "}
            <a href="/settings?tab=notifications" className="text-teal-400 hover:underline">
              Settings
            </a>
            .
          </p>
        </div>
      )}
    </div>
  );
}
