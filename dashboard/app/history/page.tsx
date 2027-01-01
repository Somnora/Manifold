"use client";

import { useState } from "react";
import { api, type Launch } from "@/lib/api";
import { WithLinks } from "@/components/WithLinks";
import { useGpuWords, useWhere } from "@/lib/gpuWords";
import { useNewest } from "@/lib/useNewest";
import { ONCE, usePolling } from "@/lib/usePolling";
import { StatusBadge } from "@/components/Badge";
import { Asked, remember } from "@/components/Asked";
import { AuditLog } from "@/components/AuditLog";
import { PageTitle } from "@/components/PageTitle";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { ShowOlder } from "@/components/ShowOlder";
import { SpendSummaryPanel } from "@/components/SpendSummary";
import { costWords, counted, formatDate, formatDuration, formatMoney, reachedBy } from "@/lib/format";

// Activity: everything that happened, in three ledgers. "Spend" is the
// backend's spend summary over the launch history; "Audit" is the full
// action trail (agents, MCP, backend safety actions); "Worklog" is the
// persistent markdown record of completed jobs and agent runs.
type Tab = "spend" | "audit" | "worklog";

export default function ActivityPage() {
  const [tab, setTab] = useState<Tab>("spend");

  return (
    <div className="space-y-4">
      <Asked
        keep={["tab"]}
        answers={{
          tab: (asked) => setTab(asked === "audit" || asked === "worklog" ? asked : "spend"),
        }}
      />
      <PageTitle name="Activity">
        What your machines cost, what was done and by whom, and a log of finished work.
      </PageTitle>
      <div className="flex overflow-hidden rounded border border-zinc-300 text-xs self-start w-fit">
        {(
          [
            ["spend", "Spend"],
            ["audit", "Audit trail"],
            ["worklog", "Worklog"],
          ] as [Tab, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            onClick={() => remember("tab", key)}
            className={`px-4 py-1.5 ${
              tab === key
                ? "bg-zinc-900 text-white"
                : "text-zinc-600 hover:bg-zinc-50"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === "spend" ? (
        <SpendLedger />
      ) : tab === "audit" ? (
        <AuditLog />
      ) : (
        <WorklogLedger />
      )}
    </div>
  );
}

function WorklogLedger() {
  const { data, error, stale, lastSuccess, refresh, more } = useNewest(
    api.worklog,
    5000,
    { first: 40, step: 100, most: 10000 },
  );

  return (
    <div className="space-y-3">
      <PollErrorBanner
        error={error}
        stale={stale}
        lastSuccess={lastSuccess}
        what="worklog"
      />

      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-200 bg-white px-4 py-2.5 text-xs text-zinc-500">
        <span>
          {data?.path && (
            <>
              Kept in <span className="break-all font-mono text-zinc-700">{data.path}</span>
            </>
          )}
        </span>
        <button
          type="button"
          onClick={refresh}
          className="rounded border border-zinc-300 px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-50"
        >
          Refresh
        </button>
      </div>

      <div
        className={`space-y-2.5 ${stale ? "pointer-events-none opacity-40" : ""}`}
      >
        {data === null ? (
          <p className="text-xs text-zinc-400">Loading worklog entries...</p>
        ) : data.entries.length === 0 ? (
          <p className="rounded-lg border border-dashed border-zinc-300 bg-white p-6 text-center text-sm text-zinc-500">
            Nothing yet. Every job and agent run that ends gets an entry here.
          </p>
        ) : (
          [...data.entries].reverse().map((entry, idx) => (
            <article
              key={`${idx}-${entry.slice(0, 32)}`}
              className="rounded-lg border border-zinc-200 bg-white p-4"
            >
              <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-relaxed text-zinc-800">
                {entry}
              </pre>
            </article>
          ))
        )}
        {data && (
          <ShowOlder shown={data.entries.length} of={data.total} what="entries" onMore={more} />
        )}
      </div>
    </div>
  );
}

// How many machines the table begins with, and how many more a click shows.
const FEW = 20;
const MORE = 50;

// Money on top, launch records underneath. All dollars come from the backend, and
// what the rows say adds up to the totals above them. A row whose end was never
// observed says so instead of inventing one: its cost is a range.
function SpendLedger() {
  const { data: launches, error } = usePolling(() => api.launches(), 5000);
  const gpu = useGpuWords();

  const [shown, setShown] = useState(FEW);
  const rows = (launches ?? []).slice(0, shown);

  return (
    <div className="space-y-4">
      <SpendSummaryPanel />

      {error && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
        </p>
      )}

      <div className="overflow-x-auto rounded-lg border border-zinc-200 bg-white">
        <table className="w-full text-sm">
          <thead className="bg-zinc-50 text-left text-xs uppercase tracking-wide text-zinc-500">
            <tr>
              <th className="px-4 py-2 font-medium">Created</th>
              <th className="px-4 py-2 font-medium">Machine</th>
              <th className="px-4 py-2 font-medium">Region</th>
              <th className="px-4 py-2 font-medium">Status</th>
              <th
                className="px-4 py-2 font-medium text-right"
                title="How often Manifold asked the cloud for this machine. It asks again when none is free."
              >
                Tries
              </th>
              <th className="px-4 py-2 font-medium text-right">Rate</th>
              <th className="px-4 py-2 font-medium text-right">Ran for</th>
              <th className="px-4 py-2 font-medium text-right">Cost</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {rows.map((l) => (
              <LaunchRow key={l.id} launch={l} gpu={(type) => gpu(type, l.provider)} />
            ))}
            {rows.length === 0 && (
              <tr>
                <td
                  colSpan={8}
                  className="px-4 py-8 text-center text-sm text-zinc-500"
                >
                  {launches
                    ? "No launches yet."
                    : error
                      ? "The launches could not be loaded, so what is here is not known."
                      : "Loading launches..."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <ShowOlder
        shown={rows.length}
        of={launches?.length ?? 0}
        what="launches"
        onMore={() => setShown((n) => n + MORE)}
      />
    </div>
  );
}

function LaunchRow({
  launch: l,
  gpu,
}: {
  launch: Launch;
  gpu: (type: string) => string;
}) {
  const where = useWhere();
  const [open, setOpen] = useState(false);

  // Wall clock between two timestamps the record HAS. When there is no end
  // time, Manifold never observed one, and substituting "now" is exactly the
  // bug this ledger used to ship: a failed launch's runtime (and cost) grew
  // forever. Say "unknown" and let the summary above bound it.
  const runtimeSeconds =
    l.launched_at && l.terminated_at
      ? Math.max(
          0,
          (new Date(l.terminated_at).getTime() -
            new Date(l.launched_at).getTime()) /
            1000,
        )
      : null;
  const fellBack =
    l.launched_type && l.launched_type !== l.requested_type && gpu(l.launched_type);
  const script = l.bootstrap?.state === "exited" && l.bootstrap.exit_code !== 0
    ? l.bootstrap : null;

  return (
    <>
      <tr
        onClick={() => setOpen(!open)}
        title={l.error ?? "How it was reached, and how busy its GPU was"}
        className="cursor-pointer hover:bg-zinc-50"
      >
        <td className="px-4 py-2 whitespace-nowrap text-zinc-600">
          {/* A button for the Tab key; its click is the row's. */}
          <button
            type="button"
            aria-expanded={open}
            aria-label="More about this launch"
            className="mr-1.5 inline-block w-2 text-zinc-400"
          >
            {open ? "▾" : "▸"}
          </button>
          {formatDate(l.created_at)}
        </td>
        <td className="px-4 py-2">
          {l.name && <span className="mr-1.5 font-medium text-zinc-900">{l.name}</span>}
          {gpu(l.requested_type)}
          {fellBack && (
            <span className="text-zinc-500">
              {" "}
              (launched {fellBack})
            </span>
          )}
          {l.created_by && (
            <span
              className="ml-1.5 rounded bg-zinc-100 px-1.5 py-0.5 text-[11px] text-zinc-500"
              title="Whose token caused this launch. A job's launch counts for whoever queued the job, a watch's for whoever set the watch. Older rows do not say."
            >
              by {l.created_by}
            </span>
          )}
          {l.purpose && (
            <span className="line-clamp-1 text-xs text-zinc-500" title={l.purpose}>
              for: {l.purpose}
            </span>
          )}
        </td>
        <td className="px-4 py-2 text-zinc-600">{where(l.region)}</td>
        <td className="px-4 py-2">
          <StatusBadge status={l.status} />
          {script && (
            <span className="ml-1.5 whitespace-nowrap text-[11px] text-red-700">
              script failed
            </span>
          )}
        </td>
        <td className="px-4 py-2 text-right text-zinc-600">{l.attempts}</td>
        <td className="px-4 py-2 text-right text-zinc-600">
          {l.hourly_rate_cents != null
            ? `${formatMoney(l.hourly_rate_cents / 100)}/hr`
            : "-"}
        </td>
        <td className="px-4 py-2 text-right tabular-nums text-zinc-600">
          {runtimeSeconds != null ? (
            formatDuration(runtimeSeconds)
          ) : l.launched_at ? (
            <span
              className="text-amber-700"
              title={
                l.status === "active"
                  ? "Still running."
                  : "This machine existed, but Manifold never saw it stop. So its cost is a range, and not in the totals above."
              }
            >
              {l.status === "active" ? "running" : "unknown"}
            </span>
          ) : (
            "-"
          )}
        </td>
        <td
          className="px-4 py-2 text-right tabular-nums text-zinc-900"
          title={
            l.cost.state === "rate_unknown"
              ? "Manifold never recorded what it costs per hour."
              : undefined
          }
        >
          {costWords(l.cost)}
        </td>
      </tr>
      {open && (
        <tr className="bg-zinc-50/60">
          <td colSpan={8} className="px-4 py-3">
            {script && (
              <p className="mb-1.5 break-words text-xs text-red-700">
                The setup script failed (exit {script.exit_code}).{" "}
                {script.reason ?? "Its log gave no reason, or could not be read."}
              </p>
            )}
            {l.error && (
              <p className="mb-1.5 break-words text-xs text-red-700">
                <WithLinks text={l.error} />
              </p>
            )}
            {l.launched_at && (
              <p className="mb-1.5 text-xs text-zinc-500">
                Reached by: {reachedBy(l.connection_mode)}
                {l.filesystem && ` · Filesystem: ${l.filesystem}`}
              </p>
            )}
            {l.launched_at && <UtilizationDetail launch={l} />}
            {!l.launched_at && !l.error && (
              <p className="text-xs text-zinc-500">
                {["failed", "terminated"].includes(l.status)
                  ? "No machine was started."
                  : "There is no machine yet."}
              </p>
            )}
          </td>
        </tr>
      )}
    </>
  );
}

// Asked when the row is opened, and every half minute while the machine runs.
function UtilizationDetail({ launch }: { launch: Launch }) {
  const { data: util, error } = usePolling(
    () => api.launchUtilization(launch.id),
    launch.status === "active" ? 30_000 : ONCE,
  );
  if (!util) {
    return (
      <p className="text-xs text-zinc-500">
        {error
          ? `How busy its GPU was could not be loaded: ${error}`
          : "Loading how busy its GPU was..."}
      </p>
    );
  }
  if (!util.available) {
    return (
      <p className="text-xs text-zinc-500">
        The GPU was not measured during this launch.
      </p>
    );
  }
  return (
    <div className="space-y-1.5 text-xs">
      <p className="font-medium text-zinc-700">{util.verdict}</p>
      {util.hint && (
        <p
          className={
            util.right_size_hint
              ? "rounded bg-amber-50 px-2 py-1 text-amber-800"
              : "text-zinc-500"
          }
        >
          {util.right_size_hint ? "Right-size hint: " : ""}
          {util.hint}
        </p>
      )}
      <p className="text-[11px] text-zinc-400">
        {util.sample_count != null && `From ${counted(util.sample_count, "measurement")}. `}
        Manifold never changes your GPU choice.
      </p>
    </div>
  );
}
