"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { api, type Launch } from "@/lib/api";
import { endAnyway } from "@/lib/endAnyway";
import { usePolling } from "@/lib/usePolling";
import { LaunchForm } from "@/components/LaunchForm";
import { InstanceCard } from "@/components/InstanceCard";
import { SilentClouds } from "@/components/SilentClouds";
import { JustEnded, type Ended } from "@/components/JustEnded";
import { TurnedOff } from "@/components/TurnedOff";
import { StatusBadge } from "@/components/Badge";
import { WatchPanel } from "@/components/WatchPanel";
import { ClusterPanel } from "@/components/ClusterPanel";
import { VisualTaskGraph } from "@/components/VisualTaskGraph";
import { FleetPanel } from "@/components/FleetPanel";
import { Onboarding } from "@/components/Onboarding";
import {
  useSpendSummary,
  OrphanedSpendAlert,
  SpendTotalLink,
} from "@/components/SpendSummary";
import { knownBurn } from "@/lib/fleet";
import { formatMoney } from "@/lib/format";

const IN_FLIGHT = ["launching", "retrying", "booting"];
const RECENT_FAILURE_WINDOW_MS = 15 * 60 * 1000;

export default function InstancesPage() {
  const [dismissed, setDismissed] = useState<Set<string>>(new Set());
  const [ended, setEnded] = useState<Ended[]>([]);

  const { data, error, stale, lastSuccess, refresh } = usePolling(async () => {
    const [fleet, launches] = await Promise.all([api.fleet(), api.launches()]);
    return { ...fleet, launches };
  }, 2000);

  const { data: setup, refresh: refreshSetup } = usePolling(
    () => api.settingsStatus(),
    10000,
  );
  // Spend is the backend's number, polled slowly (see SpendSummary).
  const { data: spend } = useSpendSummary();
  // Cheap polls that only decide whether the view-only panels below are worth
  // mounting (see the gating note near the render). The panels do their own
  // finer-grained polling once they mount.
  const { data: taskList } = usePolling(api.tasks, 8000);

  const instances = data?.instances ?? [];
  const silentClouds = data?.clouds_not_answering ?? [];
  const launches = data?.launches ?? [];

  // First run: no key, nothing ever launched, and the walkthrough not yet
  // finished or skipped. All three matter. Checking only the key would greet
  // someone who deliberately removed it; checking only the launch history
  // would greet a real install that is currently in demo mode, which reads
  // from a different database. `onboardingDone` starts null (unknown) so the
  // wizard cannot flash on screen before the answer arrives.
  const [onboardingDone, setOnboardingDone] = useState<boolean | null>(null);
  useEffect(() => {
    api
      .preferences()
      .then(({ preferences: { onboarding } }) =>
        setOnboardingDone(onboarding.completed || onboarding.dismissed_at !== ""),
      )
      .catch(() => setOnboardingDone(true)); // unreachable backend: stay quiet
  }, []);
  const anyCloudConfigured = Boolean(
    setup?.lambda_configured ||
      setup?.gcp_configured ||
      setup?.shadeform_configured,
  );
  const firstRun =
    onboardingDone === false &&
    setup !== null &&
    !setup.mock &&
    !anyCloudConfigured &&
    launches.length === 0;
  // It stays until it is finished or skipped. Its second step saves the key,
  // and with that this is no first run any more: the guide was gone ten seconds
  // later, before the limits were set.
  const [guided, setGuided] = useState(false);
  if (firstRun && !guided) setGuided(true);
  // A new form asks at once what the new key gives.
  const [setupChanges, setSetupChanges] = useState(0);

  // Gates for the pure-view panels: only render them when they have something
  // to show, so the default (empty/mock) screen isn't three big empty boxes.
  const hasTasks = (taskList?.length ?? 0) > 0;
  // The fleet panel keys off INSTANCES, not launches: it reports on boxes that
  // exist, and a launch is only a request for one.
  const hasFleet = instances.some((i) => i.status === "active");

  // Launches still working their way toward an instance card.
  const inFlight = launches.filter((l) => IN_FLIGHT.includes(l.status));
  // Recent failures stay visible until dismissed: never fail silently.
  // Recent when the list was read, which is every two seconds.
  const readAt = lastSuccess?.getTime() ?? 0;
  const failed = launches.filter(
    (l) =>
      l.status === "failed" &&
      !dismissed.has(l.id) &&
      readAt - new Date(l.created_at).getTime() < RECENT_FAILURE_WINDOW_MS,
  );

  return (
    <div className="space-y-6">
      {guided && onboardingDone === false && setup && (
        <Onboarding
          envPath={setup.env_path}
          demoCommand={setup.demo_command}
          demoUrl={setup.demo_url}
          onSetupChanged={() => {
            refreshSetup();
            setSetupChanges((n) => n + 1);
          }}
          onFinished={() => setOnboardingDone(true)}
        />
      )}
      {setup && !setup.mock && !anyCloudConfigured && (
        <div className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <span className="font-medium">No cloud provider key yet:</span> add a
          Lambda, Google Cloud, or Shadeform credential in{" "}
          <Link href="/settings" className="font-medium underline">
            Settings
          </Link>{" "}
          to launch cloud GPUs, or open{" "}
          <Link href="/models?action=runner" className="font-medium underline">
            Models page
          </Link>{" "}
          to serve local MLX / llama.cpp models on this machine at $0/hr.
        </div>
      )}
      {setup?.demo && (
        <div className="rounded-lg border border-zinc-300 bg-zinc-100 px-4 py-3 text-xs text-zinc-600">
          This is the demo: the machines and the history are invented, and no
          GPU is paid for. Agents and models found on this computer are the real
          ones.{" "}
          {setup.demo_of_the_app
            ? "It ends when you quit Manifold, or in Manifold under Settings."
            : "Ctrl+C in the terminal that started it ends it."}
        </div>
      )}
      {setup?.mock && !setup.demo && (
        <div className="rounded-lg border border-zinc-300 bg-zinc-100 px-4 py-3 text-xs text-zinc-600">
          Mock mode: demo catalog, zero spend. Real GPUs need the backend
          started without MANIFOLD_MOCK=1 and a key in{" "}
          <Link href="/settings" className="underline">
            Settings
          </Link>
          .
        </div>
      )}
      {spend && <OrphanedSpendAlert summary={spend} linkToInstances={false} />}
      <div className="flex flex-wrap items-start justify-end gap-x-6 gap-y-2 text-sm">
        <span className="text-zinc-500">
          {/* The historical total beside it is NOT derived here: it comes
              from /spend/summary, the only place the cost formula lives. */}
          {silentClouds.length > 0 ? "Known burn" : "Current burn"}:{" "}
          <span className="font-medium tabular-nums text-zinc-900">
            {data ? `${formatMoney(knownBurn(data))}/hr` : ""}
          </span>
        </span>
        {/* Nothing while the backend has not answered: a reassuring $0 that
            turns out to be $400 is worse than a blank. */}
        {spend && <SpendTotalLink summary={spend} />}
      </div>

      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Launch an instance
        </h2>
        <LaunchForm key={setupChanges} onLaunched={refresh} />
      </section>

      {error && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
          {stale && lastSuccess && (
            <span className="mt-1 block font-medium">
              Everything below is a snapshot from{" "}
              {lastSuccess.toLocaleTimeString()}, NOT live. Instances may
              have changed (or been terminated) since; check the Lambda
              console for current billing truth until the backend is back.
            </span>
          )}
        </p>
      )}

      {(inFlight.length > 0 || failed.length > 0) && (
        <section className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
            Pending launches
          </h2>
          {inFlight.map((l) => (
            <PendingLaunchCard key={l.id} launch={l} onChanged={refresh} />
          ))}
          {failed.map((l) => (
            <FailedLaunchCard
              key={l.id}
              launch={l}
              onDismiss={() => setDismissed((prev) => new Set(prev).add(l.id))}
            />
          ))}
        </section>
      )}

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Running instances
        </h2>
        {data && <SilentClouds fleet={data} />}
        {data && <TurnedOff fleet={data} onChanged={refresh} />}
        <JustEnded
          ended={ended}
          onDismiss={(id) => setEnded((all) => all.filter((x) => x.id !== id))}
        />
        {instances.length === 0 ? (
          <p className="rounded-lg border border-dashed border-zinc-300 p-6 text-center text-sm text-zinc-500">
            {/* "Nothing is billing" only when every cloud has said so. */}
            {!data
              ? error
                ? "Not known: the backend has not answered yet."
                : "Asking the clouds what is running..."
              : silentClouds.length > 0
                ? "Nothing else is known to be running."
                : data.turned_off.length > 0
                  ? "No instances running."
                  : "No instances running. Nothing is billing."}
          </p>
        ) : (
          // Stale = the backend stopped answering: grey the cards and block
          // interaction so a snapshot can't be mistaken for live instances.
          <div
            className={`space-y-3 ${stale ? "pointer-events-none opacity-40" : ""}`}
          >
            {instances.map((i) => (
              <InstanceCard
                key={i.id}
                instance={i}
                onChanged={refresh}
                onEnded={(rescue) =>
                  setEnded((all) => [
                    { id: i.id, name: i.name || i.id, rescue },
                    ...all.filter((x) => x.id !== i.id),
                  ])
                }
              />
            ))}
          </div>
        )}
      </section>

      {/* GPU workspaces — always shown: the legacy cluster-shaped API now
          launches one instance whose GPUs can work together locally. */}
      <section>
        <ClusterPanel key={`w${setupChanges}`} />
      </section>

      {/* The task graph and live telemetry are pure views. Mount each only
          when it has data; otherwise show a compact single-line placeholder so
          the empty/mock screen reads as intentional, not broken. */}
      {/* items-start, not the default stretch: these two are independent
          panels, and letting the shorter one inherit the taller one's height
          is what left the telemetry panel as one small tile floating in a
          column of dead space. */}
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
        {hasTasks ? (
          <VisualTaskGraph />
        ) : (
          <p className="rounded-xl border border-dashed border-zinc-300 bg-zinc-50 px-4 py-3 text-xs text-zinc-500">
            Agent task graph appears here when jobs or workspace tasks run.
          </p>
        )}
        {hasFleet ? (
          <FleetPanel instances={instances} />
        ) : (
          <p className="rounded-xl border border-dashed border-zinc-300 bg-zinc-50 px-4 py-3 text-xs text-zinc-500">
            Running instances and their GPU load appear here.
          </p>
        )}
      </div>

      <section>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Capacity watches
        </h2>
        <WatchPanel key={setupChanges} />
      </section>
    </div>
  );
}

function mmss(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function PendingLaunchCard({
  launch,
  onChanged,
}: {
  launch: Launch;
  onChanged: () => void;
}) {
  const [cancelling, setCancelling] = useState(false);
  const [refused, setRefused] = useState("");
  // Once there is a machine, its own card ends it.
  const canCancel = launch.status === "launching" || launch.status === "retrying";
  async function cancel() {
    setCancelling(true);
    setRefused("");
    try {
      await endAnyway(launch.id, (owner) => api.cancelLaunch(launch.id, owner));
      onChanged();
    } catch (err) {
      setRefused(err instanceof Error ? err.message : String(err));
    } finally {
      setCancelling(false);
    }
  }
  const booting =
    launch.phase === "waiting_for_active" &&
    launch.boot_elapsed_seconds != null &&
    launch.boot_timeout_seconds != null;
  const pct = booting
    ? Math.min(
        100,
        (launch.boot_elapsed_seconds! / launch.boot_timeout_seconds!) * 100,
      )
    : 0;
  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <StatusBadge status={launch.status} />
          <span className="text-sm font-medium">
            {launch.requested_type} in {launch.region}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-zinc-500">attempt {launch.attempts}</span>
          {canCancel && (
            <button
              onClick={cancel}
              disabled={cancelling}
              className="rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-600 hover:bg-white disabled:opacity-50"
            >
              {cancelling ? "Cancelling..." : "Cancel launch"}
            </button>
          )}
        </div>
      </div>
      {booting && (
        <div className="mt-2">
          <div className="flex items-center justify-between text-xs text-amber-800">
            <span>Booting on Lambda</span>
            <span className="tabular-nums">
              {mmss(launch.boot_elapsed_seconds!)} /{" "}
              {mmss(launch.boot_timeout_seconds!)}
            </span>
          </div>
          <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-amber-200">
            <div
              className="h-full rounded-full bg-amber-500 transition-all"
              style={{ width: `${pct}%` }}
            />
          </div>
          <p className="mt-1 text-[11px] text-amber-700">
            Large GPU instances can take 15-40 minutes to boot. Safe to leave
            this running.
          </p>
        </div>
      )}
      {!booting && launch.phase_detail && (
        <p className="mt-2 text-xs text-amber-800">{launch.phase_detail}</p>
      )}
      {launch.error && (
        <p className="mt-2 text-xs text-amber-800">{launch.error}</p>
      )}
      {refused && <p className="mt-2 text-xs text-red-700">{refused}</p>}
    </div>
  );
}

function FailedLaunchCard({
  launch,
  onDismiss,
}: {
  launch: Launch;
  onDismiss: () => void;
}) {
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <StatusBadge status="failed" />
          <span className="text-sm font-medium">
            {launch.requested_type} in {launch.region}
          </span>
          <span className="text-xs text-zinc-500">
            after {launch.attempts} attempt{launch.attempts === 1 ? "" : "s"}
          </span>
        </div>
        <button
          onClick={onDismiss}
          className="rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-600 hover:bg-white"
        >
          Dismiss
        </button>
      </div>
      {launch.error && (
        <p className="mt-2 text-xs text-red-800">{launch.error}</p>
      )}
    </div>
  );
}
