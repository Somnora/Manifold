"use client";

import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import { api, LAMBDA_PROVIDER, type Launch } from "@/lib/api";
import { endAnyway } from "@/lib/endAnyway";
import { usePointed } from "@/lib/useIntoView";
import { ONCE, usePolling } from "@/lib/usePolling";
import { Asked } from "@/components/Asked";
import { LaunchForm, type Choice } from "@/components/LaunchForm";
import { WithLinks } from "@/components/WithLinks";
import { InstanceCard } from "@/components/InstanceCard";
import { SilentClouds } from "@/components/SilentClouds";
import { StartingUp } from "@/components/StartingUp";
import { JustEnded, type Ended } from "@/components/JustEnded";
import { TurnedOff } from "@/components/TurnedOff";
import { StatusBadge } from "@/components/Badge";
import { WatchPanel, type Wanted } from "@/components/WatchPanel";
import { ClusterPanel } from "@/components/ClusterPanel";
import { Onboarding } from "@/components/Onboarding";
import {
  useSpendSummary,
  OrphanedSpendAlert,
  SpendTotalLink,
} from "@/components/SpendSummary";
import { knownBurn } from "@/lib/fleet";
import { formatDate, formatMoney } from "@/lib/format";
import { useGpuWords, useWhere } from "@/lib/gpuWords";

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
  const gpu = useGpuWords();
  const instances = data?.instances ?? [];
  const silentClouds = data?.clouds_not_answering ?? [];
  const launches = data?.launches ?? [];

  // First run: no key, nothing ever launched, and the walkthrough not yet
  // finished or skipped. All three matter. Checking only the key would greet
  // someone who deliberately removed it; checking only the launch history
  // would greet a real install that is currently in demo mode, which reads
  // from a different database. `onboardingDone` is null (unknown) at first so the
  // wizard cannot flash on screen before the answer arrives.
  const { data: saved } = usePolling(() => api.preferences(), ONCE);
  const [finished, setFinished] = useState(false);
  const guide = saved?.preferences.onboarding;
  const onboardingDone =
    finished || (guide ? guide.completed || guide.dismissed_at !== "" : null);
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
  // The cloud that was set up in the launch form: it stays chosen there.
  const [connected, setConnected] = useState<string>();

  // Launches still working their way toward an instance card. One whose machine
  // is on the page already shows there how far it is, and not a second time.
  const underWay = launches.filter((l) => IN_FLIGHT.includes(l.status));
  const costOf = (id: string) => launches.find((l) => l.lambda_instance_id === id)?.cost;
  const startOf = (id: string) => underWay.find((l) => l.lambda_instance_id === id);
  const inFlight = underWay.filter(
    (l) => !instances.some((i) => i.id === l.lambda_instance_id),
  );
  // Recent failures stay visible until dismissed or until the same was launched
  // after all: never fail silently. Recent when the list was read, which is every
  // two seconds. A machine that never came up has failed 40 minutes after it was
  // asked for: the time of the failure counts.
  const readAt = lastSuccess?.getTime() ?? 0;
  const failed = launches.filter(
    (l) =>
      l.status === "failed" &&
      !dismissed.has(l.id) &&
      !l.launched_since &&
      readAt - new Date(l.failed_at ?? l.created_at).getTime() < RECENT_FAILURE_WINDOW_MS,
  );

  // The GPU somebody wants to be told about; with empty names when they said
  // only that theirs is not free.
  const [wanted, setWanted] = useState<Wanted | null>(null);
  // What a watch found or a launch that failed asked for, to launch it now.
  const [choice, setChoice] = useState<Choice | null>(null);
  const form = useRef<HTMLElement>(null);
  function fillIn(chosen: Choice) {
    setChoice(chosen);
    form.current?.scrollIntoView({ block: "start", behavior: "smooth" });
  }

  // What comes of a launch stands above the form that started it, where
  // somebody at the form may not see it.
  const pending = useRef<HTMLElement>(null);
  const [launched, setLaunched] = useState(0);
  const somethingPending = inFlight.length + failed.length > 0;
  useEffect(() => {
    if (launched && somethingPending)
      pending.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [launched, somethingPending]);

  // The machine or the watch that a notification is about.
  const [pointed, point] = usePointed();

  return (
    <div className="space-y-6">
      <Asked answers={{ machine: point, watch: point }} />
      {guided && onboardingDone === false && setup && (
        <Onboarding
          envPath={setup.env_path}
          demoCommand={setup.demo_command}
          demoUrl={setup.demo_url}
          onSetupChanged={() => {
            refreshSetup();
            setSetupChanges((n) => n + 1);
          }}
          onFinished={() => setFinished(true)}
        />
      )}
      {setup && !setup.mock && !anyCloudConfigured && (
        <div className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <span className="font-medium">No cloud is set up yet:</span> connect
          one below to rent a GPU. A small model also{" "}
          <Link href="/models?action=runner" className="font-medium underline">
            runs on this computer
          </Link>
          , without a cloud and for free.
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
      {error && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
          {error}
          {stale && lastSuccess && (
            <span className="mt-1 block font-medium">
              Everything below is a snapshot from{" "}
              {lastSuccess.toLocaleTimeString()}, NOT live. Machines may
              have changed (or been terminated) since. Until Manifold answers
              again, only your cloud&apos;s own console shows what is billing.
            </span>
          )}
        </p>
      )}

      <section className="space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-x-6 gap-y-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
            Running machines
          </h2>
          <div className="flex flex-wrap items-start justify-end gap-x-6 gap-y-2 text-sm">
            <span className="text-zinc-500">
              {/* The historical total beside it is NOT derived here: it comes
                  from /spend/summary, the only place the cost formula lives. */}
              {silentClouds.length > 0 ? "Known cost now" : "Cost now"}:{" "}
              <span className="font-medium tabular-nums text-zinc-900">
                {data ? `${formatMoney(knownBurn(data))}/hr` : ""}
              </span>
            </span>
            {/* Nothing while the backend has not answered: a reassuring $0 that
                turns out to be $400 is worse than a blank. */}
            {spend && <SpendTotalLink summary={spend} />}
          </div>
        </div>
        {data && <SilentClouds fleet={data} />}
        {data && <TurnedOff fleet={data} onChanged={refresh} />}
        <JustEnded
          ended={ended}
          costOf={costOf}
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
                  ? "No machines running."
                  : "No machines running. Nothing is billing."}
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
                starting={startOf(i.id)}
                cost={costOf(i.id)}
                pointed={pointed}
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

      {(inFlight.length > 0 || failed.length > 0) && (
        <section ref={pending} className="space-y-3">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
            {inFlight.length > 0 ? "Pending launches" : "Failed launches"}
          </h2>
          {inFlight.map((l) => (
            <PendingLaunchCard
              key={l.id}
              launch={l}
              gpu={gpu(l.requested_type, l.provider)}
              onChanged={refresh}
            />
          ))}
          {failed.map((l) => (
            <FailedLaunchCard
              key={l.id}
              launch={l}
              gpu={gpu(l.requested_type, l.provider)}
              onWatch={setWanted}
              onAgain={() =>
                fillIn({
                  provider: l.provider || LAMBDA_PROVIDER,
                  type: l.requested_type,
                  region: l.region,
                  filesystem: l.filesystem ?? "",
                })
              }
              onDismiss={() => setDismissed((prev) => new Set(prev).add(l.id))}
            />
          ))}
        </section>
      )}

      <section ref={form}>
        <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Launch a machine
        </h2>
        <LaunchForm
          key={setupChanges}
          machines={instances.map((i) => `${i.id} ${i.status}`).sort().join()}
          first={connected}
          noneFree={failed.filter((l) => l.found_no_gpu).map((l) => l.id).join()}
          choice={choice}
          onLaunched={() => {
            setLaunched((n) => n + 1);
            refresh();
          }}
          onConnected={(cloud) => {
            setConnected(cloud);
            setChoice(null);      // the new form begins with that cloud
            refreshSetup();
            setSetupChanges((n) => n + 1);
          }}
          onWatch={() => setWanted({ type: "", region: "" })}
        />
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
          More ways to get a GPU
        </h2>
        <WatchPanel
          key={`${setupChanges} ${wanted?.type} ${wanted?.region}`}
          want={wanted}
          pointed={pointed}
          onLaunch={(found) =>
            fillIn({
              provider: found.provider || LAMBDA_PROVIDER,
              type: found.instance_type,
              region: found.region ?? "",
              filesystem: found.filesystem,
            })
          }
        />
        <ClusterPanel key={`w${setupChanges}`} />
      </section>
    </div>
  );
}

function PendingLaunchCard({
  launch,
  gpu,
  onChanged,
}: {
  launch: Launch;
  gpu: string;
  onChanged: () => void;
}) {
  const where = useWhere();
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
  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <StatusBadge status={launch.status} />
          <span className="text-sm font-medium">
            {gpu} in {where(launch.region)}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {launch.attempts > 1 && (
            <span className="text-xs text-zinc-500">asked {launch.attempts} times</span>
          )}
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
      <StartingUp launch={launch} />
      {refused && <p className="mt-2 text-xs text-red-700">{refused}</p>}
    </div>
  );
}

function FailedLaunchCard({
  launch,
  gpu,
  onDismiss,
  onAgain,
  onWatch,
}: {
  launch: Launch;
  gpu: string;
  onDismiss: () => void;
  onAgain: () => void;
  onWatch: (wanted: Wanted) => void;
}) {
  const where = useWhere();
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 p-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <StatusBadge status="failed" />
          <span className="text-sm font-medium">
            {gpu} in {where(launch.region)}
          </span>
          <span className="text-xs text-zinc-500">
            after {launch.attempts} attempt{launch.attempts === 1 ? "" : "s"}
            {launch.failed_at && `, ${formatDate(launch.failed_at)}`}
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
        <p className="mt-2 text-xs text-red-800">
          <WithLinks text={launch.error} />
        </p>
      )}
      <div className="mt-2 flex flex-wrap gap-2 text-xs font-medium text-red-800">
        <button
          onClick={onAgain}
          title="Puts its GPU, region and filesystem into the form below. Limits, purpose and a setup script are to be given again."
          className="rounded border border-red-300 bg-white px-3 py-1 hover:bg-red-100"
        >
          Fill in the form again
        </button>
        {launch.found_no_gpu && (launch.provider ?? LAMBDA_PROVIDER) === LAMBDA_PROVIDER && (
          <button
            onClick={() =>
              onWatch({ type: launch.requested_type, region: launch.region })
            }
            className="rounded border border-red-300 bg-white px-3 py-1 hover:bg-red-100"
          >
            Tell me when one is free
          </button>
        )}
      </div>
    </div>
  );
}
