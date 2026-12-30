import { WithLinks } from "@/components/WithLinks";
import { LAMBDA_PROVIDER, type Launch } from "@/lib/api";
import { cloudName } from "@/lib/format";

// How far a launch is: on its own card while the cloud looks for a machine, and
// on the machine's card once there is one (Phase 531).
export function StartingUp({ launch }: { launch: Launch }) {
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
    <>
      {booting && (
        <div className="mt-2">
          <div className="flex items-center justify-between text-xs text-amber-800">
            <span>Booting on {cloudName(launch.provider ?? LAMBDA_PROVIDER)}</span>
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
            Large machines can take 15 to 40 minutes to start. You can leave
            this page.
          </p>
        </div>
      )}
      {!booting && launch.phase_detail && (
        <p className="mt-2 text-xs text-amber-800">{launch.phase_detail}</p>
      )}
      {launch.error && (
        <p className="mt-2 text-xs text-amber-800">
          <WithLinks text={launch.error} />
        </p>
      )}
    </>
  );
}

function mmss(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
