"use client";

import Link from "next/link";

import { type Fleet } from "@/lib/api";
import { GoogleSignIn } from "@/components/GoogleSignIn";
import { WithLinks } from "@/components/WithLinks";
import { cloudName, formatDate, formatMoney } from "@/lib/format";
import { useGpuWords, useWhere } from "@/lib/gpuWords";
import { useCloudsSetUp, useUsualCloud } from "@/lib/useClouds";

// Clouds that did not say what they are running, above the list of instances.
//
// A cloud that failed used to be left out without a word, and the page went
// on to say "No instances running. Nothing is billing." while one was.
// The default cloud was chosen once and is forgotten. Agents that name none are
// all sent there, and to somebody who uses another cloud by now nothing said so.
function DefaultNote({ provider }: { provider: string }) {
  const usual = useUsualCloud();
  const setUp = useCloudsSetUp() ?? {};
  const another = Object.keys(setUp).some((cloud) => setUp[cloud] && cloud !== provider);
  if (usual !== provider || !another) return null;
  return (
    <p>
      It is your default cloud, so a launch that names no cloud, for example an
      agent&apos;s, is refused until it answers.{" "}
      <Link href="/settings?tab=cloud#default-cloud" className="underline">
        Choose another default cloud
      </Link>
    </p>
  );
}

export function SilentClouds({ fleet }: { fleet: Fleet }) {
  const where = useWhere();
  const gpu = useGpuWords();
  return fleet.clouds_not_answering.map((cloud) => {
    const shown = fleet.instances.filter(
      (box) => box.as_of && box.provider === cloud.provider,
    ).length;
    // Loud only when something of ours may be billing there. An expired login
    // to a cloud nobody uses stays a note.
    const alarming = shown + cloud.on_record.length > 0;
    return (
      <div
        key={cloud.provider}
        role="status"
        data-testid="silent-cloud"
        className={`space-y-1 rounded border px-4 py-3 text-sm ${
          alarming
            ? "border-amber-300 bg-amber-50 text-amber-900"
            : "border-zinc-200 bg-zinc-50 text-zinc-600"
        }`}
      >
        <p>
          <span className="font-medium">
            {cloudName(cloud.provider)} did not say what is running there.
          </span>{" "}
          {cloud.last_answer_at
            ? `Its last answer is from ${formatDate(cloud.last_answer_at)}` +
              (shown > 0 ? " and is shown below." : ".")
            : "It has not answered since Manifold was started."}
          {alarming && " Whatever runs there goes on billing."}
        </p>
        {cloud.on_record.length > 0 && (
          <p>
            Launched there and not seen to end:{" "}
            {cloud.on_record
              .map(
                (box) =>
                  `${gpu(box.instance_type, cloud.provider)} in ${where(box.region)}` +
                  (box.hourly_rate_usd == null
                    ? ""
                    : ` at ${formatMoney(box.hourly_rate_usd)}/hr`),
              )
              .join(", ")}
            .
          </p>
        )}
        <p className="break-words text-xs opacity-80">
          <WithLinks text={cloud.problem} />
        </p>
        <DefaultNote provider={cloud.provider} />
        {cloud.provider === "gcp" && <GoogleSignIn />}
      </div>
    );
  });
}
