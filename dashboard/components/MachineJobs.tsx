import Link from "next/link";
import { jobTitle } from "@/lib/jobGoals";

export type MachineJob = { id: string; template: string; status: string };

const SHOWN = 3;

// What runs on a machine and what waits for it, each a way to that job.
export function MachineJobs({ jobs }: { jobs: MachineJob[] }) {
  const links = (says: string, some: MachineJob[]) =>
    some.length > 0 && (
      <span>
        {says}{" "}
        {some.slice(0, SHOWN).map((job, i) => (
          <span key={job.id}>
            {i > 0 && ", "}
            <Link
              href={`/jobs?job=${encodeURIComponent(job.id)}`}
              title={`Show the job ${job.id}`}
              className="text-teal-700 hover:underline"
            >
              {jobTitle(job.template)}
            </Link>
          </span>
        ))}
        {some.length > SHOWN && ` and ${some.length - SHOWN} more`}
      </span>
    );
  return (
    <p className="mt-1 flex flex-wrap gap-x-3 text-xs text-zinc-500">
      {links("Running here:", jobs.filter((job) => job.status === "running"))}
      {links("Waiting for this machine:", jobs.filter((job) => job.status === "queued"))}
    </p>
  );
}

// What ending a machine ends with it, for the question before. "" when nothing runs.
export function whatStops(jobs: MachineJob[]): string {
  const running = jobs.filter((job) => job.status === "running");
  if (running.length === 0) return "";
  const names = running.slice(0, SHOWN).map((job) => `“${jobTitle(job.template)}”`);
  const more = running.length > SHOWN ? ` and ${running.length - SHOWN} more` : "";
  return `${running.length === 1 ? "A job is" : `${running.length} jobs are`} still running and would be stopped: ${names.join(", ")}${more}.`;
}
