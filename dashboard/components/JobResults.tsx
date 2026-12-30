"use client";

import { CopyButton } from "@/components/CopyButton";
import { ShowFolder } from "@/components/ShowFolder";
import type { JobResults, Template } from "@/lib/api";
import { formatBytes } from "@/lib/format";

export type ResultsGoTo = { folder: string; max_gb: number; max_minutes: number };

// Whether what a job writes is copied to this computer. A server never ends, so
// it has no results.
export function CopyResults({
  template,
  to,
  ownMachine,
  checked,
  onChange,
}: {
  template: Template;
  to: ResultsGoTo | null;
  ownMachine: boolean;
  checked: boolean;
  onChange: (on: boolean) => void;
}) {
  if (!to || template.role === "server") return null;
  return (
    <label className="flex items-start gap-2 text-xs text-zinc-600">
      <input
        type="checkbox"
        name="copy_results"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-0.5 rounded border-zinc-300"
      />
      <span>
        Copy its results to this computer when it has succeeded, into{" "}
        <span className="break-all font-mono">{to.folder}</span>. At most {to.max_gb} GB
        and {to.max_minutes} minutes, the smallest files first; everything stays on the
        filesystem as well.
        {ownMachine && " Its machine is ended after that, and costs money until then."}
      </span>
    </label>
  );
}

const files = (n: number) => `${n} file${n === 1 ? "" : "s"}`;

// How that went, on the job's card.
export function ResultsLine({ results, status }: { results: JobResults; status: string }) {
  const { state, left } = results;
  if (state === "wanted") {
    return status === "succeeded" ? (
      <p className="mt-2 text-xs text-zinc-500">Its results will be copied to this computer.</p>
    ) : null;
  }
  if (state === "copying") {
    return (
      <p className="mt-2 text-xs text-zinc-500">
        Copying its results to this computer
        {results.of_files
          ? `: ${formatBytes(results.bytes ?? 0)} of ${formatBytes(results.of_bytes ?? 0)}, ${results.files} of ${files(results.of_files)}`
          : ""}
      </p>
    );
  }
  // That a job failed is said above.
  if (state === "none" && results.error) return null;
  return (
    <div className={`mt-2 text-xs ${left || results.error ? "text-amber-700" : "text-zinc-500"}`}>
      {results.folder && (
        <p>
          {files(results.files ?? 0)} ({formatBytes(results.bytes ?? 0)}) on this computer:{" "}
          <span className="break-all font-mono">{results.folder}</span>{" "}
          <CopyButton text={results.folder} className="ml-1 underline" />{" "}
          <ShowFolder path={results.folder} className="ml-1 underline" />
        </p>
      )}
      {left && (
        <p title={left.named.join("\n")}>
          {files(left.files)} ({formatBytes(left.bytes)}) only on the filesystem: {left.why}
        </p>
      )}
      {results.error && <p>Its results were not all copied: {results.error}</p>}
      {state === "none" && <p>It changed no files on its filesystem.</p>}
    </div>
  );
}
