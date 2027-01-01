"use client";

import Link from "next/link";
import { ShowFolder } from "@/components/ShowFolder";
import type { LaunchCost, RescueReport } from "@/lib/api";
import { costWords } from "@/lib/format";
import { inStorage, wroteTo } from "@/lib/jobGoals";

export type Ended = {
  id: string;
  name: string;
  // null: ended with "terminate anyway", which saves nothing.
  rescue: RescueReport | null;
};

// What became of the files of a machine that was ended on this page. Its card
// is gone with it, and "where are my results?" had its answer in the bell only.
export function JustEnded({
  ended,
  costOf,
  onDismiss,
}: {
  ended: Ended[];
  costOf: (id: string) => LaunchCost | undefined;
  onDismiss: (id: string) => void;
}) {
  return ended.map(({ id, name, rescue }) => (
    <p
      key={id}
      data-testid="just-ended"
      className="flex items-start justify-between gap-3 rounded border border-zinc-200 bg-white px-3 py-2 text-sm text-zinc-700"
    >
      <span className="min-w-0 break-words">
        <span className="font-medium text-zinc-900">{name}</span> has ended
        <WhatItCost cost={costOf(id)} />.{" "}
        {whereTheFilesAre(rescue)}
      </span>
      <button
        onClick={() => onDismiss(id)}
        className="shrink-0 text-xs text-zinc-500 underline hover:text-zinc-900"
      >
        Dismiss
      </button>
    </p>
  ));
}

// Nothing while its end is not written down yet, which takes a moment.
function WhatItCost({ cost }: { cost?: LaunchCost }) {
  return cost?.state === "billed" ? <> and cost {costWords(cost)}</> : null;
}

// "/lambda/nfs/data/ephemeral-backup/2027-01-01-ab12/", where it can be looked at.
function SavedTo({ path }: { path: string }) {
  const [at] = wroteTo([path]);
  const shown = <span className="break-all font-mono text-xs">{path}</span>;
  return at ? (
    <Link
      href={inStorage(at.filesystem, at.folders[0])}
      title="Show them on the Storage page"
      className="text-teal-700 hover:underline"
    >
      {shown}
    </Link>
  ) : (
    shown
  );
}

function whereTheFilesAre(rescue: RescueReport | null) {
  if (!rescue) return "Nothing was saved from its disk.";
  if (rescue.files_found === null)
    return `Nobody could look at its disk before that: ${rescue.check_error}`;
  const places = [
    rescue.synced_to,
    rescue.downloaded.length > 0 && rescue.local_dir,
  ].filter((place): place is string => Boolean(place));
  const lost = rescue.unsaved.length + (places.length ? 0 : (rescue.other_files?.count ?? 0));
  const notSaved = lost > 0 && ` ${lost} ${lost === 1 ? "file was" : "files were"} not saved.`;
  if (places.length === 0)
    return notSaved || "There were no files to save on its scratch disk.";
  return (
    <>
      The files of its scratch disk are in{" "}
      {places.map((place, i) => (
        <span key={place}>
          {i > 0 && " and "}
          {place === rescue.synced_to ? (
            <SavedTo path={place} />
          ) : (
            <>
              <span className="font-mono text-xs">{place}</span> on this computer{" "}
              <ShowFolder path={place} className="text-xs underline" />
            </>
          )}
        </span>
      ))}
      .{notSaved}
    </>
  );
}
