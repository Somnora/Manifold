"use client";

import { formatBytes } from "@/lib/format";
import { dismissUpload, stopUpload, useUploads } from "@/lib/uploads";

// The uploads to one instance, or to the filesystem of a storageId(), that are
// under way, and those that failed.
export function UploadList({ instanceId }: { instanceId: string }) {
  const uploads = useUploads(instanceId);
  return uploads.map((u) => (
    <div key={u.id} className="mt-2 text-xs text-zinc-600">
      <div className="flex items-center gap-3">
        <span className="min-w-0 truncate font-mono">{u.name}</span>
        {!u.failed && (
          <div
            role="progressbar"
            aria-label={`Upload of ${u.name}`}
            aria-valuemax={u.total}
            aria-valuenow={u.sent ?? undefined}
            className="h-1.5 min-w-16 flex-1 overflow-hidden rounded-full bg-zinc-200"
          >
            <div
              className="h-full rounded-full bg-indigo-500"
              style={{ width: `${((u.sent ?? 0) / (u.total || 1)) * 100}%` }}
            />
          </div>
        )}
        <span className="shrink-0">
          {u.sent !== null && `${formatBytes(u.sent)} of `}
          {formatBytes(u.total)}
        </span>
        {u.sent === u.total && <span className="shrink-0">{u.atEnd}</span>}
        {/* What is being unpacked cannot be taken back. */}
        {!(u.isFolder && u.sent === u.total) && (
          <button
            onClick={() => (u.failed ? dismissUpload(u.id) : stopUpload(u.id))}
            className="shrink-0 rounded border border-zinc-300 bg-white px-1.5 py-0.5 hover:bg-zinc-100"
          >
            {u.failed ? "Dismiss" : "Stop"}
          </button>
        )}
      </div>
      {u.failed ? (
        <p className="mt-1 text-red-700">Not uploaded: {u.problem}</p>
      ) : (
        u.problem && (
          <p className="mt-1 text-amber-700">
            Interrupted: {u.problem.replace(/\.$/, "")}. It goes on where it
            stopped as soon as it can.
          </p>
        )
      )}
    </div>
  ));
}
