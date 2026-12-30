"use client";

import { useCallback, useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { uploadFile } from "@/lib/uploads";
import { usePolling } from "@/lib/usePolling";
import { Badge } from "@/components/Badge";
import { UploadFolderButton } from "@/components/UploadFolderButton";
import { UploadList } from "@/components/UploadList";
import { formatBytes, formatDate } from "@/lib/format";

// Live view of what the instance is producing, plus the file bridge:
// upload local files to the box and download outputs back, all over the
// managed SSH connection (works in every region; no S3 keys needed).
export function RecentFiles({ instanceId }: { instanceId: string }) {
  const load = useCallback(
    () => api.recentFiles(instanceId),
    [instanceId],
  );
  const { data, error, refresh } = usePolling(load, 5000);
  const fileInput = useRef<HTMLInputElement>(null);
  const [dest, setDest] = useState("inbox/");
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState("");
  const [downloadError, setDownloadError] = useState("");

  async function onUpload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    setNotice("");
    for (const file of Array.from(files)) {
      try {
        const result = await uploadFile(instanceId, file, dest);
        setNotice(
          result
            ? `Uploaded ${file.name} (${formatBytes(result.bytes)}) to ${result.path}`
            : `Stopped ${file.name}. Nothing of it is left on the machine.`,
        );
      } catch {
        // UploadList says why.
      }
    }
    refresh();
    setUploading(false);
    if (fileInput.current) fileInput.current.value = "";
  }

  function absolutePath(f: { root: string; path: string }): string {
    return f.root === "ephemeral"
      ? `/workspace/ephemeral/${f.path}`
      : `/lambda/nfs/${f.path}`;
  }

  // Downloads mint a single-use nonce first (api.startDownload): a plain
  // href cannot carry the Authorization header, and the long-lived token
  // must never appear in a URL.
  async function download(url: string) {
    setDownloadError("");
    try {
      await api.startDownload(url);
    } catch (err) {
      setDownloadError(err instanceof ApiError ? err.message : String(err));
    }
  }

  const files = data?.files ?? [];
  // "Nothing" is only true when everything was looked at.
  const missing = [
    data?.truncated && "there are too many files to look at all of them",
    data?.unreadable_folders &&
      `${data.unreadable_folders} ${
        data.unreadable_folders === 1 ? "folder" : "folders"
      } cannot be read`,
  ]
    .filter(Boolean)
    .join(", and ");

  return (
    <div className="mt-3 rounded border border-zinc-100 bg-zinc-50 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-zinc-500">
          Recent files (last {data?.hours ?? 24}h)
          {missing && ` (not all: ${missing})`}
        </p>
        <div className="flex items-center gap-2">
          <input
            className="w-32 rounded border border-zinc-300 bg-white px-2 py-1 font-mono text-xs"
            value={dest}
            onChange={(e) => setDest(e.target.value)}
            aria-label="Folder to upload to"
            title="Destination on the persistent filesystem (or absolute path)"
          />
          <input
            ref={fileInput}
            type="file"
            multiple
            className="hidden"
            onChange={(e) => onUpload(e.target.files)}
          />
          <button
            onClick={() => fileInput.current?.click()}
            disabled={uploading}
            className="rounded bg-zinc-900 px-3 py-1 text-xs font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
          >
            {uploading ? "Uploading..." : "Upload files"}
          </button>
          <UploadFolderButton
            instanceId={instanceId}
            dest={dest}
            className="rounded border border-zinc-300 bg-white px-3 py-1 text-xs font-medium hover:bg-zinc-100 disabled:opacity-50"
            onNotice={(said) => {
              setNotice(said);
              if (said) refresh();
            }}
          />
        </div>
      </div>
      <UploadList instanceId={instanceId} />
      {notice && <p className="mt-1 text-xs text-emerald-700">{notice}</p>}
      {downloadError && (
        <p className="mt-1 text-xs text-red-700">{downloadError}</p>
      )}

      {error && <p className="mt-2 text-xs text-amber-700">Files: {error}</p>}
      {files.length === 0 ? (
        !error && (
          <p className="mt-2 text-xs text-zinc-400">
            {!data
              ? "Loading..."
              : missing
                ? "Nothing found in what could be looked at."
                : `Nothing written in the last ${data.hours} hours.`}
          </p>
        )
      ) : (
        <ul className="mt-2 max-h-48 overflow-y-auto">
          {files.map((f) => (
            <li
              key={`${f.root}:${f.path}`}
              className="flex items-center justify-between gap-3 py-0.5 font-mono text-xs text-zinc-700"
            >
              <span className="flex min-w-0 items-center gap-2">
                <Badge
                  label={f.root === "persistent" ? "filesystem" : "scratch"}
                  tone={f.root === "persistent" ? "green" : "amber"}
                />
                <span className="truncate">{f.path}</span>
              </span>
              <span className="flex shrink-0 items-center gap-2 text-zinc-400">
                <span>
                  {formatBytes(f.size_bytes)} · {formatDate(f.modified)}
                </span>
                <button
                  onClick={() =>
                    download(api.downloadUrl(instanceId, absolutePath(f)))
                  }
                  className="rounded border border-zinc-300 bg-white px-1.5 py-0.5 text-zinc-600 hover:bg-zinc-100"
                >
                  Download
                </button>
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
