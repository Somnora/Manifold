"use client";

import { useEffect, useState } from "react";
import {
  api,
  ApiError,
  LAMBDA_PROVIDER,
  type Filesystem,
  type StoredFile,
} from "@/lib/api";
import { API_BASE } from "@/lib/backend";
import { formatBytes, formatDate } from "@/lib/format";
import { ONCE, usePolling } from "@/lib/usePolling";
import { useGoogle, useLambda } from "@/lib/useClouds";
import { NeedsCloud } from "@/components/LambdaOnlyNote";
import { PageTitle } from "@/components/PageTitle";
import { WithoutStorageKeys } from "@/components/StorageKeys";
import { StorageUpload } from "@/components/StorageUpload";
import { VolumesPanel } from "@/components/VolumesPanel";
import { useWhere } from "@/lib/gpuWords";

export default function StoragePage() {
  const lambda = useLambda();
  const google = useGoogle();
  return (
    <div className="space-y-4">
      <PageTitle name="Storage">
        Files here stay when a GPU machine ends. Storage belongs to one place: only
        machines that you launch there can use it.
      </PageTitle>
      {lambda === false && (
        <NeedsCloud what="Filesystems whose files one can browse here come from" />
      )}
      {lambda === null && <p className="text-xs text-zinc-500">Loading...</p>}
      {lambda && <Filesystems />}
      {/* GCP data volumes, below everything above and separate from it: a
          volume is not a filesystem kind, and the browser above cannot show
          one. Its own panel is what keeps the two from being read as the
          same thing with a different label. */}
      {google === false && <NeedsCloud what="Data volumes belong to" cloud="gcp" />}
      {google && <VolumesPanel />}
    </div>
  );
}

// Browse, send, fetch and delete files on a persistent filesystem via the
// backend's S3 adapter endpoints. Works with no instance running: that is the point.
function Filesystems() {
  const where = useWhere();
  const [filesystems, setFilesystems] = useState<Filesystem[]>([]);
  const [selected, setSelected] = useState("");
  // Create a filebase without leaving for the Lambda console: pick a
  // region (e.g. where a GPU has capacity but no storage exists yet),
  // name it, done. Creation is free; storage bills by GB-month used.
  // Lambda's regions: this form creates a Lambda filesystem (Google Cloud
  // volumes have their own panel below).
  const { data: regions, error: regionsError } = usePolling(
    () => api.regions(LAMBDA_PROVIDER),
    ONCE,
  );
  const [newName, setNewName] = useState("");
  const [pickedRegion, setPickedRegion] = useState("");
  const newRegion = pickedRegion || regions?.[0]?.code || "";
  const [creating, setCreating] = useState(false);
  const [createNote, setCreateNote] = useState("");
  const [prefix, setPrefix] = useState("");
  // Without Lambda's storage keys no file is asked for. Not known yet: neither.
  const { data: status, refresh: lookAgain } = usePolling(
    () => api.settingsStatus(),
    ONCE,
  );
  const hasKeys = status && (status.mock || status.s3_configured);
  // The files that were read last, and of which filesystem they are. Only the
  // chosen filesystem's own are shown: the rows have Delete buttons, and the
  // same file name can exist on two filesystems.
  const [listing, setListing] = useState<{
    of: string;
    files: StoredFile[];
    onlyFirst?: number;
  } | null>(null);
  const [error, setError] = useState("");
  // Unreachable is UNKNOWN, not empty: only trust the file list (and the
  // "no files" / count copy) when the last read of it succeeded.
  const [readFailure, setReadFailure] = useState<{
    of: string;
    text: string;
  } | null>(null);
  // Whether the FILESYSTEM list itself ever loaded. Without this, `readOk`
  // starting false made the page open on "the backend or storage is
  // unreachable" - a claim of an outage - on every load, and forever on a
  // healthy account that simply has no filesystems yet (the file effect
  // early-returns when nothing is selected, so readOk never flips).
  const [fsLoaded, setFsLoaded] = useState<"ok" | "error" | null>(null);
  const [attempt, setAttempt] = useState(0); // "Try again" asks once more
  const asked = `${selected}\n${prefix}\n${attempt}`;
  const [answered, setAnswered] = useState("");
  const loading = selected !== "" && answered !== asked;
  const [confirming, setConfirming] = useState<{
    of: string;
    key: string;
  } | null>(null);
  // Filesystem deletion: destroys the whole volume, so the user proves
  // intent by typing the name back (the backend refuses without it).
  const [deleting, setDeleting] = useState(false);
  const [deleteTyped, setDeleteTyped] = useState<string | null>(null);
  const [deleteNote, setDeleteNote] = useState("");
  const [removing, setRemoving] = useState(""); // the file that is being deleted

  useEffect(() => {
    api
      .filesystems()
      .then((fs) => {
        setFilesystems(fs);
        setFsLoaded("ok");
        setError("");
        if (fs.length > 0) setSelected((v) => v || fs[0].name);
      })
      .catch((e) => {
        setFsLoaded("error");
        setError(e.message);
      });
  }, [attempt]);

  async function createFilebase(e: React.FormEvent) {
    e.preventDefault();
    if (!newName.trim() || !newRegion) return;
    setCreating(true);
    setCreateNote("");
    try {
      const fs = await api.createFilesystem(newName.trim(), newRegion);
      setFilesystems((prev) => [...prev, { ...fs, saved_copies: null }]);
      setSelected(fs.name);
      setNewName("");
      setCreateNote(
        `Created ${fs.name} in ${where(fs.region)}. It is ready to mount on the ` +
          `next launch there.`,
      );
    } catch (err) {
      setCreateNote(err instanceof ApiError ? err.message : String(err));
    } finally {
      setCreating(false);
    }
  }

  async function deleteFilebase() {
    if (!fs || deleteTyped !== fs.name) return;
    setDeleting(true);
    setDeleteNote("");
    try {
      const r = await api.deleteFilesystem(fs.name, deleteTyped);
      setFilesystems((prev) => prev.filter((f) => f.name !== r.deleted));
      setSelected((v) => {
        const rest = filesystems.filter((f) => f.name !== r.deleted);
        return v === r.deleted ? (rest[0]?.name ?? "") : v;
      });
      setDeleteTyped(null);
      setDeleteNote(`Deleted ${r.deleted} in ${where(r.region)}.`);
    } catch (err) {
      setDeleteNote(err instanceof ApiError ? err.message : String(err));
    } finally {
      setDeleting(false);
    }
  }

  useEffect(() => {
    if (!selected || !hasKeys) return;
    let cancelled = false;
    api
      .storageFiles(selected, prefix)
      .then((r) => {
        if (!cancelled) {
          setListing({ of: selected, files: r.files, onlyFirst: r.only_first });
          setError("");
          setReadFailure(null);
        }
      })
      .catch((e) => {
        if (!cancelled) {
          // The list on screen is not truth any more.
          setReadFailure({ of: selected, text: e.message });
        }
      })
      .finally(() => {
        if (!cancelled) setAnswered(asked);
      });
    return () => {
      cancelled = true;
    };
  }, [selected, prefix, asked, hasKeys]);

  async function deleteFile(key: string) {
    setError("");
    setRemoving(key);
    try {
      await api.deleteFile(selected, key);
      setListing(
        (prev) =>
          prev && {
            ...prev,
            files:
              prev.of === selected
                ? prev.files.filter((f) => f.key !== key)
                : prev.files,
          },
      );
      setConfirming(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setRemoving("");
    }
  }

  async function downloadFile(key: string) {
    setError("");
    try {
      await api.startDownload(`${API_BASE}${api.storageFilePath(selected, key)}`);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }

  const fs = filesystems.find((f) => f.name === selected);
  const known = listing !== null && listing.of === selected;
  const files = known ? listing.files : [];
  const failure = readFailure?.of === selected ? readFailure.text : "";
  const readOk = known && !failure;
  const totalBytes = files.reduce((sum, f) => sum + f.size_bytes, 0);

  return (
    <div className="space-y-4">
      {!(fsLoaded === "ok" && filesystems.length === 0) && (
        <div className="flex flex-wrap items-end gap-3">
          <label className="block min-w-0 max-w-full text-xs font-medium text-zinc-600">
            Filesystem
            <select
              className="mt-1 block max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
              value={selected}
              onChange={(e) => setSelected(e.target.value)}
            >
              {filesystems.map((f) => (
                <option key={f.name} value={f.name}>
                  {f.name} ({f.region})
                </option>
              ))}
            </select>
          </label>
          {hasKeys !== false && (
            <label className="block flex-1 text-xs font-medium text-zinc-600">
              Only names that begin with
              <input
                className="mt-1 block w-full max-w-sm rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
                placeholder="e.g. models/"
                value={prefix}
                onChange={(e) => setPrefix(e.target.value)}
              />
            </label>
          )}
          {/* Otherwise the box for uploads says it. */}
          {fs && (hasKeys === false || (failure && !known)) && (
            <p className="pb-1.5 text-xs text-zinc-500">
              On a machine it is the folder{" "}
              <span className="font-mono">{fs.mount_point}</span>.
            </p>
          )}
        </div>
      )}

      {/* These pile up by themselves and bill as storage, so they are said
          where storage is looked at. Only a running machine can measure or
          delete them. */}
      {fs?.saved_copies && fs.saved_copies.size_bytes > 0 && (
        <p className="rounded border border-zinc-200 bg-white px-3 py-2 text-xs text-zinc-600">
          Copies from ended machines took{" "}
          <span className="font-medium">
            {formatBytes(fs.saved_copies.size_bytes)}
          </span>{" "}
          here on {formatDate(fs.saved_copies.measured_at)}. They are in
          ephemeral-backup/, one folder for each machine, and stay until you
          delete them: in the Files panel of a running machine that has this
          filesystem.
        </p>
      )}

      {(error || failure) && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
          {error || failure}
          {(fsLoaded === "error" || failure) && (
            <button
              type="button"
              className="ml-3 rounded border border-red-300 px-2 py-0.5 text-xs font-medium hover:bg-red-100"
              onClick={() => {
                if (fsLoaded === "error") setFsLoaded(null);
                setError("");
                setAttempt((n) => n + 1);
              }}
            >
              Try again
            </button>
          )}
        </p>
      )}

      {fs && hasKeys === false && (
        <WithoutStorageKeys key={fs.name} filesystem={fs} onSaved={lookAgain} />
      )}

      {/* Not before a first list: without the keys, or in a region where Lambda
          has no such service, nothing can be sent either. */}
      {fs && known && (
        <StorageUpload
          key={fs.name}
          filesystem={fs}
          onStored={() => setAttempt((n) => n + 1)}
        />
      )}

      {/* overflow-x-auto, not overflow-hidden: a 120-character HF cache key
          used to push the delete confirm's buttons clean off-screen - a
          confirm that could not be cancelled. Greyed only when a read of a
          SELECTED filesystem genuinely failed; it used to grey on first
          paint and on an empty account, dressing normal states as broken. */}
      <div
        hidden={!!fs && hasKeys === false}
        className={`overflow-x-auto rounded-lg border border-zinc-200 bg-white ${
          selected && !readOk && !loading ? "opacity-40" : ""
        }`}
      >
        <table className="w-full text-sm">
          <thead className="bg-zinc-50 text-left text-xs uppercase tracking-wide text-zinc-500">
            <tr>
              <th className="px-4 py-2 font-medium">File</th>
              <th className="px-4 py-2 font-medium">Size</th>
              <th className="px-4 py-2 font-medium">Modified</th>
              <th className="px-4 py-2" />
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {files.map((f) => (
              <tr key={f.key}>
                {/* break-all: S3 keys have no spaces; without it a long key
                    is what shoved the row past the viewport. */}
                <td className="break-all px-4 py-2 font-mono text-xs">
                  {f.key}
                </td>
                <td className="px-4 py-2 whitespace-nowrap text-zinc-600">
                  {formatBytes(f.size_bytes)}
                </td>
                <td className="px-4 py-2 whitespace-nowrap text-zinc-600">
                  {formatDate(f.last_modified)}
                </td>
                <td className="px-4 py-2 text-right">
                  {confirming?.of === selected && confirming.key === f.key ? (
                    /* Names what is destroyed. "Delete?" was the entire
                       confirmation for a possibly-16GB checkpoint on a
                       bucket with no versioning, while the whole-filesystem
                       delete above demands the name typed back. */
                    <span className="inline-flex flex-wrap items-center justify-end gap-2">
                      <span className="break-all text-left text-xs text-zinc-600">
                        Delete <span className="font-mono">{f.key}</span> (
                        {formatBytes(f.size_bytes)})? Permanent, no undo.
                      </span>
                      <button
                        onClick={() => deleteFile(f.key)}
                        disabled={removing !== ""}
                        className="rounded bg-red-600 px-2 py-0.5 text-xs font-medium text-white hover:bg-red-500 disabled:opacity-40"
                      >
                        {removing === f.key ? "Deleting..." : "Yes"}
                      </button>
                      <button
                        onClick={() => setConfirming(null)}
                        className="rounded border border-zinc-300 px-2 py-0.5 text-xs hover:bg-zinc-50"
                      >
                        No
                      </button>
                    </span>
                  ) : (
                    <span className="inline-flex gap-2">
                      <button
                        onClick={() => downloadFile(f.key)}
                        className="rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-100"
                      >
                        Download
                      </button>
                      <button
                        onClick={() =>
                          setConfirming({ of: selected, key: f.key })
                        }
                        className="rounded border border-red-200 px-2 py-0.5 text-xs text-red-700 hover:bg-red-50"
                      >
                        Delete
                      </button>
                    </span>
                  )}
                </td>
              </tr>
            ))}
            {files.length === 0 && (!known || !loading) && (
              <tr>
                <td
                  colSpan={4}
                  className="px-4 py-8 text-center text-sm text-zinc-500"
                >
                  {/* Four different situations that used to share one
                      sentence - and the one they shared was "unreachable",
                      shown on every first paint and on a healthy empty
                      account. Loading, empty, and broken are different
                      facts and only one is bad news. */}
                  {fsLoaded === null
                    ? "Loading filesystems..."
                    : fsLoaded === "error"
                      ? "The filesystem list could not be read, so it is unknown (not necessarily empty)."
                      : filesystems.length === 0
                        ? "No filesystems yet. Create one below: that is free."
                        : !known && !failure
                          ? `Loading the files of ${selected}...`
                          : failure
                            ? "The files could not be listed (the reason is above), so this list is unknown, not necessarily empty."
                            : prefix
                              ? `No file here has a name that begins with ${prefix}`
                              : "No files on it yet."}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Count is a claim of fact: only make it after a successful read,
          and only when there is a filesystem to be counting. "File count
          unavailable" on a fresh page implied a fault where there was
          only an empty account. */}
      {selected &&
        hasKeys &&
        (readOk ? (
          <p className="text-xs text-zinc-500">
            {files.length} file{files.length === 1 ? "" : "s"},{" "}
            {formatBytes(totalBytes)} total
            {listing?.onlyFirst !== undefined &&
              `. These are only the first ${listing.onlyFirst.toLocaleString()} of this filesystem: type how a name begins to see others.`}
          </p>
        ) : (
          <p className="text-xs text-zinc-400">File count unavailable.</p>
        ))}

      <form
        onSubmit={createFilebase}
        className="flex flex-wrap items-end gap-3 rounded-lg border border-zinc-200 bg-white p-4"
      >
        <label className="block text-xs font-medium text-zinc-600">
          New filesystem
          <input
            className="mt-1 block rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
            placeholder="e.g. training-data"
            value={newName}
            readOnly={creating}
            onChange={(e) => setNewName(e.target.value)}
          />
        </label>
        <label className="block min-w-0 max-w-full text-xs font-medium text-zinc-600">
          Region
          <select
            className="mt-1 block max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
            value={newRegion}
            onChange={(e) => setPickedRegion(e.target.value)}
          >
            {!regions && <option value="">Loading...</option>}
            {regions?.map((r) => (
              <option key={r.code} value={r.code}>
                {r.name} ({r.code})
              </option>
            ))}
          </select>
        </label>
        <button
          type="submit"
          disabled={creating || !newName.trim() || !newRegion}
          className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          {creating ? "Creating..." : "Create"}
        </button>
        <p className="pb-1.5 text-xs text-zinc-500">
          Creating one is free. You pay by the month for what is stored in it.
          Choose the region where you will launch.
        </p>
        {!regions && regionsError && (
          <p className="w-full text-xs text-red-700">
            Lambda&rsquo;s regions could not be loaded: {regionsError}
          </p>
        )}
        {createNote && (
          <p className="w-full text-xs text-zinc-600">{createNote}</p>
        )}
      </form>

      {fs && (
        <div className="rounded-lg border border-zinc-200 bg-white p-4">
          {deleteTyped === null ? (
            <div className="flex flex-wrap items-center gap-3">
              <button
                onClick={() => {
                  setDeleteTyped("");
                  setDeleteNote("");
                }}
                disabled={fs.is_in_use}
                title={
                  fs.is_in_use
                    ? "Attached to a running machine; terminate it first"
                    : `Delete ${fs.name} and everything on it`
                }
                className="max-w-full break-words rounded border border-red-300 px-3 py-1.5 text-sm text-red-700 hover:bg-red-50 disabled:opacity-40"
              >
                Delete {fs.name}...
              </button>
              <p className="text-xs text-zinc-500">
                Deletes the filesystem and every file on it. They cannot
                be brought back.
                {fs.is_in_use &&
                  " Not possible while a running machine has it."}
              </p>
              {fs.is_in_use && (
                <button
                  type="button"
                  onClick={() => setAttempt((n) => n + 1)}
                  className="rounded border border-zinc-300 px-2 py-0.5 text-xs hover:bg-zinc-50"
                >
                  Look again
                </button>
              )}
            </div>
          ) : (
            <div className="flex flex-wrap items-end gap-3">
              <label className="block text-xs font-medium text-red-700">
                Type {fs.name} to confirm. This deletes everything on it for
                good.{" "}
                {fs.bytes_used === null
                  ? "Lambda does not say how much that is."
                  : `Lambda counts ${formatBytes(fs.bytes_used)}, and updates that only every few hours.`}
                {!!fs.saved_copies?.size_bytes &&
                  ` Files saved from ended machines took ${formatBytes(fs.saved_copies.size_bytes)} here on ${formatDate(fs.saved_copies.measured_at)}.`}
                <input
                  autoFocus
                  className="mt-1 block w-64 rounded border border-red-300 bg-white px-2.5 py-1.5 font-mono text-sm"
                  value={deleteTyped}
                  onChange={(e) => setDeleteTyped(e.target.value)}
                />
              </label>
              <button
                onClick={deleteFilebase}
                disabled={deleting || deleteTyped !== fs.name}
                className="rounded bg-red-600 px-4 py-1.5 text-sm font-medium text-white hover:bg-red-500 disabled:opacity-40"
              >
                {deleting ? "Deleting..." : "Delete forever"}
              </button>
              <button
                onClick={() => setDeleteTyped(null)}
                className="rounded border border-zinc-300 px-3 py-1.5 text-sm text-zinc-600 hover:bg-zinc-50"
              >
                Cancel
              </button>
            </div>
          )}
        </div>
      )}
      {deleteNote && <p className="text-xs text-zinc-600">{deleteNote}</p>}
    </div>
  );
}
