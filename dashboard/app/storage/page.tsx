"use client";

import { useEffect, useState } from "react";
import {
  api,
  ApiError,
  LAMBDA_PROVIDER,
  type Filesystem,
  type StoredFolder,
} from "@/lib/api";
import { API_BASE } from "@/lib/backend";
import { formatBytes, formatDate } from "@/lib/format";
import { ONCE, usePolling } from "@/lib/usePolling";
import { useGoogle, useLambda } from "@/lib/useClouds";
import { Folder } from "lucide-react";
import { ask } from "@/components/Ask";
import { Asked } from "@/components/Asked";
import { NeedsCloud } from "@/components/LambdaOnlyNote";
import { PageTitle } from "@/components/PageTitle";
import { WithoutStorageKeys } from "@/components/StorageKeys";
import { StorageUpload } from "@/components/StorageUpload";
import { isText, TextFile } from "@/components/TextFile";
import { VolumesPanel } from "@/components/VolumesPanel";
import { useGpuWords, useWhere } from "@/lib/gpuWords";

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
  const gpu = useGpuWords();
  const [filesystems, setFilesystems] = useState<Filesystem[]>([]);
  // What somebody chose, or a link to this page named.
  const [picked, setSelected] = useState("");
  const isHere = filesystems.some((f) => f.name === picked);
  const selected = isHere ? picked : (filesystems[0]?.name ?? "");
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
  // The open folder: "" or a name with a / at its end.
  const [opened, setFolder] = useState("");
  // A folder of a filesystem that is not here is none of the one shown instead.
  const folder = isHere || !picked ? opened : "";
  // What is looked for in it. It is asked for once the typing has stopped.
  const [typed, setTyped] = useState("");
  const [text, setText] = useState("");
  useEffect(() => {
    const wanted = typed.trim();
    if (wanted === text) return;
    const later = setTimeout(() => setText(wanted), 300);
    return () => clearTimeout(later);
  }, [typed, text]);
  const show = (name: string) => {
    setFolder(name);
    setTyped("");
    setText("");
    setConfirming(null);
    setFreed("");
    setError("");
  };
  // On the filesystem that is shown, also when a link named one that is not here.
  const open = (name: string) => {
    setSelected(selected);
    show(name);
  };
  // Without Lambda's storage keys no file is asked for. Not known yet: neither.
  const { data: status, refresh: lookAgain } = usePolling(
    () => api.settingsStatus(),
    ONCE,
  );
  const hasKeys = status && (status.mock || status.s3_configured);
  // The files that were read last, and of which filesystem they are. Only the
  // chosen filesystem's own are shown: the rows have Delete buttons, and the
  // same file name can exist on two filesystems.
  const [listing, setListing] = useState<(StoredFolder & { of: string }) | null>(null);
  // Why the last thing that somebody asked for was not done. It stays until the next:
  // the list is read again right after it, and that took the reason away (Phase 649).
  const [error, setError] = useState("");
  const [fsFailure, setFsFailure] = useState("");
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
  const place = `${selected}\n${folder}\n${text}`;
  const asked = `${place}\n${attempt}`;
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
  // The text file that is open. A folder: a new one is written there.
  const [reading, setReading] = useState<string | null>(null);
  const [removing, setRemoving] = useState(""); // the file or folder that is being deleted
  const [freed, setFreed] = useState("");

  useEffect(() => {
    api
      .filesystems()
      .then((fs) => {
        setFilesystems(fs);
        setFsLoaded("ok");
      })
      .catch((e) => {
        setFsLoaded("error");
        setFsFailure(e.message);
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
      .storageFolder(selected, folder, text)
      .then((r) => {
        if (!cancelled) {
          setListing({ ...r, of: place });
          setReadFailure(null);
        }
      })
      .catch((e) => {
        if (!cancelled) {
          // The list on screen is not truth any more.
          setReadFailure({ of: place, text: e.message });
        }
      })
      .finally(() => {
        if (!cancelled) setAnswered(asked);
      });
    return () => {
      cancelled = true;
    };
  }, [selected, folder, text, place, asked, hasKeys]);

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
              prev.of === place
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

  async function deleteFolder(name: string, count: number, size: number, machine = "") {
    const all = `${count.toLocaleString()} ${count === 1 ? "file" : "files"}`;
    const yes = await ask({
      title: `Delete ${name} and all that is in it?`,
      text:
        (machine && `It was saved from ${gpu(machine)}. `) +
        (count ? `${all}, ${formatBytes(size)}. They cannot be brought back.` : "It has no files in it.") +
        (fs?.is_in_use && count
          ? ` A running machine has ${selected}, and a job there may need them.`
          : ""),
      action: "Delete the folder",
      no: "Keep it",
    });
    if (!yes) return;
    setError("");
    setRemoving(name);
    try {
      await api.deleteStorageFolder(selected, name, count);
      setFreed(`Deleted ${name}: ${all}, ${formatBytes(size)}.`);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setRemoving("");
      // A part of it can be gone.
      setAttempt((n) => n + 1);
    }
  }

  // A file, or a folder as one .tar file.
  async function download(path: string) {
    setError("");
    try {
      await api.startDownload(`${API_BASE}${path}`);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }

  const fs = filesystems.find((f) => f.name === selected);
  const known = listing !== null && listing.of === place;
  const files = known ? listing.files : [];
  const folders = known ? listing.folders : [];
  const failure = readFailure?.of === place ? readFailure.text : "";
  const readOk = known && !failure;
  const counted = folders.every((f) => f.files !== null) && !listing?.only_first;
  const inAll = files.length + folders.reduce((sum, f) => sum + (f.files ?? 0), 0);
  const totalBytes = [...files, ...folders].reduce((sum, f) => sum + (f.size_bytes ?? 0), 0);

  return (
    <div className="space-y-4">
      <Asked
        answers={{
          filesystem: (name) => {
            setSelected(name);
            show("");
          },
          folder: (name) => show(`${name.replace(/\/+$/, "")}/`),
        }}
      />
      {fsLoaded === "ok" && picked && !isHere && (
        <p className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-800">
          Lambda has no filesystem named {picked}. If it is a data volume at Google Cloud, only a
          running machine that has it can show its files.
        </p>
      )}
      {!(fsLoaded === "ok" && filesystems.length === 0) && (
        <div className="flex flex-wrap items-end gap-3">
          <label className="block min-w-0 max-w-full text-xs font-medium text-zinc-600">
            Filesystem
            <select
              className="mt-1 block max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
              value={selected}
              onChange={(e) => {
                setSelected(e.target.value);
                show("");
              }}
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
              Find a file{folder && ` in ${folder}`}
              <input
                className="mt-1 block w-full max-w-sm rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
                placeholder="a part of its name"
                value={typed}
                onChange={(e) => setTyped(e.target.value)}
              />
            </label>
          )}
          {hasKeys && fs && (
            <button
              type="button"
              onClick={() => setReading(folder)}
              className="rounded border border-zinc-300 bg-white px-3 py-1.5 text-sm text-zinc-700 hover:bg-zinc-50"
            >
              Write a text file
            </button>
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
          delete them
          {hasKeys ? (
            <>
              .{" "}
              <button
                type="button"
                onClick={() => open("ephemeral-backup/")}
                className="text-teal-700 hover:underline"
              >
                Show them
              </button>
            </>
          ) : (
            ": with Browse on a running machine that has this filesystem."
          )}
        </p>
      )}

      {(error || (fsLoaded === "error" && fsFailure) || failure) && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800">
          {error || (fsLoaded === "error" && fsFailure) || failure}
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
      {fs && listing?.of.startsWith(`${fs.name}\n`) && (
        <StorageUpload
          key={fs.name}
          filesystem={fs}
          opened={folder}
          onStored={(into) => {
            // To where they are now. Who looks for something goes on looking.
            if (into !== null && !typed) open(into);
            setAttempt((n) => n + 1);
          }}
        />
      )}

      {fs && reading !== null && (
        <TextFile
          filesystem={fs.name}
          path={reading}
          onClose={() => setReading(null)}
          onSaved={() => setAttempt((n) => n + 1)}
        />
      )}

      {fs && hasKeys && (
        <nav aria-label="Folder" className="flex flex-wrap items-center gap-x-1 text-sm">
          {["", ...folder.split("/").slice(0, -1)].map((name, i, all) => {
            const to = all.slice(1, i + 1).map((part) => `${part}/`).join("");
            return (
              <span key={to} className="flex min-w-0 max-w-full items-center gap-1">
                {i > 0 && <span className="text-zinc-400">/</span>}
                {i === all.length - 1 ? (
                  <span className="min-w-0 break-all font-medium">{name || selected}</span>
                ) : (
                  <button
                    type="button"
                    onClick={() => open(to)}
                    className="min-w-0 break-all text-left text-teal-700 hover:underline"
                  >
                    {name || selected}
                  </button>
                )}
              </span>
            );
          })}
        </nav>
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
              <th className="px-4 py-2 font-medium">Name</th>
              <th className="px-4 py-2 font-medium">Size</th>
              <th className="px-4 py-2 font-medium">Modified</th>
              <th className="px-4 py-2" />
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {folders.map((f) => {
              const name = `${folder}${f.name}/`;
              return (
                <tr key={name}>
                  <td className="break-all px-4 py-2">
                    <button
                      type="button"
                      onClick={() => open(name)}
                      title={`Open ${name}`}
                      className="inline-flex items-center gap-2 text-left font-mono text-xs text-teal-700 hover:underline"
                    >
                      <Folder aria-hidden className="h-3.5 w-3.5 shrink-0" />
                      {f.name}/
                    </button>
                    {f.machine && (
                      <span className="ml-2 break-words text-xs text-zinc-500">
                        from {gpu(f.machine)}
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-2 text-zinc-600">
                    {f.files === null || f.size_bytes === null ? (
                      "too many files to count"
                    ) : (
                      <>
                        <span className="whitespace-nowrap">{formatBytes(f.size_bytes)}</span>{" "}
                        <span className="whitespace-nowrap text-xs text-zinc-500">
                          in {f.files.toLocaleString()} {f.files === 1 ? "file" : "files"}
                        </span>
                      </>
                    )}
                  </td>
                  <td className="px-4 py-2 whitespace-nowrap text-zinc-600">
                    {f.last_modified && formatDate(f.last_modified)}
                  </td>
                  <td className="px-4 py-2 text-right">
                    {f.files !== null && f.size_bytes !== null && (
                      <span className="inline-flex gap-2">
                        {f.files > 0 && (
                          <button
                            onClick={() => download(api.storageFolderPath(selected, name))}
                            title={`Download ${name} as one file, ${f.name}.tar`}
                            className="rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-100"
                          >
                            Download
                          </button>
                        )}
                        <button
                          onClick={() => deleteFolder(name, f.files ?? 0, f.size_bytes ?? 0, f.machine)}
                          disabled={removing !== ""}
                          title={`Delete ${name} and all that is in it`}
                          className="rounded border border-red-200 px-2 py-0.5 text-xs text-red-700 hover:bg-red-50 disabled:opacity-40"
                        >
                          {removing === name ? "Deleting..." : "Delete"}
                        </button>
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
            {files.map((f) => (
              <tr key={f.key}>
                {/* break-all: S3 keys have no spaces; without it a long key
                    is what shoved the row past the viewport. */}
                <td className="break-all px-4 py-2 font-mono text-xs">
                  {isText(f.key) ? (
                    <button
                      type="button"
                      onClick={() => setReading(f.key)}
                      title="Read it, or change it"
                      className="break-all text-left text-teal-700 hover:underline"
                    >
                      {f.key.slice(folder.length)}
                    </button>
                  ) : (
                    f.key.slice(folder.length)
                  )}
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
                        onClick={() => download(api.storageFilePath(selected, f.key))}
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
            {files.length === 0 && folders.length === 0 && (!known || !loading) && (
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
                            : text
                              ? `No file here has “${text}” in its name.`
                              : folder
                                ? "No files in this folder."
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
            {counted
              ? `${inAll.toLocaleString()} ${inAll === 1 ? "file" : "files"}, ${formatBytes(totalBytes)} total`
              : listing?.only_first === undefined
                ? "How much this is in all was not counted: there are too many files."
                : text
                  ? `Only the first ${listing.only_first.toLocaleString()} files here were looked through. Open a folder to look in fewer.`
                  : `These are only the first ${listing.only_first.toLocaleString()}: there are more.`}
          </p>
        ) : (
          <p className="text-xs text-zinc-400">File count unavailable.</p>
        ))}
      {freed && <p className="text-xs text-zinc-600">{freed}</p>}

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
