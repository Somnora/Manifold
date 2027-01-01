"use client";

import { useEffect, useRef, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { UploadFolderButton } from "@/components/UploadFolderButton";
import { UploadList } from "@/components/UploadList";
import { counted, formatBytes, formatDate } from "@/lib/format";
import { uploadFile } from "@/lib/uploads";

type Entry = { name: string; is_dir: boolean; size_bytes: number | null; modified: string };
type UsageChild = { name: string; is_dir: boolean; total_bytes: number; file_count: number };

// Full file browser for the instance, read over the managed
// SSH connection (every region, no S3 keys). Two lenses on the
// same directory: Browse (names, dirs first) and Sizes (recursive totals,
// heaviest first — the "what is eating my filesystem" cleanup view).
export function FileNavigator({ instanceId }: { instanceId: string }) {
  const [rootName, setRootName] = useState<"persistent" | "ephemeral">("persistent");
  const [path, setPath] = useState("");
  // What the machine said, and about which folder. Never shown under another
  // folder's name: these rows have a Delete button.
  const [listing, setListing] = useState<{ of: string; entries: Entry[] } | null>(null);
  const [usage, setUsage] = useState<{
    of: string;
    children: UsageChild[];
    truncated: boolean;
  } | null>(null);
  const [mode, setMode] = useState<"browse" | "sizes">("browse");
  const [error, setError] = useState("");
  const [failure, setFailure] = useState<{ of: string; text: string } | null>(null);
  const [notice, setNotice] = useState("");
  // Of the folder it was asked in. The question goes away with that folder:
  // the next one can hold something of the same name.
  const [confirm, setConfirm] = useState<{ of: string; entry: Entry } | null>(null);
  // Raised when something changed there, to list the folder that is open THEN.
  // An upload that called load() itself listed the one it had begun in.
  const [changes, setChanges] = useState(0);
  const changed = () => setChanges((n) => n + 1);
  const fileInput = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const [deleting, setDeleting] = useState(false);

  function absolute(name?: string) {
    const rel = [path, name].filter(Boolean).join("/");
    return rootName === "persistent"
      ? `/lambda/nfs/${rel}`
      : `/workspace/ephemeral/${rel}`;
  }

  function go(to: string) {
    setError("");
    setConfirm(null);
    setPath(to);
  }

  const here = `${rootName}:${path}`;
  const entries = listing?.of === here ? listing.entries : null;
  const confirmDelete = confirm?.of === here ? confirm.entry : null;
  const sizes = mode === "sizes" && usage?.of === here ? usage : null;
  const asked = `${here}:${mode}:${changes}`;
  const [answered, setAnswered] = useState("");
  const loading = answered !== asked;

  // The last path that listed successfully: when a navigation lands on a
  // missing path (stale rows clicked mid-load once stacked the folder name
  // three deep), we bounce back here instead of stranding the user.
  const lastGood = useRef("");

  useEffect(() => {
    // An answer that comes after something else was chosen is not listened to.
    let late = false;
    async function load() {
      try {
        const said = await api.listDir(instanceId, rootName, path);
        if (late) return;
        setListing({ of: here, entries: said.entries });
        setFailure(null);
        lastGood.current = path;
        if (mode === "sizes") {
          const u = await api.dirUsage(instanceId, rootName, path);
          if (late) return;
          setUsage({ of: here, children: u.children, truncated: u.truncated });
        }
      } catch (err) {
        if (late) return;
        if (
          err instanceof ApiError &&
          err.status === 404 &&
          path !== lastGood.current
        ) {
          setNotice(
            `Path not found; returned to /${lastGood.current || ""}`,
          );
          setPath(lastGood.current);
          return;
        }
        setFailure({
          of: here,
          text: err instanceof ApiError ? err.message : String(err),
        });
      }
      setAnswered(asked);
    }
    load();
    return () => {
      late = true;
    };
  }, [instanceId, rootName, path, mode, here, asked]);

  async function copyPath(abs: string) {
    try {
      await navigator.clipboard.writeText(abs);
      setNotice(`Copied ${abs}`);
    } catch {
      setError("Could not access the clipboard");
    }
  }

  // Downloads mint a single-use nonce first (api.startDownload): a plain
  // href cannot carry the Authorization header, and the long-lived token
  // must never appear in a URL.
  async function download(url: string) {
    setError("");
    setNotice("Looking whether all of it can be read…");
    try {
      await api.startDownload(url);
      setNotice("The download has started.");
    } catch (err) {
      setNotice("");
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  const crumbs = path ? path.split("/") : [];

  async function doDelete(entry: Entry) {
    setError("");
    setDeleting(true);
    try {
      await api.deletePath(
        instanceId,
        rootName,
        [path, entry.name].filter(Boolean).join("/"),
        entry.is_dir,
      );
      setNotice(`Deleted ${entry.name}`);
      setConfirm(null);
      changed();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
      setConfirm(null);
    } finally {
      setDeleting(false);
    }
  }

  async function onUpload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    setNotice("");
    setError("");
    const folder = absolute().replace(/\/*$/, "/");
    let done = 0;
    for (const file of Array.from(files)) {
      try {
        if (await uploadFile(instanceId, file, folder)) done++;
      } catch {
        // UploadList says why.
      }
    }
    if (done) setNotice(`Uploaded ${counted(done, "file")} to ${folder}`);
    changed();
    setUploading(false);
    if (fileInput.current) fileInput.current.value = "";
  }

  const usageByName = new Map((sizes?.children ?? []).map((u) => [u.name, u]));
  const rows =
    entries && sizes
      ? [...entries].sort(
          (a, b) =>
            (usageByName.get(b.name)?.total_bytes ?? 0) -
            (usageByName.get(a.name)?.total_bytes ?? 0),
        )
      : entries;

  return (
    <div className="mt-3 flex min-h-0 flex-1 flex-col rounded border border-zinc-200 bg-white">
      {/* toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 px-3 py-2">
        <div className="flex items-center gap-2 text-xs">
          <select
            aria-label="Disk"
            className="rounded border border-zinc-300 bg-white px-1.5 py-1"
            value={rootName}
            onChange={(e) => {
              setRootName(e.target.value as "persistent" | "ephemeral");
              lastGood.current = "";
              go("");
            }}
          >
            <option value="persistent">persistent, is kept (/lambda/nfs)</option>
            <option value="ephemeral">ephemeral, goes with the machine (/workspace/ephemeral)</option>
          </select>
          <button
            onClick={() => go(crumbs.slice(0, -1).join("/"))}
            disabled={!path || loading}
            className="rounded border border-zinc-300 px-2 py-0.5 text-zinc-600 hover:bg-zinc-50 disabled:opacity-40"
            title="Up one folder"
          >
            Up
          </button>
          <nav className="flex items-center gap-1 font-mono">
            <button className="text-zinc-500 hover:underline" onClick={() => go("")}>
              /
            </button>
            {crumbs.map((crumb, i) => (
              <span key={i} className="flex items-center gap-1">
                <button
                  className="text-zinc-700 hover:underline"
                  onClick={() => go(crumbs.slice(0, i + 1).join("/"))}
                >
                  {crumb}
                </button>
                {i < crumbs.length - 1 && <span className="text-zinc-600">/</span>}
              </span>
            ))}
          </nav>
        </div>
        <div className="flex items-center gap-2">
          <div className="flex overflow-hidden rounded border border-zinc-300 text-xs">
            {(["browse", "sizes"] as const).map((m) => (
              <button
                key={m}
                onClick={() => setMode(m)}
                className={`px-2 py-1 ${
                  mode === m ? "bg-zinc-900 text-white" : "text-zinc-600 hover:bg-zinc-50"
                }`}
              >
                {m === "browse" ? "Browse" : "Sizes"}
              </button>
            ))}
          </div>
          <input
            ref={fileInput}
            type="file"
            multiple
            className="hidden"
            onChange={(e) => onUpload(e.target.files)}
          />
          <button
            onClick={() => copyPath(absolute())}
            className="rounded border border-zinc-300 px-2 py-1 text-xs hover:bg-zinc-50"
            title="Copy this folder's absolute path"
          >
            Copy path
          </button>
          <button
            onClick={() => fileInput.current?.click()}
            disabled={uploading}
            className="rounded border border-zinc-300 px-2 py-1 text-xs hover:bg-zinc-50 disabled:opacity-50"
          >
            {uploading ? "Uploading..." : "Upload here"}
          </button>
          <UploadFolderButton
            instanceId={instanceId}
            dest={absolute()}
            className="rounded border border-zinc-300 px-2 py-1 text-xs hover:bg-zinc-50 disabled:opacity-50"
            onNotice={(said) => {
              setNotice(said);
              setError("");
              if (said) changed();
            }}
          />
          {path && (
            <button
              onClick={() => download(api.archiveUrl(instanceId, absolute()))}
              className="rounded bg-zinc-900 px-2 py-1 text-xs font-medium text-white hover:bg-zinc-700"
            >
              Download folder (.tar.gz)
            </button>
          )}
        </div>
      </div>

      {sizes?.truncated && (
        <p className="border-b border-amber-100 bg-amber-50 px-3 py-1 text-xs text-amber-800">
          Very large tree; sizes below are a partial count.
        </p>
      )}
      <div className="px-3">
        <UploadList instanceId={instanceId} />
      </div>
      {notice && <p className="px-3 pt-2 text-xs text-emerald-700">{notice}</p>}
      {(error || failure?.of === here) && (
        <p className="px-3 pt-2 text-xs text-red-700">{error || failure?.text}</p>
      )}

      {/* delete confirmation: above the list, which can be longer than the dock */}
      {confirmDelete && (
        <div className="border-b border-red-200 bg-red-50 px-3 py-2 text-xs text-red-900">
          {confirmDelete.is_dir ? (
            <span>
              Delete <span className="break-all font-mono">{absolute(confirmDelete.name)}/</span>{" "}
              and <span className="font-medium">everything inside it</span>?
              This cannot be undone.
            </span>
          ) : (
            <span>
              Delete <span className="break-all font-mono">{absolute(confirmDelete.name)}</span>?
            </span>
          )}
          <span className="ml-2 inline-flex gap-2">
            <button
              onClick={() => doDelete(confirmDelete)}
              disabled={deleting}
              className="rounded bg-red-600 px-2 py-0.5 font-medium text-white hover:bg-red-500 disabled:opacity-50"
            >
              {deleting ? "Deleting..." : "Delete"}
            </button>
            <button
              onClick={() => setConfirm(null)}
              className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-zinc-700 hover:bg-zinc-100"
            >
              Cancel
            </button>
          </span>
        </div>
      )}

      {/* The listing fills the dock's pane, whose edge is what one drags. */}
      <div className="min-h-24 flex-1 overflow-auto">
        {rows === null ? (
          <p className="p-4 text-center text-xs text-zinc-400">
            {loading ? "Loading…" : "What is in this folder is not known. "}
            {!loading && (
              <button onClick={changed} className="underline hover:text-zinc-700">
                Try again
              </button>
            )}
          </p>
        ) : rows.length === 0 ? (
          <p className="p-4 text-center text-xs text-zinc-400">Empty directory.</p>
        ) : (
          <table className="w-full text-xs">
            <tbody className="divide-y divide-zinc-50">
              {rows.map((entry) => {
                const u = usageByName.get(entry.name);
                return (
                  <tr key={entry.name} className="group hover:bg-zinc-50">
                    <td className="px-3 py-1.5">
                      {entry.is_dir ? (
                        <button
                          className="font-mono font-medium text-zinc-800 hover:underline disabled:opacity-40"
                          disabled={loading}
                          onClick={() => {
                            // Ignore clicks while a listing is in flight:
                            // stale rows once let repeat-clicks stack the
                            // folder name onto the path multiple times.
                            if (loading) return;
                            go([path, entry.name].filter(Boolean).join("/"));
                          }}
                        >
                          {entry.name}/
                        </button>
                      ) : (
                        <span className="font-mono text-zinc-700">{entry.name}</span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-3 py-1.5 text-right font-mono text-zinc-500">
                      {u
                        ? `${formatBytes(u.total_bytes)}${
                            entry.is_dir ? ` · ${u.file_count} ${u.file_count === 1 ? "file" : "files"}` : ""
                          }`
                        : entry.is_dir
                          ? ""
                          : formatBytes(entry.size_bytes ?? 0)}
                    </td>
                    <td className="whitespace-nowrap px-3 py-1.5 text-right text-zinc-400">
                      {formatDate(entry.modified)}
                    </td>
                    <td className="whitespace-nowrap px-3 py-1.5 text-right">
                      {/* Not `invisible`: the Tab key skips what is. */}
                      <span className="flex justify-end gap-1 opacity-0 focus-within:opacity-100 group-hover:opacity-100">
                        <button
                          onClick={() => copyPath(absolute(entry.name))}
                          className="rounded border border-zinc-300 px-1.5 py-0.5 text-zinc-600 hover:bg-zinc-100"
                          title="Copy absolute path"
                        >
                          Copy path
                        </button>
                        {!entry.is_dir && (
                          <button
                            onClick={() =>
                              download(
                                api.downloadUrl(instanceId, absolute(entry.name)),
                              )
                            }
                            className="rounded border border-zinc-300 px-1.5 py-0.5 text-zinc-600 hover:bg-zinc-100"
                          >
                            Download
                          </button>
                        )}
                        {entry.is_dir && (
                          <button
                            onClick={() =>
                              download(
                                api.archiveUrl(instanceId, absolute(entry.name)),
                              )
                            }
                            className="rounded border border-zinc-300 px-1.5 py-0.5 text-zinc-600 hover:bg-zinc-100"
                          >
                            .tar.gz
                          </button>
                        )}
                        <button
                          onClick={() => setConfirm({ of: here, entry })}
                          className="rounded border border-red-200 px-1.5 py-0.5 text-red-700 hover:bg-red-50"
                        >
                          Delete
                        </button>
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
