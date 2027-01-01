"use client";

import { useState } from "react";
import { ask } from "@/components/Ask";
import { ChooseFiles } from "@/components/ChooseFiles";
import { notSent } from "@/components/UploadFolderButton";
import { UploadList } from "@/components/UploadList";
import { api, type Filesystem } from "@/lib/api";
import { formatBytes, formatDate } from "@/lib/format";
import type { Picked } from "@/lib/jobFiles";
import { reason, storageId, uploadToStorage } from "@/lib/uploads";

// Where the bundled jobs look for what they read.
const JOBS_READ_FROM = "datasets/";

class CannotTell extends Error {}

// Whether files that are there may be replaced: asked when there are any.
// null: somebody said no.
async function mayReplace(
  filesystem: string,
  place: string,
  keys: string[],
): Promise<boolean | null> {
  const there = await api.storageFiles(filesystem, place).catch((err) => {
    throw new CannotTell(reason(err));
  });
  const wanted = new Set(keys);
  const taken = there.files.filter((f) => wanted.has(f.key));
  if (taken.length === 0 && !there.only_first) return false;
  const [first] = taken;
  const which = !first
    ? `${place || filesystem} has more files than can be listed, so some of these may be there already.`
    : keys.length === 1
      ? `${filesystem} has ${first.key} already (${formatBytes(first.size_bytes)}, ${formatDate(first.last_modified)}).`
      : `${filesystem} has ${taken.length} of these ${keys.length} files already, ${first.key} for example.`;
  const yes = await ask({
    title: keys.length === 1 ? "Replace the file there?" : "Replace the files there?",
    text: `${which} What is replaced cannot be brought back.`,
    action: "Replace",
    no: "Send nothing",
  });
  return yes || null;
}

// Sends files or a folder of this computer to a filesystem while no machine
// runs. `onStored` is called when the list of its files may be another one.
export function StorageUpload({
  filesystem: { name: filesystem, mount_point },
  opened,
  onStored,
}: {
  filesystem: Filesystem;
  // The folder that is open on the page. Files go there unless somebody types another.
  opened: string;
  // With the folder they went into; null: nothing arrived.
  onStored: (folder: string | null) => void;
}) {
  const [typed, setTyped] = useState(opened || JOBS_READ_FROM);
  const [was, setWas] = useState(opened);
  if (was !== opened) {
    setWas(opened);
    setTyped(opened || JOBS_READ_FROM);
  }
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState("");
  const folder = typed.trim().replace(/\/*$/, typed.trim() ? "/" : "");
  const wrong = folder.startsWith("/");

  async function send(picked: Picked) {
    const files = Array.isArray(picked)
      ? picked.map((file) => ({ key: folder + file.name, file }))
      : picked.items.map(({ path, file }) => ({
          key: `${folder}${picked.name}/${path}`,
          file,
        }));
    // What it is called, and what the names of all of its files begin with.
    const [name, place] = !Array.isArray(picked)
      ? [`${picked.name}/`, `${folder}${picked.name}/`]
      : files.length > 1
        ? [`${files.length} files`, folder]
        : [picked[0].name, files[0].key];
    setBusy(true);
    setSaid("");
    let arrived = 0;
    try {
      const replace = await mayReplace(filesystem, place, files.map((f) => f.key));
      if (replace === null) {
        setSaid("Nothing was sent.");
        return;
      }
      arrived = await uploadToStorage(filesystem, name, files, replace);
      const left = Array.isArray(picked) ? "" : notSent(picked);
      setSaid(
        arrived < files.length
          ? `Stopped ${name}: ${arrived} of ${files.length} ${files.length === 1 ? "file" : "files"} arrived.`
          : `Uploaded ${name} to ${place || filesystem}.${left}`,
      );
    } catch (err) {
      // What failed on its way says why in the UploadList.
      if (err instanceof CannotTell) setSaid(`Nothing was sent: ${err.message}`);
    } finally {
      setBusy(false);
      onStored(arrived ? folder : null);
    }
  }

  return (
    <div
      data-storage-upload
      className="rounded-lg border border-zinc-200 bg-white p-4 text-xs text-zinc-500"
    >
      <div className="flex flex-wrap items-end gap-3">
        <label className="block font-medium text-zinc-600">
          Upload from this computer into
          <input
            className="mt-1 block w-64 rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
            placeholder="the filesystem itself"
            value={typed}
            onChange={(e) => setTyped(e.target.value)}
          />
        </label>
        <ChooseFiles
          words={{ files: "Upload files", folder: "Upload a folder" }}
          className="rounded border border-zinc-300 px-3 py-1.5 text-sm text-zinc-700 hover:bg-zinc-100 disabled:opacity-50"
          disabled={busy || wrong}
          onPick={send}
        >
          <span>No machine has to run for this.</span>
        </ChooseFiles>
      </div>
      <p className="mt-2">
        {wrong ? (
          <span className="text-red-700">
            Leave out the / at the beginning: this is a folder of the filesystem.
          </span>
        ) : (
          <>
            On a machine:{" "}
            <span className="break-all font-mono">
              {mount_point}/{folder}
            </span>
          </>
        )}
      </p>
      <UploadList instanceId={storageId(filesystem)} />
      {said && <p className="mt-2 text-zinc-700">{said}</p>}
    </div>
  );
}
