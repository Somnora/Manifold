// Files on their way from this browser to an instance, or to a filesystem
// while no machine runs (uploadToStorage).
//
// A file goes up in one request, and the backend writes it on to the
// instance while it comes in. What breaks off goes on from what has arrived.
//
// The list lives outside the panels. Closing a panel or going to another
// page does not end an upload, and every file panel of the instance shows it.
import { useSyncExternalStore } from "react";
import { api, ApiError } from "./api";
import { API_BASE } from "./backend";
import type { Chosen, Item } from "./folderPick";
import { ARCHIVE, packFolder } from "./folderTar";
import { authHeaders, notifyUnauthorized } from "./token";

export type Upload = {
  id: number;
  instanceId: string; // or storageId() of a filesystem
  name: string;
  // Sent as one archive, which is unpacked there when all of it has arrived.
  isFolder: boolean;
  // null after a break, until the instance has said how much arrived.
  sent: number | null;
  total: number;
  // What goes on there when all of it was sent. Empty where nothing does.
  atEnd: string;
  // Why it is not moving right now. Empty while it is.
  problem: string;
  // It does not go on. It stays on the list until somebody has read why:
  // the panel may have been closed when it happened.
  failed: boolean;
};

// After a break: how often it is tried without getting further, and how soon.
const TRIES = 40;
const RETRY_MS = 5_000;

let uploads: readonly Upload[] = [];
let lastId = 0;
const watchers = new Set<() => void>();
const stops = new Map<number, AbortController>();

function show(next: readonly Upload[]) {
  uploads = next;
  watchers.forEach((tell) => tell());
}

function update(id: number, change: Partial<Upload>) {
  show(uploads.map((u) => (u.id === id ? { ...u, ...change } : u)));
}

export function useUploads(instanceId: string): Upload[] {
  const all = useSyncExternalStore(
    (tell) => {
      watchers.add(tell);
      return () => watchers.delete(tell);
    },
    () => uploads,
    () => uploads,
  );
  return all.filter((u) => u.instanceId === instanceId);
}

export function stopUpload(id: number) {
  stops.get(id)?.abort();
}

// Takes an upload that failed off the list.
export function dismissUpload(id: number) {
  show(uploads.filter((u) => u.id !== id));
}

type Arrived = { path: string; bytes: number };

// What is sent. `changed` names a file that the browser can no longer read.
type Cargo = {
  name: string;
  isFolder: boolean;
  path: string;
  body: Blob;
  changed: () => Promise<string | null>;
};

// Resolves with where the file is on the instance, or with null when the
// upload was stopped. A `dest` that ends in "/" is a folder.
export function uploadFile(
  instanceId: string,
  file: File,
  dest = "inbox/",
): Promise<Arrived | null> {
  return upload(instanceId, {
    name: file.name,
    isFolder: false,
    path: dest.endsWith("/") ? dest + file.name : dest,
    body: file,
    changed: async () => ((await canRead(file)) ? null : file.name),
  });
}

// The folder is merged into one of its name in `dest`: a file of the same
// name is replaced, the others stay.
export async function uploadFolder(
  instanceId: string,
  { name, items }: Chosen,
  dest: string,
): Promise<Arrived | null> {
  const there = `${dest.replace(/\/*$/, dest ? "/" : "")}${name}`;
  const done = await upload(instanceId, {
    name: `${name}/`,
    isFolder: true,
    path: `${there}/${ARCHIVE}`,
    body: packFolder(items),
    changed: () => firstUnreadable(items),
  });
  return (
    done && {
      path: done.path,
      // Of the files, not of the archive.
      bytes: items.reduce((sum, { file }) => sum + file.size, 0),
    }
  );
}

function upload(instanceId: string, cargo: Cargo): Promise<Arrived | null> {
  const { name, isFolder, body } = cargo;
  const atEnd = isFolder ? "Unpacking there..." : "";
  return listed(
    { instanceId, name, isFolder, total: body.size, atEnd },
    (id, stop) => run(id, instanceId, cargo, stop),
  );
}

export const storageId = (filesystem: string) => `storage:${filesystem}`;

// Puts the files there one after the other and resolves with how many
// arrived: fewer when it was stopped. The backend itself tries again what
// does not get through to Lambda, so nothing goes on here after a break.
export function uploadToStorage(
  filesystem: string,
  name: string,
  files: { key: string; file: File }[],
  replace: boolean,
): Promise<number> {
  const total = files.reduce((sum, { file }) => sum + file.size, 0);
  const atEnd = "Storing it there...";
  return listed(
    { instanceId: storageId(filesystem), name, isFolder: false, total, atEnd },
    async (id, stop) => {
      let before = 0;
      for (const [arrived, { key, file }] of files.entries()) {
        try {
          await send(
            "PUT",
            `${API_BASE}${api.storageFilePath(filesystem, key)}&total=${file.size}&replace=${replace}`,
            file,
            (bytes) => update(id, { sent: before + bytes }),
            stop,
          );
        } catch (err) {
          if (stop.aborted) return arrived;
          const why = (await canRead(file))
            ? await whyRefused(err, () => api.storageFiles(filesystem, key))
            : `${file.name} was changed or moved on this computer. Choose it again.`;
          const others =
            files.length > 1
              ? ` ${arrived} of the ${files.length} files arrived.`
              : "";
          throw new ApiError(0, `${why}${others}`);
        }
        before += file.size;
      }
      return files.length;
    },
  );
}

// A browser that is still sending does not get to see why it was refused.
// A small question in the same matter does.
async function whyRefused(
  err: unknown,
  ask: () => Promise<unknown>,
): Promise<string> {
  if (err instanceof ApiError && err.status !== 0) return err.message;
  try {
    await ask();
  } catch (other) {
    return reason(other);
  }
  return reason(err);
}

// Keeps an upload on the list for as long as `work` goes on.
async function listed<Done>(
  what: Pick<Upload, "instanceId" | "name" | "isFolder" | "total" | "atEnd">,
  work: (id: number, stop: AbortSignal) => Promise<Done>,
): Promise<Done> {
  const id = ++lastId;
  const stop = new AbortController();
  stops.set(id, stop);
  show([...uploads, { id, ...what, sent: 0, problem: "", failed: false }]);
  try {
    const done = await work(id, stop.signal);
    dismissUpload(id);
    return done;
  } catch (err) {
    update(id, { sent: null, problem: reason(err), failed: true });
    throw err;
  } finally {
    stops.delete(id);
  }
}

async function run(
  id: number,
  instanceId: string,
  { name, isFolder, path, body, changed }: Cargo,
  stop: AbortSignal,
): Promise<Arrived | null> {
  let begun = false;
  let furthest = 0;
  for (let tries = 1; !stop.aborted; tries++) {
    try {
      // Asked first: it refuses what the upload would refuse, and a
      // browser that is still sending does not get to see a refusal.
      const there = await api.uploadArrived(instanceId, path, body.size);
      // What is there before this upload began is of another one.
      const offset = begun ? there.arrived_bytes : 0;
      if (offset > furthest) {
        furthest = offset;
        tries = 1;
      }
      begun = true;
      update(id, { sent: offset, problem: "" });
      return await send<Arrived>(
        "PUT",
        `${API_BASE}${api.uploadPath(instanceId, path, body.size)}&offset=${offset}${isFolder ? "&unpack=true" : ""}`,
        body.slice(offset),
        (bytes) => update(id, { sent: offset + bytes }),
        stop,
      );
    } catch (err) {
      if (stop.aborted) break;
      const other = await changed();
      const problem = other
        ? `${other} was changed or moved on this computer. Choose ${isFolder ? name : "it"} again.`
        : reason(err);
      if (!begun) throw new ApiError(0, problem);
      // 422: all of it arrived, and it could not be unpacked there.
      const refused = err instanceof ApiError && err.status === 422;
      if (other || refused || tries >= TRIES) {
        const left = await clearAway(instanceId, path);
        throw new ApiError(0, `${problem} ${left}`.trim());
      }
      update(id, { sent: null, problem });
      await pause(RETRY_MS, stop);
    }
  }
  const left = await clearAway(instanceId, path);
  if (left) throw new ApiError(0, `Stopped. ${left}`);
  return null;
}

// Removes what had arrived of an upload that does not go on. Returns what
// to say when that did not work.
async function clearAway(instanceId: string, path: string): Promise<string> {
  try {
    await api.uploadDiscard(instanceId, path);
    return "";
  } catch {
    return `What had arrived may still be on the machine, as ${path}.part.`;
  }
}

export async function firstUnreadable(items: Item[]): Promise<string | null> {
  for (let i = 0; i < items.length; i += 100) {
    const some = items.slice(i, i + 100);
    const readable = await Promise.all(some.map(({ file }) => canRead(file)));
    const bad = readable.indexOf(false);
    if (bad >= 0) return some[bad].path;
  }
  return null;
}

// A browser does not read a file that changed after it was chosen.
export async function canRead(file: File): Promise<boolean> {
  try {
    await file.slice(0, 1).arrayBuffer();
    return true;
  } catch {
    return false;
  }
}

export function reason(err: unknown): string {
  return err instanceof ApiError ? err.message : String(err);
}

// XMLHttpRequest, because fetch does not tell how much it has sent.
export function send<Answer>(
  method: "PUT" | "POST",
  url: string,
  body: Blob,
  onSent: (bytes: number) => void,
  stop: AbortSignal,
): Promise<Answer> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const abort = () => request.abort();
    request.open(method, url);
    for (const [name, value] of Object.entries(authHeaders())) {
      request.setRequestHeader(name, value);
    }
    request.upload.onprogress = (event) => onSent(event.loaded);
    request.onloadend = () => {
      stop.removeEventListener("abort", abort);
      const answer = parse(request.responseText);
      if (request.status === 401) notifyUnauthorized();
      if (request.status >= 200 && request.status < 300) {
        resolve(answer as Answer);
      } else {
        reject(
          new ApiError(
            request.status,
            typeof answer.detail === "string"
              ? answer.detail
              : "The connection broke off.",
          ),
        );
      }
    };
    stop.addEventListener("abort", abort);
    request.send(body);
    if (stop.aborted) abort();
  });
}

function parse(raw: string): Record<string, unknown> {
  try {
    return JSON.parse(raw);
  } catch {
    return {};
  }
}

function pause(ms: number, stop: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, ms);
    stop.addEventListener("abort", () => {
      clearTimeout(timer);
      resolve();
    });
  });
}
