// Files on their way from this browser to an instance.
//
// A file goes up in one request, and the backend writes it on to the
// instance while it comes in. What breaks off goes on from what has arrived.
//
// The list lives outside the panels. Closing a panel or going to another
// page does not end an upload, and every file panel of the instance shows it.
import { useSyncExternalStore } from "react";
import { api, ApiError } from "./api";
import { API_BASE } from "./backend";
import { authHeaders, notifyUnauthorized } from "./token";

export type Upload = {
  id: number;
  instanceId: string;
  name: string;
  // null after a break, until the instance has said how much arrived.
  sent: number | null;
  total: number;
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

// Resolves with where the file is on the instance, or with null when the
// upload was stopped. A `dest` that ends in "/" is a folder.
export async function uploadFile(
  instanceId: string,
  file: File,
  dest = "inbox/",
): Promise<{ path: string; bytes: number } | null> {
  const path = dest.endsWith("/") ? dest + file.name : dest;
  const id = ++lastId;
  const stop = new AbortController();
  stops.set(id, stop);
  show([
    ...uploads,
    {
      id,
      instanceId,
      name: file.name,
      sent: 0,
      total: file.size,
      problem: "",
      failed: false,
    },
  ]);
  try {
    const done = await run(id, instanceId, file, path, stop.signal);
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
  file: File,
  path: string,
  stop: AbortSignal,
): Promise<{ path: string; bytes: number } | null> {
  let begun = false;
  let furthest = 0;
  for (let tries = 1; !stop.aborted; tries++) {
    try {
      // Asked first: it refuses what the upload would refuse, and a
      // browser that is still sending does not get to see a refusal.
      const there = await api.uploadArrived(instanceId, path, file.size);
      // What is there before this upload began is of another one.
      const offset = begun ? there.arrived_bytes : 0;
      if (offset > furthest) {
        furthest = offset;
        tries = 1;
      }
      begun = true;
      update(id, { sent: offset, problem: "" });
      return await send(
        `${API_BASE}${api.uploadPath(instanceId, path, file.size)}&offset=${offset}`,
        file.slice(offset),
        (bytes) => update(id, { sent: offset + bytes }),
        stop,
      );
    } catch (err) {
      if (stop.aborted) break;
      const readable = await canRead(file);
      const problem = readable
        ? reason(err)
        : `${file.name} was changed or moved on this computer. Choose it again.`;
      if (!begun) throw new ApiError(0, problem);
      if (!readable || tries >= TRIES) {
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
    return `What had arrived may still be on the instance, as ${path}.part.`;
  }
}

// A browser does not read a file that changed after it was chosen.
async function canRead(file: File): Promise<boolean> {
  try {
    await file.slice(0, 1).arrayBuffer();
    return true;
  } catch {
    return false;
  }
}

function reason(err: unknown): string {
  return err instanceof ApiError ? err.message : String(err);
}

// XMLHttpRequest, because fetch does not tell how much it has sent.
function send(
  url: string,
  body: Blob,
  onSent: (bytes: number) => void,
  stop: AbortSignal,
): Promise<{ path: string; bytes: number }> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const abort = () => request.abort();
    request.open("PUT", url);
    for (const [name, value] of Object.entries(authHeaders())) {
      request.setRequestHeader(name, value);
    }
    request.upload.onprogress = (event) => onSent(event.loaded);
    request.onloadend = () => {
      stop.removeEventListener("abort", abort);
      const answer = parse(request.responseText);
      if (request.status === 401) notifyUnauthorized();
      if (request.status >= 200 && request.status < 300) {
        resolve(answer as { path: string; bytes: number });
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
