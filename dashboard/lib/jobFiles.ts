// The files that a job brings along. They are chosen in its form and sent to
// Manifold when it is queued, which puts them on the job's filesystem before
// the job starts. So a job on a machine of its own needs none that is running.
import { api, ApiError, type JobFile, type NamesFile } from "./api";
import { API_BASE } from "./backend";
import type { Chosen } from "./folderPick";
import { packFolder } from "./folderTar";
import { canRead, firstUnreadable, reason, send } from "./uploads";

// Files, or a whole folder.
export type Picked = File[] | Chosen;

// One of them, with its place on the filesystem.
export type Along = { path: string; what: File | Chosen };

// What was chosen for a field that has this value.
export function placed(names: NamesFile, value: string, picked: Picked): Along[] {
  const at = `${names.below}${value.replace(/\/+$/, "")}`;
  if (!Array.isArray(picked)) return [{ path: at, what: picked }];
  return picked.map((file) => ({
    path: names.folder ? `${at}/${file.name}` : at,
    what: file,
  }));
}

export function sizeOf(what: File | Chosen): number {
  return what instanceof File
    ? what.size
    : what.items.reduce((sum, { file }) => sum + file.size, 0);
}

// What Manifold keeps already. The job may be refused after its files have
// been sent, and is queued again with another setting.
const kept = new WeakMap<File | Chosen, string>();

export function forget(files: Along[]) {
  files.forEach(({ what }) => kept.delete(what));
}

// Sends them one after the other; `onSent` gets the bytes of all of them.
export async function keepFiles(
  files: Along[],
  onSent: (sent: number, total: number) => void,
  stop: AbortSignal,
): Promise<JobFile[]> {
  const total = files.reduce((sum, { what }) => sum + sizeOf(what), 0);
  let before = 0;
  const done: JobFile[] = [];
  for (const { path, what } of files) {
    const folder = !(what instanceof File);
    let id = kept.get(what);
    if (!id) {
      const body = folder ? packFolder(what.items) : what;
      try {
        const answer = await send<{ id: string }>(
          "POST",
          `${API_BASE}${api.jobFilePath(body.size)}`,
          body,
          (bytes) => onSent(Math.min(before + bytes, total), total),
          stop,
        );
        id = answer.id;
      } catch (err) {
        if (stop.aborted) throw err;
        const changed = folder
          ? await firstUnreadable(what.items)
          : (await canRead(what)) ? null : what.name;
        throw new ApiError(
          0,
          changed
            ? `${changed} was changed or moved on this computer. Choose ${folder ? what.name : "it"} again.`
            : `${what.name} could not be sent: ${reason(err)}`,
        );
      }
      kept.set(what, id);
    }
    before += sizeOf(what);
    onSent(before, total);
    done.push({ id, path, ...(folder ? { folder } : {}) });
  }
  return done;
}
