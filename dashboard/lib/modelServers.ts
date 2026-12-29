// The model servers that do not answer yet. The list of live models begins when
// a server's container runs. Before that comes the machine, for up to 40
// minutes, and it costs money meanwhile.
import type { Brain, Task } from "./api";

const LATELY_MS = 60 * 60 * 1000;

// Those that wait or run, and what became of one that failed in the last hour,
// unless its model was started again since. Tasks come newest first.
export function serversNow(tasks: Task[], now: number): Task[] {
  return tasks.filter(
    (t, i) =>
      t.serves &&
      (t.status === "queued" ||
        t.status === "running" ||
        (t.status === "failed" &&
          t.error !== "cancelled by user" &&
          t.finished_at !== null &&
          now - Date.parse(t.finished_at) < LATELY_MS &&
          !tasks.slice(0, i).some((later) => later.serves === t.serves))),
  );
}

export const isListed = (t: Task, brains: Brain[]) =>
  t.status === "running" &&
  brains.some(
    (b) => b.model === t.serves && b.ref.startsWith(`instance:${t.instance_id}`),
  );
