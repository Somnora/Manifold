import { api } from "./api";
import { authHeaders, notifyUnauthorized } from "./token";

// What a running agent session says while it happens: the text as it is
// written, a command's output, each finished step.
//
// Every such stream ends some time. The backend ends each one after an hour,
// this computer sleeps, Manifold is started again. The Workbench opened it
// once, so from then on it showed no live text (Phase 256). This goes back
// for it, and asks for what came after the last event that arrived.

export type SessionEvent = {
  id?: number;
  kind?: string;
  data?: Record<string, unknown>;
};

const FIRST_WAIT_MS = 1_000;
const LONGEST_WAIT_MS = 10_000;
// The backend sends a sign of life every 15 seconds. Without one for this
// long the connection is dead, also when nobody has said so.
const SILENT_MS = 45_000;

const pause = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    if (signal.aborted) return resolve();
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      resolve();
    }, { once: true });
  });

/** Follows a session until `signal` ends it. `onLive` says whether the stream
    is open now. */
export async function followSession(
  sessionId: string,
  signal: AbortSignal,
  onEvent: (event: SessionEvent) => void,
  onLive: (live: boolean) => void,
): Promise<void> {
  let after = 0;
  let wait = FIRST_WAIT_MS;
  while (!signal.aborted) {
    const connection = new AbortController();
    const end = () => connection.abort();
    signal.addEventListener("abort", end);
    let silent: ReturnType<typeof setTimeout> | undefined;
    const heard = () => {
      clearTimeout(silent);
      silent = setTimeout(end, SILENT_MS);
    };
    try {
      heard();
      const resp = await fetch(api.harnessEventsUrl(sessionId, after), {
        headers: authHeaders(),
        signal: connection.signal,
      });
      if (resp.status === 401) notifyUnauthorized();
      // A session that is gone, or not for this person: asking again does not
      // change that, and the page says it (it asks for the session too).
      if (resp.status >= 400 && resp.status < 500) return;
      if (resp.ok && resp.body) {
        onLive(true);
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        for (;;) {
          const { value, done } = await reader.read();
          if (done || signal.aborted) break;
          heard();
          wait = FIRST_WAIT_MS;
          buffer += decoder.decode(value, { stream: true });
          const blocks = buffer.split("\n\n");
          buffer = blocks.pop() ?? "";
          for (const block of blocks) {
            const line = block.split("\n").find((l) => l.startsWith("data:"));
            if (!line) continue;                // a sign of life
            const event = JSON.parse(line.slice(5)) as SessionEvent;
            if (typeof event.id === "number") after = event.id;
            onEvent(event);
          }
        }
      }
    } catch {
      // It broke, or `signal` ended it. The loop knows which.
    } finally {
      clearTimeout(silent);
      signal.removeEventListener("abort", end);
      if (!signal.aborted) onLive(false);
    }
    await pause(wait, signal);
    wait = Math.min(wait * 2, LONGEST_WAIT_MS);
  }
}
