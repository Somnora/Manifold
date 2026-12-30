"use client";

import { useCallback, useEffect, useRef, useState } from "react";

// Poll an async loader on an interval. Boring by design: the backend is
// local, payloads are tiny, and polling keeps the dashboard state honest
// without a websocket layer. `refresh()` forces an immediate reload.
//
// `key` names what is asked about, when that can change while the component
// stays (the chosen session). What is returned always belongs to the current
// key: after a change that is nothing until its own answer is there, which is
// asked for at once. Without it the answer about the thing before stays up,
// for good if the new one cannot be loaded.
//
// ONCE instead of an interval is for what hardly changes: the machines that a
// cloud offers, a setting. It is asked for until there is an answer, and then
// only by refresh(). A request that is made once and fails leaves the page
// wrong until somebody reloads it.
//
// Two rules keep it from becoming the freeze it was. Both exist because
// `setInterval` fires on a schedule while a request takes however long it
// takes, and lib/api.ts waits 30 SECONDS before giving up:
//
//  1. One poll at a time. A tick that lands while the previous one is
//     still out is dropped (or deferred, if someone asked for it). Without
//     this, a slow backend makes every hook queue a new fetch every
//     interval while none of them finish - arrivals outrun completions,
//     so the queue grows without bound. A browser only opens ~6
//     connections per origin, so the rest sit in its network queue, and
//     the fetch behind a click on a tab sits there too. That is the
//     "app froze, I have to restart it" report: the queue never drains,
//     because the pile-up is what makes it slow.
//
//  2. A hidden document does not poll. Timers in a background window are
//     throttled and coalesced, then fire in a burst on wake, which is
//     precisely the moment the backend is slowest (stale connections, a
//     laptop that just resumed). Stepping away used to build the pile-up
//     that greeted you on return. Coming back polls once, immediately.

export const ONCE = 0;
const ASK_AGAIN_MS = 10_000;

type Answer<T> = {
  key: string | null;
  data: T | null;
  error: string;
  lastSuccess: Date | null;
};

export function usePolling<T>(
  load: () => Promise<T>,
  intervalMs: number,
  key: string | null = null,
): {
  data: T | null;
  error: string;
  /** true when data exists but the LATEST poll failed: what's on screen is
      a snapshot from lastSuccess, not live state. Render it as such. */
  stale: boolean;
  lastSuccess: Date | null;
  /** ends when the answer is there */
  refresh: () => Promise<void>;
} {
  const nothing: Answer<T> = { key, data: null, error: "", lastSuccess: null };
  const [answer, setAnswer] = useState(nothing);
  const wanted = useRef({ load, key });
  useEffect(() => {
    wanted.current = { load, key };       // before the effect that asks
  });
  const inFlight = useRef<{ key: string | null; again: boolean } | null>(null);
  const answered = useRef<{ key: string | null } | null>(null);

  const tick = useCallback(async () => {
    if (inFlight.current && inFlight.current.key === wanted.current.key) {
      // Someone wants fresh data and a poll is already out. Remember it
      // and run once more when that one lands, rather than dropping the
      // request: refresh() after a mutation must not leave stale state on
      // screen for a whole interval. Interval ticks set the same flag, so
      // at most ONE extra poll is ever owed, however many pile up here.
      inFlight.current.again = true;
      return;
    }
    // A poll for another key may still be out. It is not waited for, and
    // it ends without a word.
    const poll = { key: wanted.current.key, again: false };
    inFlight.current = poll;
    do {
      poll.again = false;
      let change: (old: Answer<T>) => Answer<T>;
      try {
        const data = await wanted.current.load();
        const lastSuccess = new Date();
        change = () => ({ key: poll.key, data, error: "", lastSuccess });
        if (inFlight.current === poll) answered.current = { key: poll.key };
      } catch (e) {
        const error = e instanceof Error ? e.message : String(e);
        change = (old) =>
          old.key === poll.key
            ? { ...old, error }
            : { key: poll.key, data: null, error, lastSuccess: null };
      }
      if (inFlight.current !== poll) return;
      setAnswer(change);
    } while (poll.again);
    inFlight.current = null;
  }, []);

  useEffect(() => {
    tick();
    const done = () =>
      intervalMs === ONCE && answered.current?.key === wanted.current.key;
    const id = setInterval(() => {
      if (typeof document !== "undefined" && document.hidden) return;
      if (!done()) tick();
    }, intervalMs || ASK_AGAIN_MS);
    // Back from another tab, another app, or a sleeping laptop: reload now
    // instead of showing whatever was true when the window was hidden.
    const onVisible = () => {
      if (!document.hidden && !done()) tick();
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      clearInterval(id);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [tick, intervalMs, key]);

  const { data, error, lastSuccess } = answer.key === key ? answer : nothing;
  return { data, error, stale: !!(error && data), lastSuccess, refresh: tick };
}
