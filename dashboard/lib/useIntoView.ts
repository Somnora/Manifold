import { useCallback, useEffect, useRef, useState } from "react";

// For something that opens below the edge of the window, where the button that opened it
// seemed to do nothing. `grown` changes when more of it is there: then it is brought into
// view once more.
export function useIntoView<T extends HTMLElement>(open: boolean, grown?: unknown) {
  const ref = useRef<T>(null);
  useEffect(() => {
    if (open) ref.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [open, grown]);
  return ref;
}

// The one card that a link to this page asked for, "/jobs?job=<id>" (Phase 642).
// `times` changes when the same one is asked for again, by somebody who has
// scrolled away from it meanwhile. `first` is true once for each time: a job that
// ends moves to another list, and the page must not jump after it.
export type Pointed = { id: string; times: number; first: (times: number) => boolean };

export function usePointed() {
  const [{ id, times }, setPointed] = useState({ id: "", times: 0 });
  const scrolled = useRef(0);
  const first = useCallback((times: number) => {
    const isFirst = scrolled.current !== times;
    scrolled.current = times;
    return isFirst;
  }, []);
  const point = (id: string) => setPointed((was) => ({ id, times: was.times + 1 }));
  const pointed: Pointed = { id, times, first };
  return [pointed, point] as const;
}

// For the card: brought to the middle of the window, and with a ring around it. What
// stands above it may still be loading and would push it out of the window, so it is
// brought back while the page grows: for a few seconds, or until somebody does something.
const BY_HAND = ["wheel", "touchstart", "pointerdown", "keydown"];

export function usePointedAt<T extends HTMLElement>(id: string, pointed?: Pointed) {
  const ref = useRef<T>(null);
  const times = pointed?.id === id ? pointed.times : 0;
  const first = pointed?.first;
  useEffect(() => {
    if (!times || !first?.(times)) return;
    const show = () => ref.current?.scrollIntoView({ block: "center", behavior: "smooth" });
    show();
    const grows = new ResizeObserver(show);
    grows.observe(document.body);
    const stop = () => {
      grows.disconnect();
      clearTimeout(end);
      for (const what of BY_HAND) window.removeEventListener(what, stop);
    };
    const end = setTimeout(stop, 4000);
    for (const what of BY_HAND) window.addEventListener(what, stop, { passive: true });
    return stop;
  }, [times, first]);
  return { ref, ring: times ? "ring-2 ring-teal-400" : "" };
}
