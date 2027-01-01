import { useEffect, useRef, useState } from "react";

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
// scrolled away from it meanwhile.
export type Pointed = { id: string; times: number };

export function usePointed() {
  const [pointed, setPointed] = useState<Pointed>({ id: "", times: 0 });
  const point = (id: string) => setPointed(({ times }) => ({ id, times: times + 1 }));
  return [pointed, point] as const;
}

// For the card: brought to the middle of the window, and with a ring around it.
export function usePointedAt<T extends HTMLElement>(id: string, pointed?: Pointed) {
  const ref = useRef<T>(null);
  const times = pointed?.id === id ? pointed.times : 0;
  useEffect(() => {
    if (times) ref.current?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [times]);
  return { ref, ring: times ? "ring-2 ring-teal-400" : "" };
}
