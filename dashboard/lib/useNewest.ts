"use client";

import { useEffect, useState } from "react";
import { usePolling } from "@/lib/usePolling";

// A list that the backend cuts after its newest entries, and its `total`. `more`
// asks for the next ones; it is undefined where the backend gives out no more.
// The answer goes to <ShowOlder>, or the page would look as if that were all.
export function useNewest<T extends { total: number }>(
  ask: (limit: number) => Promise<T>,
  intervalMs: number,
  { first, step, most }: { first: number; step: number; most: number },
) {
  const [limit, setLimit] = useState(first);
  const polled = usePolling(() => ask(limit), intervalMs);
  const { refresh } = polled;
  useEffect(() => {
    if (limit > first) refresh();
  }, [limit, first, refresh]);
  return {
    ...polled,
    more: limit < most ? () => setLimit((n) => Math.min(n + step, most)) : undefined,
  };
}
