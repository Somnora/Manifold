"use client";

import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef } from "react";

type Props = {
  // What to do for each name in the address: "/models?action=deploy".
  answers: Record<string, (value: string) => void>;
  // The names that say what is open. They stay in the address, for a reload.
  keep?: string[];
};

// Does what a link asks of this page, also while the page is open already
// (Phase 485). The pages used to read the address once, as they opened, and "New
// agent session" in the command palette did nothing on the Workbench. What was
// done is taken out of the address, so that the same link works again.
export function Asked(props: Props) {
  // The static export is built without an address: only the browser has one.
  return (
    <Suspense>
      <Answer {...props} />
    </Suspense>
  );
}

function Answer({ answers, keep = [] }: Props) {
  const asked = useSearchParams().toString();
  const newest = useRef({ answers, keep });
  useEffect(() => {
    newest.current = { answers, keep };
  });
  useEffect(() => {
    const { answers, keep } = newest.current;
    // Not from `asked`: TokenGate may have taken its token out meanwhile.
    const left = new URLSearchParams(window.location.search);
    for (const [name, value] of new URLSearchParams(asked)) {
      answers[name]?.(value);
      if (answers[name] && !keep.includes(name)) left.delete(name);
    }
    const query = String(left) && `?${left}`;
    if (query !== window.location.search) {
      const { pathname, hash } = window.location;
      window.history.replaceState(null, "", `${pathname}${query}${hash}`);
    }
  }, [asked]);
  return null;
}

// Says in the address what is open now, for a reload and for the link to it.
export function remember(name: string, value: string) {
  window.history.replaceState(null, "", `?${name}=${encodeURIComponent(value)}`);
}
