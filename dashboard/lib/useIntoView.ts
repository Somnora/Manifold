import { useEffect, useRef } from "react";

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
