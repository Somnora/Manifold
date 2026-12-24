"use client";

import { useCallback, useRef, useState, type UIEvent } from "react";

/** Keeps a scrolling box at its end while something is added to it, until the
 * person scrolls up. Down at the end again, it goes on following.
 *
 *   const { box, onScroll, following, follow } = useFollow();
 *   <div ref={box} onScroll={onScroll} className="overflow-y-auto">
 *     <div>…everything inside, in one element…</div>
 *   </div>
 *
 * A box that appears starts at its end. follow() goes there at once.
 *
 * What counts is the size of the box and of what is in it, whatever changed
 * it: a turn, live output, or a bar below that takes some of the height.
 * It jumps and does not glide: on the way the box is not at its end, and that
 * cannot be told from a person who scrolled. */
export function useFollow() {
  const element = useRef<HTMLDivElement | null>(null);
  // Read by the observer, which runs before React has rendered a change.
  // With the state alone, the bar that appears after scrolling up made the
  // box smaller, and the box was sent back to its end.
  const follows = useRef(true);
  const lastTop = useRef(0);
  const [following, setFollowing] = useState(true);

  const set = useCallback((on: boolean) => {
    follows.current = on;
    setFollowing(on);
  }, []);

  const toEnd = useCallback(() => {
    const el = element.current;
    if (!el || !follows.current) return;
    el.scrollTop = el.scrollHeight;
    lastTop.current = el.scrollTop;
  }, []);

  const box = useCallback(
    (el: HTMLDivElement) => {
      element.current = el;
      set(true);
      const watcher = new ResizeObserver(toEnd);
      watcher.observe(el);
      if (el.firstElementChild) watcher.observe(el.firstElementChild);
      return () => {
        watcher.disconnect();
        element.current = null;
      };
    },
    [set, toEnd],
  );

  function onScroll(e: UIEvent<HTMLDivElement>) {
    const el = e.currentTarget;
    const movedUp = el.scrollTop < lastTop.current;
    lastTop.current = el.scrollTop;
    const left = el.scrollHeight - el.scrollTop - el.clientHeight;
    // Moved up and still at the end: what is inside became shorter.
    if (left < 2) set(true);
    else if (movedUp) set(false);
    else if (left < 80) set(true);
  }

  function follow() {
    set(true);
    toEnd();
  }

  return { box, onScroll, following, follow };
}
