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
  const last = useRef({ top: 0, height: 0, inside: 0 });
  const [following, setFollowing] = useState(true);

  const set = useCallback((on: boolean) => {
    follows.current = on;
    setFollowing(on);
  }, []);

  const remember = useCallback((el: HTMLDivElement) => {
    last.current = {
      top: el.scrollTop,
      height: el.clientHeight,
      inside: el.scrollHeight,
    };
  }, []);

  const toEnd = useCallback(() => {
    const el = element.current;
    if (!el || !follows.current) return;
    el.scrollTop = el.scrollHeight;
    remember(el);
  }, [remember]);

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
    // At the end, a box that gets taller moves up by as much, and so it does
    // when what is inside gets shorter. That was nobody's hand: the bar goes
    // away when a message is sent, and the answer can be there already.
    const { top, height, inside } = last.current;
    const byItself =
      Math.max(0, el.clientHeight - height) +
      Math.max(0, inside - el.scrollHeight);
    const movedUp = top - el.scrollTop > (byItself && byItself + 1);
    remember(el);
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
