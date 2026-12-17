"use client";

import {
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { createPortal } from "react-dom";

type CursorMode = "off" | "follow" | "tour";

const subscribe = () => () => {};
const useHydrated = () =>
  useSyncExternalStore(subscribe, () => true, () => false);

const DESTRUCTIVE = /\b(delete|remove|terminate|clear|revoke|cancel|stop)\b/i;

function targetLabel(element: HTMLElement): string {
  return (
    element.dataset.demoLabel ||
    element.getAttribute("aria-label") ||
    element.getAttribute("title") ||
    element.textContent ||
    element.tagName.toLowerCase()
  )
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 52);
}

function tourTargets(): HTMLElement[] {
  const candidates = Array.from(
    document.querySelectorAll<HTMLElement>(
      "[data-demo-target], main button, main a[href], main select, header nav a[href]",
    ),
  );
  const seen = new Set<string>();
  const safe = candidates.filter((element) => {
    if (element.closest("[data-demo-cursor-control]")) return false;
    if (element.matches(":disabled,[aria-disabled='true']")) return false;
    const style = getComputedStyle(element);
    if (style.display === "none" || style.visibility === "hidden") return false;
    const box = element.getBoundingClientRect();
    if (box.width < 8 || box.height < 8) return false;
    const label = targetLabel(element);
    if (!label || DESTRUCTIVE.test(label) || seen.has(label)) return false;
    seen.add(label);
    return true;
  });

  // Navigation establishes orientation; a small sample of page controls
  // demonstrates the current workflow without turning the tour into a
  // minutes-long crawl through every parameter field.
  const nav = safe.filter((element) => element.closest("header nav"));
  const page = safe.filter((element) => !element.closest("header nav"));
  return [...nav.slice(0, 6), ...page.slice(0, 8)];
}

const DEMO_CURSOR_STORAGE_KEY = "manifold-show-demo-cursor";
const DEMO_CURSOR_EVENT = "manifold-demo-cursor-pref";

export function readDemoCursorEnabled(): boolean {
  if (typeof window === "undefined") return false;
  try {
    return window.localStorage.getItem(DEMO_CURSOR_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

export function setDemoCursorEnabled(enabled: boolean): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(DEMO_CURSOR_STORAGE_KEY, enabled ? "1" : "0");
    window.dispatchEvent(new Event(DEMO_CURSOR_EVENT));
  } catch {
    /* private mode / unavailable storage */
  }
}

function subscribeDemoCursorPref(onStoreChange: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  window.addEventListener(DEMO_CURSOR_EVENT, onStoreChange);
  window.addEventListener("storage", onStoreChange);
  return () => {
    window.removeEventListener(DEMO_CURSOR_EVENT, onStoreChange);
    window.removeEventListener("storage", onStoreChange);
  };
}

export function DemoCursor() {
  const hydrated = useHydrated();
  const enabled = useSyncExternalStore(
    subscribeDemoCursorPref,
    readDemoCursorEnabled,
    () => false,
  );
  const [mode, setMode] = useState<CursorMode>("off");
  const cursorRef = useRef<HTMLDivElement>(null);
  const ringsRef = useRef<HTMLDivElement>(null);
  const labelRef = useRef<HTMLSpanElement>(null);
  const target = useRef({ x: 0, y: 0 });
  const current = useRef({ x: 0, y: 0 });

  const pulseAt = useCallback((x: number, y: number) => {
    const ring = document.createElement("span");
    ring.className = "demo-cursor-click";
    ring.style.left = `${x}px`;
    ring.style.top = `${y}px`;
    ring.addEventListener("animationend", () => ring.remove(), { once: true });
    ringsRef.current?.appendChild(ring);
  }, []);

  useEffect(() => {
    if (mode === "off") return;
    document.body.classList.add("demo-cursor-active");
    const start = {
      x: Math.round(window.innerWidth * 0.72),
      y: Math.round(window.innerHeight * 0.34),
    };
    target.current = start;
    current.current = start;
    let frame = 0;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const animate = () => {
      const ease = reduced ? 1 : mode === "tour" ? 0.11 : 0.26;
      current.current.x += (target.current.x - current.current.x) * ease;
      current.current.y += (target.current.y - current.current.y) * ease;
      if (cursorRef.current) {
        cursorRef.current.style.transform =
          `translate3d(${current.current.x}px, ${current.current.y}px, 0)`;
      }
      frame = requestAnimationFrame(animate);
    };
    frame = requestAnimationFrame(animate);
    return () => {
      cancelAnimationFrame(frame);
      document.body.classList.remove("demo-cursor-active");
    };
  }, [mode]);

  useEffect(() => {
    if (mode === "off") return;
    const onPointerMove = (event: PointerEvent) => {
      if (mode === "tour") return;
      target.current = { x: event.clientX, y: event.clientY };
    };
    const onPointerDown = (event: PointerEvent) => {
      if ((event.target as Element | null)?.closest("[data-demo-cursor-control]")) {
        return;
      }
      if (mode === "tour") setMode("follow");
      target.current = { x: event.clientX, y: event.clientY };
      pulseAt(event.clientX, event.clientY);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setMode("off");
    };
    document.addEventListener("pointermove", onPointerMove, { passive: true });
    document.addEventListener("pointerdown", onPointerDown, { passive: true });
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointermove", onPointerMove);
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [mode, pulseAt]);

  useEffect(() => {
    if (mode !== "tour") return;
    const targets = tourTargets();
    if (targets.length === 0) {
      const timer = window.setTimeout(() => setMode("follow"), 0);
      return () => window.clearTimeout(timer);
    }

    let index = 0;
    let active: HTMLElement | null = null;
    const timers: number[] = [];
    const later = (fn: () => void, delay: number) => {
      const timer = window.setTimeout(fn, delay);
      timers.push(timer);
    };
    const step = () => {
      if (index >= targets.length) {
        if (labelRef.current) labelRef.current.textContent = "Tour complete";
        later(() => setMode("follow"), 850);
        return;
      }
      active?.classList.remove("demo-cursor-target");
      active = targets[index++];
      active.scrollIntoView({ behavior: "smooth", block: "center" });
      if (labelRef.current) labelRef.current.textContent = targetLabel(active);
      later(() => {
        if (!active?.isConnected) return;
        const box = active.getBoundingClientRect();
        target.current = {
          x: Math.round(box.left + Math.min(box.width * 0.5, 42)),
          y: Math.round(box.top + box.height * 0.5),
        };
        active.classList.add("demo-cursor-target");
      }, 320);
      later(() => {
        pulseAt(target.current.x, target.current.y);
        active?.classList.add("demo-cursor-pressed");
        later(() => active?.classList.remove("demo-cursor-pressed"), 180);
      }, 1180);
      later(step, 1900);
    };
    step();
    return () => {
      timers.forEach(window.clearTimeout);
      active?.classList.remove("demo-cursor-target", "demo-cursor-pressed");
    };
  }, [mode, pulseAt]);

  const overlay = mode !== "off" && (
    <div className="pointer-events-none fixed inset-0 z-[100]" aria-hidden="true">
      <div ref={ringsRef} className="absolute inset-0" />
      <div ref={cursorRef} className="demo-cursor absolute left-0 top-0">
        <svg width="29" height="34" viewBox="0 0 29 34" fill="none">
          <path
            d="M2.4 1.8 25.7 20l-11.1 1.7-5.4 9.9L2.4 1.8Z"
            fill="#f6f6f9"
            stroke="#0b0b0e"
            strokeWidth="2.3"
            strokeLinejoin="round"
          />
          <path d="m14.6 21.7 5.7 8.1" stroke="#0b0b0e" strokeWidth="2.3" />
        </svg>
        <span
          ref={labelRef}
          className={`demo-cursor-label ${mode === "tour" ? "opacity-100" : "opacity-0"}`}
        />
      </div>
    </div>
  );

  if (!enabled) return null;

  return (
    <>
      <div
        data-demo-cursor-control
        className="flex h-8 items-center overflow-hidden rounded border border-zinc-300 bg-zinc-100/70 text-zinc-500"
      >
        <button
          type="button"
          aria-label={mode === "off" ? "Show demo cursor" : "Hide demo cursor"}
          aria-pressed={mode !== "off"}
          title="Show the pointer and click ripples in recordings"
          onClick={() => setMode((value) => (value === "off" ? "follow" : "off"))}
          className={`grid h-7 w-8 place-items-center hover:text-zinc-900 ${
            mode !== "off" ? "bg-teal-400/15 text-teal-400" : ""
          }`}
        >
          <svg width="14" height="16" viewBox="0 0 29 34" fill="none" aria-hidden="true">
            <path
              d="M2.4 1.8 25.7 20l-11.1 1.7-5.4 9.9L2.4 1.8Z"
              fill="currentColor"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinejoin="round"
            />
          </svg>
        </button>
        <button
          type="button"
          aria-label={mode === "tour" ? "Stop cursor tour" : "Play cursor tour"}
          title="Animate a safe tour of visible controls (no actions are executed)"
          onClick={() => setMode((value) => (value === "tour" ? "follow" : "tour"))}
          className={`grid h-7 w-8 place-items-center border-l border-zinc-300 hover:text-zinc-900 ${
            mode === "tour" ? "bg-teal-400/15 text-teal-400" : ""
          }`}
        >
          {mode === "tour" ? (
            <span className="h-2.5 w-2.5 rounded-[2px] bg-current" />
          ) : (
            <span className="ml-0.5 block h-0 w-0 border-y-[5px] border-l-[8px] border-y-transparent border-l-current" />
          )}
        </button>
      </div>
      {hydrated && overlay ? createPortal(overlay, document.body) : null}
    </>
  );
}
