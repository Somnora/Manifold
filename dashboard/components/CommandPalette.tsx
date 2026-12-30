"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { ModalPortal } from "@/components/ModalPortal";
import { useTerminalDock } from "@/components/TerminalDock";
import { useApprovals } from "@/components/GlobalApprovalBanner";
import { SETTINGS_TABS } from "@/lib/settingsTabs";

type PaletteItem = {
  id: string;
  label: string;
  detail: string;
  group: "Actions" | "Navigate";
  keywords: string;
  run: () => void;
};

// Global Cmd+K / Ctrl+K command palette: instant navigation and workflow
// actions across Manifold with zero background polling.
export function CommandPaletteButton() {
  const router = useRouter();
  const { toggleLocal } = useTerminalDock();
  const { waiting, setOpen: setApprovalsOpen } = useApprovals();

  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen((prev) => {
          const next = !prev;
          if (next) {
            setQuery("");
            setSelected(0);
          }
          return next;
        });
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (open) {
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [open]);

  const items: PaletteItem[] = useMemo(() => {
    const go = (href: string) => {
      setOpen(false);
      router.push(href);
    };
    return [
      {
        id: "act-deploy",
        label: "Deploy Any Model",
        detail: "Find a machine that a model fits on, and run it there",
        group: "Actions",
        keywords: "gpu launch model serve vllm sglang hf huggingface",
        run: () => go("/models?action=deploy"),
      },
      {
        id: "act-new-session",
        label: "New agent session",
        detail: "Let a model work on code, with checkpoints to go back to",
        group: "Actions",
        keywords: "harness code chat agent workbench session",
        run: () => go("/workbench?action=new"),
      },
      {
        id: "act-connect",
        label: "Connect Any Agent",
        detail: "Copy one-command setup for Claude Code, Codex, OpenCode, Aider, Cursor, CLI",
        group: "Actions",
        keywords: "claude codex aider cursor opencode cli gateway v1",
        run: () => go("/models?action=connect"),
      },
      {
        id: "act-local-runner",
        label: "Start a Model on This Computer",
        detail: "With MLX or llama.cpp, for $0/hr",
        group: "Actions",
        keywords: "mlx llamacpp gguf local apple silicon free runner",
        run: () => go("/models?action=runner"),
      },
      {
        id: "act-approvals",
        label: `See what waits for your approval (${waiting ?? "not loaded"})`,
        detail: "Approve or deny commands, file changes and GPU launches",
        group: "Actions",
        keywords: "approve deny gate permission security",
        run: () => {
          setOpen(false);
          setApprovalsOpen(true);
        },
      },
      {
        id: "act-terminal",
        label: "Open or Hide the Terminal",
        detail: "A shell on this computer, beside the page",
        group: "Actions",
        keywords: "shell pty bash zsh local terminal dock toggle",
        run: () => {
          setOpen(false);
          toggleLocal();
        },
      },
      {
        id: "act-evals",
        label: "Compare Models & Run Records",
        detail: "Give models the same tasks, and make training files from what agents did",
        group: "Actions",
        keywords: "benchmark eval shootout capsule distill dataset",
        run: () => go("/models?tab=evals"),
      },
      {
        id: "nav-instances",
        label: "Machines & GPU Workspaces",
        detail: "Launch machines, see what runs and what it costs",
        group: "Navigate",
        keywords: "home fleet gpu instances machines clusters burn",
        run: () => go("/"),
      },
      {
        id: "nav-models",
        label: "Models",
        detail: "Every model you can use, in the cloud and on this computer",
        group: "Navigate",
        keywords: "models hub brains gateway v1 local pull gguf",
        run: () => go("/models"),
      },
      {
        id: "nav-workbench",
        label: "Agent Workbench",
        detail: "Agent sessions with their changes, checkpoints and helpers",
        group: "Navigate",
        keywords: "workbench harness coding agent sessions swarm escalation cockpit",
        run: () => go("/workbench"),
      },
      {
        id: "nav-jobs",
        label: "Jobs & Pipelines",
        detail: "What is queued and running, templates, and run records",
        group: "Navigate",
        keywords: "jobs tasks queue templates dag capsules",
        run: () => go("/jobs"),
      },
      {
        id: "nav-storage",
        label: "Storage",
        detail: "Your filesystems and the files in them",
        group: "Navigate",
        keywords: "storage persistent filesystems volumes s3 buckets",
        run: () => go("/storage"),
      },
      {
        id: "nav-autopilot",
        label: "Autopilot",
        detail: "Give a model a goal. It runs the jobs and asks before it spends",
        group: "Navigate",
        keywords: "autopilot autonomous workflow runs approval",
        run: () => go("/autopilot"),
      },
      {
        id: "nav-history",
        label: "Activity, Spend & Worklog",
        detail: "What was spent, who did what, and a log of finished work",
        group: "Navigate",
        keywords: "history spend audit worklog cost markdown",
        run: () => go("/history"),
      },
      ...SETTINGS_TABS.map((t) => ({
        id: `nav-settings-${t.id}`,
        label: `Settings: ${t.label}`,
        detail: t.holds,
        group: "Navigate" as const,
        keywords: "settings api keys gcp mcp aliases policy budget",
        run: () => go(`/settings?tab=${t.id}`),
      })),
    ];
  }, [waiting, router, setApprovalsOpen, toggleLocal]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    const terms = q.split(/\s+/);
    return items.filter((item) => {
      const hay = `${item.label} ${item.detail} ${item.keywords}`.toLowerCase();
      return terms.every((t) => hay.includes(t));
    });
  }, [items, query]);

  const clampedIndex = Math.min(selected, Math.max(0, filtered.length - 1));

  function onInputKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelected((prev) =>
        filtered.length ? (prev + 1) % filtered.length : 0,
      );
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelected((prev) =>
        filtered.length ? (prev - 1 + filtered.length) % filtered.length : 0,
      );
    } else if (e.key === "Enter" && filtered[clampedIndex]) {
      e.preventDefault();
      filtered[clampedIndex].run();
    }
  }

  return (
    <>
      <button
        type="button"
        onClick={() => {
          setQuery("");
          setSelected(0);
          setOpen(true);
        }}
        title="Command palette (⌘K / Ctrl+K)"
        aria-label="Open command palette"
        className="flex h-8 items-center gap-1.5 rounded border border-zinc-200 bg-white px-2 font-mono text-[11px] text-zinc-500 transition-colors hover:border-zinc-300 hover:text-zinc-800"
      >
        <span>⌘K</span>
      </button>

      {open && (
        <ModalPortal
          onClose={() => setOpen(false)}
          labelledBy="command-palette-title"
        >
          <div
            className="fixed inset-0 bg-zinc-950/60 backdrop-blur-[1px]"
            onClick={() => setOpen(false)}
          />
          <div className="relative z-10 flex max-h-[75vh] w-full max-w-lg flex-col overflow-hidden rounded-xl border border-zinc-300 bg-white shadow-2xl">
            <div className="flex items-center gap-2 border-b border-zinc-200 px-3.5 py-2.5">
              <span
                id="command-palette-title"
                className="font-mono text-xs text-teal-700"
              >
                &gt;_
              </span>
              <input
                ref={inputRef}
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setSelected(0);
                }}
                onKeyDown={onInputKeyDown}
                aria-label="Command or page"
                placeholder="Type a command or page (deploy, workbench, approvals, settings...)"
                className="flex-1 bg-transparent text-sm text-zinc-900 placeholder:text-zinc-400 focus:outline-none"
              />
              <kbd className="rounded border border-zinc-200 bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500">
                ESC
              </kbd>
            </div>

            <div className="overflow-y-auto p-1.5">
              {filtered.length === 0 ? (
                <p className="px-3 py-6 text-center text-xs text-zinc-400">
                  No matching commands for &ldquo;{query}&rdquo;
                </p>
              ) : (
                filtered.map((item, idx) => {
                  const active = idx === clampedIndex;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onMouseEnter={() => setSelected(idx)}
                      onClick={item.run}
                      className={`flex w-full items-center justify-between gap-3 rounded-lg px-3 py-2 text-left transition-colors ${
                        active
                          ? "bg-teal-50 text-zinc-900"
                          : "text-zinc-700 hover:bg-zinc-100"
                      }`}
                    >
                      <div className="min-w-0">
                        <p className="truncate text-xs font-medium text-zinc-900">
                          {item.label}
                        </p>
                        <p className="truncate text-[11px] text-zinc-500">
                          {item.detail}
                        </p>
                      </div>
                      <span className="shrink-0 rounded border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                        {item.group}
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </ModalPortal>
      )}
    </>
  );
}
