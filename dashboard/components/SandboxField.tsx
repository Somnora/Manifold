"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";

// Where a new local session runs its commands (Phase 129): the part of the
// Workbench's new-session form shown for a folder on this computer.
//
// The backend says what can be picked here and what it would pick itself.
// The fields are ordinary form fields, read by the form when it is
// submitted, so what is sent is always what is on the screen.

export type SandboxId = "docker" | "host";

// Checked against docs/agent-harness.md, "How commands run on this computer".
const OPTIONS: { id: SandboxId; label: string; meaning: string }[] = [
  {
    id: "docker",
    label: "In a Docker container",
    meaning:
      "It sees only this folder and has no network. Builds and tests run without asking.",
  },
  {
    id: "host",
    label: "Directly on this computer",
    meaning:
      "With your own tools and network. Every command that is not plainly read-only asks you first.",
  },
];

// The same for a session that is there: also one on a machine, or without files.
export const RUNS_COMMANDS: Record<string, string> = {
  docker: "commands run in a Docker container",
  host: "commands run directly on this computer",
};

/** What the form holds now: both undefined while nothing can be picked. */
export function readSandboxFields(form: HTMLFormElement) {
  const fields = new FormData(form);
  return {
    sandbox: (fields.get("sandbox") as SandboxId | null) ?? undefined,
    sandboxImage: String(fields.get("sandbox_image") ?? "").trim() || undefined,
  };
}

export function SandboxField({
  lastSandbox,
  lastImage,
}: {
  // What the person picked for their last session, if anything.
  lastSandbox?: SandboxId;
  lastImage?: string;
}) {
  // Asking Docker takes a moment and the answer rarely changes: read when
  // the form opens, when the window comes back, and on "Check again".
  const { data: view, error, refresh } = usePolling(
    () => api.harnessSandbox(),
    300_000,
  );
  const [picked, setPicked] = useState<SandboxId | undefined>(lastSandbox);
  const [image, setImage] = useState(lastImage ?? "");

  const option = (id: SandboxId) => view?.options.find((o) => o.id === id);
  const selected =
    picked && option(picked)?.available ? picked : view?.default ?? null;
  const missing = view?.options.some((o) => !o.available) ?? false;

  return (
    <fieldset className="space-y-1.5" data-testid="sandbox-field">
      <legend className="font-medium text-zinc-700">Where commands run</legend>

      {error && (
        <p className="break-words rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-amber-800">
          Could not check what is available: {error}
        </p>
      )}
      {!view && !error && <p className="text-zinc-500">Checking for Docker...</p>}

      {view &&
        OPTIONS.map(({ id, label, meaning }) => {
          const available = option(id)?.available ?? false;
          return (
            <label
              key={id}
              className={`flex items-start gap-2 rounded border px-2.5 py-1.5 ${
                selected === id
                  ? "border-teal-300 bg-teal-50"
                  : "border-zinc-200"
              } ${available ? "" : "opacity-60"}`}
            >
              <input
                type="radio"
                name="sandbox"
                value={id}
                checked={selected === id}
                disabled={!available}
                onChange={() => setPicked(id)}
                className="mt-0.5"
              />
              <span>
                <span className="font-medium text-zinc-800">{label}</span>
                <span className="block text-zinc-600">
                  {available
                    ? meaning
                    : `Not available: ${option(id)?.reason ?? "the backend did not say why"}`}
                </span>
              </span>
            </label>
          );
        })}

      {missing && (
        <button
          type="button"
          onClick={refresh}
          className="text-[11px] text-zinc-500 underline hover:text-zinc-900"
        >
          Check again
        </button>
      )}

      {selected === "docker" && view && (
        <label className="block space-y-1">
          <span className="font-medium text-zinc-700">Docker image</span>
          <input
            name="sandbox_image"
            value={image}
            onChange={(e) => setImage(e.target.value)}
            placeholder={view.image}
            spellCheck={false}
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
          />
          <span className="block text-[11px] text-zinc-500">
            Commands have only the programs in this image, and no network to
            install more. Name one with this project&apos;s tools, such as
            node:22 for a Node project. Empty means {view.image}.
          </span>
        </label>
      )}
    </fieldset>
  );
}
