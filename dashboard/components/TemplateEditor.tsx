"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type Template } from "@/lib/api";
import { ask } from "@/components/Ask";
import { GuideLink } from "@/components/GuideLink";
import { useIntoView } from "@/lib/useIntoView";

// Author your own job templates, right where you queue jobs. A template is
// a YAML recipe - image, command with {{param}} placeholders, a parameter
// schema, mounts - and a custom one is validated by the SAME loader and
// jail as the bundled set (mounts only under /workspace/ephemeral or
// {persistent}; ports always loopback). Write one by hand, or ask any agent
// connected over MCP to build it from a workflow you proved together - once
// saved it is a one-click job with a parameter form, no agent needed again.
const STARTER = `name: my-template
description: What this job does, in one line.
image: pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime
# {{placeholders}} are filled from the parameter form and shell-quoted. Outside
# the quotes a value may be any text; the script reads it as "$1", "$2", ...
command: >-
  bash -c 'echo processing "$1"' argv0 {{input_dir}}
parameters:
  - name: input_dir
    type: string
    description: Directory under the filesystem to process
    # no default = required
volumes:
  # {persistent} = your Lambda filesystem; /workspace/ephemeral = scratch.
  - host: "{persistent}/outputs"
    container: /out
`;

/** Opens the editor with this text, which is not saved yet. */
export const openInEditor = (yaml: string) =>
  window.dispatchEvent(new CustomEvent("editTemplate", { detail: yaml }));

export function TemplateEditor({
  templates,
  onChanged,
  onUse,
}: {
  templates: Template[];
  onChanged: () => void;
  // Somebody wants to fill in the form of the template that they saved.
  onUse: (name: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [yaml, setYaml] = useState(STARTER);
  const [editing, setEditing] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState("");
  const [times, setTimes] = useState(0);
  const card = useIntoView<HTMLElement>(open, times);

  const custom = templates.filter((t) => t.custom);

  // The text as it was opened or saved. Anything else is somebody's work, and
  // one click on another template took it away.
  const [kept, setKept] = useState(STARTER);
  const written = useRef(false);
  useEffect(() => {
    written.current = yaml !== kept;
  });
  const show = useCallback(async (name: string | null, text: string) => {
    if (
      written.current &&
      !(await ask({
        title: "Drop what you wrote?",
        text: "The template in the editor has changes that are not saved.",
        action: "Drop it",
      }))
    )
      return;
    setEditing(name);
    setYaml(text);
    setKept(text);
    setOpen(true);
    setTimes((n) => n + 1);
    setError("");
    setSaved("");
  }, []);

  useEffect(() => {
    const opened = (e: Event) => void show(null, (e as CustomEvent<string>).detail);
    window.addEventListener("editTemplate", opened);
    return () => window.removeEventListener("editTemplate", opened);
  }, [show]);

  async function save() {
    setBusy(true);
    setError("");
    setSaved("");
    try {
      const { name } = await api.saveCustomTemplate(yaml);
      setSaved(name);
      setEditing(name);
      setKept(yaml);
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function remove(name: string) {
    if (
      !(await ask({
        title: `Delete the custom template '${name}'?`,
        text: "This cannot be undone.",
        action: "Delete",
      }))
    )
      return;
    setError("");
    try {
      await api.deleteCustomTemplate(name);
      if (editing === name) {
        setEditing(null);
        setYaml(STARTER);
        setKept(STARTER);
      }
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  return (
    <section ref={card} className="rounded-lg border border-zinc-200 bg-white p-4">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-zinc-500">
          Custom templates{custom.length > 0 ? ` (${custom.length})` : ""}
        </h3>
        <div className="flex gap-2">
          <button
            onClick={() => show(null, STARTER)}
            className="rounded border border-zinc-300 px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
          >
            New template
          </button>
          {open && (
            <button
              onClick={() => setOpen(false)}
              className="rounded border border-zinc-300 px-2.5 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
            >
              Close
            </button>
          )}
        </div>
      </div>

      {custom.length > 0 && (
        <ul className="mt-2 space-y-1">
          {custom.map((t) => (
            <li
              key={t.name}
              className="flex items-center justify-between gap-3 rounded border border-zinc-100 bg-zinc-50 px-2.5 py-1.5 text-sm"
            >
              <span className="min-w-0 break-words">
                <span className="font-mono font-medium">{t.name}</span>
                <span className="ml-2 text-xs text-zinc-500">
                  {t.description}
                </span>
              </span>
              <span className="flex shrink-0 gap-2 text-xs">
                <button
                  onClick={() => show(t.name, t.yaml || "")}
                  className="text-zinc-600 hover:text-zinc-900"
                >
                  Edit
                </button>
                <button
                  onClick={() => remove(t.name)}
                  className="text-red-700 hover:text-red-900"
                >
                  Delete
                </button>
              </span>
            </li>
          ))}
        </ul>
      )}

      {!open && custom.length === 0 && (
        <p className="mt-2 text-xs text-zinc-400">
          Make a job of your own: an image, a command, and the fields to fill
          in. Write it here, or ask an agent to save something that worked as a
          template (its tool is called{" "}
          <span className="font-mono">save_template</span>).{" "}
          <GuideLink guide="custom-templates">How a template is written</GuideLink>
        </p>
      )}

      {open && (
        <div className="mt-3 space-y-2">
          {/* Literal hex colors, deliberately: the dark theme REMAPS the
              zinc scale (zinc-100 is near-black here), so text-zinc-100 on
              bg-zinc-950 rendered ink-on-ink. This box is a terminal-style
              editor; give it the terminal's own fixed palette. */}
          <textarea
            aria-label="YAML Template Editor"
            value={yaml}
            onChange={(e) => setYaml(e.target.value)}
            rows={16}
            spellCheck={false}
            className="w-full rounded border border-zinc-300 bg-[#09090b] p-3 font-mono text-xs leading-relaxed text-[#e4e4e7] caret-teal-400 placeholder:text-[#71717a]"
          />
          {/^secret_env:.*(\n\s*-.*)*\bHF_TOKEN\b/m.test(yaml) && (
            <p className="text-xs text-amber-700">
              What this job runs is given your Hugging Face token. Read its
              command before you save it. Only an admin can.
            </p>
          )}
          <div className="flex items-center justify-between gap-3">
            <p className="text-[11px] text-zinc-400">
              Checked when you save it: folders only under{" "}
              <span className="font-mono">{"{persistent}"}</span> or{" "}
              <span className="font-mono">/workspace/ephemeral</span>; its
              ports can only be reached through Manifold.
            </p>
            <button
              onClick={save}
              disabled={busy || yaml.trim().length < 20}
              className="shrink-0 rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
            >
              {busy ? "Validating..." : editing ? "Save changes" : "Save template"}
            </button>
          </div>
          {saved && (
            <p className="flex flex-wrap items-center gap-2 text-xs text-emerald-700">
              <span className="min-w-0 break-words">
                Saved as {saved}. It is in the list of jobs, under “Your own templates”.
              </span>
              <button
                type="button"
                onClick={() => onUse(saved)}
                className="rounded border border-zinc-300 px-2 py-0.5 text-zinc-700 hover:bg-zinc-100"
              >
                Fill it in
              </button>
            </p>
          )}
          {error && (
            <p className="whitespace-pre-wrap rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
              {error}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
