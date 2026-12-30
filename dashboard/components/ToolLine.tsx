"use client";

import { useState } from "react";
import type { HarnessTurn } from "@/lib/api";
import { toolInWords } from "@/lib/toolWords";

function DiffLines({ diff }: { diff: string }) {
  return diff.split("\n").map((line, i) => {
    let cls = "text-zinc-600";
    if (line.startsWith("+++") || line.startsWith("---") || line.startsWith("diff --git")) {
      cls = "font-semibold text-zinc-900";
    } else if (line.startsWith("@@")) {
      cls = "text-sky-700";
    } else if (line.startsWith("+")) {
      cls = "bg-emerald-50 text-emerald-800";
    } else if (line.startsWith("-")) {
      cls = "bg-red-50 text-red-800";
    }
    return (
      <div key={i} className={`whitespace-pre px-2 ${cls}`}>
        {line || " "}
      </div>
    );
  });
}

// One thing an agent did (Phase 483): what, how it ended, and with a click what
// came of it and what exactly the model asked for. `result` is missing until
// there is one, `given` when only the result is known.
export function ToolLine({
  name,
  given,
  result,
}: {
  name: string;
  given?: string;
  result?: HarnessTurn & { truncated?: boolean; original_chars?: number };
}) {
  const [open, setOpen] = useState(false);
  const { does, to } = toolInWords(name, given ?? "");
  const ok = result?.meta?.ok;
  const found = (result?.meta?.data as Record<string, unknown> | undefined)?.diff;
  const diff = typeof found === "string" ? found : "";
  const [says, look] = !result
    ? ["not done yet", "bg-zinc-100 text-zinc-600"]
    : ok === true
      ? ["done", "bg-emerald-100 text-emerald-800"]
      : ok === false
        ? ["failed", "bg-red-100 text-red-800"]
        : ["not known", "bg-amber-100 text-amber-800"];

  return (
    <div
      data-testid="tool-line"
      className="overflow-hidden rounded border border-zinc-200 bg-zinc-50 text-xs"
    >
      <button
        type="button"
        disabled={!result}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-2 px-2.5 py-1.5 text-left enabled:hover:bg-zinc-100"
      >
        <span className="shrink-0 font-medium text-zinc-800">{does}</span>
        <span className="min-w-0 truncate font-mono text-[11px] text-zinc-600">{to}</span>
        <span className="ml-auto flex shrink-0 items-center gap-2 text-[10px]">
          {result?.meta?.approval === "session_allow" && (
            <span
              data-testid="workbench-not-asked"
              className="rounded bg-sky-100 px-1.5 py-0.5 text-sky-800"
            >
              not asked: allowed for session
            </span>
          )}
          <span className={`rounded px-1.5 py-0.5 ${look}`}>{says}</span>
          {result && <span className="text-zinc-500">{open ? "Hide" : "Expand"}</span>}
        </span>
      </button>
      {open && result && (
        <div className="space-y-2 border-t border-zinc-200 p-2.5">
          {diff && (
            <div className="max-h-64 overflow-auto rounded border border-zinc-200 bg-zinc-950 py-1 font-mono text-[11px]">
              <DiffLines diff={diff} />
            </div>
          )}
          <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words rounded border border-zinc-200 bg-white p-2 font-mono text-[11px] text-zinc-700">
            {result.content || "(empty output)"}
          </pre>
          {result.truncated && (
            <p className="px-2 text-[11px] text-amber-700">
              Cut in this record: it was {result.original_chars?.toLocaleString()} characters long.
            </p>
          )}
          <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words px-2 font-mono text-[11px] text-zinc-500">
            {name} {given}
          </pre>
        </div>
      )}
    </div>
  );
}
