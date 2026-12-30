"use client";

import { useState } from "react";
import { CopyButton } from "@/components/CopyButton";
import { ToolLine } from "@/components/ToolLine";
import type { HarnessTurn } from "@/lib/api";

type ToolCall = NonNullable<HarnessTurn["tool_calls"]>[number];

// Which result belongs to which call. The results of a reply follow it, before
// the next one: a model may use the same id again in every reply.
function resultsOfCalls(turns: HarnessTurn[]) {
  const results = new Map<ToolCall, HarnessTurn>();
  const answered = new Set<HarnessTurn>();
  let open: ToolCall[] = [];
  for (const turn of turns) {
    if (turn.role === "assistant") open = [...(turn.tool_calls ?? [])];
    if (turn.role !== "tool") continue;
    const at = open.findIndex((call) => call.id === turn.tool_call_id);
    if (at < 0) continue;
    results.set(open[at], turn);
    answered.add(turn);
    open.splice(at, 1);
  }
  return { results, answered };
}

function FencedCodeBlock({ lang, code }: { lang: string; code: string }) {
  return (
    <div className="overflow-hidden rounded-md border border-zinc-200 bg-zinc-950">
      <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-100 px-3 py-1 font-mono text-[10px] text-zinc-500">
        <span>{lang || "code"}</span>
        <CopyButton
          text={code}
          className="rounded border border-zinc-300 bg-white px-1.5 py-0.5 text-[10px] text-zinc-700 hover:bg-zinc-200"
        />
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-xs leading-relaxed text-zinc-800">
        {code}
      </pre>
    </div>
  );
}

// Lightweight inline formatting: **bold** and `inline code` (pure text nodes, zero HTML injection).
function renderInlineTokens(text: string) {
  const tokens = text.split(/(`[^`\n]+`|\*\*[^*\n]+\*\*)/g);
  return tokens.map((tok, idx) => {
    if (tok.startsWith("`") && tok.endsWith("`") && tok.length > 2) {
      return (
        <code
          key={idx}
          className="rounded border border-zinc-200 bg-zinc-100 px-1 py-0.5 font-mono text-[12px] text-teal-800"
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    if (tok.startsWith("**") && tok.endsWith("**") && tok.length > 4) {
      return (
        <strong key={idx} className="font-semibold text-zinc-900">
          {tok.slice(2, -2)}
        </strong>
      );
    }
    return <span key={idx}>{tok}</span>;
  });
}

// Lightweight fenced-code + inline-markdown renderer (zero heavy markdown deps; safe text only).
export function RichMessageText({ text }: { text: string }) {
  const parts = text.split(/(```[\s\S]*?```)/g);
  return (
    <div className="space-y-2 text-sm leading-relaxed text-zinc-800">
      {parts.map((part, i) => {
        if (part.startsWith("```") && part.endsWith("```")) {
          const inner = part.slice(3, -3);
          const nl = inner.indexOf("\n");
          const lang = nl > 0 ? inner.slice(0, nl).trim() : "";
          const code = nl >= 0 ? inner.slice(nl + 1) : inner;
          return <FencedCodeBlock key={i} lang={lang} code={code} />;
        }
        if (!part) return null;
        return (
          <p key={i} className="whitespace-pre-wrap break-words">
            {renderInlineTokens(part)}
          </p>
        );
      })}
    </div>
  );
}

// What happened in an agent session, step by step: in the Workbench, where one can
// fork from a step, and in the record of a run (Phase 528).
export function AgentSteps({
  turns,
  onFork,
  forking,
}: {
  turns: HarnessTurn[];
  onFork?: (stepIndex: number) => void;
  forking?: boolean;
}) {
  const [expandedThink, setExpandedThink] = useState<Record<number, boolean>>({});
  const { results, answered } = resultsOfCalls(turns);
  const fork = (step: number) =>
    onFork && (
      <button
        type="button"
        onClick={() => onFork(step)}
        disabled={forking}
        className="hover:text-zinc-800 hover:underline"
      >
        Fork from here
      </button>
    );
  return (
    <>
      {turns.map((t, idx) => {
        // After a summary the newest turns are stored once
        // more, for the model. They happened once.
        if (t.meta?.copied_from_step != null) return null;
        if (t.role === "user") {
          // Manifold writes to the model in the user's place
          // when a reply could not be used. Those are not the
          // user's words.
          const note = !!t.meta?.synthetic;
          return (
            <div
              key={`${t.step_index}-${idx}`}
              className={`ml-8 rounded-lg border border-zinc-200 bg-zinc-50 p-3 ${
                note ? "border-dashed" : ""
              }`}
            >
              <div className="mb-1 flex items-center justify-between text-[10px] text-zinc-400">
                <span className="font-mono uppercase">
                  {note ? "note from Manifold to the model" : "user"} · step{" "}
                  {t.step_index}
                </span>
                {fork(t.step_index)}
              </div>
              <p className="whitespace-pre-wrap text-sm text-zinc-900">
                {t.content}
              </p>
            </div>
          );
        }

        if (t.role === "tool") {
          // Else it stands in the line of its call.
          if (answered.has(t)) return null;
          return (
            <ToolLine
              key={`${t.step_index}-${t.tool_call_id || idx}`}
              name={t.tool_name || "tool"}
              result={t}
            />
          );
        }

        if (t.role === "assistant") {
          const thought = t.step_index;
          const thinkOpen = !!expandedThink[thought];
          const tier = t.meta?.tier as string | undefined;
          return (
            <div
              key={`${t.step_index}-${idx}`}
              className="space-y-2 rounded-lg border border-zinc-200 bg-white p-3.5"
            >
              <div className="flex items-center justify-between text-[10px] text-zinc-400">
                <div className="flex items-center gap-2 font-mono">
                  <span>assistant · step {t.step_index}</span>
                  {tier === "deep" && (
                    <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-indigo-800">
                      deeper model ({String(t.meta?.escalated_model || "")})
                    </span>
                  )}
                  {t.latency_ms != null && (
                    <span>{t.latency_ms}ms</span>
                  )}
                </div>
                {fork(t.step_index)}
              </div>

              {t.reasoning_content && (
                <div className="rounded border border-zinc-200 bg-zinc-50 text-xs">
                  <button
                    type="button"
                    onClick={() =>
                      setExpandedThink((prev) => ({
                        ...prev,
                        [thought]: !prev[thought],
                      }))
                    }
                    className="flex w-full items-center justify-between px-2.5 py-1.5 text-left font-mono text-[11px] text-zinc-500"
                  >
                    <span>Thinking trace</span>
                    <span>{thinkOpen ? "Hide" : "Show"}</span>
                  </button>
                  {thinkOpen && (
                    <pre className="whitespace-pre-wrap border-t border-zinc-200 p-2.5 font-mono text-[11px] text-zinc-600">
                      {t.reasoning_content}
                    </pre>
                  )}
                </div>
              )}

              {t.content && <RichMessageText text={t.content} />}

              {t.tool_calls && t.tool_calls.length > 0 && (
                <div className="space-y-1 pt-1">
                  {t.tool_calls.map((tc, nth) => (
                    <ToolLine
                      key={nth}
                      name={tc.name}
                      given={String(tc.arguments)}
                      result={results.get(tc)}
                    />
                  ))}
                </div>
              )}
            </div>
          );
        }

        return (
          <details
            key={`${t.step_index}-${idx}`}
            className="rounded border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs text-amber-800"
          >
            <summary className="cursor-pointer">
              Context compacted at step {t.step_index}. The model goes on
              from a summary of the earlier steps, which all stay here.
            </summary>
            <p className="mt-1.5 whitespace-pre-wrap break-words">
              {t.content}
            </p>
          </details>
        );
      })}
    </>
  );
}
