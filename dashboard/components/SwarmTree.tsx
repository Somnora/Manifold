"use client";

import { useState } from "react";
import {
  api,
  ApiError,
  type SubagentCopy,
  type SubagentMerge,
  type SwarmNode,
  type SwarmTreeResponse,
} from "@/lib/api";
import { formatMoney } from "@/lib/format";
import { modelWords } from "@/lib/modelName";
import { describeStop, statusWords } from "@/lib/sessionStatus";
import { ask } from "@/components/Ask";

type Result = {
  helper: string;
  good: boolean;
  text: string;
  // The helper's side of a conflict.
  diff: string | null;
};

const isBusy = (node: SwarmNode) =>
  node.status === "running" || node.status === "waiting_approval";

const files = (n: number) => `${n} ${n === 1 ? "file" : "files"}`;

// What it was started for. The backend writes the role in front of it.
const titleOf = (node: SwarmNode) =>
  node.title?.replace(`[${node.role}] `, "") || node.session_id;

function find(node: SwarmNode, id: string): SwarmNode | undefined {
  if (node.session_id === id) return node;
  for (const child of node.children ?? []) {
    const found = find(child, id);
    if (found) return found;
  }
}

function countHelpers(node: SwarmNode): number {
  return (node.children ?? []).reduce((n, child) => n + 1 + countHelpers(child), 0);
}

// What became of the copies, one line each. Work that was never merged is
// saved as a commit before its copy goes, so say where it is.
function copiesText(copies: SubagentCopy[], tree: SwarmNode): string {
  return copies
    .map((c) => {
      const helper = find(tree, c.subagent_id);
      const whose = `The copy of ${helper ? `“${titleOf(helper)}”` : c.subagent_id}`;
      return c.copy === "kept"
        ? `${whose} was kept: ${c.reason ?? "no reason was given"}`
        : c.saved_commit
          ? `${whose} is deleted. What was not merged is saved: git show ${c.saved_commit.slice(0, 12)}`
          : `${whose} is deleted. Nothing in it was left to merge.`;
    })
    .join("\n");
}

// The state of a helper's private copy of the folder, in one sentence.
function copyState(node: SwarmNode): { text: string; tone: string } | null {
  if (node.diff_error) {
    return {
      text: `Its copy could not be read: ${node.diff_error}`,
      tone: "text-red-700",
    };
  }
  if (node.worktree_state === "cleaned") {
    return {
      text: node.saved_commit
        ? `Its copy is deleted. What was not merged is saved: git show ${node.saved_commit.slice(0, 12)}`
        : "Its copy is deleted.",
      tone: "text-zinc-500",
    };
  }
  if (node.unmerged_files == null) return null;
  if (node.unmerged_files > 0) {
    return {
      text:
        `${files(node.unmerged_files)} not merged yet` +
        (node.worktree_state === "conflict" ? "; the last merge found a conflict" : ""),
      tone: "text-amber-700",
    };
  }
  return {
    text: node.worktree_state === "integrated" ? "Merged, nothing new since" : "No changes",
    tone: "text-zinc-500",
  };
}

// The helpers of a session: what each is doing, how much of its work is not
// in the coordinator's folder yet, and what a person can do about it.
export function SwarmTree({
  swarm,
  onSelect,
  onChanged,
}: {
  swarm: SwarmTreeResponse;
  onSelect: (id: string) => void;
  onChanged: () => void;
}) {
  const [busyId, setBusyId] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);

  async function act(helper: string, work: () => Promise<Omit<Result, "helper">>) {
    setBusyId(helper);
    setResult(null);
    try {
      setResult({ helper, ...(await work()) });
    } catch (ex) {
      const body = ex instanceof ApiError ? (ex.body as Partial<SubagentMerge>) : undefined;
      setResult({
        helper,
        good: false,
        text: ex instanceof ApiError ? ex.message : String(ex),
        diff: body?.conflict_diff ?? null,
      });
    } finally {
      setBusyId(null);
      onChanged();
    }
  }

  const merge = (id: string) =>
    act(id, async () => {
      const res = await api.integrateSubagentDiff(id);
      return { good: res.applied, text: res.detail, diff: res.conflict_diff };
    });

  const cancel = (id: string) =>
    act(id, async () => {
      const res = await api.cancelHarnessSubagent(id);
      return {
        good: true,
        text: ["Cancelled.", copiesText(res.copies, swarm.tree)].filter(Boolean).join("\n"),
        diff: null,
      };
    });

  async function deleteCopy(id: string) {
    if (
      !(await ask({
        title: "Delete this helper's copy of the folder?",
        text:
          "Work in it that was not merged is saved as a commit first. The " +
          "helper cannot go on after this.",
        action: "Delete the copy",
      }))
    ) {
      return;
    }
    void act(id, async () => {
      const res = await api.cancelHarnessSubagent(id, true);
      return {
        good: res.copies.every((c) => c.copy === "deleted"),
        text: copiesText(res.copies, swarm.tree),
        diff: null,
      };
    });
  }

  const helpers = countHelpers(swarm.tree);
  return (
    <div className="mt-2 space-y-2" data-testid="swarm-tree">
      <p className="text-[11px] text-zinc-500">
        {helpers === 0
          ? "No helpers started."
          : `${helpers} ${helpers === 1 ? "helper" : "helpers"}` +
            (swarm.active_subagents != null ? `, ${swarm.active_subagents} running` : "")}
        {helpers > 0 && swarm.tokens_used_total != null && (
          <>
            {" · "}
            {swarm.tokens_estimated ? "~" : ""}
            {swarm.tokens_used_total.toLocaleString()}
            {swarm.token_budget != null
              ? ` of ${swarm.token_budget.toLocaleString()}`
              : ""}{" "}
            tokens together
          </>
        )}
      </p>
      {helpers > 0 && (
        <SwarmNodeCard
          node={swarm.tree}
          busyId={busyId}
          result={result}
          onSelect={onSelect}
          onMerge={merge}
          onCancel={cancel}
          onDeleteCopy={deleteCopy}
        />
      )}
    </div>
  );
}

function ActionResult({ result }: { result: Result }) {
  return (
    <div
      data-testid="swarm-result"
      className={`mt-1.5 rounded border px-2 py-1.5 text-[11px] ${
        result.good
          ? "border-emerald-200 bg-emerald-50 text-emerald-800"
          : "border-red-200 bg-red-50 text-red-800"
      }`}
    >
      <p className="whitespace-pre-wrap break-words">{result.text}</p>
      {result.diff && (
        <details className="mt-1">
          <summary className="cursor-pointer font-medium">
            What the helper changed in those files
          </summary>
          <pre className="mt-1 max-h-60 overflow-auto rounded border border-zinc-200 bg-zinc-950 p-2 font-mono text-[10px] text-zinc-800">
            {result.diff}
          </pre>
        </details>
      )}
    </div>
  );
}

function SwarmNodeCard({
  node,
  busyId,
  result,
  onSelect,
  onMerge,
  onCancel,
  onDeleteCopy,
  depth = 0,
}: {
  node: SwarmNode;
  busyId: string | null;
  // What the last action did, shown on the helper it was for.
  result: Result | null;
  onSelect: (id: string) => void;
  onMerge: (id: string) => void;
  onCancel: (id: string) => void;
  onDeleteCopy: (id: string) => void;
  depth?: number;
}) {
  const running = isBusy(node);
  const stop = describeStop({ ...node, running });
  const copy = copyState(node);
  const hasCopy =
    node.workspace_mode === "worktree" && node.worktree_state !== "cleaned";
  const facts = [
    node.role,
    modelWords(node.model_ref) + (node.lora_name ? ` +${node.lora_name}` : ""),
    node.observed_tok_per_sec != null ? `${node.observed_tok_per_sec} tok/s` : null,
    node.tokens_used != null ? `${node.tokens_used.toLocaleString()} tokens` : null,
    node.estimated_cost_usd != null
      ? `launches ${formatMoney(node.estimated_cost_usd)}`
      : null,
  ].filter(Boolean);
  return (
    <div style={{ marginLeft: depth * 8 }} className="space-y-1.5">
      <div
        className="rounded border border-zinc-200 bg-zinc-50 p-2"
        data-testid={depth > 0 ? "swarm-helper" : "swarm-coordinator"}
      >
        <div className="flex items-center justify-between gap-1">
          <button
            type="button"
            onClick={() => onSelect(node.session_id)}
            title={node.session_id}
            className="line-clamp-2 min-w-0 text-left text-[11px] font-semibold text-zinc-900 hover:underline"
          >
            {titleOf(node)}
          </button>
          <span className="shrink-0 rounded bg-zinc-200 px-1 py-0.5 font-mono text-[9px]">
            {statusWords(node.status)}
          </span>
        </div>
        <p className="mt-0.5 break-words font-mono text-[10px] text-zinc-500">
          {facts.join(" · ")}
        </p>
        {depth > 0 && stop && (
          <p
            className={`mt-0.5 break-words text-[10px] ${
              stop.tone === "red" ? "text-red-700" : "text-amber-700"
            }`}
          >
            {stop.title}
            {stop.detail ? `: ${stop.detail}` : ""}
          </p>
        )}
        {copy && (
          <p
            className={`mt-0.5 break-words text-[10px] ${copy.tone}`}
            title={node.diff_stat || undefined}
          >
            {copy.text}
          </p>
        )}
        {depth > 0 && (
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            {!running && (node.unmerged_files ?? 0) > 0 && (
              <button
                type="button"
                disabled={busyId !== null}
                onClick={() => onMerge(node.session_id)}
                className="rounded bg-teal-600 px-1.5 py-0.5 text-[10px] text-white disabled:opacity-50"
              >
                {busyId === node.session_id ? "Working..." : "Merge into the folder"}
              </button>
            )}
            {!running && hasCopy && (
              <button
                type="button"
                disabled={busyId !== null}
                onClick={() => onDeleteCopy(node.session_id)}
                className="rounded border border-zinc-300 bg-white px-1.5 py-0.5 text-[10px] text-zinc-700 disabled:opacity-50"
              >
                Delete its copy
              </button>
            )}
            {running && (
              <button
                type="button"
                disabled={busyId !== null}
                onClick={() => onCancel(node.session_id)}
                className="rounded border border-red-300 bg-white px-1.5 py-0.5 text-[10px] text-red-700 disabled:opacity-50"
              >
                Cancel
              </button>
            )}
          </div>
        )}
        {result?.helper === node.session_id && <ActionResult result={result} />}
      </div>
      {(node.children ?? []).map((child) => (
        <SwarmNodeCard
          key={child.session_id}
          node={child}
          depth={depth + 1}
          busyId={busyId}
          result={result}
          onSelect={onSelect}
          onMerge={onMerge}
          onCancel={onCancel}
          onDeleteCopy={onDeleteCopy}
        />
      ))}
    </div>
  );
}
