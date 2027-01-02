"use client";

import { useState } from "react";
import { api, ApiError } from "@/lib/api";
import { modelName, nameFromLink } from "@/lib/modelName";
import { ONCE, usePolling } from "@/lib/usePolling";
import { ModalPortal } from "@/components/ModalPortal";

export type RunnerChoice = {
  engine?: "mlx" | "llamacpp";
  model?: string;
  ctxSize?: number;
  noThinking?: boolean;
};

const chip = (active: boolean) =>
  `rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-colors ${
    active
      ? "border-teal-300 bg-teal-100 text-teal-900"
      : "border-zinc-200 bg-zinc-50 text-zinc-700 hover:border-zinc-300 hover:bg-zinc-100"
  }`;

// A model server on this computer, answering on 127.0.0.1 only.
export function StartRunner({
  choice,
  onClose,
  onStarted,
}: {
  choice: RunnerChoice;
  onClose: () => void;
  onStarted: () => void;
}) {
  const [engine, setEngine] = useState(choice.engine ?? "llamacpp");
  const [model, setModel] = useState(choice.model ?? "");
  const [ctxSize, setCtxSize] = useState(choice.ctxSize ?? 32768);
  const [noThinking, setNoThinking] = useState(choice.noThinking ?? false);
  const { data: library } = usePolling(() => api.localModels(), ONCE);
  const { data: offer } = usePolling(() => api.localPresets(), ONCE);
  // Null where it cannot be told. Counted in 10^9 bytes, as the sizes of files are.
  const memory = offer?.memory_gb ?? null;
  const offered = (offer?.presets ?? []).filter((p) => p.engine === engine);
  const fitting = offered.filter((p) => memory == null || p.memory_gb <= memory);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setErr("");
    setBusy(true);
    try {
      await api.startLocalRunner({
        engine,
        model: modelName(model),
        ctx_size: ctxSize,
        parallel: 1,
        no_thinking: noThinking,
      });
      onStarted();
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
    } finally {
      setBusy(false);
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="start-runner-title">
      <div className="fixed inset-0 bg-zinc-950/60 backdrop-blur-[1px]" onClick={onClose} />
      <form
        onSubmit={submit}
        className="relative z-10 w-full max-w-lg space-y-3 rounded-xl border border-zinc-200 bg-white p-5 text-xs shadow-2xl"
      >
        <div className="flex items-center justify-between">
          <h3 id="start-runner-title" className="text-sm font-semibold">
            Run a model on this computer
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-zinc-500 hover:text-zinc-900"
          >
            Close
          </button>
        </div>
        {err && (
          <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
            {err}
          </p>
        )}
        {library && library.models.length > 0 && (
          <div className="space-y-1">
            <span className="font-medium text-zinc-500">On this computer</span>
            <div className="flex flex-wrap gap-1.5">
              {library.models.map((m) => (
                <button
                  key={m.name}
                  type="button"
                  onClick={() => {
                    setEngine("llamacpp");
                    setModel(m.name);
                  }}
                  className={chip(engine === "llamacpp" && model === m.name)}
                >
                  {m.name}
                </button>
              ))}
            </div>
          </div>
        )}
        <label className="block space-y-1">
          <span className="font-medium text-zinc-700">Program that runs it</span>
          <select
            value={engine}
            onChange={(e) => setEngine(e.target.value as "mlx" | "llamacpp")}
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5"
          >
            <option value="llamacpp">llama.cpp, for GGUF files</option>
            <option value="mlx">MLX, for Macs with Apple Silicon</option>
          </select>
        </label>
        {offered.length > 0 && (
          <div className="space-y-1">
            <span className="font-medium text-zinc-500">
              {fitting.length > 0
                ? "Downloaded at the first start"
                : "None of the models offered here"}
              {memory != null &&
                fitting.length < offered.length &&
                `${fitting.length > 0 ? ": what" : ""} fits the ${Math.round(memory / 1.0737)} GB of memory of this computer`}
            </span>
            <ul className="space-y-1">
              {fitting.map((p) => (
                <li key={p.model}>
                  <button
                    type="button"
                    aria-pressed={model === p.model}
                    title={p.model}
                    onClick={() => {
                      setModel(p.model);
                      setCtxSize(32768);
                    }}
                    className={`w-full rounded border px-2.5 py-1.5 text-left ${
                      model === p.model
                        ? "border-zinc-900"
                        : "border-zinc-200 hover:border-zinc-900"
                    }`}
                  >
                    <span className="font-medium text-zinc-800">{p.label}</span>{" "}
                    <span className="text-zinc-500">
                      {p.size_gb} GB. {p.note}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
        <label className="block space-y-1">
          <span className="font-medium text-zinc-700">
            {engine === "mlx"
              ? "Model: its name on Hugging Face, in MLX format"
              : "Model: a GGUF file on this computer, or its name on Hugging Face"}
          </span>
          <input
            required
            placeholder={
              engine === "mlx"
                ? "mlx-community/Qwen3.5-9B-MLX-4bit"
                : "openbmb/MiniCPM5-2B-GGUF:Q4_K_M"
            }
            value={model}
            onChange={(e) => setModel(nameFromLink(e.target.value))}
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
          />
        </label>
        {engine === "llamacpp" && (
          <label className="block space-y-1">
            <span className="font-medium text-zinc-700">
              Text it can read at once, in tokens (1,000 are about 750 words)
            </span>
            <input
              type="number"
              min={512}
              value={ctxSize}
              onChange={(e) => setCtxSize(Number(e.target.value))}
              className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
            />
          </label>
        )}
        <label className="flex items-start gap-2">
          <input
            type="checkbox"
            checked={noThinking}
            onChange={(e) => setNoThinking(e.target.checked)}
            className="mt-0.5"
          />
          <span>
            <span className="font-medium text-zinc-700">
              Answer at once, without thinking first
            </span>
            <span className="block text-zinc-500">
              The answer comes much sooner, and is worse where a question needs
              several steps.
            </span>
          </span>
        </label>
        <div className="flex justify-end gap-2 pt-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-zinc-300 px-3 py-1.5"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={busy}
            className="rounded bg-zinc-900 px-3.5 py-1.5 font-medium text-white disabled:opacity-50"
          >
            {busy ? "Starting..." : "Start model"}
          </button>
        </div>
      </form>
    </ModalPortal>
  );
}
