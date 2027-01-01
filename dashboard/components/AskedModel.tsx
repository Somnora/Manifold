"use client";

import { useState } from "react";
import Link from "next/link";
import { api, type AskableModel } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";

// Which model a job asks that asks one on its own machine: writing training data,
// scoring it, comparing two models. The form had a port for it, 8080, folded away. With
// the only model at another port, or with none, the job waited for nobody and failed
// (Phase 621).

export const ELSEWHERE = "elsewhere";

/** `asked`: the chosen model, null for one that is given by its address or port.
 *  `gone`: the chosen one does not run any more. `looking`: no answer yet. */
export function useAskedModel(needed: boolean) {
  const { data: models, error } = usePolling<AskableModel[] | null>(
    async () => (needed ? (await api.askableModels()).models : null),
    5000,
    String(needed),
  );
  const [picked, pick] = useState<AskableModel | typeof ELSEWHERE | null>(null);
  if (!needed && picked) pick(null);
  // Proposed once. A model that starts later takes no field away in which somebody
  // is typing an address.
  if (needed && models && !picked)
    pick(models.find((m) => !m.gives_embeddings) ?? ELSEWHERE);
  const chosen = needed && picked !== ELSEWHERE ? picked : null;
  const now = models?.find((m) => m.task_id === chosen?.task_id);
  return {
    models: models ?? null,
    asked: now ?? chosen,
    gone: !!chosen && !!models && !now,
    looking: needed && !models && !error,
    pick,
  };
}

export function AskedModel({
  of: { models, asked, gone, pick },
  addressField,
  machineIsThere,
  onServe,
}: {
  of: ReturnType<typeof useAskedModel>;
  // The title of the field that takes the address of a model elsewhere, if there is one.
  addressField: string;
  machineIsThere: boolean;
  // Opens the job that runs a model.
  onServe: () => void;
}) {
  if (!models) return null;
  const byAddress = addressField && `fill in “${addressField}” above`;
  if (models.length === 0)
    return (
      <p className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800">
        This job asks a model on its own machine, and none runs right now.{" "}
        {machineIsThere ? (
          <button type="button" onClick={onServe} className="font-medium underline">
            Run a model first
          </button>
        ) : (
          <Link href="/models?action=deploy" className="font-medium underline">
            Run a model first
          </Link>
        )}
        {byAddress ? `, or ${byAddress} for one that runs elsewhere.` : "."}
      </p>
    );
  return (
    <div className="rounded border border-sky-200 bg-sky-50/60 p-3 text-xs">
      <label className="block font-medium text-sky-900">
        Model that it asks
        <select
          name="asked_model"
          required
          className="mt-1 w-full min-w-0 max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
          value={gone ? "" : (asked?.task_id ?? ELSEWHERE)}
          onChange={(e) =>
            pick(models.find((m) => m.task_id === e.target.value) ?? ELSEWHERE)}
        >
          {gone && <option value="">Choose one</option>}
          {models.map((m) => (
            <option key={m.task_id} value={m.task_id} disabled={!!m.gives_embeddings}>
              {m.model_id}
              {m.machine && ` · ${m.running ? "on" : "will run on"} ${m.machine}`}
              {!m.running && " · waits in the queue"}
              {m.gives_embeddings && " · answers no questions"}
            </option>
          ))}
          <option value={ELSEWHERE}>Another one, by its address or port</option>
        </select>
      </label>
      <p className={`mt-1 ${gone ? "text-amber-800" : "text-sky-800/80"}`}>
        {gone
          ? `${asked?.model_id} does not run any more.`
          : asked
            ? "The job runs on the same machine, beside this model."
            : byAddress
              ? `For one that runs elsewhere ${byAddress}. Otherwise the job asks its own machine at the port under “More options”.`
              : "The job asks its own machine at the port above."}
      </p>
    </div>
  );
}
