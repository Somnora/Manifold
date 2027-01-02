"use client";

import { useState } from "react";
import { api, type HarnessSessionView } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";
import { StartRunner } from "@/components/StartRunner";

const HERE = /^local:(mlx|llamacpp)-lr_[0-9a-f]{8}(?:-\d+)?\/(.+)$/;

type Props = {
  session: Pick<HarnessSessionView, "model_ref" | "status">;
  onGoOn: () => void;
};

// A model that Manifold runs on this computer ends with Manifold, and its session
// can go on only when it runs again (Phase 583).
export function StartItsModel(props: Props) {
  const [, engine, model] = HERE.exec(props.session.model_ref) ?? [];
  return model ? (
    <Its {...props} engine={engine as "mlx" | "llamacpp"} model={model} />
  ) : null;
}

function Its({
  session,
  onGoOn,
  engine,
  model,
}: Props & { engine: "mlx" | "llamacpp"; model: string }) {
  const [starting, setStarting] = useState(false);
  const { data, refresh } = usePolling(async () => {
    const [brains, { runners }] = await Promise.all([api.brains(), api.localRunners()]);
    return { brains, runners };
  }, 5000);
  const same = (ref: string) => {
    const [, itsEngine, itsModel] = HERE.exec(ref) ?? [];
    return itsEngine === engine && itsModel === model;
  };
  // Not known yet is not "it does not run". One that still loads is listed.
  if (!data || data.brains.some((b) => same(b.ref))) return null;
  const last = data.runners.find((r) => same(r.brain_ref));
  const failed = session.status === "failed";
  return (
    <div
      data-testid="start-its-model"
      className="flex flex-wrap items-center justify-between gap-2 border-t border-amber-200 bg-amber-50 px-3.5 py-2 text-xs text-amber-900"
    >
      <p className="min-w-0 flex-1 break-words">
        The model of this session, {model}, is not running on this computer.
        {last?.reason ? ` It ended: ${last.reason}` : ""}
      </p>
      <button
        type="button"
        onClick={() => setStarting(true)}
        className="rounded bg-zinc-900 px-2.5 py-1 font-medium text-white"
      >
        {failed ? "Start it and go on" : "Start it"}
      </button>
      {starting && (
        <StartRunner
          choice={{
            engine,
            model,
            ctxSize: last?.context_length ?? undefined,
            noThinking: last?.no_thinking,
          }}
          onClose={() => setStarting(false)}
          onStarted={() => {
            setStarting(false);
            refresh();
            if (failed) onGoOn();
          }}
        />
      )}
    </div>
  );
}
