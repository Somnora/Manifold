"use client";

import { useState } from "react";
import { api, ApiError, type HarnessSessionView } from "@/lib/api";
import { modelWords } from "@/lib/modelName";
import { useSessionModels } from "@/lib/sessionModels";
import { ModalPortal } from "@/components/ModalPortal";
import { NoModelYet } from "@/components/NoModelYet";

// Another model for a session at rest (Phase 584). It was bound to the one it
// began with, so its conversation was lost for work once that one was gone.
export function ChangeModel({
  session,
  onChanged,
}: {
  session: Pick<HarnessSessionView, "id" | "model_ref" | "status">;
  // `goOn`: it had stopped, and is to try again at once.
  onChanged: (model: string, goOn: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] hover:bg-zinc-100"
      >
        Change model
      </button>
      {open && (
        <Choose session={session} onChanged={onChanged} onClose={() => setOpen(false)} />
      )}
    </>
  );
}

function Choose({
  session,
  onChanged,
  onClose,
}: Parameters<typeof ChangeModel>[0] & { onClose: () => void }) {
  const { models, error } = useSessionModels();
  const [model, setModel] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const others = models?.filter((m) => m.name !== session.model_ref);
  const stopped = session.status === "failed" || session.status === "paused";

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setErr("");
    setBusy(true);
    try {
      const now = await api.setHarnessSessionModel(session.id, model.trim());
      onClose();
      onChanged(now.model_ref, stopped);
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
      setBusy(false);
    }
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="change-model-title">
      <div className="fixed inset-0 bg-zinc-950/60 backdrop-blur-[1px]" onClick={onClose} />
      <form
        onSubmit={submit}
        className="relative z-10 w-full max-w-lg space-y-3 rounded-xl border border-zinc-200 bg-white p-5 text-xs shadow-2xl"
      >
        <h3 id="change-model-title" className="text-sm font-semibold">
          Another model for this session
        </h3>
        <p className="break-words text-zinc-600">
          It has {modelWords(session.model_ref)} now. The conversation, the folder and the limits stay.
          If the new model reads less than the conversation holds, the older part is
          summarized first.
        </p>
        {err && (
          <p className="break-words rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
            {err}
          </p>
        )}
        {!others ? (
          <p className="text-zinc-500">
            {error ? `The models could not be loaded: ${error}` : "Looking for models..."}
          </p>
        ) : others.length > 0 ? (
          <div className="flex flex-wrap gap-1.5">
            {others.map((m) => (
              <button
                key={m.name}
                type="button"
                aria-pressed={model === m.name}
                onClick={() => setModel(m.name)}
                className={`max-w-full rounded-full border px-2.5 py-0.5 font-mono text-[11px] ${
                  model === m.name
                    ? "border-teal-300 bg-teal-100 text-teal-900"
                    : "border-zinc-200 bg-zinc-50 text-zinc-700 hover:bg-zinc-100"
                }`}
              >
                <span className="min-w-0 max-w-full break-words">{m.label}</span>
              </button>
            ))}
          </div>
        ) : models?.length ? (
          <p className="text-zinc-600">No other model runs now.</p>
        ) : (
          <NoModelYet onLeave={onClose} />
        )}
        <label className="block space-y-1">
          <span className="font-medium text-zinc-700">Model</span>
          <input
            required
            value={model}
            readOnly={busy}
            onChange={(e) => setModel(e.target.value)}
            placeholder="choose one above, or type its name"
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
          />
        </label>
        <div className="flex justify-end gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-zinc-300 px-3 py-1.5 hover:bg-zinc-100"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={busy || !model.trim()}
            className="rounded bg-zinc-900 px-3 py-1.5 font-medium text-white disabled:opacity-50"
          >
            {busy ? "Changing..." : stopped ? "Use it and go on" : "Use it"}
          </button>
        </div>
      </form>
    </ModalPortal>
  );
}
