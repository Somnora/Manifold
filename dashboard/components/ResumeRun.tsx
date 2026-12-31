"use client";

import { useState } from "react";
import { api, ApiError, type AgentRun, type Brain } from "@/lib/api";

// An Autopilot run that stopped before it was done goes on from its last step
// (Phase 585). One click, unless something has to be said first: which model,
// when its own is gone, or how far, when it used up a limit.
export function ResumeRun({
  run,
  brains,
  onChanged,
}: {
  run: AgentRun;
  brains: Brain[] | null; // null: not known yet
  onChanged: () => void;
}) {
  const had = run.brain_instance_id;
  const own = brains?.find((b) => b.ref === had || b.ref === `instance:${had}`);
  const noSteps = run.max_steps !== 0 && run.steps_taken >= run.max_steps;
  const noTokens =
    run.token_budget != null && (run.tokens_used ?? 0) >= run.token_budget;
  const [asking, setAsking] = useState(false);
  const [model, setModel] = useState("");
  const [steps, setSteps] = useState("20");
  const [tokens, setTokens] = useState(String(run.token_budget ?? ""));
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const chosen = model || (own?.ref ?? "");

  async function resume() {
    setErr("");
    setBusy(true);
    try {
      await api.resumeAutopilot(run.id, {
        brain: chosen || undefined,
        more_steps: noSteps ? Number(steps) : undefined,
        more_tokens: noTokens ? Number(tokens) : undefined,
      });
      setAsking(false);
      onChanged();
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
      setAsking(true); // another model may be the way
    } finally {
      setBusy(false);
    }
  }

  const field = "mt-1 block rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm";
  if (!asking)
    return (
      <button
        type="button"
        disabled={busy || brains === null}
        onClick={() => (!own || noSteps || noTokens ? setAsking(true) : resume())}
        className="mt-2 rounded border border-zinc-300 px-2.5 py-1 text-xs font-medium hover:bg-zinc-50 disabled:opacity-50"
      >
        {busy ? "Resuming..." : "Resume"}
      </button>
    );
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        resume();
      }}
      className="mt-3 space-y-3 rounded border border-zinc-200 bg-zinc-50 p-3 text-xs"
    >
      <p className="text-zinc-600">
        It goes on from its last step, with the same goal and the same questions to you.
        {!own && " The model that it had does not run now."}
      </p>
      <div className="flex flex-wrap gap-3">
        <label className="block min-w-0 font-medium text-zinc-600">
          Model
          <select
            required
            value={chosen}
            onChange={(e) => setModel(e.target.value)}
            className={`${field} w-full min-w-0 max-w-full`}
          >
            {!chosen && <option value="">choose one</option>}
            {(brains ?? []).map((b) => (
              <option key={b.ref} value={b.ref}>
                {b.label}
              </option>
            ))}
          </select>
        </label>
        {noSteps && (
          <label className="block font-medium text-zinc-600">
            More steps
            <input
              type="number"
              required
              min={1}
              max={50}
              value={steps}
              onChange={(e) => setSteps(e.target.value)}
              className={`${field} w-24`}
            />
          </label>
        )}
        {noTokens && (
          <label className="block font-medium text-zinc-600">
            More tokens
            <input
              type="number"
              required
              min={1}
              value={tokens}
              onChange={(e) => setTokens(e.target.value)}
              className={`${field} w-36`}
            />
          </label>
        )}
      </div>
      {err && <p className="break-words text-red-700">Not resumed: {err}</p>}
      <div className="flex gap-2">
        <button
          type="submit"
          disabled={busy || !chosen}
          className="rounded bg-zinc-900 px-3 py-1.5 font-medium text-white disabled:opacity-50"
        >
          {busy ? "Resuming..." : "Resume"}
        </button>
        <button
          type="button"
          onClick={() => setAsking(false)}
          className="rounded border border-zinc-300 px-3 py-1.5 hover:bg-zinc-100"
        >
          Not now
        </button>
      </div>
    </form>
  );
}
