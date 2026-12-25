"use client";

import { useState } from "react";
import { ApiError, api } from "@/lib/api";

// Starts the demo beside the app and ends it. The backend opens it in the
// browser: a link in the Mac app's own window would lead nowhere.
//
// `url` is what the backend said when it was last asked. The answer to a
// button counts until the backend says something new.
export function DemoButton({
  url,
  onChanged,
}: {
  url: string | null;
  onChanged: () => void;
}) {
  const [asked, setAsked] = useState(url);
  const [running, setRunning] = useState(url);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  if (url !== asked) {
    setAsked(url);
    setRunning(url);
  }

  async function run(what: string, act: () => Promise<{ demo_url: string | null }>) {
    setBusy(what);
    setError("");
    try {
      setRunning((await act()).demo_url);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy("");
      onChanged();
    }
  }

  const button =
    "rounded border border-zinc-300 bg-white px-3 py-1 text-xs font-medium text-zinc-700 hover:border-zinc-400 disabled:opacity-50";
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={busy !== ""}
          onClick={() => run("start", api.startDemo)}
          className={button}
        >
          {busy === "start"
            ? "Opening the demo..."
            : running
              ? "Show the demo again"
              : "Open the demo"}
        </button>
        {running && (
          <button
            type="button"
            disabled={busy !== ""}
            onClick={() => run("end", api.endDemo)}
            className={button}
          >
            {busy === "end" ? "Ending the demo..." : "End the demo"}
          </button>
        )}
      </div>
      {running && (
        <p className="mt-2 text-xs text-zinc-500">
          The demo runs at {running}. It ends when you quit Manifold, or here
          and under Settings.
        </p>
      )}
      {error && <p className="mt-2 text-xs text-red-600">{error}</p>}
    </div>
  );
}
