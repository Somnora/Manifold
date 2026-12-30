"use client";

import { type ReactNode, useEffect, useRef, useState } from "react";
import { ApiError, api } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";

// Signs in to Google with one click (Phase 476). The backend starts Google's
// own gcloud program, which opens the sign-in page in the browser.
//
// Beside a problem with Google it shows itself only when Google's last answer
// was that somebody has to sign in; `always` is for the form that sets Google
// up. `otherwise` is what to show where it cannot be done from here.
export function GoogleSignIn({
  always = false,
  onDone,
  otherwise = null,
}: {
  always?: boolean;
  onDone?: () => void;
  otherwise?: ReactNode;
}) {
  const { data, error: unknown, refresh } = usePolling(() => api.googleLogin(), 3000);
  const [error, setError] = useState("");
  const state = data?.state;

  const before = useRef(state);
  useEffect(() => {
    if (before.current === "waiting" && state === "done") onDone?.();
    before.current = state;
  }, [state, onDone]);

  if (!data) return unknown ? otherwise : null;
  if (data.why_not) return otherwise;
  if (state === "done" && !data.needed) {
    return <p className="text-xs text-emerald-700">You are signed in to Google.</p>;
  }
  if (!always && !data.needed && state === "idle") return null;

  async function signIn() {
    setError("");
    try {
      await api.signInToGoogle();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
    await refresh();
  }

  const waiting = state === "waiting";
  const problem = error || (state === "failed" ? data.problem : "");
  return (
    <div className="space-y-1 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        {waiting && <span role="status">Finish signing in on Google&apos;s page in your browser.</span>}
        <button
          type="button"
          onClick={signIn}
          className="rounded border border-zinc-300 bg-white px-3 py-1 font-medium text-zinc-700 hover:border-zinc-400"
        >
          {waiting ? "Open the page again" : "Sign in to Google"}
        </button>
      </div>
      {problem && <p className="break-words text-red-700">{problem}</p>}
    </div>
  );
}
