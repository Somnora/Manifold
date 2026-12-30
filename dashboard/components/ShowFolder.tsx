"use client";

import { useState } from "react";
import { api, ApiError } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";

// A folder on the computer that Manifold runs on, in its Finder. Nothing for
// somebody at another computer: it would open there, where they do not see it.
export function ShowFolder({ path, className }: { path: string; className?: string }) {
  const { data } = usePolling(() => api.thisComputer(), ONCE);
  const [problem, setProblem] = useState("");

  async function show() {
    setProblem("");
    try {
      await api.showFolder(path);
    } catch (err) {
      setProblem(err instanceof ApiError ? err.message : String(err));
    }
  }

  if (!data?.shows_folders_in) return null;
  return (
    <>
      <button type="button" onClick={() => void show()} className={className}>
        Show in {data.shows_folders_in}
      </button>
      {problem && <span className="ml-1 text-red-700">{problem}</span>}
    </>
  );
}
