"use client";

import { useState } from "react";
import { api, ApiError, type HarnessLocalFolder } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";
import { Badge } from "@/components/Badge";

// Which folders on this machine agents may work in (Phase 127). Two places
// need it: the Settings card, where the list is managed, and the Workbench's
// new-session form, where a person finds out their folder is not on it.
// The backend decides everything here: what may be allowed, who may do it
// and from where. This file only asks and shows the answer.

// What allowing a folder means. Printed beside both buttons, because it is
// what a person has to know before they press one. Checked against
// docs/agent-harness.md ("Approvals", "File writes").
const WHAT_ALLOWING_MEANS =
  "Agents working there can read every file in the folder and below it, and " +
  "what they read goes to the model you pick. They can change files without " +
  "asking when the change can be undone. Commands that are not plainly " +
  "read-only ask you first, except builds and tests in the Docker sandbox.";

const message = (err: unknown) =>
  err instanceof ApiError ? err.message : String(err);

function useLocalFolders() {
  // A long interval on purpose: every read looks at each folder on disk,
  // and a short one would keep an external drive from ever sleeping. After
  // a change here the list is read again at once.
  const { data, error, refresh } = usePolling(
    () => api.harnessLocalFolders(),
    300_000,
  );
  return { view: data, loadError: error, refresh };
}

export function LocalFoldersCard() {
  const { view, loadError, refresh } = useLocalFolders();
  const [path, setPath] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  async function change(action: () => Promise<string>) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      setNotice(await action());
      refresh();
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }

  function add(e: React.FormEvent) {
    e.preventDefault();
    void change(async () => {
      const { folder } = await api.allowHarnessLocalFolder(path.trim());
      setPath("");
      return `Allowed ${folder.path}.`;
    });
  }

  function remove(folder: HarnessLocalFolder) {
    void change(async () => {
      await api.removeHarnessLocalFolder(folder.id!);
      return `Removed ${folder.path}. A session working there stops before its next step.`;
    });
  }

  return (
    <section
      id="local-folders"
      className="rounded-lg border border-zinc-200 bg-white p-4"
    >
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        Folders Agents May Work In
      </h2>
      <p className="mt-1 text-xs text-zinc-500">
        A local Workbench session can open these folders on this computer, and
        anything under them. {WHAT_ALLOWING_MEANS}
      </p>

      {loadError && (
        <p className="mt-2 rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-xs text-amber-800">
          {loadError}
        </p>
      )}
      {view?.off_reason && (
        <p className="mt-2 rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-xs text-amber-800">
          {view.off_reason}
        </p>
      )}

      {view === null ? (
        !loadError && (
          <p className="mt-3 text-xs text-zinc-400">Reading the list...</p>
        )
      ) : view.folders.length === 0 ? (
        <p className="mt-3 text-xs text-zinc-500">
          No folder is allowed yet, so no local session can start.
        </p>
      ) : (
        <ul className="mt-3 space-y-2">
          {view.folders.map((folder) => (
            <li
              key={folder.id ?? `config:${folder.path}`}
              className="rounded border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="min-w-0 break-all font-mono text-zinc-900">
                  {folder.path}
                </span>
                {folder.id === null ? (
                  <Badge label="from config.yaml" tone="zinc" />
                ) : (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => remove(folder)}
                    aria-label={`Stop allowing ${folder.path}`}
                    className="rounded border border-zinc-300 px-2 py-0.5 font-medium text-zinc-700 hover:bg-white disabled:opacity-50"
                  >
                    Remove
                  </button>
                )}
              </div>
              {folder.problem && (
                <p className="mt-1 text-[11px] text-amber-800">
                  {folder.problem}
                </p>
              )}
            </li>
          ))}
        </ul>
      )}

      {view && !view.off_reason && view.can_add && (
        <form onSubmit={add} className="mt-3 space-y-1">
          <div className="flex gap-2">
            <input
              required
              value={path}
              onChange={(e) => setPath(e.target.value)}
              aria-label="Folder to allow"
              placeholder="/Users/you/code/my-project"
              className="min-w-0 flex-1 rounded border border-zinc-300 px-2.5 py-1.5 font-mono text-xs"
            />
            <button
              type="submit"
              disabled={busy || !path.trim()}
              className="shrink-0 rounded bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50"
            >
              Allow folder
            </button>
          </div>
          <PathTip />
        </form>
      )}
      {view && !view.off_reason && !view.can_add && (
        <p className="mt-3 text-xs text-zinc-500">
          A folder can only be allowed from the computer Manifold runs on.
        </p>
      )}

      {notice && (
        <p className="mt-2 break-words text-xs text-emerald-700">{notice}</p>
      )}
      {error && (
        <p className="mt-2 break-words text-xs text-red-700">{error}</p>
      )}
    </section>
  );
}

// The new-session form's folder field: pick an allowed folder, or type one
// and allow it on the spot.
export function LocalFolderField({
  value,
  onChange,
}: {
  value: string;
  onChange: (path: string) => void;
}) {
  const { view, loadError, refresh } = useLocalFolders();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const typed = value.trim();
  // Only decides whether to offer the button. Whether a session may open
  // the folder is the backend's answer, given when it is created.
  const listed =
    view?.folders.some(
      (f) => typed === f.path || typed.startsWith(`${f.path}/`),
    ) ?? false;

  async function allow() {
    setBusy(true);
    setError("");
    try {
      const { folder } = await api.allowHarnessLocalFolder(typed);
      onChange(folder.path);
      refresh();
    } catch (err) {
      setError(message(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-1.5">
      <label className="block space-y-1">
        <span className="font-medium text-zinc-700">Folder on this computer</span>
        <input
          required
          placeholder="/Users/you/code/my-project"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
        />
      </label>

      {(loadError || error) && (
        <p className="break-words rounded border border-red-200 bg-red-50 px-2.5 py-1.5 text-red-800">
          {error || loadError}
        </p>
      )}
      {view?.off_reason && (
        <p className="rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-amber-800">
          {view.off_reason}
        </p>
      )}

      {view && view.folders.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-zinc-500">Allowed:</span>
          {view.folders.map((f) => (
            <button
              key={f.id ?? `config:${f.path}`}
              type="button"
              disabled={f.problem !== null}
              title={f.problem ?? undefined}
              onClick={() => onChange(f.path)}
              className={`max-w-full truncate rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-colors disabled:opacity-50 ${
                typed === f.path
                  ? "border-teal-300 bg-teal-100 text-teal-900"
                  : "border-zinc-200 bg-zinc-50 text-zinc-700 hover:border-zinc-300 hover:bg-zinc-100"
              }`}
            >
              {f.path}
            </button>
          ))}
        </div>
      )}

      {view && !view.off_reason && typed === "" && view.can_add && <PathTip />}

      {view && !view.off_reason && typed !== "" && !listed && (
        <div className="space-y-1.5 rounded border border-amber-200 bg-amber-50 px-2.5 py-2 text-amber-900">
          <p className="font-medium">Agents may not work in this folder yet.</p>
          {view.can_add ? (
            <>
              <p>{WHAT_ALLOWING_MEANS}</p>
              <button
                type="button"
                disabled={busy}
                onClick={() => void allow()}
                className="rounded bg-zinc-900 px-3 py-1 font-medium text-white disabled:opacity-50"
              >
                {busy ? "Allowing..." : "Allow this folder"}
              </button>
              <p className="text-[11px] opacity-80">
                You can take it back in Settings.
              </p>
            </>
          ) : (
            <p>
              A folder can only be allowed from the computer Manifold runs on.
            </p>
          )}
        </div>
      )}
    </div>
  );
}

function PathTip() {
  return (
    <p className="text-[11px] text-zinc-500">
      On a Mac: select the folder in Finder and press Option+Command+C to copy
      its path.
    </p>
  );
}
