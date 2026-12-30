"use client";

import { useState } from "react";

import { useTerminalDock } from "@/components/TerminalDock";
import { api, ApiError, type Filesystem } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";
import { useWhere } from "@/lib/gpuWords";

// Lambda's keys for the files on a filesystem, under Settings and on the
// Storage page.
export function StorageKeysForm({ onSaved }: { onSaved: () => void }) {
  const [accessKey, setAccessKey] = useState("");
  const [secretKey, setSecretKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    setNotice("");
    try {
      const result = await api.setS3Keys(accessKey.trim(), secretKey.trim());
      setNotice(
        result.validated
          ? `Keys saved: ${result.note}.`
          : `Keys saved, but they have not opened a filesystem yet: ${result.note}`,
      );
      setAccessKey("");
      setSecretKey("");
      onSaved();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <form onSubmit={submit} className="mt-3 space-y-2">
        <input
          type="text"
          className="w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
          aria-label="Access key ID"
          placeholder="access key id"
          value={accessKey}
          readOnly={busy}
          onChange={(e) => setAccessKey(e.target.value)}
          autoComplete="off"
        />
        <div className="flex gap-2">
          <input
            type="password"
            className="flex-1 rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
            aria-label="Secret access key"
            placeholder="secret access key"
            value={secretKey}
            readOnly={busy}
            onChange={(e) => setSecretKey(e.target.value)}
            autoComplete="off"
          />
          <button
            type="submit"
            disabled={busy || !accessKey.trim() || secretKey.trim().length < 8}
            className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
          >
            {busy ? "Saving..." : "Save"}
          </button>
        </div>
      </form>
      {notice && <p className="mt-2 text-xs text-emerald-700">{notice}</p>}
      {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
    </>
  );
}

// The Storage page without those keys (Phase 533). It asked for the files all
// the same and showed the refusal as an error, each time somebody opened it.
export function WithoutStorageKeys({
  filesystem,
  onSaved,
}: {
  filesystem: Filesystem;
  onSaved: () => void;
}) {
  const where = useWhere();
  const [adding, setAdding] = useState(false);
  const { dockPanel } = useTerminalDock();
  const { data: instances } = usePolling(() => api.instances(), 8000);
  const machine = instances?.find(
    (i) =>
      i.connection_state === "connected" &&
      i.filesystems.includes(filesystem.name),
  );
  return (
    <section
      data-without-keys
      className="space-y-3 rounded-lg border border-zinc-200 bg-white p-4 text-sm text-zinc-600"
    >
      <p>
        The files of {filesystem.name} can be seen in two ways. A running
        machine that has this filesystem shows them. Without a machine, Lambda
        shows them to whoever has its storage keys.
      </p>
      <div className="flex flex-wrap items-center gap-2">
        {machine ? (
          <button
            type="button"
            onClick={() =>
              dockPanel("browse", machine.id, machine.name || machine.id)
            }
            className="rounded bg-zinc-900 px-3 py-1 text-xs font-medium text-white hover:bg-zinc-700"
          >
            Browse on {machine.name || machine.id}
          </button>
        ) : (
          instances && (
            <span className="text-xs text-zinc-500">
              No connected machine has it now.
            </span>
          )
        )}
        {!adding && (
          <button
            type="button"
            onClick={() => setAdding(true)}
            className="rounded border border-zinc-300 px-3 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
          >
            Add storage keys
          </button>
        )}
      </div>
      {adding && (
        <div>
          <p className="text-xs text-zinc-500">
            On{" "}
            <a
              href="https://cloud.lambda.com"
              target="_blank"
              rel="noreferrer"
              className="text-teal-700 hover:underline"
            >
              Lambda&rsquo;s website
            </a>{" "}
            they are called S3 Adapter Keys. Make them for {where(filesystem.region)}:
            each belongs to one region, and Lambda{" "}
            <a
              href="https://docs.lambda.com/platform/regions"
              target="_blank"
              rel="noreferrer"
              className="text-teal-700 hover:underline"
            >
              offers them in some regions only
            </a>
            .
          </p>
          <StorageKeysForm onSaved={onSaved} />
        </div>
      )}
    </section>
  );
}
