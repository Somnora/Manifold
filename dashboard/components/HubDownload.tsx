"use client";

import { useState } from "react";
import Link from "next/link";
import { api, ApiError, type HubFiles, type ModelPullJob } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";
import { ask } from "@/components/Ask";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { formatBytes } from "@/lib/format";

const GB = 1e9; // the unit of size_gb and memory_gb
const STATE = {
  running: "downloading",
  succeeded: "done",
  failed: "failed",
  cancelled: "cancelled",
  unfinished: "not finished",
};

// A model from Hugging Face into the library on this computer. The files of a
// repository are listed to choose from: before, only somebody who knew the
// exact name of one could download it.
export function HubDownload() {
  const [address, setAddress] = useState("");
  const [found, setFound] = useState<HubFiles | null>(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const { data: offer } = usePolling(() => api.localPresets(), ONCE);
  // The repositories of what this computer can run, without the name of a file.
  const examples = (offer?.presets ?? [])
    .filter((p) => p.engine === "llamacpp")
    .filter((p) => offer?.memory_gb == null || p.memory_gb <= offer.memory_gb)
    .map((p) => p.model.split(":")[0]);
  const {
    data: pulls,
    error: pullsError,
    stale,
    lastSuccess,
    refresh,
  } = usePolling(() => api.modelPulls(), 2000);

  async function look(repo: string) {
    setAddress(repo);
    setBusy("look");
    setError("");
    setFound(null);
    try {
      setFound(await api.hubFiles(repo.trim()));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }

  async function act(what: string, does: () => Promise<unknown>) {
    setBusy(what);
    setError("");
    try {
      await does();
      refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }

  const download = (repo: string, file: string) =>
    act(file, () =>
      api.pullModelResumable({
        hf_repo: repo,
        hf_filename: file,
        background: true,
      }),
    );

  const goOn = (p: ModelPullJob) =>
    act(p.name, () =>
      api.pullModelResumable({
        name: p.name,
        ...(p.instance_id
          ? { instance_id: p.instance_id }
          : p.filesystem
            ? { filesystem: p.filesystem }
            : { hf_repo: p.hf_repo!, hf_filename: p.hf_filename! }),
        background: true,
      }),
    );

  async function drop(p: ModelPullJob) {
    const yes = await ask({
      title: `Delete what has arrived of ${p.name}?`,
      text: `${formatBytes(p.kept_bytes ?? 0)} are deleted from this computer. To have the model, it has to be downloaded from its start.`,
      action: "Delete",
      no: "Keep it",
    });
    if (yes) await act(p.name, () => api.cancelModelPull(p.pull_id, true));
  }

  // What is in the library now. A file that was downloaded and then deleted
  // still counted as here, and could not be downloaded again.
  const { data: library } = usePolling(
    () => api.localModels(),
    5000,
    `${pulls?.filter((p) => p.status === "succeeded").length ?? 0}`,
  );
  const nameOf = (file: string) => file.split("/").pop() ?? file;
  // The newest pull of that file, by the name it gets in the library.
  const pullOf = (file: string) => pulls?.find((p) => p.name === nameOf(file));
  const inLibrary = (file: string) =>
    library?.models.some((m) => m.name.toLowerCase() === nameOf(file).toLowerCase());
  const memory = found?.memory_gb ?? null;

  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-4 text-xs">
      <h2 className="text-sm font-semibold text-zinc-900">
        Download from Hugging Face
      </h2>
      <p className="mt-0.5 text-zinc-500">
        A model as one .gguf file. A download that broke off goes on where it
        stopped, and the file is checked against Hugging Face&apos;s own
        checksum. A model with a license needs your Hugging Face token, saved{" "}
        <Link href="/settings?tab=models#model-keys" className="underline">
          under Settings
        </Link>
        .
      </p>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          look(address);
        }}
        className="mt-3 flex flex-wrap items-end gap-3"
      >
        <label className="min-w-0 flex-1 space-y-1">
          <span className="text-zinc-600">Repository, or a link to it</span>
          <input
            required
            placeholder="openbmb/MiniCPM5-2B-GGUF"
            value={address}
            onChange={(e) => setAddress(e.target.value)}
            className="w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono"
          />
        </label>
        <button
          type="submit"
          disabled={busy !== ""}
          className="rounded bg-zinc-900 px-3.5 py-1.5 font-medium text-white hover:bg-zinc-800 disabled:opacity-50"
        >
          {busy === "look" ? "Looking..." : "Show files"}
        </button>
      </form>
      {!found && (
        <p className="mt-2 flex flex-wrap items-center gap-1.5 text-zinc-500">
          For example:
          {examples.map((repo) => (
            <button
              key={repo}
              type="button"
              disabled={busy !== ""}
              onClick={() => look(repo)}
              className="rounded-full border border-zinc-200 bg-zinc-50 px-2.5 py-0.5 font-mono text-[11px] text-zinc-700 hover:bg-zinc-100"
            >
              {repo}
            </button>
          ))}
        </p>
      )}

      {error && (
        <p className="mt-3 rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
          {error}
        </p>
      )}
      {found && !found.reachable && (
        <p className="mt-3 rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
          {found.repo}: {found.error ?? "its files could not be listed."}
        </p>
      )}
      {found?.reachable && found.files.length === 0 && (
        <p className="mt-3 text-zinc-600">
          {found.repo} has no GGUF model. Look for a repository of the same model
          whose name ends in GGUF.
        </p>
      )}
      {found?.reachable && found.files.length > 0 && (
        <div className="mt-3">
          <p className="text-zinc-500">
            Files of <span className="font-mono">{found.repo}</span>. Smaller
            ones need less memory and answer less well; Q4_K_M is a common
            middle.
          </p>
          {found.cannot_run && (
            <p className="mt-2 rounded border border-amber-200 bg-amber-50 px-3 py-2 text-amber-900">
              {found.cannot_run}.
            </p>
          )}
          <ul
            data-testid="hub-files"
            className="mt-2 max-h-80 divide-y divide-zinc-100 overflow-y-auto rounded border border-zinc-200"
          >
            {found.files.map((f) => {
              const pull = f.file ? pullOf(f.file) : undefined;
              const here =
                (f.file && inLibrary(f.file)) ??
                (f.in_library || pull?.status === "succeeded");
              const tooLarge =
                memory != null && f.size_gb != null && f.size_gb > memory;
              return (
                <li
                  key={f.file ?? f.quant}
                  className={`flex flex-wrap items-center gap-2 px-3 py-2 ${
                    f.file && f.file === found.asked ? "bg-teal-50" : ""
                  }`}
                >
                  <span className="break-all font-mono text-zinc-800">
                    {f.file ?? f.quant}
                  </span>
                  <span className="text-zinc-500">
                    {f.size_gb != null
                      ? formatBytes(f.size_gb * GB)
                      : "size unknown"}
                  </span>
                  {tooLarge && (
                    <span className="text-amber-700">
                      larger than this computer&apos;s memory (
                      {formatBytes(memory * GB)})
                    </span>
                  )}
                  <span className="ml-auto shrink-0 text-zinc-500">
                    {!f.file ? (
                      `in ${f.parts} parts, which are not downloaded here`
                    ) : here ? (
                      "on this computer"
                    ) : pull?.status === "running" ? (
                      "downloading"
                    ) : (
                      <button
                        type="button"
                        disabled={busy !== ""}
                        onClick={() => download(found.repo, f.file!)}
                        className="rounded border border-zinc-300 px-2 py-0.5 text-[11px] text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                      >
                        Download
                      </button>
                    )}
                  </span>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      <div className="mt-3">
        <PollErrorBanner
          error={pullsError}
          stale={stale}
          lastSuccess={lastSuccess}
          what="downloads"
        />
      </div>
      {pulls && pulls.length > 0 && (
        <div className="mt-4 space-y-2">
          <h3 className="font-semibold uppercase tracking-wide text-zinc-500">
            Downloads
          </h3>
          {pulls.map((p) => (
            <div
              key={p.pull_id}
              className="flex flex-wrap items-center justify-between gap-2 rounded border border-zinc-200 bg-zinc-50 px-3 py-2 font-mono"
            >
              <div>
                <span className="font-semibold text-zinc-900">{p.name}</span>{" "}
                <span className="text-zinc-500">
                  {p.source === "sftp"
                    ? "(from a machine) "
                    : p.filesystem
                      ? `(from ${p.filesystem}) `
                      : ""}
                  ·{" "}
                  {STATE[p.status]} · {formatBytes(p.bytes_done)}
                  {p.total_bytes ? ` / ${formatBytes(p.total_bytes)}` : ""}
                  {p.speed_mbps != null ? ` · ${p.speed_mbps} MB/s` : ""}
                </span>
              </div>
              {p.status === "running" && (
                <button
                  type="button"
                  onClick={() =>
                    api
                      .cancelModelPull(p.pull_id)
                      .then(refresh)
                      .catch((e) =>
                        setError(e instanceof ApiError ? e.message : String(e)),
                      )
                  }
                  className="rounded border border-red-300 bg-white px-2 py-0.5 text-red-700"
                >
                  Cancel
                </button>
              )}
              {/* Of several tries only the newest: they share one file. */}
              {p.kept_bytes != null && pullOf(p.name) === p && (
                <div className="flex flex-wrap items-center gap-2 font-sans">
                  {(p.instance_id || p.filesystem || (p.hf_repo && p.hf_filename)) && (
                    <button
                      type="button"
                      disabled={busy !== ""}
                      onClick={() => goOn(p)}
                      className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                    >
                      Go on
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={busy !== ""}
                    onClick={() => drop(p)}
                    className="rounded border border-red-300 bg-white px-2 py-0.5 text-red-700 disabled:opacity-50"
                  >
                    Delete
                  </button>
                </div>
              )}
              {p.status === "unfinished" && (
                <p className="w-full break-words font-sans text-zinc-600">
                  Manifold was closed before it was done. What has arrived is
                  kept
                  {p.source
                    ? "."
                    : ". Where it came from is not known: download it again above and it goes on from there."}
                </p>
              )}
              {p.earlier_kept_as && (
                <p className="w-full break-words font-sans text-zinc-600">
                  The earlier model of that name is now {p.earlier_kept_as}.
                </p>
              )}
              {p.status === "failed" && p.error && (
                <p className="w-full break-words font-sans text-red-700">
                  {p.error}
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
