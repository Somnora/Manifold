"use client";

import { useState } from "react";
import Link from "next/link";
import { api, ApiError, type Instance, type LocalModel } from "@/lib/api";
import { useIntoView } from "@/lib/useIntoView";
import { usePolling } from "@/lib/usePolling";
import { ask } from "@/components/Ask";
import { MachineSelect, useMachine } from "@/components/MachineSelect";
import { PollErrorBanner } from "@/components/PollErrorBanner";
import { StartRunner } from "@/components/StartRunner";
import { formatBytes } from "@/lib/format";

// The models on this computer: the one you trained (Phase 85), which lives on
// a filesystem you pay to reach until it is pulled here, and those from
// Hugging Face. From here they run, with llama-server or in Ollama, and turn
// up as a brain on their own.
export function OwnItLocallyPanel({
  instances,
  onModelsPage = false,
  pulls = "",
  onStarted,
}: {
  instances: Instance[] | null;
  // There it starts open, with the download from Hugging Face above it.
  onModelsPage?: boolean;
  // A model on a machine that somebody wants here: open, with its name filled in.
  pulls?: string;
  onStarted: () => void;
}) {
  const [open, setOpen] = useState(onModelsPage || pulls !== "");
  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-4">
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-zinc-800">
            Own it locally
          </h3>
          <p className="mt-0.5 text-xs text-zinc-500">
            The models on this computer. They run here for $0 and can be picked
            wherever Manifold asks for a model.
            {!onModelsPage && (
              <>
                {" "}
                <Link
                  href="/models?tab=local"
                  className="font-medium text-teal-600 hover:underline"
                >
                  Get one from Hugging Face
                </Link>
              </>
            )}
          </p>
        </div>
        <button
          onClick={() => setOpen((v) => !v)}
          className="shrink-0 rounded border border-zinc-300 px-2.5 py-1 text-xs text-zinc-700 hover:bg-zinc-50"
        >
          {open ? "Hide" : "Open"}
        </button>
      </div>
      {open && (
        <Library
          instances={instances}
          onModelsPage={onModelsPage}
          pulls={pulls}
          onStarted={onStarted}
        />
      )}
    </section>
  );
}

function Library({
  instances,
  onModelsPage,
  pulls,
  onStarted,
}: {
  instances: Instance[] | null;
  onModelsPage: boolean;
  pulls: string;
  onStarted: () => void;
}) {
  const {
    data: library,
    error: libraryError,
    stale,
    lastSuccess,
    refresh,
  } = usePolling(() => api.localModels(), 5000);
  const { data: runners } = usePolling(() => api.localRunners(), 5000);
  const [toRun, setToRun] = useState<string | null>(null);
  const [pullName, setPullName] = useState(pulls);
  const all = useIntoView<HTMLDivElement>(pulls !== "", library !== null);
  const machine = useMachine(instances);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [note, setNote] = useState("");

  const source = machine.picked ?? machine.connected[0];
  // null: not known yet.
  const llama = runners?.engines.llamacpp ?? null;
  const runs = (name: string) =>
    runners?.runners.some((r) => r.model === name && r.status === "running");

  async function act(what: string, action: () => Promise<string>) {
    setBusy(what);
    setError("");
    setNote("");
    try {
      setNote(await action());
      refresh();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy("");
    }
  }

  const pull = () =>
    act("pull", async () => {
      const r = await api.pullModel(source.id, pullName.trim());
      // It took minutes, and the next name can stand there by now.
      setPullName((now) => (now === pullName ? "" : now));
      return (
        `Pulled ${r.name} (${formatBytes(r.bytes)}) to your library.` +
        (r.earlier_kept_as
          ? ` The earlier model of that name is now ${r.earlier_kept_as}.`
          : "")
      );
    });

  const install = (name: string) =>
    act(name, async () => {
      const r = await api.installModel({ name });
      return (
        `${r.ollama_name} is installed. It appears in the lists of models as ` +
        `"${r.brain_ref}" within about ten seconds.`
      );
    });

  async function remove(m: LocalModel) {
    const yes = await ask({
      title: `Delete ${m.name}?`,
      text: `The file (${formatBytes(m.size_bytes)}) is deleted from this computer. To use it again it has to be downloaded or pulled again.`,
      action: "Delete",
    });
    if (!yes) return;
    await act(m.name, async () => {
      const r = await api.deleteLocalModel(m.name);
      return `Deleted ${r.deleted}: ${formatBytes(r.freed_bytes)} are free again.`;
    });
  }

  const small =
    "shrink-0 rounded border border-zinc-300 px-2 py-0.5 text-[11px] text-zinc-700 hover:bg-zinc-50 disabled:opacity-50";

  return (
    <div ref={all} className="mt-3 space-y-3">
      <PollErrorBanner
        error={libraryError}
        stale={stale}
        lastSuccess={lastSuccess}
        what="models on this computer"
      />
      {library && (
        <>
          <div className="rounded border border-zinc-200">
            {library.models.length === 0 ? (
              <p className="px-3 py-2 text-xs text-zinc-500">
                Nothing here yet. Download a model from Hugging Face{" "}
                {onModelsPage ? "above" : "on the Models page"}, or run{" "}
                <span className="font-mono">gguf-quantize</span> on your merged
                model and pull the .gguf it writes.
              </p>
            ) : (
              <ul className="divide-y divide-zinc-100" data-testid="local-models">
                {library.models.map((m) => (
                  <li
                    key={m.name}
                    className="flex flex-wrap items-center gap-2 px-3 py-2 text-xs"
                  >
                    <span className="break-all font-mono text-zinc-800">
                      {m.name}
                    </span>
                    <span className="text-zinc-500">
                      {formatBytes(m.size_bytes)}
                    </span>
                    <span className="ml-auto flex flex-wrap items-center gap-2">
                      {runs(m.name) ? (
                        <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] text-emerald-700">
                          started, see Models
                        </span>
                      ) : (
                        llama?.available && (
                          <button
                            onClick={() => setToRun(m.name)}
                            className="shrink-0 rounded bg-zinc-900 px-2 py-0.5 text-[11px] font-medium text-white hover:bg-zinc-700"
                          >
                            Run
                          </button>
                        )
                      )}
                      {m.installed ? (
                        <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[11px] text-emerald-700">
                          in Ollama as {m.suggested_ollama_name}
                        </span>
                      ) : (
                        library.ollama_available && (
                          <button
                            onClick={() => install(m.name)}
                            disabled={busy !== ""}
                            className={small}
                            title={
                              m.installed === null
                                ? "Ollama did not say which models it has. Start it, then try again."
                                : `Installs as ${m.suggested_ollama_name}`
                            }
                          >
                            {busy === m.name
                              ? "Installing..."
                              : "Install into Ollama"}
                          </button>
                        )
                      )}
                      {!runs(m.name) && (
                        <button
                          onClick={() => remove(m)}
                          disabled={busy !== ""}
                          className={small}
                        >
                          Delete
                        </button>
                      )}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <p className="text-[11px] leading-relaxed text-zinc-500">
            Library: <span className="font-mono">{library.library_path}</span>.{" "}
            {(llama?.available || library.ollama_available) && (
              <>
                {llama?.available &&
                  "Run starts it with llama-server, reachable from this computer only. "}
                {library.ollama_available && "Installing hands it to Ollama. "}
                You can then pick it wherever Manifold asks for a model.
              </>
            )}
            {llama && !llama.available && !library.ollama_available && (
              <>
                Nothing on this computer can run it yet. Install llama.cpp
                (<span className="font-mono">brew install llama.cpp</span> on a
                Mac) or Ollama (ollama.com). LM Studio opens the file, too.
              </>
            )}
          </p>
        </>
      )}

      {source ? (
        <div className="flex flex-wrap items-end gap-2">
          {machine.machines.length > 1 && (
            <label className="block text-xs font-medium text-zinc-600">
              Machine
              <MachineSelect
                of={machine}
                className="mt-1 block rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
              />
            </label>
          )}
          <label className="block min-w-0 flex-1 text-xs font-medium text-zinc-600">
            Pull a .gguf from {source.name || source.id}
            <input
              className="mt-1 block w-full min-w-0 rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
              value={pullName}
              onChange={(e) => setPullName(e.target.value)}
              placeholder="my-student.gguf"
              title="The gguf-quantize output, a filename under <filesystem>/models."
            />
          </label>
          <button
            onClick={pull}
            disabled={busy !== "" || !pullName.trim() || machine.lost !== ""}
            title={machine.lost && `${source.name} is ${machine.lost}.`}
            className="shrink-0 rounded bg-zinc-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
          >
            {busy === "pull" ? "Pulling..." : "Pull"}
          </button>
        </div>
      ) : (
        <p className="text-[11px] text-zinc-500">
          A model you trained on a machine comes here over that
          machine&apos;s connection, so <strong>pull it before you
          terminate</strong>. No machine is connected now.
        </p>
      )}

      {note && (
        <p className="rounded border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
          {note}
        </p>
      )}
      {error && (
        <p className="whitespace-pre-wrap rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
          {error}
        </p>
      )}
      {toRun && (
        <StartRunner
          choice={{ model: toRun }}
          onClose={() => setToRun(null)}
          onStarted={() => {
            setToRun(null);
            onStarted();
          }}
        />
      )}
    </div>
  );
}
