"use client";

import { useState } from "react";
import { ModalPortal } from "@/components/ModalPortal";
import { ApiError, api, type ModelServer } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";

const FIELD = "rounded border border-zinc-300 px-2 py-1 font-mono";
const SEND =
  "rounded bg-zinc-900 px-3 py-1 font-medium text-white disabled:opacity-50";

// The model servers of one instance: the LoRA adapters each has loaded, and
// the servers that somebody started by hand and told Manifold about.
export function ModelServersDialog({
  instanceId,
  model,
  onClose,
  onChanged,
}: {
  instanceId: string;
  model: string; // one of those that it serves
  onClose: () => void;
  onChanged: () => void;
}) {
  const { data, error, refresh } = usePolling(
    () => api.instanceEndpoints(instanceId),
    5000,
  );
  const [loraName, setLoraName] = useState("");
  const [loraPath, setLoraPath] = useState("/data/outputs/");
  const [pickedPort, setPickedPort] = useState<number | null>(null);
  const [epPort, setEpPort] = useState(8080);
  const [epModel, setEpModel] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  const servers = data?.servers ?? [];
  const takers = servers.filter((s) => s.ready && s.takes_loras !== false);
  // The one that was proposed or picked stays, also while it does not answer: the
  // adapter went to the next server in the list.
  const port = pickedPort ?? takers[0]?.port ?? null;
  if (pickedPort === null && port !== null) setPickedPort(port);
  const target = servers.find((s) => s.port === port);
  const offered = servers.filter((s) => takers.includes(s) || s === target);

  async function run(act: () => Promise<unknown>, done: string) {
    setBusy(true);
    setErr("");
    setMsg("");
    try {
      await act();
      setMsg(done);
      return true;
    } catch (ex) {
      setErr(ex instanceof ApiError ? ex.message : String(ex));
      return false;
    } finally {
      setBusy(false);
      refresh();
      onChanged();
    }
  }

  async function load(e: React.FormEvent) {
    e.preventDefault();
    const name = loraName.trim();
    const loaded = await run(
      () =>
        api.loadLora(instanceId, {
          lora_name: name,
          lora_path: loraPath.trim(),
          port: target!.port,
        }),
      `Loaded ${name}. Agents ask for it by that name, as they do for a model.`,
    );
    if (loaded) setLoraName("");
  }

  async function register(e: React.FormEvent) {
    e.preventDefault();
    const registered = await run(
      () =>
        api.registerEndpoint(instanceId, {
          port: epPort,
          model_id: epModel.trim(),
        }),
      `Registered port ${epPort}.`,
    );
    if (registered) setEpModel("");
  }

  return (
    <ModalPortal onClose={onClose} labelledBy="model-servers-title">
      <div className="fixed inset-0 bg-zinc-950/40" onClick={onClose} />
      <div className="relative z-10 max-h-[85vh] w-full max-w-xl space-y-4 overflow-y-auto rounded-xl border border-zinc-200 bg-white p-5 text-xs shadow-2xl">
        <div className="flex items-start justify-between gap-4">
          <div>
            <h3
              id="model-servers-title"
              className="font-mono text-sm font-semibold"
            >
              LoRA adapters and endpoints
            </h3>
            <p className="break-all text-[11px] text-zinc-500">
              Of the machine that serves{" "}
              <span className="font-mono">{model}</span>
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="text-zinc-500 hover:text-zinc-900"
          >
            Close
          </button>
        </div>

        {err && (
          <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-red-800">
            {err}
          </p>
        )}
        {msg && (
          <p className="rounded border border-emerald-200 bg-emerald-50 px-3 py-2 text-emerald-800">
            {msg}
          </p>
        )}

        <section className="space-y-3 rounded border border-zinc-200 p-3">
          <p className="font-semibold text-zinc-800">Model servers</p>
          {!data && (
            <p className="text-zinc-500">
              {error ? `Could not be loaded: ${error}` : "Loading..."}
            </p>
          )}
          {data && data.servers === null && (
            <p className="text-zinc-500">
              There is no connection to this machine, so nobody can tell.
            </p>
          )}
          {data?.servers?.length === 0 && (
            <p className="text-zinc-500">No model is served here.</p>
          )}
          {servers.map((server) => (
            <div key={server.port}>
              <p className="font-mono text-zinc-800">
                {server.model}{" "}
                <span className="text-zinc-500">port {server.port}</span>
              </p>
              <Adapters
                server={server}
                busy={busy}
                onUnload={(name) =>
                  run(
                    () =>
                      api.unloadLora(instanceId, {
                        lora_name: name,
                        port: server.port,
                      }),
                    `Unloaded ${name}.`,
                  )
                }
              />
            </div>
          ))}

          {target && (
            <form
              onSubmit={load}
              className="space-y-2 border-t border-zinc-100 pt-3"
            >
              <p className="text-zinc-600">
                Load an adapter from /data/outputs or /data/models on the
                machine. The server goes on answering meanwhile.
              </p>
              {offered.length > 1 && (
                <select
                  aria-label="Server"
                  value={target.port}
                  onChange={(e) => setPickedPort(Number(e.target.value))}
                  className={`w-full ${FIELD}`}
                >
                  {offered.map((s) => (
                    <option key={s.port} value={s.port}>
                      {s.model} (port {s.port})
                      {!s.ready && " · does not answer now"}
                    </option>
                  ))}
                </select>
              )}
              <div className="grid grid-cols-2 gap-2">
                <input
                  required
                  aria-label="Name of the adapter"
                  placeholder="name, e.g. coder-lora"
                  value={loraName}
                  readOnly={busy}
                  onChange={(e) => setLoraName(e.target.value)}
                  className={FIELD}
                />
                <input
                  required
                  aria-label="Path of the adapter"
                  placeholder="/data/outputs/coder-lora"
                  value={loraPath}
                  readOnly={busy}
                  onChange={(e) => setLoraPath(e.target.value)}
                  className={FIELD}
                />
              </div>
              <button
                type="submit"
                disabled={busy || !takers.includes(target)}
                className={SEND}
              >
                Load adapter
              </button>
            </form>
          )}
        </section>

        <form
          onSubmit={register}
          className="space-y-2 rounded border border-zinc-200 p-3"
        >
          <p className="font-semibold text-zinc-800">
            Register a server that you started yourself
          </p>
          <p className="text-zinc-600">
            One that listens on 127.0.0.1 of the machine. Manifold did not
            start it, so it has to be told.
          </p>
          <div className="grid grid-cols-3 gap-2">
            <input
              type="number"
              required
              aria-label="Port"
              value={epPort}
              onChange={(e) => setEpPort(Number(e.target.value))}
              className={FIELD}
            />
            <input
              required
              aria-label="Model that it serves"
              placeholder="model that it serves"
              value={epModel}
              readOnly={busy}
              onChange={(e) => setEpModel(e.target.value)}
              className={`col-span-2 ${FIELD}`}
            />
          </div>
          <button type="submit" disabled={busy} className={SEND}>
            Register
          </button>

          {data && data.endpoints.length > 0 && (
            <div className="mt-2 space-y-1 border-t border-zinc-100 pt-2">
              {data.endpoints.map((ep) => (
                <div
                  key={ep.port}
                  className="flex items-center justify-between font-mono text-[11px]"
                >
                  <span>
                    127.0.0.1:{ep.port} → {ep.model_id}
                  </span>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      run(
                        () => api.deleteEndpoint(instanceId, ep.port),
                        `Port ${ep.port} is no longer registered. The server itself was left alone.`,
                      )
                    }
                    className="text-red-600 hover:underline"
                  >
                    Remove
                  </button>
                </div>
              ))}
            </div>
          )}
        </form>
      </div>
    </ModalPortal>
  );
}

function Adapters({
  server,
  busy,
  onUnload,
}: {
  server: ModelServer;
  busy: boolean;
  onUnload: (name: string) => void;
}) {
  if (!server.ready)
    return <p className="mt-1 text-zinc-500">It is not answering yet.</p>;
  return (
    <div className="mt-1 space-y-1">
      {server.loras === null && (
        <p className="text-zinc-500">It does not say which adapters it has.</p>
      )}
      {server.loras?.length === 0 && server.takes_loras !== false && (
        <p className="text-zinc-500">No adapter is loaded.</p>
      )}
      {server.loras?.map((name) => (
        <div
          key={name}
          className="flex items-center justify-between font-mono text-[11px]"
        >
          <span>{name}</span>
          {server.takes_loras !== false && (
            <button
              type="button"
              disabled={busy}
              onClick={() => onUnload(name)}
              className="text-red-600 hover:underline"
            >
              Unload
            </button>
          )}
        </div>
      ))}
      {server.takes_loras === false && (
        <p className="text-zinc-500">
          It takes no adapters while it runs. A vLLM or SGLang server does when
          that is switched on at its start: &quot;Let me add LoRA
          adapters while it runs&quot; under Deploy Any Model, or enable_lora on the Jobs
          page.
        </p>
      )}
    </div>
  );
}
