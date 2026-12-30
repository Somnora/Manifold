"use client";

import { useEffect, useRef, useState } from "react";

import { ask } from "@/components/Ask";
import { Badge } from "@/components/Badge";
import { api, ApiError, type OwnServer } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";

// Servers with an OpenAI-compatible API that somebody runs themselves, on a VM or
// another computer (Phase 567). Manifold asks them; it never starts or stops one.
export function OwnServers() {
  const { data: servers, error, refresh } = usePolling(() => api.ownServers(), 15000);
  const here = useRef<HTMLElement>(null);
  useEffect(() => {
    if (window.location.hash === "#model-servers") here.current?.scrollIntoView();
  }, []);
  return (
    <section
      id="model-servers"
      ref={here}
      className="scroll-mt-20 rounded-lg border border-zinc-200 bg-white p-4"
    >
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        Your own model servers
      </h2>
      <p className="mt-2 text-xs text-zinc-500">
        A model that already runs on a virtual machine or another computer of yours, with
        vLLM, SGLang, llama-server, Ollama or anything else that has an OpenAI-compatible
        API. Agent sessions, Autopilot and other programs can then use it. Manifold only
        asks the server for answers: it does not start it, end it or know what it costs.
        Ollama and LM Studio on this computer are found without this.
      </p>
      {servers && servers.length > 0 && (
        <ul className="mt-3 divide-y divide-zinc-100">
          {servers.map((s) => (
            <ServerRow key={s.name} its={s} onChanged={refresh} />
          ))}
        </ul>
      )}
      {error && !servers && (
        <p className="mt-2 text-xs text-red-700">
          Your servers could not be loaded: {error}
        </p>
      )}
      <AddServer onAdded={refresh} />
    </section>
  );
}

function ServerRow({ its, onChanged }: { its: OwnServer; onChanged: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function remove() {
    const yes = await ask({
      title: `Remove ${its.name}?`,
      text: "Sessions and names for models that use it then get no answer. The server itself goes on running.",
      action: "Remove it",
    });
    if (!yes) return;
    setBusy(true);
    setError("");
    try {
      await api.removeOwnServer(its.name);
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <li className="py-2.5 text-xs text-zinc-600">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="min-w-0 max-w-full">
          <span className="text-sm font-medium text-zinc-800">{its.name}</span>{" "}
          <span className="font-mono">{its.address}</span>
          {its.has_key && ", with a key"}
        </span>
        <span className="flex items-center gap-2">
          <Badge
            label={its.models ? "answers" : "no answer"}
            tone={its.models ? "green" : "amber"}
          />
          <button
            type="button"
            onClick={remove}
            disabled={busy}
            className="rounded border border-red-200 px-2 py-0.5 text-[11px] font-medium text-red-700 hover:bg-red-50 disabled:opacity-50"
          >
            Remove
          </button>
        </span>
      </div>
      <p className="mt-1">
        {its.models === null
          ? "It does not answer now. Manifold asks again every half minute."
          : its.models.length === 0
            ? "It answers, but has no model."
            : `Models: ${its.models.join(", ")}`}
      </p>
      {its.warning && <p className="mt-1 text-amber-800">{its.warning}</p>}
      {error && <p className="mt-1 text-red-700">{error}</p>}
    </li>
  );
}

function AddServer({ onAdded }: { onAdded: () => void }) {
  const [name, setName] = useState("");
  const [address, setAddress] = useState("");
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  async function add(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setNotice("");
    setError("");
    try {
      const said = await api.addOwnServer({
        name: name.trim(),
        address: address.trim(),
        key: key.trim(),
      });
      setNotice(
        said.models.length
          ? `Added. It serves ${said.models.join(", ")}.`
          : "Added. It answers, but has no model yet.",
      );
      setName("");
      setAddress("");
      setKey("");
      onAdded();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const field =
    "mt-1 w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-900";
  return (
    <form onSubmit={add} className="mt-3">
      <div className="grid grid-cols-1 gap-2 text-xs text-zinc-600 sm:grid-cols-3">
        <label>
          Address
          <input
            className={`${field} font-mono`}
            placeholder="http://192.168.1.20:8000"
            value={address}
            onChange={(e) => setAddress(e.target.value)}
            readOnly={busy}
            autoComplete="off"
            spellCheck={false}
          />
        </label>
        <label>
          Name
          <input
            className={field}
            placeholder="my-server"
            value={name}
            onChange={(e) => setName(e.target.value)}
            readOnly={busy}
            maxLength={32}
            autoComplete="off"
            spellCheck={false}
          />
        </label>
        <label>
          Key, if it wants one
          <input
            type="password"
            className={`${field} font-mono`}
            value={key}
            onChange={(e) => setKey(e.target.value)}
            readOnly={busy}
            autoComplete="off"
          />
        </label>
      </div>
      <button
        type="submit"
        disabled={busy || !name.trim() || !address.trim()}
        className="mt-2 rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
      >
        {busy ? "Asking it..." : "Try and add"}
      </button>
      {notice && <p className="mt-1.5 text-xs text-emerald-700">{notice}</p>}
      {error && <p className="mt-1.5 text-xs text-red-700">{error}</p>}
    </form>
  );
}
