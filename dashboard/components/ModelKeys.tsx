"use client";

import { useEffect, useRef, useState } from "react";

import { ask } from "@/components/Ask";
import { Badge } from "@/components/Badge";
import { api, ApiError, type GatewayAliasesConfig, type ModelKey } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";

// The keys of Hugging Face and of the frontier APIs. Which ones there are says
// the backend, from config.yaml: one that we do not know here has no link.
const ABOUT: Record<string, { page: string; use?: string }> = {
  HF_TOKEN: {
    page: "https://huggingface.co/settings/tokens",
    use: "For models whose license you have to accept first, such as Llama and Gemma. A token with the role Read is enough. It is sent to the GPU machine that serves such a model.",
  },
  ANTHROPIC_API_KEY: { page: "https://platform.claude.com/settings/keys" },
  OPENAI_API_KEY: { page: "https://platform.openai.com/api-keys" },
  GEMINI_API_KEY: { page: "https://aistudio.google.com/apikey" },
};

export function ModelKeys({ keys, onChanged }: { keys: ModelKey[]; onChanged: () => void }) {
  const { data: gateway, refresh } = usePolling(() => api.gatewayAliases(), 5000);
  // It is there once the keys are loaded, which is after the browser looked for it.
  const here = useRef<HTMLElement>(null);
  useEffect(() => {
    if (window.location.hash === "#model-keys") here.current?.scrollIntoView();
  }, []);
  return (
    <section id="model-keys" ref={here} className="scroll-mt-20 rounded-lg border border-zinc-200 bg-white p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        Keys for models
      </h2>
      <p className="mt-2 text-xs text-zinc-500">
        With the key of a company below, its model can drive Autopilot and, if you allow
        it, agent sessions and other programs. That company bills you for each request.
        A key is tried before it is saved.
      </p>
      <ul className="mt-3 divide-y divide-zinc-100">
        {keys.map((k) => (
          <KeyRow key={k.name} its={k} onChanged={onChanged}>
            {k.configured &&
              gateway &&
              Object.entries(k.models).map(([name, model]) => (
                <ForOthers
                  key={name}
                  name={name}
                  model={model}
                  gateway={gateway}
                  onChanged={refresh}
                />
              ))}
          </KeyRow>
        ))}
      </ul>
    </section>
  );
}

// A paid API answers Autopilot, which names it itself. Everybody else reaches it
// through an alias that allows it, and this makes one or takes it away.
function ForOthers({
  name,
  model,
  gateway,
  onChanged,
}: {
  name: string;
  model: string;
  gateway: GatewayAliasesConfig;
  onChanged: () => void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const ref = `api:${name}`;
  const through = Object.keys(gateway.aliases).filter((alias) =>
    gateway.aliases[alias].targets.includes(ref),
  );

  async function allow(yes: boolean) {
    const aliases = { ...gateway.aliases };
    if (yes && aliases[name]) {
      setError(
        `There is an alias "${name}" for something else. Add ${ref} to it, or make another one, under Gateway Aliases.`,
      );
      return;
    }
    if (yes) aliases[name] = { targets: [ref], allow_paid: true };
    for (const alias of yes ? [] : through) {
      const targets = aliases[alias].targets.filter((target) => target !== ref);
      if (targets.length) aliases[alias] = { ...aliases[alias], targets };
      else delete aliases[alias];
    }
    setBusy(true);
    setError("");
    try {
      await api.saveGatewayAliases({
        aliases,
        include_local_engines: gateway.include_local_engines,
      });
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-1 text-xs text-zinc-600">
      <label className="flex cursor-pointer items-start gap-1.5">
        <input
          type="checkbox"
          className="mt-0.5"
          checked={through.length > 0}
          disabled={busy}
          onChange={(e) => allow(e.target.checked)}
        />
        <span>
          Agent sessions and other programs may use {model} too, as the model{" "}
          <span className="font-mono">{through.join(", ") || name}</span>. Each step of a
          session sends the whole conversation and is billed; a token limit on the session
          bounds that.
        </span>
      </label>
      {error && <p className="mt-1 break-words text-red-700">{error}</p>}
    </div>
  );
}

function KeyRow({
  its,
  onChanged,
  children,
}: {
  its: ModelKey;
  onChanged: () => void;
  children?: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const about = ABOUT[its.name];

  async function run(what: () => Promise<string>) {
    setBusy(true);
    setNotice("");
    setError("");
    try {
      setNotice(await what());
      setKey("");
      setOpen(false);
      onChanged();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  function save(e: React.FormEvent) {
    e.preventDefault();
    run(async () => {
      const said = await api.setModelKey(its.name, key.trim());
      return `Saved${said.works ? ", and it works" : ""}. ${said.note}`.trim();
    });
  }

  async function remove() {
    const yes = await ask({
      title: `Remove the ${its.title} key?`,
      text:
        its.name === "HF_TOKEN"
          ? "Models with a license can then not be downloaded with it. The token itself stays valid until you delete it at Hugging Face."
          : `Its models can then not be chosen, and whatever uses one of them now stops. The key itself stays valid until you delete it at ${its.title}.`,
      action: "Remove it",
    });
    if (yes)
      run(async () => {
        await api.removeModelKey(its.name);
        return "Removed.";
      });
  }

  const small = "rounded border px-2 py-0.5 text-[11px] font-medium disabled:opacity-50";
  return (
    <li className="py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm font-medium text-zinc-800">{its.title}</span>
        <span className="flex items-center gap-2">
          <Badge
            label={its.configured ? "saved" : "not set"}
            tone={its.configured ? "green" : "zinc"}
          />
          <button
            type="button"
            onClick={() => setOpen(!open)}
            aria-expanded={open}
            className={`${small} border-zinc-300 text-zinc-700 hover:bg-zinc-50`}
          >
            {open ? "Close" : its.configured ? "Replace" : "Add key"}
          </button>
          {its.configured && (
            <button
              type="button"
              onClick={remove}
              disabled={busy}
              className={`${small} border-red-200 text-red-700 hover:bg-red-50`}
            >
              Remove
            </button>
          )}
        </span>
      </div>
      {about?.use && <p className="mt-1 text-xs text-zinc-500">{about.use}</p>}
      {children}
      {open && (
        <form onSubmit={save} className="mt-2">
          <div className="flex gap-2">
            <input
              type="password"
              aria-label={`${its.title} key`}
              className="min-w-0 flex-1 rounded border border-zinc-300 bg-white px-2.5 py-1.5 font-mono text-sm"
              placeholder={its.name}
              value={key}
              onChange={(e) => setKey(e.target.value)}
              autoComplete="off"
            />
            <button
              type="submit"
              disabled={busy || key.trim().length < 8}
              className="shrink-0 rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
            >
              {busy ? "Trying it..." : "Try and save"}
            </button>
          </div>
          {about && (
            <a
              href={about.page}
              target="_blank"
              rel="noreferrer"
              className="mt-1 inline-block text-xs text-teal-700 hover:underline"
            >
              Get one from {its.title}
            </a>
          )}
        </form>
      )}
      {notice && <p className="mt-1.5 text-xs text-emerald-700">{notice}</p>}
      {error && <p className="mt-1.5 break-words text-xs text-red-700">{error}</p>}
    </li>
  );
}
