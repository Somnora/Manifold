"use client";

import { useCallback, useState } from "react";
import { api, ApiError, type Preferences } from "@/lib/api";
import { WithLinks } from "@/components/WithLinks";
import { cloudName } from "@/lib/format";
import { ONCE, usePolling } from "@/lib/usePolling";

// The account's default cloud (Phase 102): where a launch goes when nobody
// names a provider. Agents over MCP, the bridge, and the launch form on
// first paint all follow it, so this one control moves a whole project
// from one cloud to another without anyone re-learning anything.
//
// It is deliberately the owner's switch and has no MCP tool: an agent
// quietly redirecting where the money goes is not a setting, it is a
// footgun. Agents can still override per launch.
export function DefaultProviderPanel({
  lambdaConfigured,
  gcpConfigured,
  shadeformConfigured,
}: {
  // undefined = the status has not loaded yet. Left undefined rather than
  // defaulted to false: "we have not asked" and "it is not set up" are
  // different answers and only one of them should be printed.
  lambdaConfigured?: boolean;
  gcpConfigured?: boolean;
  shadeformConfigured?: boolean;
}) {
  const { data, error: loadError } = usePolling(() => api.preferences(), ONCE);
  const [changed, setChanged] = useState<Preferences | null>(null);
  const prefs = changed ?? data?.preferences;
  const providers = data?.registered_providers ?? [];
  // Set up is not the same as usable: a login expires.
  const { data: fleet } = usePolling(() => api.fleet(), 15000);
  const silent = (name: string) =>
    fleet?.clouds_not_answering.find((cloud) => cloud.provider === name);
  // The card is there once the choice is loaded, after the browser looked for it.
  const here = useCallback((card: HTMLElement | null) => {
    if (window.location.hash === "#default-cloud") card?.scrollIntoView();
  }, []);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);

  async function choose(name: string) {
    if (!prefs || name === prefs.providers.default_provider) return;
    setError("");
    try {
      const updated = await api.updatePreferences({
        providers: { default_provider: name },
      });
      setChanged(updated);
      setSaved(true);
      setTimeout(() => setSaved(false), 1500);
    } catch (err) {
      // The backend refuses a provider it has not registered. Show its
      // words and leave the stored choice alone.
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  function configured(name: string): boolean | undefined {
    if (name === "lambda") return lambdaConfigured;
    if (name === "gcp") return gcpConfigured;
    if (name === "shadeform") return shadeformConfigured;
    return undefined;
  }

  if (!prefs) {
    return (
      <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm text-zinc-500">
        {loadError ? `The default cloud could not be loaded: ${loadError}` : "Loading..."}
      </section>
    );
  }

  const usual = prefs.providers.default_provider;
  const problem = configured(usual) !== false && silent(usual)?.problem;

  return (
    <section
      id="default-cloud"
      ref={here}
      className="scroll-mt-20 rounded-lg border border-zinc-200 bg-white p-4"
    >
      <div className="flex items-baseline justify-between">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
          Default cloud
        </h2>
        {saved && (
          <span className="font-mono text-[11px] text-teal-400">saved</span>
        )}
      </div>
      <p className="mt-1 text-xs text-zinc-500">
        The cloud for a launch that names none, yours or an agent&apos;s. Jobs that
        are queued already, capacity watches, Autopilot runs and clusters keep the
        cloud they were made for.
      </p>

      <div className="mt-3 space-y-2">
        {providers.map((name) => {
          const ready = configured(name);
          return (
            <label
              key={name}
              className="flex cursor-pointer items-start gap-2.5"
            >
              <input
                type="radio"
                name="default-provider"
                checked={usual === name}
                onChange={() => void choose(name)}
                className="mt-0.5 h-3.5 w-3.5 shrink-0 accent-teal-400"
              />
              <span className="min-w-0">
                <span className="text-sm text-zinc-800">
                  {cloudName(name)}
                </span>{" "}
                {ready === false && (
                  <span className="ml-1.5 text-xs text-amber-700">
                    not set up yet:{" "}
                    {name === "gcp"
                      ? "needs your Google login and a project id, on this page"
                      : "needs its API key, on this page"}
                  </span>
                )}
                {ready !== false && silent(name) ? (
                  <span className="ml-1.5 text-xs text-amber-700">does not answer now</span>
                ) : (
                  ready === true && (
                    <span className="ml-1.5 text-xs text-zinc-400">
                      set up
                    </span>
                  )
                )}
              </span>
            </label>
          );
        })}
      </div>

      {problem && (
        <p className="mt-3 rounded border border-amber-300/40 bg-amber-50 px-2 py-1 text-[11px] text-amber-700">
          Until {cloudName(usual)} answers, a launch that names no cloud is
          refused. If you use another cloud now, choose it here.{" "}
          <WithLinks text={problem} />
        </p>
      )}
      {configured(usual) === false && (
        <p className="mt-3 rounded border border-amber-300/40 bg-amber-50 px-2 py-1 text-[11px] text-amber-700">
          Until this one is set up, a launch that names no cloud is refused
          and told what is missing. A launch that names another cloud works.
        </p>
      )}

      {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
    </section>
  );
}
