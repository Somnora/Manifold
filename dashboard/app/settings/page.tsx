"use client";

import { Suspense, useState, useSyncExternalStore } from "react";
import { useSearchParams } from "next/navigation";
import { api, ApiError, type AutowakeAlias } from "@/lib/api";
import { SETTINGS_TABS, type SettingsTab } from "@/lib/settingsTabs";
import { cloudName } from "@/lib/format";
import { usePolling } from "@/lib/usePolling";
import { ask } from "@/components/Ask";
import { Badge } from "@/components/Badge";
import { CloudKeyForm, GoogleForm } from "@/components/CloudLogin";
import { ConnectAgentPanel } from "@/components/ConnectAgentPanel";
import {
  readDemoCursorEnabled,
  setDemoCursorEnabled,
} from "@/components/DemoCursor";
import { DefaultProviderPanel } from "@/components/DefaultProviderPanel";
import { DemoButton } from "@/components/DemoButton";
import { LocalFoldersCard } from "@/components/LocalFolders";
import { ModelKeys } from "@/components/ModelKeys";
import { PolicyCard } from "@/components/PolicyCard";
import { GuideLink } from "@/components/GuideLink";
import { requestName, servesRequests } from "@/lib/approvalCard";
import { PageTitle } from "@/components/PageTitle";
import { PolicySettings } from "@/components/PolicySettings";
import { PrincipalsPanel } from "@/components/PrincipalsPanel";
import { ResearchKeysPanel } from "@/components/ResearchKeysPanel";

// First-run setup. Secrets are pasted here once, validated against Lambda,
// and written to .env on the machine running the backend. They are never
// displayed again, never logged, and never leave that machine.
export default function SettingsPage() {
  // Which part is open stands in the address, which only the browser knows.
  return (
    <Suspense>
      <SettingsTabs />
    </Suspense>
  );
}

function SettingsTabs() {
  const { data: status, error, refresh } = usePolling(
    () => api.settingsStatus(),
    5000,
  );
  const asked = useSearchParams().get("tab");
  const tab: SettingsTab =
    SETTINGS_TABS.find((t) => t.id === asked)?.id ?? "cloud";
  const [changes, setChanges] = useState(0);
  const saved = () => {
    refresh();
    setChanges((n) => n + 1);
  };
  const show = (t: SettingsTab) => tab === "all" || tab === t;
  const anyCloud = Boolean(
    status?.lambda_configured || status?.gcp_configured || status?.shadeform_configured,
  );

  return (
    /* The full centered container, in two columns at lg. This page lived in
       a 672px column with no mx-auto - left-hugging inside the 1104px
       layout, with the dead space growing as the window did. items-start,
       not the default stretch: unequal cards must not inherit each other's
       height (a grid stretches its columns to one height). */
    <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
      <div className="lg:col-span-2">
        <PageTitle name="Settings">
          Your clouds and keys, the limits on what a machine may cost, and what
          Manifold asks you before it does it.
        </PageTitle>
      </div>
      {error && (
        <p className="rounded border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800 lg:col-span-2">
          {error}
        </p>
      )}

      <nav
        aria-label="Settings"
        className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:col-span-2 lg:grid-cols-6"
      >
        {SETTINGS_TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            aria-current={tab === t.id ? "page" : undefined}
            // The address alone changes: nothing is loaded for it, and a
            // reload or a bookmark comes back to the same part.
            onClick={() => window.history.replaceState(null, "", `?tab=${t.id}`)}
            className={`flex flex-col items-start rounded-lg border px-3 py-2 text-left transition-colors ${
              tab === t.id
                ? "border-teal-400 bg-teal-50"
                : "border-zinc-200 bg-white hover:border-zinc-400"
            }`}
          >
            <span className="block text-sm font-medium text-zinc-900">{t.label}</span>
            <span className="mt-0.5 block text-[11px] leading-snug text-zinc-500">
              {t.holds}
            </span>
          </button>
        ))}
      </nav>

      {show("cloud") && status && (
        <section className="rounded-lg border border-zinc-200 bg-white p-4 lg:col-span-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
            Status
          </h2>
          <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 text-sm md:grid-cols-4">
            <StatusItem
              label="Mode"
              ok={!status.mock}
              okLabel="real machines"
              badLabel="demo, nothing is rented"
              badTone="amber"
            />
            <StatusItem
              label="Lambda API key"
              ok={status.lambda_configured}
              okLabel="configured"
              // One cloud is enough. Red is for having none.
              badLabel={anyCloud ? "not set" : "missing"}
              badTone={anyCloud ? "zinc" : "red"}
            />
            <StatusItem
              label="Google Cloud"
              ok={status.gcp_configured}
              okLabel="configured"
              badLabel="not set"
              badTone="zinc"
            />
            <StatusItem
              label="Shadeform"
              ok={Boolean(status.shadeform_configured)}
              okLabel="configured"
              badLabel="not set"
              badTone="zinc"
            />
            <StatusItem
              label="S3 storage keys"
              ok={status.s3_configured}
              okLabel="configured"
              badLabel="not set"
              badTone="zinc"
            />
            <StatusItem
              label="Tailscale"
              ok={status.tailscale_available}
              okLabel="available"
              badLabel="not set"
              badTone="zinc"
            />
            {/* Presence only, like every credential here: protected or
                open, never the token itself. */}
            <StatusItem
              label="Who may use it"
              ok={status.auth_required}
              okLabel="whoever has the token"
              badLabel="anybody on this computer"
              badTone="zinc"
            />
          </dl>
          {status.mock && (
            <p className="mt-3 text-xs text-amber-700">
              {status.demo
                ? "This is the demo, and what you save here is deleted with it. Put your keys into your own Manifold."
                : "Nothing is rented in this mode, and what is offered is made up. Keys that you save here are checked and kept for later: start the backend without MANIFOLD_MOCK=1 to use them."}
            </p>
          )}
          <p className="mt-2 text-xs text-zinc-400">
            Secrets are written to {status.env_path} and never shown again.
          </p>
          <VersionLine />
          {status.demo_command && !status.mock && (
            <div className="mt-3 border-t border-zinc-100 pt-3">
              <p className="mb-2 text-xs text-zinc-500">
                The demo shows Manifold with invented machines and a month of
                example history. It costs nothing and changes nothing here.
              </p>
              <DemoButton url={status.demo_url} onChanged={refresh} />
            </div>
          )}
        </section>
      )}

      {/* Two PACKED column stacks, not grid auto-placement: placement
          pairs cards by row, so a short card beside a tall one left a hole
          beneath it. Each stack flows tightly; reading order is the left
          column then the right, which suits settings. */}
      <div className="space-y-6">
        {show("cloud") && (
          <CloudCard title="Lambda API key">
            <CloudKeyForm cloud="lambda" onSaved={saved} />
          </CloudCard>
        )}
        {show("cloud") && (
          <CloudCard title="Google Cloud Configuration">
            <GoogleForm onSaved={saved} />
          </CloudCard>
        )}
        {show("cloud") && (
          <CloudCard title="Shadeform API key">
            <CloudKeyForm cloud="shadeform" onSaved={saved} />
          </CloudCard>
        )}
        {show("cloud") && <S3KeysForm onSaved={refresh} />}
        {show("models") && status && (
          <ModelKeys keys={status.model_keys} onChanged={refresh} />
        )}
        {show("models") && <ResearchKeysPanel />}
        {show("agents") && <ConnectAgentPanel status={status} />}
        {show("agents") && <LocalFoldersCard />}
        {show("limits") && <PolicySettings part="limits" />}
        {show("notifications") && <PolicySettings part="notifications" />}
        {show("cloud") && (
          <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm text-zinc-600">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
              Credits and billing
            </h2>
            <p className="mt-2 text-xs">
              Lambda does not expose credits or invoices through its API, so
              Manifold cannot show your remaining balance here. The Activity
              page tracks what Manifold itself spends; for the account-level
              view (credit balance, invoices, payment methods) use{" "}
              <a
                href="https://cloud.lambda.com/settings/billing"
                target="_blank"
                rel="noreferrer"
                className="text-teal-700 hover:underline"
              >
                Lambda&apos;s billing page
              </a>
              .
            </p>
          </section>
        )}
      </div>

      <div className="space-y-6">
        {/* Beside the clouds' own forms: which one a launch defaults to only
            makes sense there. Read again after a cloud was set up, which can
            change it. */}
        {show("cloud") && (
          <DefaultProviderPanel
            key={changes}
            // Mock clouds need no keys, so there is nothing to say then.
            lambdaConfigured={status?.mock ? undefined : status?.lambda_configured}
            gcpConfigured={status?.mock ? undefined : status?.gcp_configured}
            shadeformConfigured={status?.mock ? undefined : status?.shadeform_configured}
          />
        )}
        {show("models") && <GatewayAliasesCard />}
        {show("agents") && <ExternalMcpServersCard />}
        {show("limits") && <PrincipalsPanel />}
        {show("limits") && <PolicyCard />}
        {show("notifications") && <InterfacePreferencesCard />}
        {show("cloud") && (
          <section className="rounded-lg border border-zinc-200 bg-white p-4 text-sm text-zinc-600">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
              Where the Lambda keys come from
            </h2>
            <ol className="mt-2 list-decimal space-y-1 pl-5 text-xs">
              <li>
                Create a Lambda account at cloud.lambda.com, then generate an API
                key under <span className="font-mono">API keys</span>.
              </li>
              <li>
                Generate storage keys under{" "}
                <span className="font-mono">S3 Adapter Keys</span>, for the
                region of your filesystem. Only the files on the Storage page
                need them, and Lambda offers that in some regions only.
              </li>
              <li>
                The launch form adds this computer&rsquo;s SSH key to your
                account when none of its keys fits. Persistent filesystems can
                be created right on the Storage page here.
              </li>
            </ol>
          </section>
        )}
      </div>
    </div>
  );
}

function subscribeDemoPref(cb: () => void) {
  if (typeof window === "undefined") return () => {};
  window.addEventListener("manifold-demo-cursor-pref", cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener("manifold-demo-cursor-pref", cb);
    window.removeEventListener("storage", cb);
  };
}

function InterfacePreferencesCard() {
  const showDemoCursor = useSyncExternalStore(
    subscribeDemoPref,
    readDemoCursorEnabled,
    () => false,
  );
  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        Interface & Shortcuts
      </h2>
      <div className="mt-3 space-y-3 text-xs text-zinc-600">
        <label className="flex cursor-pointer items-center justify-between gap-3">
          <div>
            <p className="font-medium text-zinc-800">
              Show demo recording cursor in header
            </p>
            <p className="text-[11px] text-zinc-500">
              Adds the pointer highlight &amp; tour overlay toggle to the top
              bar for screen recordings.
            </p>
          </div>
          <input
            type="checkbox"
            checked={showDemoCursor}
            onChange={(e) => setDemoCursorEnabled(e.target.checked)}
            className="h-4 w-4 rounded border-zinc-300"
          />
        </label>
        <div className="flex items-center justify-between border-t border-zinc-100 pt-2.5 text-[11px] text-zinc-500">
          <span>Quick command palette (jump to any page or action)</span>
          <kbd className="rounded border border-zinc-200 bg-zinc-100 px-1.5 py-0.5 font-mono text-[10px] text-zinc-700">
            ⌘K / Ctrl+K
          </kbd>
        </div>
      </div>
    </section>
  );
}

function StatusItem({
  label,
  ok,
  okLabel,
  badLabel,
  badTone = "red",
}: {
  label: string;
  ok: boolean;
  okLabel: string;
  badLabel: string;
  badTone?: "red" | "amber" | "zinc";
}) {
  return (
    <div>
      <dt className="text-xs text-zinc-400">{label}</dt>
      <dd className="mt-0.5">
        <Badge label={ok ? okLabel : badLabel} tone={ok ? "green" : badTone} />
      </dd>
    </div>
  );
}

// Which version this is, and whether there is a newer one. "Not known" is
// said as such: it is not the same as "up to date".
function VersionLine() {
  const { data } = usePolling(() => api.updates(), 60_000);
  if (!data) return null;
  return (
    <p className="mt-2 text-xs text-zinc-400">
      Manifold {data.current}.{" "}
      {data.newer ? (
        <a
          href={data.page}
          target="_blank"
          rel="noreferrer"
          className="text-teal-700 hover:underline"
        >
          Version {data.latest} is available
        </a>
      ) : data.newer === false ? (
        "This is the newest version."
      ) : data.asks ? (
        "Whether there is a newer version is not known yet."
      ) : (
        "It does not ask for newer versions."
      )}
    </p>
  );
}

// One cloud's login. The form itself is the same as in the first-run guide.
function CloudCard({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-4">
      <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-zinc-500">
        {title}
      </h2>
      {children}
    </section>
  );
}

// What the machine behind such a name does.
const WAKE_WORDS: Record<string, string> = {
  sleeping: "no machine",
  waking: "starting its machine",
  awake: "running",
};

function GatewayAliasesCard() {
  const {
    data: cfg,
    error: cfgErr,
    refresh: refreshAliases,
  } = usePolling(() => api.gatewayAliases(), 5000);
  const {
    data: awake,
    error: awakeErr,
    refresh: refreshAwake,
  } = usePolling(() => api.autowakeAliases(), 5000);

  const [aliasName, setAliasName] = useState("");
  const [targetsRaw, setTargetsRaw] = useState("");
  const [allowPaid, setAllowPaid] = useState(false);
  const { data: brains } = usePolling(() => api.brains(), 10000);
  const targets = targetsRaw.split(",").map((s) => s.trim()).filter(Boolean);
  // What can be asked right now, so that nobody has to type it.
  const offered = [...new Set((brains ?? []).filter(servesRequests).map(requestName))]
    .filter((model) => !targets.includes(model));
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  async function addAlias(e: React.FormEvent) {
    e.preventDefault();
    if (!cfg) return;
    const name = aliasName.trim();
    if (!name || targets.length === 0) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await api.changeGatewayAliases({
        aliases: { [name]: { targets, allow_paid: allowPaid && targets.some((t) => t.startsWith("api:")) } },
      });
      setAliasName("");
      setTargetsRaw("");
      setAllowPaid(false);
      setNotice(`Saved the name "${name}".`);
      refreshAliases();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function removeAlias(name: string) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await api.changeGatewayAliases({ aliases: { [name]: null } });
      setNotice(`Removed the name "${name}".`);
      refreshAliases();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function toggleLocalEngines(nextVal: boolean) {
    setBusy(true);
    setError("");
    try {
      await api.changeGatewayAliases({ include_local_engines: nextVal });
      refreshAliases();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  /** Saving an alias again is what lets it wake after it gave up. */
  async function wakeAgain(a: AutowakeAlias) {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await api.createAutowakeAlias({
        name: a.name,
        model_id: a.model_id,
        provider: a.provider,
        instance_type: a.instance_type,
        region: a.region,
        filesystem: a.filesystem,
        max_active_seconds: a.max_active_seconds,
        idle_timeout_seconds: a.idle_timeout_seconds,
        max_lifetime_seconds: a.max_lifetime_seconds,
        require_approval: a.require_approval,
        options: a.options,
      });
      setNotice(`The next request for "${a.name}" wakes it.`);
      refreshAwake();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function removeAutowake(name: string) {
    const yes = await ask({
      title: `Delete the name "${name}"?`,
      text: "Its machine, region and time limits are forgotten with it. A program that asks for this name is told that there is no such model.",
      action: "Delete it",
    });
    if (!yes) return;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      await api.deleteAutowakeAlias(name);
      setNotice(`Deleted the name "${name}".`);
      refreshAwake();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const aliasEntries = Object.entries(cfg?.aliases ?? {});
  const invalidEntries = Object.entries(cfg?.invalid ?? {});

  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        Names for models
      </h2>
      <p className="mt-1 text-xs text-zinc-500">
        Give a model a name of your own, such as{" "}
        <span className="font-mono">coder</span>, and use that name in your editor or
        agent. When you change the model later, you change it here and not in every
        program.{" "}
        <GuideLink guide="openai-proxy" at="aliases">More about names</GuideLink>
      </p>

      {(cfgErr || awakeErr) && (
        <p className="mt-2 rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-xs text-amber-800">
          {cfgErr || awakeErr}
        </p>
      )}

      {cfg === null ? (
        <p className="mt-3 text-xs text-zinc-400">Loading the names...</p>
      ) : (
        <div className="mt-3 space-y-2">
          {aliasEntries.length === 0 ? (
            <p className="text-xs text-zinc-400">No names yet.</p>
          ) : (
            aliasEntries.map(([name, entry]) => (
              <div
                key={name}
                className="flex flex-wrap items-center justify-between gap-2 rounded border border-zinc-200 bg-zinc-50 px-2.5 py-2 text-xs"
              >
                <div className="min-w-0">
                  <span className="font-mono font-medium text-zinc-900">{name}</span>
                  <span className="mx-1.5 text-zinc-400">→</span>
                  <span className="font-mono text-zinc-600">
                    {entry.targets.join(", ")}
                  </span>
                  {entry.allow_paid && (
                    <span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                      paid allowed
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void removeAlias(name)}
                  className="text-xs text-red-600 hover:underline disabled:opacity-50"
                >
                  Remove
                </button>
              </div>
            ))
          )}

          {invalidEntries.map(([name, reason]) => (
            <p key={name} className="text-xs text-amber-700">
              The name <span className="font-mono">{name}</span> does not work: {reason}{" "}
              <button
                type="button"
                disabled={busy}
                aria-label={`Remove ${name}`}
                onClick={() => void removeAlias(name)}
                className="text-red-600 hover:underline disabled:opacity-50"
              >
                Remove
              </button>
            </p>
          ))}
        </div>
      )}

      <form onSubmit={addAlias} className="mt-3 space-y-2 border-t border-zinc-100 pt-3">
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          <label className="block text-xs font-medium text-zinc-600">
            Name
            <input
              type="text"
              value={aliasName}
              readOnly={busy}
              onChange={(e) => setAliasName(e.target.value)}
              placeholder="coder"
              className="mt-1 block w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono text-xs font-normal"
            />
          </label>
          <label className="block text-xs font-medium text-zinc-600 sm:col-span-2">
            Models it stands for
            <input
              type="text"
              value={targetsRaw}
              readOnly={busy}
              onChange={(e) => setTargetsRaw(e.target.value)}
              placeholder="Qwen/Qwen3-8B"
              className="mt-1 block w-full rounded border border-zinc-300 px-2.5 py-1.5 font-mono text-xs font-normal"
            />
          </label>
        </div>
        {offered.length > 0 && (
          <p className="flex flex-wrap items-center gap-1.5 text-xs text-zinc-500">
            Running now:
            {offered.map((model) => (
              <button
                key={model}
                type="button"
                onClick={() => setTargetsRaw([...targets, model].join(", "))}
                className="rounded border border-zinc-200 bg-white px-1.5 py-0.5 font-mono text-[11px] text-zinc-700 hover:border-zinc-400"
              >
                + {model}
              </button>
            ))}
          </p>
        )}
        <p className="text-[11px] text-zinc-400">
          Several models, with commas between them, are tried in this order: the next one
          answers when the one before it cannot.
        </p>
        {cfg?.aliases[aliasName.trim()] && (
          <p className="text-xs text-amber-700">
            This name stands for {cfg.aliases[aliasName.trim()].targets.join(", ")} now.
            Saving replaces that.
          </p>
        )}
        {targets.some((t) => t.startsWith("api:")) && (
          <label className="flex cursor-pointer items-center gap-1.5 text-xs text-zinc-600">
            <input
              type="checkbox"
              checked={allowPaid}
              onChange={(e) => setAllowPaid(e.target.checked)}
            />
            This name may send requests to a company that bills you for each one
          </label>
        )}
        <button
          type="submit"
          disabled={busy || !aliasName.trim() || targets.length === 0}
          className="rounded bg-zinc-900 px-3 py-1 text-xs font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          Save name
        </button>
      </form>

      {cfg && (
        <label className="mt-4 flex cursor-pointer items-start gap-2 border-t border-zinc-200 pt-3 text-xs text-zinc-600">
          <input
            type="checkbox"
            className="mt-0.5"
            checked={cfg.include_local_engines}
            disabled={busy}
            onChange={(e) => void toggleLocalEngines(e.target.checked)}
          />
          <span>
            Show models on this computer to other programs
            <span className="block text-[11px] text-zinc-400">
              They are then in the list that Manifold gives a program. By their full name,
              such as local:ollama/qwen3:8b, they can be used either way.
            </span>
          </span>
        </label>
      )}

      {awake && (
        <div className="mt-4 border-t border-zinc-200 pt-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-zinc-500">
              Names that start a GPU machine
            </h3>
            <Badge
              label={awake.enabled ? "on" : "off in config.yaml"}
              tone={awake.enabled ? "green" : "zinc"}
            />
          </div>
          {awake.aliases.length === 0 ? (
            <p className="mt-1.5 text-xs text-zinc-400">
              None. The first request for such a name starts the machine that its model
              runs on, and it ends when nobody uses it.{" "}
              <GuideLink guide="openai-proxy" at="autowake-a-model-that-starts-its-own-gpu">
                How to set one up
              </GuideLink>
            </p>
          ) : (
            <div className="mt-2 space-y-1.5">
              {awake.aliases.map((a) => (
                <div
                  key={a.name}
                  className="flex flex-wrap items-center justify-between gap-2 rounded border border-zinc-200 bg-zinc-50 px-2.5 py-2 text-xs"
                >
                  <div className="min-w-0">
                    <span className="font-mono font-medium text-zinc-900">
                      {a.name}
                    </span>
                    <span className="mx-1.5 text-zinc-400">→</span>
                    <span className="font-mono text-zinc-600">{a.model_id}</span>
                    <span className="ml-2 text-zinc-400">
                      ({[cloudName(a.provider), a.instance_type, a.region].filter(Boolean).join(", ")})
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <Badge
                      label={WAKE_WORDS[a.state] ?? a.state}
                      tone={
                        a.state === "awake"
                          ? "green"
                          : a.state === "waking"
                            ? "amber"
                            : "zinc"
                      }
                    />
                    {a.gave_up && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void wakeAgain(a)}
                        className="rounded border border-zinc-300 px-2 py-0.5 text-xs font-medium text-zinc-700 hover:bg-zinc-100 disabled:opacity-50"
                      >
                        Let it wake again
                      </button>
                    )}
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void removeAutowake(a.name)}
                      className="text-xs text-red-600 hover:underline disabled:opacity-50"
                    >
                      Delete
                    </button>
                  </div>
                  {a.last_refusal && a.state === "sleeping" && (
                    <p className="w-full break-words text-xs text-amber-700">
                      Not woken: {a.last_refusal.reason}
                    </p>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {notice && <p className="mt-2 text-xs text-emerald-700">{notice}</p>}
      {error && <p className="mt-2 text-xs text-red-700">{error}</p>}
    </section>
  );
}

const MCP_EXAMPLE = `{"mcpServers": {
  "files": {"command": "/path/to/server", "args": ["--stdio"]}
}}`;

function ExternalMcpServersCard() {
  const { data, error, refresh } = usePolling(
    () => api.harnessMcpServers(false),
    15000,
  );
  const [probing, setProbing] = useState(false);
  const [probeErr, setProbeErr] = useState("");

  const view = data;

  // The connections stay open, so the list that is read next shows them. It
  // used to show the answer of this request for good.
  async function probeAll() {
    setProbing(true);
    setProbeErr("");
    try {
      await api.harnessMcpServers(true);
      refresh();
    } catch (err) {
      setProbeErr(err instanceof ApiError ? err.message : String(err));
    } finally {
      setProbing(false);
    }
  }

  return (
    <section className="rounded-lg border border-zinc-200 bg-white p-4">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
          External MCP Servers
        </h2>
        <button
          type="button"
          onClick={() => void probeAll()}
          disabled={probing}
          className="rounded border border-zinc-300 px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
        >
          {probing ? "Connecting..." : "Connect & refresh"}
        </button>
      </div>
      <p className="mt-1 text-xs text-zinc-500">
        Configured in{" "}
        <span className="font-mono">
          {view?.config_path || "mcp_servers.json"}
        </span>
        , which is read again at every use. A Workbench session gets the ones
        that you tick for it. Values of keys are never shown.
      </p>

      {(error || probeErr) && (
        <p className="mt-2 rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-xs text-amber-800">
          {probeErr || error}
        </p>
      )}
      {view?.config_error && (
        <p className="mt-2 rounded border border-red-200 bg-red-50 px-2.5 py-1.5 text-xs text-red-700">
          The file could not be read: {view.config_error}
        </p>
      )}

      {view === null ? (
        <p className="mt-3 text-xs text-zinc-400">Checking MCP servers...</p>
      ) : view.servers.length === 0 ? (
        <div className="mt-3 space-y-1.5 text-xs text-zinc-500">
          <p>
            No external MCP servers configured. To add one, write it into that
            file, for example:
          </p>
          <pre className="overflow-x-auto rounded border border-zinc-200 bg-zinc-50 p-2.5 font-mono text-[11px] text-zinc-700">
            {MCP_EXAMPLE}
          </pre>
          <p>
            <GuideLink guide="agent-harness" at="external-mcp-servers">
              More about external MCP servers
            </GuideLink>
          </p>
        </div>
      ) : (
        <div className="mt-3 space-y-2">
          {view.servers.map((srv) => (
            <div
              key={srv.name}
              className="rounded border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono font-medium text-zinc-900">
                    {srv.name}
                  </span>
                  <span className="rounded bg-zinc-200/70 px-1.5 py-0.5 font-mono text-[10px] text-zinc-600">
                    {srv.transport}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  {srv.tools != null && (
                    <span className="font-mono text-[11px] text-zinc-500">
                      tools: {srv.tools.length}
                      {!!srv.tools_tokens &&
                        `, about ${srv.tools_tokens.toLocaleString("en-US")} tokens in every request`}
                    </span>
                  )}
                  <Badge
                    label={
                      srv.enabled === false
                        ? "disabled"
                        : srv.connected === true
                          ? "connected"
                          : srv.connected === false
                            ? "not connected"
                            : "unknown"
                    }
                    tone={
                      srv.connected === true
                        ? "green"
                        : srv.connected === false
                          ? "zinc"
                          : "amber"
                    }
                  />
                </div>
              </div>
              {!!srv.tools?.length && (
                <p className="mt-1 break-words font-mono text-[11px] text-zinc-500">
                  {srv.tools.map((t) => t.name).join(", ")}
                </p>
              )}
              {(srv.connect_error || srv.error) && (
                <p className="mt-1 text-[11px] text-red-700">
                  {srv.connect_error || srv.error}
                </p>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function S3KeysForm({ onSaved }: { onSaved: () => void }) {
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
    <section className="rounded-lg border border-zinc-200 bg-white p-4">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        S3 storage keys
      </h2>
      <p className="mt-2 text-xs text-zinc-500">
        Only for the files on the Storage page: to list, upload and download
        them while no machine runs. Launches, jobs and saved files work without them. On
        Lambda&rsquo;s website they are called S3 Adapter Keys, and each belongs
        to one region.
      </p>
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
    </section>
  );
}
