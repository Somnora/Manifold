"use client";

import { useState } from "react";
import { api, ApiError, type PrincipalRole } from "@/lib/api";
import { readAmount } from "@/lib/amount";
import { formatDate } from "@/lib/format";
import { ONCE, usePolling } from "@/lib/usePolling";
import { ask } from "@/components/Ask";
import { CopyButton } from "@/components/CopyButton";
import { GuideLink } from "@/components/GuideLink";

// What each role means, shown where the choice is made (Phase 80).
const ROLE_HELP: Record<PrincipalRole, string> = {
  viewer: "observes: machines, spend, logs. Launches nothing.",
  operator: "works: launches, jobs, terminals, files.",
  admin: "governs: secrets, policy, credentials. Owner-minted only.",
};

// Named API tokens (Phase 79). Every launch, job, and audit row carries
// the name of the token that caused it, so give each caller its own:
// an agent, a script, a coworker's laptop. The token value appears
// exactly once, in the mint response; the backend keeps only a hash.
// Management is owner-token-only until roles arrive (Phase 80).
export function PrincipalsPanel() {
  const { data, error: loadError, refresh } = usePolling(
    () => api.principals(),
    ONCE,
  );
  const principals = data?.principals ?? [];
  const authEnabled = data?.auth_enabled;
  const [name, setName] = useState("");
  const [role, setRole] = useState<PrincipalRole>("operator");
  const [ceiling, setCeiling] = useState("");
  const [minted, setMinted] = useState<{ name: string; token: string } | null>(
    null,
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function mint() {
    // An amount that is none must not make a token without a limit.
    const cap = ceiling.trim()
      ? readAmount(ceiling, { zero: "0 is no cap. A viewer launches nothing." })
      : undefined;
    if (typeof cap === "string") {
      setError(`No token was made. The cap: ${cap}`);
      return;
    }
    setBusy(true);
    setError("");
    setMinted(null);
    try {
      const r = await api.createPrincipal(name.trim().toLowerCase(), role, cap);
      setMinted({ name: r.name, token: r.token });
      setName("");
      setCeiling("");
      refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function revoke(principalName: string) {
    if (
      !(await ask({
        title: `Revoke '${principalName}'?`,
        text:
          "Every client using its token stops working immediately. Its name " +
          "stays in history.",
        action: "Revoke",
      }))
    )
      return;
    setError("");
    try {
      await api.revokePrincipal(principalName);
      refresh();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }

  return (
    <div className="rounded-lg border border-zinc-200 bg-white p-5">
      <h3 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        API access
      </h3>
      <p className="mt-1 text-xs text-zinc-500">
        Named tokens for other callers: agents, scripts, teammates. Whatever
        a token does is recorded under its name. Managing these needs the
        owner token (the one in .env).{" "}
        <GuideLink guide="team-mode">Using Manifold as a team</GuideLink>
      </p>

      {authEnabled === false && (
        <p className="mt-3 rounded border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-500">
          Nobody needs a token here, because no MANIFOLD_API_TOKEN is set. Tokens
          would change nothing. In the demo that is normal.
        </p>
      )}

      {authEnabled && (
        <div className="mt-3 space-y-1.5">
          <div className="flex gap-2">
            <input
              value={name}
              readOnly={busy}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. claude-mcp, night-job"
              aria-label="Name of the token"
              className="w-56 rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
            />
            <select
              value={role}
              onChange={(e) => setRole(e.target.value as PrincipalRole)}
              aria-label="Role"
              className="rounded border border-zinc-300 bg-white px-2 py-1.5 text-sm"
            >
              <option value="viewer">viewer</option>
              <option value="operator">operator</option>
              <option value="admin">admin</option>
            </select>
            <input
              value={ceiling}
              readOnly={busy}
              onChange={(e) => setCeiling(e.target.value)}
              placeholder="$/hr cap"
              aria-label="Hourly cap in USD"
              title="The most that the machines launched with this token may cost per hour. A launch above it is refused. Empty: no limit."
              className="w-20 rounded border border-zinc-300 px-2 py-1.5 text-sm"
            />
            <button
              onClick={mint}
              disabled={busy || name.trim().length < 2}
              className="rounded border border-zinc-900 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
            >
              {busy ? "Making it..." : "Make a token"}
            </button>
          </div>
          <p className="text-[11px] text-zinc-400">
            {role}: {ROLE_HELP[role]}
          </p>
        </div>
      )}

      {minted && (
        <div className="mt-3 rounded border border-amber-300 bg-amber-50 p-3">
          <p className="text-xs font-medium text-amber-900">
            Token for &apos;{minted.name}&apos;. This is the only time it is
            shown; the backend keeps a hash, not the value.
          </p>
          <div className="mt-2 flex items-center gap-2">
            <code className="break-all rounded bg-white px-2 py-1 font-mono text-xs text-zinc-800">
              {minted.token}
            </code>
            <CopyButton
              text={minted.token}
              className="shrink-0 rounded border border-amber-400 px-2 py-1 text-xs text-amber-900 hover:bg-amber-100"
            />
          </div>
          <p className="mt-2 text-xs text-amber-900">
            Its caller sends it as a bearer token. An agent gets it as{" "}
            <span className="font-mono">MANIFOLD_API_TOKEN</span> in the env
            block of its MCP config.
          </p>
        </div>
      )}

      {principals.length > 0 && (
        <ul className="mt-4 divide-y divide-zinc-100">
          {principals.map((p) => (
            <li key={p.id} className="flex items-center gap-3 py-2 text-sm">
              <span className="font-mono text-zinc-800">{p.name}</span>
              <span
                title={ROLE_HELP[p.role] ?? ""}
                className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${
                  p.role === "admin"
                    ? "bg-amber-100 text-amber-800"
                    : p.role === "viewer"
                      ? "bg-zinc-100 text-zinc-500"
                      : "bg-sky-100 text-sky-800"
                }`}
              >
                {p.role}
              </span>
              {p.max_hourly_spend_usd != null && (
                <span
                  className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] text-zinc-600"
                  title="The most that the machines launched with this token may cost per hour. A launch above it is refused."
                >
                  ≤ ${p.max_hourly_spend_usd.toFixed(2)}/hr
                </span>
              )}
              {p.revoked_at ? (
                <span className="rounded bg-zinc-100 px-1.5 py-0.5 text-[11px] text-zinc-500">
                  revoked {formatDate(p.revoked_at)}
                </span>
              ) : (
                <span className="text-xs text-zinc-400">
                  {p.last_used_at
                    ? `last used ${formatDate(p.last_used_at)}`
                    : "never used"}
                </span>
              )}
              <span className="ml-auto text-[11px] text-zinc-400">
                made by {p.created_by}
              </span>
              {!p.revoked_at && (
                <button
                  onClick={() => revoke(p.name)}
                  className="rounded border border-zinc-200 px-2 py-0.5 text-xs text-zinc-500 hover:bg-red-50 hover:text-red-600"
                >
                  Revoke
                </button>
              )}
            </li>
          ))}
        </ul>
      )}

      {(error || loadError) && (
        <p className="mt-3 text-xs text-red-700">{error || loadError}</p>
      )}
    </div>
  );
}
