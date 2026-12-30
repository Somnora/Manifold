"use client";

import { api, type PolicyRules } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";
import { GuideLink } from "@/components/GuideLink";

// The launch policy as ENFORCED right now (Phase 82). Deliberately
// read-only: the policy changes by editing policy.yaml and restarting,
// so every change is a reviewable commit, not a click. This card only
// answers "what will the orchestrator refuse, and under which file".
export function PolicyCard() {
  const { data: doc, error } = usePolling(() => api.policy(), ONCE);

  if (!doc) {
    return error ? (
      <p className="rounded-lg border border-zinc-200 bg-white p-5 text-xs text-zinc-500">
        The launch policy could not be loaded: {error}
      </p>
    ) : null;
  }

  return (
    <div className="rounded-lg border border-zinc-200 bg-white p-5">
      <h3 className="text-sm font-semibold uppercase tracking-wide text-zinc-500">
        Launch policy
      </h3>
      {!doc.active ? (
        <p className="mt-2 text-xs text-zinc-500">
          No rules. Every launch within the spending guardrails is allowed, and no
          model server may run code that comes with its model. A file named
          policy.yaml next to config.yaml can allow only some GPUs, regions, prices or
          lifetimes, for everybody or for one role, and can permit such code.{" "}
          <GuideLink guide="team-mode" at="the-policy-file-guardrails-you-review-like-code">
            How to write it
          </GuideLink>
        </p>
      ) : (
        <>
          <p className="mt-1 text-xs text-zinc-500">
            These rules stand in <span className="font-mono">{doc.source}</span>. To
            change them, edit the file and restart Manifold.
          </p>
          <div className="mt-3 space-y-3">
            <RulesBlock
              label="every launch"
              rules={{
                ...doc.launch,
                allow_remote_code: doc.launch.allow_remote_code === true,
              }}
            />
            {Object.entries(doc.roles).map(([role, rules]) => (
              <RulesBlock
                key={role}
                label={`role ${role}, besides the rules above`}
                rules={rules}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function RulesBlock({ label, rules }: { label: string; rules: PolicyRules }) {
  const lines: string[] = [];
  if (rules.allowed_instance_types.length)
    lines.push(`types: ${rules.allowed_instance_types.join(", ")}`);
  if (rules.allowed_regions.length)
    lines.push(`regions: ${rules.allowed_regions.join(", ")}`);
  if (rules.max_hourly_rate_usd)
    lines.push(`rate cap: $${rules.max_hourly_rate_usd.toFixed(2)}/hr per machine`);
  if (rules.require_max_lifetime) lines.push("a time limit from the launch is required");
  if (rules.allow_remote_code !== null)
    lines.push(
      `code from a model's repo: ${rules.allow_remote_code ? "permitted" : "refused"}`,
    );
  if (lines.length === 0) return null;
  return (
    <div className="rounded border border-zinc-200 bg-zinc-50 px-3 py-2">
      <p className="text-[11px] font-medium uppercase tracking-wide text-zinc-400">
        {label}
      </p>
      <ul className="mt-1 space-y-0.5">
        {lines.map((l) => (
          <li key={l} className="font-mono text-xs text-zinc-700">
            {l}
          </li>
        ))}
      </ul>
    </div>
  );
}
