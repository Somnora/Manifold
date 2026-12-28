"use client";

import { api, ApiError } from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";

// Which external MCP servers a new session gets. Until Phase 215 Settings
// listed them, and only a request by hand could give one to a session. The
// backend decides who may; nothing is shown where none is configured.
export function McpServersField({
  given,
  onChange,
}: {
  given: string[];
  onChange: (names: string[]) => void;
}) {
  const { data, error } = usePolling(async () => {
    try {
      return await api.harnessMcpServers();
    } catch (err) {
      // Only an admin may read the list, and asking again changes nothing.
      if (err instanceof ApiError && err.status === 403) return { servers: [] };
      throw err;
    }
  }, ONCE);
  const servers = (data?.servers ?? []).filter((s) => s.enabled !== false);
  const problem = error || data?.config_error;

  if (!problem && servers.length === 0) return null;
  return (
    <fieldset className="space-y-1">
      <legend className="font-medium text-zinc-700">
        External MCP servers it may use
      </legend>
      {problem && (
        <p className="text-amber-800">
          The MCP servers could not be read: {problem}
        </p>
      )}
      {servers.map((s) => (
        <label key={s.name} className="flex items-center gap-2">
          <input
            type="checkbox"
            disabled={s.valid === false}
            checked={given.includes(s.name)}
            onChange={(e) =>
              onChange(
                e.target.checked
                  ? [...given, s.name]
                  : given.filter((name) => name !== s.name),
              )
            }
          />
          <span className="font-mono">{s.name}</span>
          <span className={s.valid === false ? "text-red-700" : "text-zinc-500"}>
            {s.valid === false
              ? s.error
              : s.auto_approve?.length
                ? `asks before every tool except ${s.auto_approve.join(", ")}`
                : "asks before every tool"}
            {!!s.tools_tokens &&
              `; its tools take about ${s.tools_tokens.toLocaleString("en-US")} tokens of every request`}
          </span>
        </label>
      ))}
    </fieldset>
  );
}
