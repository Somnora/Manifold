import { api } from "@/lib/api";
import { harnessModelChoices, requestName } from "@/lib/approvalCard";
import { usePolling } from "@/lib/usePolling";

// What an agent session can run on right now: the models that are served, then
// the aliases that have something to answer with. An alias is the only way to a
// paid API.
export type SessionModel = { name: string; label: string; alias: boolean };

// `models` null: not known, which is not "none".
export function useSessionModels(): { models: SessionModel[] | null; error: string | null } {
  const { data: brains, error } = usePolling(() => api.brains(), 8000);
  const { data: gateway } = usePolling(() => api.gatewayAliases(), 8000);
  if (!brains) return { models: null, error };
  const served = harnessModelChoices(brains).map((b) => ({
    name: requestName(b),
    label: b.label,
    alias: false,
  }));
  const aliases = (gateway?.answering ?? []).map((name) => ({
    name,
    label: `${name} (${gateway?.aliases[name]?.targets.join(", ") ?? "alias"})`,
    alias: true,
  }));
  // Without the aliases an empty list is not known to be all.
  if (!served.length && !gateway) return { models: null, error };
  return { models: [...served, ...aliases], error };
}
