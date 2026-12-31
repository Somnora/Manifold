import { api } from "@/lib/api";
import { harnessModelChoices, requestName } from "@/lib/approvalCard";
import { modelWords } from "@/lib/modelName";
import { usePolling } from "@/lib/usePolling";

// What an agent session can run on right now: the models that are served, then
// the aliases that have something to answer with. An alias is the only way to a
// paid API.
export type SessionModel = { name: string; label: string; alias: boolean; paid: boolean };

// `models` null: not known, which is not "none".
export function useSessionModels(): { models: SessionModel[] | null; error: string | null } {
  const { data: brains, error } = usePolling(() => api.brains(), 8000);
  const { data: gateway } = usePolling(() => api.gatewayAliases(), 8000);
  if (!brains) return { models: null, error };
  const served = harnessModelChoices(brains).map((b) => ({
    name: requestName(b),
    label: b.label,
    alias: false,
    paid: false,
  }));
  // The first one is filled in: what can use a paid API stands last.
  const paid = (name: string) =>
    !!gateway?.aliases[name]?.targets.some((target) => target.startsWith("api:"));
  const aliases = [...(gateway?.answering ?? [])]
    .sort((a, b) => Number(paid(a)) - Number(paid(b)))
    .map((name) => ({
      name,
      label: `${name} (${gateway?.aliases[name]?.targets.map(modelWords).join(", ") ?? "alias"})`,
      alias: true,
      paid: paid(name),
    }));
  // Without the aliases an empty list is not known to be all.
  if (!served.length && !gateway) return { models: null, error };
  return { models: [...served, ...aliases], error };
}
