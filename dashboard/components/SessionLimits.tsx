import { AmountField } from "@/components/AmountField";
import type { HarnessSessionView } from "@/lib/api";

// What the two limits cover, wherever they are set (Phase 451).
export const LIMITS_COVER =
  "Both cover the helpers too. The GPU limit counts the machines that this session starts, " +
  "not what Anthropic, OpenAI or Google bills for a model: a token limit bounds that.";

// The limits of a session, at any time. One that a session had reached could
// only be raised over the API, so here it stayed paused for good.
export function SessionLimits({
  session,
  onSave,
}: {
  session: HarnessSessionView;
  onSave: (limits: { token_budget?: number | null; spend_limit_usd?: number | null }) => void;
}) {
  return (
    <div className="space-y-2">
      <AmountField
        key={`tokens ${session.id}`}
        label="Token limit"
        value={session.token_budget ?? ""}
        placeholder="none"
        rule={{ whole: true, blank: 0, zero: "Leave it empty for no limit." }}
        onSave={(tokens) => onSave({ token_budget: tokens || null })}
      />
      <AmountField
        key={`gpus ${session.id}`}
        label="GPU spend limit (USD)"
        value={session.spend_limit_usd ?? ""}
        placeholder="none"
        rule={{ blank: 0, zero: "Leave it empty for no limit." }}
        onSave={(dollars) => onSave({ spend_limit_usd: dollars || null })}
      />
      <p className="text-[11px] text-zinc-500">{LIMITS_COVER}</p>
    </div>
  );
}
