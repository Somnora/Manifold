"use client";

import { ApprovalList, useApprovals } from "@/components/GlobalApprovalBanner";

// The approvals waiting for a decision, on the Autopilot page. Same cards and
// same state as the header's list. This panel used to poll and draw its own,
// and fell behind: a failed poll looked like "nothing waiting", an agent's card
// was raw JSON on the wrong clock, and a refused click looked accepted.
//
// Renders nothing when nothing is waiting. It earns space only when a decision
// is needed, or when it cannot tell whether one is.
export function ApprovalsPanel() {
  const { pending, error } = useApprovals();
  const hasPending = pending.length > 0;
  if (!hasPending && !error) return null;

  return (
    <section data-testid="autopilot-approvals">
      <h2
        className={`mb-3 text-sm font-semibold uppercase tracking-wide ${
          hasPending ? "text-amber-800" : "text-zinc-500"
        }`}
      >
        {hasPending
          ? `Waiting for your approval (${pending.length})`
          : "Approvals"}
      </h2>
      <div className="space-y-3">
        <ApprovalList />
      </div>
    </section>
  );
}
