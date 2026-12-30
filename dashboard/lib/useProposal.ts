import { useState } from "react";

// What a form proposes stays proposed. The lists it comes from are asked for every few
// seconds, and with the first of the list of now, another model stood in the field after
// somebody had looked at it and gone on to write what it should do (Phase 515).
export function useProposal(first: string | undefined): string {
  const [kept, keep] = useState("");
  if (!kept && first) keep(first);
  return kept || first || "";
}
