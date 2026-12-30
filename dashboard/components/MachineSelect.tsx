"use client";

import { useState, type ReactNode } from "react";
import type { Instance } from "@/lib/api";
import { useWhere } from "@/lib/gpuWords";

// One of the connected machines. The list changes while a form is filled in, and a list
// box whose choice is gone shows its first entry: the page said one machine and sent
// another (Phase 512). So the chosen one stays in the list, with what became of it.
export function useMachine(all: Instance[] | null | undefined) {
  // As it was when it was chosen: its name is still known when it is gone.
  const [picked, setPicked] = useState<Instance | null>(null);
  const connected = (all ?? []).filter((i) => i.connection_state === "connected");
  const now = all?.find((i) => i.id === picked?.id);
  const lost: "" | "not connected" | "gone" =
    !picked || !all || now?.connection_state === "connected"
      ? ""
      : now ? "not connected" : "gone";
  return {
    picked,
    setPicked,
    connected,
    lost,
    machines: picked && lost ? [...connected, now ?? picked] : connected,
  };
}

export function MachineSelect({
  of: { picked, setPicked, machines, lost },
  none,
  blocked,
  className,
}: {
  of: ReturnType<typeof useMachine>;
  // The first entry, for "no machine in particular". Without it the first machine counts.
  none?: ReactNode;
  // Why a machine cannot be chosen here, "" when it can.
  blocked?: (machine: Instance) => string;
  className: string;
}) {
  const where = useWhere();
  return (
    <select
      className={className}
      value={picked?.id ?? (none ? "" : machines[0]?.id)}
      onChange={(e) => setPicked(machines.find((i) => i.id === e.target.value) ?? null)}
    >
      {none && <option value="">{none}</option>}
      {machines.map((i) => {
        const why = [blocked?.(i), i.id === picked?.id && lost].filter(Boolean);
        return (
          <option key={i.id} value={i.id} disabled={!!blocked?.(i)}>
            {[i.name || i.id, i.gpu_description || i.instance_type, i.region && where(i.region), ...why]
              .filter(Boolean)
              .join(" · ")}
          </option>
        );
      })}
    </select>
  );
}
