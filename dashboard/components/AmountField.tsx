"use client";

import { useState } from "react";
import { type AmountRule, readAmount } from "@/lib/amount";

// A number that has consequences: a spending limit, a budget. It is saved when
// the field is left or Enter is pressed. Saved with every key, "12" was a limit
// of $1 in between, and a field emptied for a new number was the default again.
export function AmountField({
  label,
  value,
  placeholder,
  rule,
  onSave,
  children,
}: {
  label: string;
  value: number | ""; // "" shows the placeholder
  placeholder?: string;
  rule?: AmountRule;
  onSave: (amount: number) => void;
  children?: React.ReactNode; // a remark beside the field
}) {
  const [typed, setTyped] = useState<string | null>(null);
  const [problem, setProblem] = useState("");

  function commit() {
    if (typed === null) return;
    const amount = readAmount(typed, rule);
    if (typeof amount === "string") {
      setProblem(amount);
      return;
    }
    setTyped(null);
    if (amount !== (value || 0)) onSave(amount);
  }

  return (
    <div>
      <label className="block text-xs font-medium text-zinc-600">
        {label}
        <span className="mt-1 flex items-center gap-2">
          <input
            inputMode="decimal"
            value={typed ?? String(value)}
            placeholder={placeholder}
            onChange={(e) => {
              setTyped(e.target.value);
              setProblem("");
            }}
            onBlur={commit}
            onKeyDown={(e) => e.key === "Enter" && commit()}
            className="block w-28 rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
          />
          {children}
        </span>
      </label>
      {typed !== null && (
        <p className={`mt-1 text-[11px] ${problem ? "text-red-700" : "text-zinc-500"}`}>
          Not saved{problem ? `: ${problem}` : " yet. Press Enter."}
        </p>
      )}
    </div>
  );
}
