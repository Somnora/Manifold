// What was typed as an amount (a limit, a budget), or in words why it is none.
// "4,00" and "abc" used to become 0 or nothing, and a limit that is dropped or
// read as 0 is no limit.
export type AmountRule = {
  whole?: boolean;
  blank?: number; // what an empty field means; without it, one is refused
  zero?: string; // why 0 is refused, where it would not mean "nothing at all"
};

export function readAmount(typed: string, rule: AmountRule = {}): number | string {
  const text = typed.trim();
  if (text === "") return rule.blank ?? "Write a number.";
  if (!/^(\d+(\.\d+)?|\.\d+)$/.test(text))
    return `"${text}" is not an amount. Write it like ${rule.whole ? "2" : "4.50"}.`;
  const amount = Number(text);
  if (rule.whole && !Number.isInteger(amount)) return "It has to be a whole number.";
  if (amount === 0 && rule.zero) return rule.zero;
  return amount;
}
