"use client";

import { createContext, useContext, useMemo } from "react";
import { api } from "@/lib/api";
import { usePolling } from "@/lib/usePolling";

// What each cloud calls its machine types: "1x A10 (24 GB PCIe)" for "gpu_1x_a10".
// Asked for once for the whole app. Often, because somebody who has just connected
// a cloud would see codes until the next answer; it is one look into Manifold's
// own database.
const ASK_MS = 5_000;

type Words = Record<string, Record<string, string>>;
type Known = { words: Words; codes: RegExp | null };
const KnownWords = createContext<Known>({ words: {}, codes: null });

export function GpuWordsProvider({ children }: { children: React.ReactNode }) {
  const { data } = usePolling(() => api.machineTypes(), ASK_MS);
  // The same answer again must not draw every page anew.
  const text = JSON.stringify(data ?? {});
  const known = useMemo(() => {
    const words = JSON.parse(text) as Words;
    return { words, codes: codesOf(words) };
  }, [text]);
  return <KnownWords.Provider value={known}>{children}</KnownWords.Provider>;
}

// Finds every code in a sentence: what is before it, the code, and the bracket
// that may follow. The longest first, so that none is taken for a part of another.
function codesOf(words: Words): RegExp | null {
  const types = [...new Set(Object.values(words).flatMap(Object.keys))]
    .sort((a, b) => b.length - a.length)
    .map((type) => type.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (types.length === 0) return null;
  return new RegExp(`(^|[^\\w-])(${types.join("|")})(?![\\w-])( \\()?`, "g");
}

// The type itself while nobody knows better, or when two clouds have it and
// `cloud` does not say which one is meant.
function nameOf(words: Words, type: string, cloud?: string | null): string {
  if (cloud) return words[cloud]?.[type] ?? type;
  const said = new Set(Object.values(words).flatMap((types) => types[type] ?? []));
  return said.size === 1 ? [...said][0] : type;
}

export function useGpuWords(): (type: string, cloud?: string | null) => string {
  const { words } = useContext(KnownWords);
  return (type, cloud) => nameOf(words, type, cloud);
}

// The same for a whole sentence of the backend. Agents read those too, and they
// need the codes, so it is the page that turns them into words.
export function useInWords(): (text: string) => string {
  const { words, codes } = useContext(KnownWords);
  return (text) =>
    codes === null
      ? text
      : text.replace(codes, (_, before: string, type: string, bracket = "") => {
          const said = nameOf(words, type);
          // "2x A6000 (2 GPUs, 96 GB)": one pair of brackets is enough.
          return before + (bracket ? said.replace(/ \(.*\)$/, "") : said) + bracket;
        });
}
