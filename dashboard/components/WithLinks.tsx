"use client";

import Link from "next/link";
import { useInWords } from "@/lib/gpuWords";
import { SETTINGS_CARDS } from "@/lib/settingsTabs";

// The point or bracket behind an address belongs to the sentence.
const ADDRESS = "https:\\/\\/[^\\s\"'<>()]*[^\\s\"'<>().,;:!?]";
// "Settings, Keys for models" and "Settings -> API access"
const CARD = `Settings(?:,| ->) (?:${Object.keys(SETTINGS_CARDS).join("|")})`;
const LEADS_SOMEWHERE = new RegExp(`(${ADDRESS}|${CARD})`);

// A message of the backend: its web addresses can be clicked (Phase 536), and it
// names a GPU in words (Phase 563). Google's refusals
// name the page of its console where the fix is made, and in the Mac app an
// address that is only text leads nowhere. A card of the Settings page that it
// names is one click away as well (Phase 590).
export function WithLinks({ text }: { text: string }) {
  const inWords = useInWords();
  return text.split(LEADS_SOMEWHERE).map((part, i) => {
    if (i % 2 === 0) return inWords(part);
    if (part.startsWith("https:"))
      return (
        <a key={i} href={part} target="_blank" rel="noreferrer" className="break-all underline">
          {part}
        </a>
      );
    const card = SETTINGS_CARDS[part.replace(/^Settings(?:,| ->) /, "")];
    return (
      <Link key={i} href={`/settings?tab=${card}`} className="underline">
        {part}
      </Link>
    );
  });
}
