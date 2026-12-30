"use client";

import { useInWords } from "@/lib/gpuWords";

// A message of the backend: its web addresses can be clicked (Phase 536), and it
// names a GPU in words (Phase 563). Google's refusals
// name the page of its console where the fix is made, and in the Mac app an
// address that is only text leads nowhere.
export function WithLinks({ text }: { text: string }) {
  const inWords = useInWords();
  // The point or bracket behind an address belongs to the sentence.
  return text.split(/(https:\/\/[^\s"'<>()]*[^\s"'<>().,;:!?])/).map((part, i) =>
    i % 2 ? (
      <a key={i} href={part} target="_blank" rel="noreferrer" className="break-all underline">
        {part}
      </a>
    ) : (
      inWords(part)
    ),
  );
}
