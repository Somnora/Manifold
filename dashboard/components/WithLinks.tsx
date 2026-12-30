// A message whose web addresses can be clicked (Phase 536). Google's refusals
// name the page of its console where the fix is made, and in the Mac app an
// address that is only text leads nowhere.
export function WithLinks({ text }: { text: string }) {
  // The point or bracket behind an address belongs to the sentence.
  return text.split(/(https:\/\/[^\s"'<>()]*[^\s"'<>().,;:!?])/).map((part, i) =>
    i % 2 ? (
      <a key={i} href={part} target="_blank" rel="noreferrer" className="break-all underline">
        {part}
      </a>
    ) : (
      part
    ),
  );
}
