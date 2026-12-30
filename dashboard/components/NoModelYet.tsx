import Link from "next/link";

// What an agent can run on, for somebody who has nothing yet (Phase 468). The
// free way stands first.
export function NoModelYet({ onLeave }: { onLeave?: () => void }) {
  const link = "font-medium underline";
  return (
    <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-left text-xs text-amber-800">
      <p className="font-medium">An agent needs a model, and none is running yet.</p>
      <ul className="mt-1 list-inside list-disc space-y-1">
        <li>
          <Link href="/models?action=runner" onClick={onLeave} className={link}>
            Start one on this computer
          </Link>
          . It costs nothing.
        </li>
        <li>
          <Link href="/models?action=deploy" onClick={onLeave} className={link}>
            Run one on a GPU machine
          </Link>
          . You see the price per hour first.
        </li>
        <li>
          <Link href="/settings?tab=models#model-servers" onClick={onLeave} className={link}>
            Add a server of your own
          </Link>{" "}
          that already runs one.
        </li>
        <li>
          <Link href="/settings?tab=models#model-keys" onClick={onLeave} className={link}>
            Save an API key
          </Link>{" "}
          of Anthropic, OpenAI or Google. They bill you for each request.
        </li>
      </ul>
    </div>
  );
}
