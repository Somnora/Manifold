// Under a list that starts with its newest entries: how many there are, and a
// button for the next ones. Nothing while all of them are shown.
export function ShowOlder({
  shown,
  of,
  what,
  onMore,
}: {
  shown: number;
  of: number;
  // "finished jobs"
  what: string;
  // Left out when there is no way to get more.
  onMore?: () => void;
}) {
  if (shown >= of) return null;
  return (
    <p className="mt-3 flex flex-wrap items-center gap-3 text-xs text-zinc-500">
      These are the newest {shown} of {of} {what}.
      {onMore && (
        <button
          onClick={onMore}
          className="rounded border border-zinc-300 px-2 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
        >
          Show older
        </button>
      )}
    </p>
  );
}
