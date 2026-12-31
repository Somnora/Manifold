import type { Written } from "@/lib/nextJobs";

// Below a field that asks for the name of something that an earlier job wrote. That name
// had to be known or looked up on the Storage page (Phase 622).
export function EarlierResults({
  results = [],
  onChoose,
}: {
  results?: Written[];
  onChoose: (result: Written) => void;
}) {
  if (results.length === 0) return null;
  return (
    <p className="mt-1.5 flex flex-wrap items-center gap-1.5 text-xs text-zinc-500">
      <span>From your jobs:</span>
      {results.map((r) => (
        <button
          key={r.name}
          type="button"
          onClick={() => onChoose(r)}
          title={r.filesystem ? `${r.name}, on ${r.filesystem}` : r.name}
          className="max-w-full break-all rounded border border-zinc-300 px-2 py-0.5 text-left font-mono text-zinc-700 hover:bg-zinc-100"
        >
          {r.name.split("/").pop()}
        </button>
      ))}
    </p>
  );
}
