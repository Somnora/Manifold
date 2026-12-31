import { useState } from "react";
import { WithLinks } from "@/components/WithLinks";
import { api, type Instance, type PullFrom } from "@/lib/api";
import { formatBytes } from "@/lib/format";
import { ONCE, usePolling } from "@/lib/usePolling";

type Source = { key: string; label: string; from: PullFrom };

// A model that a job wrote, into the library on this computer: over the connection of a
// machine, or straight from the filesystem. A job on a GPU of its own ends that machine,
// and then no page led to its result (Phase 623).
export function PullTrained({
  instances,
  file,
  on,
  busy,
  pulling,
  onPull,
}: {
  instances: Instance[] | null;
  // The name to start with, and the filesystem that it is on.
  file: string;
  on: string;
  busy: boolean;
  pulling: boolean;
  // Answers whether it is here now.
  onPull: (from: PullFrom, name: string) => Promise<boolean>;
}) {
  const [name, setName] = useState(file);
  const [chosen, choose] = useState<Source | null>(null);
  const { data: filesystems, error } = usePolling(() => api.filesystems(), ONCE);
  const { data: status } = usePolling(() => api.settingsStatus(), ONCE);
  const { data: pulls } = usePolling(
    async () => (pulling ? api.modelPulls() : null),
    2000,
    `${pulling}`,
  );
  const now = pulls?.find((p) => p.name === name.trim() && p.status === "running");

  const machines = (instances ?? []).filter((i) => i.connection_state === "connected");
  const ofMachine = (i: Instance): Source => ({
    key: i.id,
    label: i.name || i.id,
    from: { instance_id: i.id },
  });
  const ofFilesystem = (f: string): Source => ({
    key: `filesystem ${f}`,
    label: `${f}, without a machine`,
    from: { filesystem: f },
  });
  const disks = (filesystems ?? []).map((f) => f.name);
  const sources = [...machines.map(ofMachine), ...disks.map(ofFilesystem)];

  // Proposed once, when both lists are there. A machine is there already and needs no keys.
  const withIt = machines.find((i) => !on || i.filesystems.includes(on));
  const first = withIt
    ? ofMachine(withIt)
    : disks.includes(on)
      ? ofFilesystem(on)
      : sources[0];
  if (!chosen && first && instances && (filesystems || error)) choose(first);
  // Said before the click. Before, somebody was told after it (Phase 627).
  const noKeys =
    !!chosen && "filesystem" in chosen.from && !!status && !status.mock && !status.s3_configured;
  const gone = chosen && !sources.some((s) => s.key === chosen.key);

  if (!chosen)
    return (
      <p className="text-[11px] text-zinc-500">
        A model you trained on a machine comes here over that machine&apos;s
        connection, so <strong>pull it before you terminate</strong>. No machine
        is connected now.
      </p>
    );
  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-end gap-2">
        <label className="block min-w-0 max-w-full grow basis-64 text-xs font-medium text-zinc-600">
          Pull a model from
          <select
            value={chosen.key}
            onChange={(e) => choose(sources.find((s) => s.key === e.target.value) ?? chosen)}
            className="mt-1 block w-full min-w-0 max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
          >
            {gone && <option value={chosen.key}>{chosen.label} · not connected</option>}
            {sources.map((s) => (
              <option key={s.key} value={s.key}>
                {s.label}
              </option>
            ))}
          </select>
        </label>
        <label className="block min-w-0 grow basis-48 text-xs font-medium text-zinc-600">
          Its .gguf file
          <input
            className="mt-1 block w-full min-w-0 rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="my-student.gguf"
            title="The gguf-quantize output, a filename under <filesystem>/models."
          />
        </label>
        <button
          onClick={async () => {
            // It took minutes, and the next name can stand there by now.
            if (await onPull(chosen.from, name.trim()))
              setName((before) => (before === name ? "" : before));
          }}
          disabled={busy || !name.trim() || !!gone || noKeys}
          title={gone ? `${chosen.label} is not connected.` : undefined}
          className="shrink-0 rounded bg-zinc-900 px-3 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          {pulling ? "Pulling..." : "Pull"}
        </button>
      </div>
      {noKeys && (
        <p className="text-xs text-zinc-600">
          <WithLinks text="Without a machine this needs Lambda's keys for its storage. They are saved under Settings, S3 storage keys." />
        </p>
      )}
      {now && (
        <p className="text-xs text-zinc-500">
          {formatBytes(now.bytes_done)}
          {now.total_bytes ? ` of ${formatBytes(now.total_bytes)}` : ""}
          {now.speed_mbps != null ? `, ${now.speed_mbps} MB/s` : ""}
        </p>
      )}
    </div>
  );
}
