"use client";

import { useEffect, useState } from "react";
import { wsBase } from "@/lib/backend";
import { getToken } from "@/lib/token";

type GpuSample = {
  name: string;
  // null or absent: the machine does not know.
  vram_used_mib: number | null;
  vram_total_mib: number | null;
  utilization_pct: number | null;
  temperature_c?: number | null;
};

const vramPercent = (gpu: GpuSample) =>
  gpu.vram_used_mib !== null && gpu.vram_total_mib
    ? (gpu.vram_used_mib / gpu.vram_total_mib) * 100
    : null;
const percent = (value: number | null) => (value === null ? "unknown" : `${value.toFixed(1)}%`);
const gib = (mib: number | null) => (mib === null ? "?" : (mib / 1024).toFixed(1));
const add = (values: number[], value: number | null) =>
  value === null ? values : [...values, value].slice(-HISTORY);

const HISTORY = 60;
const CONNECT_AGAIN_MS = 10_000;

// Give it the instance as `key`: the readings of one machine must not stand
// under another one's name.
export function TelemetryChart({ instanceId }: { instanceId: string }) {
  const [gpus, setGpus] = useState<GpuSample[]>([]);
  const [history, setHistory] = useState<Record<number, { util: number[]; vram: number[] }>>({});
  const [state, setState] = useState<"connecting" | "live" | "unavailable">("connecting");
  // Raised when the stream ended (the backend was restarted, this computer
  // slept, the connection to the machine broke), to open it again.
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    // A falsy id means "no instance to stream" (e.g. a node still booting).
    // Don't open a malformed socket; just sit in the connecting state.
    if (!instanceId) return;

    let closed = false;
    let again: ReturnType<typeof setTimeout> | undefined;
    // Browser WebSockets cannot set headers; the API token rides as ?token=.
    const token = getToken();
    const qs = token ? `?token=${encodeURIComponent(token)}` : "";
    const ws = new WebSocket(
      `${wsBase()}/instances/${instanceId}/metrics/stream${qs}`,
    );

    ws.onmessage = (event) => {
      const payload = JSON.parse(event.data);
      if (!payload.available || !payload.gpus?.length) {
        setState("unavailable");
        return;
      }

      const gpusData: GpuSample[] = payload.gpus;
      setGpus(gpusData);
      setState("live");

      setHistory((h) => {
        const next = { ...h };
        gpusData.forEach((gpu, i) => {
          if (!next[i]) next[i] = { util: [], vram: [] };
          next[i] = {
            util: add(next[i].util, gpu.utilization_pct),
            vram: add(next[i].vram, vramPercent(gpu)),
          };
        });
        return next;
      });
    };
    // Comes after an error too.
    ws.onclose = () => {
      if (closed) return;
      setState("unavailable");
      setHistory({});       // the line must not run on over the gap
      again = setTimeout(() => setAttempt((n) => n + 1), CONNECT_AGAIN_MS);
    };
    return () => {
      closed = true;
      clearTimeout(again);
      ws.close();
    };
  }, [instanceId, attempt]);

  if (state === "unavailable") {
    return (
      <div className="mt-4 text-xs text-zinc-500">
        No GPU readings from this machine.
      </div>
    );
  }

  if (state === "connecting" && gpus.length === 0) {
    return <div className="mt-4 text-xs text-zinc-500 font-mono animate-pulse">Asking the machine how busy its GPU is...</div>;
  }

  return (
    // auto-fit, not a fixed column count: a hardcoded xl:grid-cols-2 kept a
    // second track reserved at full width, so a single-GPU box rendered one
    // tile with a dead right half (reported from a full-screen window,
    // 2026-08-17). auto-fit collapses empty tracks: one GPU spans the full
    // card, an 8x box tiles 3-4 per row, and the sparklines gain real
    // horizontal resolution. min(400px,100%) keeps narrow phones to one
    // column instead of overflowing.
    <div className="mt-4 grid gap-4 grid-cols-[repeat(auto-fit,minmax(min(400px,100%),1fr))]">
      {gpus.map((gpu, i) => {
        const hist = history[i] || { util: [], vram: [] };
        const vramPct = vramPercent(gpu);

        return (
          <div key={i} className="rounded-xl border border-zinc-200 bg-zinc-50 p-4 relative overflow-hidden shadow-sm">
            <div className="absolute top-0 left-0 right-0 h-1 bg-gradient-to-r from-indigo-500/30 to-sky-500/30" />
            <div className="flex items-center justify-between mb-4">
              <h4 className="text-sm font-semibold text-zinc-900 flex items-center gap-2">
                <div className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
                GPU {i}: {gpu.name}
              </h4>
              <span className="font-mono text-xs text-zinc-500 flex items-center gap-1.5">
                <svg className="w-3 h-3 text-red-700" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M17.657 18.657A8 8 0 016.343 7.343S7 9 9 10c0-2 .5-5 2.986-7C14 5 16.09 5.777 17.656 7.343A7.975 7.975 0 0120 13a7.975 7.975 0 01-2.343 5.657z" />
                </svg>
                {gpu.temperature_c == null ? "unknown" : `${gpu.temperature_c}°C`}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-4 mb-4">
              <div className="space-y-1">
                <div className="flex justify-between text-[10px] uppercase tracking-wider text-zinc-500">
                  <span>Memory</span>
                  <span className="font-mono text-indigo-400">{percent(vramPct)}</span>
                </div>
                <div className="w-full bg-zinc-100 rounded-full h-1.5 overflow-hidden">
                  <div className="bg-indigo-500 h-1.5 rounded-full transition-all duration-300" style={{ width: `${vramPct ?? 0}%` }} />
                </div>
                <div className="text-[10px] font-mono text-zinc-500 text-right">
                  {gib(gpu.vram_used_mib)} / {gib(gpu.vram_total_mib)} GiB
                </div>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-[10px] uppercase tracking-wider text-zinc-500">
                  <span>Compute</span>
                  <span className="font-mono text-sky-400">{percent(gpu.utilization_pct)}</span>
                </div>
                <div className="w-full bg-zinc-100 rounded-full h-1.5 overflow-hidden">
                  <div className="bg-sky-500 h-1.5 rounded-full transition-all duration-300" style={{ width: `${gpu.utilization_pct ?? 0}%` }} />
                </div>
                <div className="text-[10px] font-mono text-zinc-500 text-right">
                  of the time at work
                </div>
              </div>
            </div>

            <div className="flex gap-3 h-12">
              <Sparkline label="Memory %" values={hist.vram} color="var(--color-indigo-400)" />
              <Sparkline label="Compute %" values={hist.util} color="var(--color-sky-400)" />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function Sparkline({ label, values, color }: { label: string; values: number[]; color: string; }) {
  const w = 220;
  const h = 40;
  const points = values.map((v, i) => {
    const x = (i / Math.max(values.length - 1, 1)) * w;
    const y = h - (Math.min(v, 100) / 100) * h;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");

  return (
    <div className="flex-1 relative group">
      <svg viewBox={`0 0 ${w} ${h}`} className="h-full w-full" preserveAspectRatio="none" role="img" aria-label={`${label} history`}>
        <line x1="0" y1={h} x2={w} y2={h} stroke="var(--color-zinc-200)" strokeWidth="1" />
        {values.length > 1 && (
          <polyline points={points} fill="none" stroke={color} strokeWidth="1.5" className="drop-shadow-md" />
        )}
      </svg>
      <div className="absolute inset-0 bg-gradient-to-t from-zinc-950/50 to-transparent pointer-events-none" />
      <span className="absolute bottom-0 left-0 text-[9px] uppercase tracking-widest text-zinc-500 font-mono">
        {label}
      </span>
    </div>
  );
}
