"use client";

import Link from "next/link";
import { useState } from "react";
import { Badge } from "@/components/Badge";
import { WithLinks } from "@/components/WithLinks";
import {
  api,
  type EngineChoice,
  type ModelPreset,
  type ModelShelf as Shelf,
  type ShelfEngine,
  type ShelfSize,
} from "@/lib/api";
import { cloudName, formatMoney } from "@/lib/format";
import { useCloudsSetUp } from "@/lib/useClouds";
import { ONCE, usePolling } from "@/lib/usePolling";

// The licences that need no word: whoever knows them knows that they allow all of this.
const USUAL_LICENSES = ["Apache-2.0", "MIT"];

const sizeName = (s: ShelfSize) =>
  s.gpus > 1 ? `${s.gpus}x ${s.gpu_gb} GB` : `${s.gpu_gb} GB`;

const month = (released: string) =>
  new Date(`${released}-15`).toLocaleDateString(undefined, {
    month: "short",
    year: "numeric",
  });

// To the form that rents a machine for a model. vLLM is what it takes by itself, and
// what it shows then has a few models more. `filesystem`: the one that a model of
// one's own is on.
export const deployLink = (model: string, engine?: ShelfEngine, filesystem?: string) =>
  `/models?action=deploy${model && `&model=${encodeURIComponent(model)}`}${
    engine && engine !== "vllm" ? `&engine=${engine}` : ""
  }${filesystem ? `&filesystem=${encodeURIComponent(filesystem)}` : ""}`;

// The models that start with one click, by the GPU that they need (Phase 586). They
// were a heap of eighteen chips: what each is good for stood in a tooltip, and what
// its machine costs nowhere.
export function ModelShelf({
  shelf,
  engine = "vllm",
  cloud,
  machineType,
  chosen,
  onChoose,
  onLlamaCpp,
  renting = false,
}: {
  shelf: Shelf;
  engine?: EngineChoice;
  // Whose machines would run it. Null: not known yet.
  cloud: string | null;
  // The machine that the job would go to, if one is there.
  machineType: string;
  chosen: string;
  onChoose: (preset: ModelPreset) => void;
  // One that only llama.cpp runs: the form has to change to that program for it.
  onLlamaCpp: (preset: ModelPreset) => void;
  // It stands in the form that rents a machine: no way there, and in two columns, so
  // that the rest of that form stays in view.
  renting?: boolean;
}) {
  const [picked, setPicked] = useState("");
  const setUp = useCloudsSetUp();
  // The usual cloud may have no key here. Its prices are of no use then, and asking
  // for them ends in an error every time.
  const priced =
    cloud && setUp
      ? setUp[cloud]
        ? cloud
        : (Object.keys(setUp).find((name) => setUp[name]) ?? null)
      : null;
  // Asked for by itself: a cloud that does not answer keeps nobody from the models.
  const { data: machines } = usePolling(
    async () => (priced ? api.presetMachines(priced, engine) : null),
    ONCE,
    `${priced ?? ""} ${engine}`,
  );
  const { presets, sizes } = shelf;
  const at = (tier: string | undefined) => sizes.findIndex((s) => s.tier === tier);
  const holds = at(machines?.largest[machineType]);
  // What somebody chose, then what fits the machine that is there, then the smallest.
  const shown = Math.max(
    at(picked || presets.find((p) => p.model_id === chosen)?.tier || sizes[holds]?.tier),
    0,
  );
  const size = sizes[shown];
  if (!size) return null;
  const cheapest = machines?.cheapest[size.tier];
  const here = presets.filter((p) => p.tier === size.tier);
  const rent = here.find((p) => p.model_id === chosen) ?? here[0];

  return (
    <div className="mb-4 rounded border border-zinc-100 bg-zinc-50 p-2.5">
      <p className="text-xs text-zinc-500">
        <span className="font-medium text-zinc-600">
          Models to start with, by the GPU they need.
        </span>
        {machines && priced && ` Prices at ${cloudName(priced)}.`}
      </p>
      <div role="group" aria-label="GPU they need" className="mt-2 flex flex-wrap gap-1.5">
        {sizes.map((s, i) => {
          const from = machines?.cheapest[s.tier];
          return (
            <button
              key={s.tier}
              type="button"
              aria-pressed={i === shown}
              onClick={() => setPicked(s.tier)}
              className={`rounded border px-2.5 py-1 text-left text-xs ${
                i === shown
                  ? "border-zinc-900 bg-white text-zinc-900"
                  : "border-zinc-300 text-zinc-600 hover:border-zinc-500"
              }`}
            >
              <span className="block font-medium">{sizeName(s)}</span>
              {from && (
                <span className="block text-[11px] text-zinc-500">
                  from {formatMoney(from.price_usd_per_hour)}/hr
                </span>
              )}
            </button>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-zinc-500">
        {size.gpus > 1
          ? `A machine with ${size.gpus} GPUs of ${size.gpu_gb} GB, such as the ${size.like}.`
          : `One GPU with ${size.gpu_gb} GB, such as an ${size.like}.`}
        {holds >= 0 &&
          (holds >= shown
            ? " The machine you have is large enough."
            : " The machine you have is too small for these.")}
        {machines && !cheapest && priced && ` ${cloudName(priced)} lists none.`}{" "}
        {!renting && holds < shown && rent && (
          <Link
            href={deployLink(rent.model_id, engine === "auto" ? undefined : engine)}
            className="font-medium text-teal-600 hover:underline"
          >
            Rent a machine for {rent.label}
          </Link>
        )}
      </p>
      {cheapest?.over_limit && (
        <p className="mt-1 text-xs text-amber-700">
          The cheapest one is <WithLinks text={cheapest.over_limit} />.
        </p>
      )}
      <ul className={`mt-2 grid grid-cols-1 gap-1.5 ${renting ? "sm:grid-cols-2" : ""}`}>
        {here.map((p) => (
            <li key={p.model_id}>
              <button
                type="button"
                aria-pressed={p.model_id === chosen}
                title={p.model_id}
                onClick={() => onChoose(p)}
                className={`flex h-full w-full flex-col rounded border bg-white px-2.5 py-1.5 text-left text-xs ${
                  p.model_id === chosen
                    ? "border-zinc-900"
                    : "border-zinc-200 hover:border-zinc-500"
                }`}
              >
                <span className="flex w-full flex-wrap items-center gap-x-2 gap-y-1">
                  <span className="font-medium text-zinc-800">{p.label}</span>{" "}
                  {p.recommended && <Badge label="recommended" tone="green" />}{" "}
                  <span className="ml-auto text-[11px] text-zinc-500">
                    {month(p.released)}
                  </span>
                </span>
                <span className="mt-0.5 block text-zinc-500">
                  {p.note}
                  {!USUAL_LICENSES.includes(p.license) && ` Licence: ${p.license}.`}
                </span>
              </button>
            </li>
          ))}
      </ul>
      {shelf.only_llamacpp
        .filter((p) => p.tier === size.tier)
        .map((p) => (
          <p key={p.model_id} className="mt-2 text-xs text-zinc-600">
            Also for this GPU: <span className="font-medium">{p.label}</span> (
            {month(p.released)}). It runs with llama.cpp.{" "}
            <button
              type="button"
              title={p.model_id}
              onClick={() => onLlamaCpp(p)}
              className="font-medium text-teal-600 hover:underline"
            >
              Use llama.cpp for {p.label}
            </button>
          </p>
        ))}
      <p className="mt-2 text-xs text-zinc-500">
        A click fills in the form. None of them needs a Hugging Face token. Any other
        model: type its name {renting ? "above" : "below"}.
      </p>
    </div>
  );
}
