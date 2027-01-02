"use client";

import { useState } from "react";
import Link from "next/link";
import {
  api,
  ApiError,
  type DistillConfig,
  type Instance,
} from "@/lib/api";
import { ONCE, usePolling } from "@/lib/usePolling";
import { uploadFile } from "@/lib/uploads";
import { useIntoView } from "@/lib/useIntoView";
import { BringAlong } from "@/components/BringAlong";
import { EarlierResults } from "@/components/EarlierResults";
import { GuideLink } from "@/components/GuideLink";
import type { Along, Picked } from "@/lib/jobFiles";
import type { Written } from "@/lib/nextJobs";

// Phase 84: draft the training config for a distillation run in plain words.
// A training config is the YAML settings file a fine-tune reads: which base
// model to start from, which dataset file to train on, and how long to run.
// A brain writes the draft, the backend checks it is valid YAML carrying the
// keys a fine-tune needs, and it lands here as text to READ. Manifold does
// not train from it: that stays your move. The config, and the training file
// when it was chosen on this computer, go along with the training job, so no
// machine has to run yet. One that does can be given the config by itself.
export function DistillConfigPanel({
  open,
  onOpen,
  trainsOn = "",
  written,
  connected,
  onTrain,
}: {
  // Kept by the page: the form of the training job opens it as well.
  open: boolean;
  onOpen: (open: boolean) => void;
  // The training file that stands in it from the start.
  trainsOn?: string;
  // Training files that earlier jobs wrote.
  written?: Written[];
  connected: Instance[];
  // Puts the config into the form of the training job.
  onTrain: (
    values: { config_path: string; output_dir: string },
    files: { fields: Record<string, Picked>; more: Along[] },
  ) => void;
}) {
  const [picked, setPicked] = useState<{ ref: string; label: string } | null>(null);
  const [spec, setSpec] = useState("");
  const [dataset, setDataset] = useState(trainsOn);
  const [data, setData] = useState<Picked>();
  const [student, setStudent] = useState("");
  const [result, setResult] = useState<DistillConfig | null>(null);
  // The training file that the draft names. The field can name another by now.
  const [draftedFor, setDraftedFor] = useState("");
  const [copied, setCopied] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState("");

  // Loaded when the panel is opened, not on every Jobs-page render: this is
  // a rarely-used drawer and the brain list costs a round trip. The presets
  // are the shelf the backend will validate base_model against, so that the
  // student field offers exactly those ids: a free-text student that is not
  // on the shelf is a guaranteed 422, and finding that out after a
  // multi-minute brain call is a bad way to learn the rule.
  // The models are asked for again: one that is started now appears here.
  const shown = open ? "open" : "closed";
  const { data: presets, error: presetsError } = usePolling(
    async () => (open ? api.studentPresets() : null),
    ONCE,
    shown,
  );
  const { data: brains, error: brainsError } = usePolling(
    async () =>
      open ? (await api.brains()).filter((b) => !b.gives_embeddings) : null,
    10_000,
    shown,
  );
  const offer = brains && presets ? { brains, presets } : null;
  const offerError = brainsError || presetsError;
  // It opens below the edge of the window, and grows when the models are there.
  const section = useIntoView<HTMLElement>(open, offer !== null);
  // The first is proposed, and stays (Phase 515): the next can be a paid API.
  if (!picked && offer?.brains[0]) setPicked(offer.brains[0]);
  const brain = picked?.ref ?? "";
  const gone = !!offer && !!picked && !offer.brains.some((b) => b.ref === brain);

  // navigator.clipboard is undefined on a page served over plain HTTP from
  // anything but localhost, so this throws rather than rejecting: catch it
  // here and say so, the way the file browser does.
  async function copyYaml(yaml: string) {
    try {
      await navigator.clipboard.writeText(yaml);
      setCopied(true);
    } catch {
      setError("Could not access the clipboard. Select the YAML and copy it.");
    }
  }

  async function draft() {
    setBusy(true);
    setError("");
    setResult(null);
    setCopied(false);
    try {
      const cfg = await api.distillConfig({
        spec: spec.trim(),
        brain,
        dataset: dataset.trim(),
        ...(student.trim() ? { student_model: student.trim() } : {}),
      });
      setResult(cfg);
      setDraftedFor(dataset.trim());
      setSaved("");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  const asFile = ({ suggested_path, yaml }: DistillConfig) =>
    new File([yaml], suggested_path.split("/").pop() || "config.yaml", {
      type: "text/yaml",
    });

  const sameFile = draftedFor === dataset.trim();

  function fillIn(drafted: DistillConfig) {
    const file = sameFile && Array.isArray(data) ? data[0] : undefined;
    onTrain(
      {
        config_path: drafted.suggested_path.replace("configs/", ""),
        output_dir: drafted.output_dir.replace("/data/output/", ""),
      },
      {
        fields: { config_path: [asFile(drafted)] },
        more: file ? [{ path: drafted.dataset_path.replace("/data/", ""), what: file }] : [],
      },
    );
  }

  // Uploads through the same guarded file bridge the browser uses; `dest` is
  // the path distill.py suggested, so the config lands where axolotl-finetune
  // mounts configs/.
  async function save() {
    if (!result || connected.length === 0) return;
    setSaving(true);
    setError("");
    try {
      await uploadFile(connected[0].id, asFile(result), result.suggested_path);
      setSaved(`Saved to ${result.suggested_path} on ${connected[0].name}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <section ref={section} className="rounded-lg border border-zinc-200 bg-white p-4">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-zinc-500">
          Training config
        </h3>
        <button
          onClick={() => onOpen(!open)}
          className="shrink-0 rounded border border-zinc-300 px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50"
        >
          {open ? "Close" : "Draft a config"}
        </button>
      </div>

      <p className="mt-2 text-xs text-zinc-500">
        A training config is the YAML settings file a fine-tune reads: which
        base model to start from, which dataset file to train on, and how long
        to run. Describe the job in plain words and a model drafts one for you
        to review.{" "}
        <GuideLink guide="distill-your-own-model">
          The whole way to a small model of your own
        </GuideLink>
      </p>

      {open && (
        <div className="mt-3 space-y-3">
          {!offer ? (
            // Not loaded is not "none": that sent somebody off to set up
            // what may be there.
            <p className="text-xs text-zinc-500">
              {offerError
                ? `The models could not be loaded: ${offerError}`
                : "Looking for models..."}
            </p>
          ) : offer.brains.length === 0 && !picked ? (
            <p className="rounded border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs text-zinc-500">
              No model available to write it. It can be one served on a
              running machine (queue{" "}
              <span className="font-mono">vllm-serve</span> above), a local
              model server on this computer (Ollama or LM Studio, detected
              automatically), or the model of a company whose API key is saved{" "}
              <Link href="/settings?tab=models#model-keys" className="underline">
                under Settings
              </Link>
              .
            </p>
          ) : (
            <>
              <label className="block text-xs font-medium text-zinc-600">
                Model that writes it
                <select
                  className="mt-1 block w-full min-w-0 max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
                  value={brain}
                  onChange={(e) =>
                    setPicked(offer.brains.find((b) => b.ref === e.target.value) ?? picked)
                  }
                >
                  {gone && (
                    <option value={brain}>{picked.label} · not available now</option>
                  )}
                  {offer.brains.map((b) => (
                    <option key={b.ref} value={b.ref}>
                      {b.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-xs font-medium text-zinc-600">
                What should this model learn to do
                <textarea
                  className="mt-1 w-full rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
                  rows={3}
                  value={spec}
                  onChange={(e) => setSpec(e.target.value)}
                  placeholder='e.g. "Say what a support mail is about, in one word. Trained on a GPU with 24 GB."'
                />
              </label>

              <div className="flex flex-wrap gap-3">
                <div className="min-w-0 flex-1">
                  <label className="block text-xs font-medium text-zinc-600">
                    Training file
                    <input
                      className="mt-1 block w-full min-w-0 rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
                      value={dataset}
                      onChange={(e) => setDataset(e.target.value)}
                      placeholder="kept-tags.jsonl"
                      title="A file under <filesystem>/synthesized, which is where llm-synthesize and llm-judge write their training sets. Required: the config names this exact path, so the backend refuses to guess it."
                    />
                  </label>
                  <BringAlong
                    folder={false}
                    picked={data}
                    onPick={(chosen) => {
                      setData(chosen);
                      if (Array.isArray(chosen)) setDataset(chosen[0].name);
                    }}
                  />
                  {!dataset && (
                    <EarlierResults results={written} onChoose={(r) => setDataset(r.name)} />
                  )}
                </div>
                <label className="block min-w-0 flex-1 text-xs font-medium text-zinc-600">
                  Student model (optional)
                  {/* A select, not free text: the backend validates
                      base_model against this exact shelf, so anything else
                      is a 422 the user would only discover after paying for
                      a brain call. */}
                  <select
                    className="mt-1 block w-full min-w-0 max-w-full rounded border border-zinc-300 bg-white px-2.5 py-1.5 text-sm"
                    value={student}
                    onChange={(e) => setStudent(e.target.value)}
                    title="The small open base model the LoRA trains on top of. Left empty, the model that writes the config recommends one that fits the GPU you described."
                  >
                    <option value="">Let that model pick</option>
                    {offer.presets.map((p) => (
                      <option key={p.model_id} value={p.model_id}>
                        {p.label} - {p.vram_gib} GB
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="flex items-center justify-between gap-3">
                <p className="text-[11px] text-zinc-400">
                  Nothing here starts a training run. The draft comes back as
                  text to read.
                  {spec.trim().length < 10
                    ? " Say in a few words what the model should learn."
                    : !dataset.trim() && " Name the training file to continue."}
                </p>
                <button
                  onClick={draft}
                  disabled={
                    busy || spec.trim().length < 10 || !brain || gone || !dataset.trim()
                  }
                  className="shrink-0 rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
                >
                  {busy
                    ? `Asking ${picked?.label ?? "the model"}...`
                    : "Draft config"}
                </button>
              </div>
              {busy && (
                <p className="text-[11px] text-zinc-400">
                  A model that thinks first, or one that runs on this
                  computer, can take several minutes. Leave this open.
                </p>
              )}
            </>
          )}

          {result && (
            <div className="space-y-2 border-t border-zinc-100 pt-3">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-medium text-zinc-600">Student</span>
                <span className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-[11px] text-zinc-700">
                  {result.base_model}
                </span>
                <button
                  onClick={() => copyYaml(result.yaml)}
                  className="ml-auto shrink-0 rounded border border-zinc-300 px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-50"
                >
                  {copied ? "Copied" : "Copy YAML"}
                </button>
              </div>
              {result.advisories.length > 0 && (
                <ul className="space-y-1 text-xs text-amber-700">
                  {result.advisories.map((note) => (
                    <li key={note}>{note}</li>
                  ))}
                </ul>
              )}
              {/* Read-only on purpose: this is a preview of what the brain
                  wrote, not an editor. Literal hex colors, as in the template
                  editor: the dark theme remaps the zinc scale, so
                  text-zinc-100 on bg-zinc-950 renders ink on ink. */}
              <pre className="max-h-80 overflow-auto whitespace-pre rounded border border-zinc-300 bg-[#09090b] p-3 font-mono text-xs leading-relaxed text-[#e4e4e7]">
                {result.yaml}
              </pre>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => fillIn(result)}
                  className="rounded bg-zinc-900 px-3 py-1 text-xs font-medium text-white hover:bg-zinc-700"
                >
                  Fill in the training job
                </button>
                {connected.length > 0 && (
                  <button
                    onClick={save}
                    disabled={saving}
                    className="rounded border border-zinc-300 px-2.5 py-1 text-xs font-medium text-zinc-700 hover:bg-zinc-50 disabled:opacity-50"
                  >
                    {saving
                      ? "Saving..."
                      : `Only save it to ${result.suggested_path} on ${connected[0].name}`}
                  </button>
                )}
                {saved && <span className="text-[11px] text-emerald-700">{saved}</span>}
              </div>
              {!sameFile && (
                <p className="text-[11px] text-amber-700">
                  This draft trains on {draftedFor}. Draft it again to train on{" "}
                  {dataset.trim() || "another file"}.
                </p>
              )}
              <div className="rounded border border-zinc-200 bg-zinc-50 px-3 py-2 text-[11px] leading-relaxed text-zinc-600">
                <p className="font-medium text-zinc-700">
                  Nothing trains before you queue the job. Read it first.
                </p>
                <p className="mt-1">
                  &quot;Fill in the training job&quot; puts it into the form
                  above, and you queue it there. The config comes along with
                  the job, as{" "}
                  <span className="font-mono">{result.suggested_path}</span> on
                  its filesystem
                  {data && sameFile ? ", and so does your training file" : ""}. The
                  job&apos;s{" "}
                  <span className="font-mono">output_dir</span> has to be{" "}
                  <span className="font-mono">
                    {result.output_dir.replace("/data/output/", "")}
                  </span>{" "}
                  - the job flag wins over the{" "}
                  <span className="font-mono">output_dir</span> in the YAML,
                  so leaving it at its default puts the adapter somewhere
                  else and the merge step will not find it.
                </p>
              </div>
            </div>
          )}

          {error && (
            <p className="whitespace-pre-wrap rounded border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
              {error}
            </p>
          )}
        </div>
      )}
    </section>
  );
}
