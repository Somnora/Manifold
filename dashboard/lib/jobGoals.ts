// What somebody wants to do, and the job for it. The template's own name stays
// beside it: the API, the agents and the docs know a job by that one.
// backend/tests/test_job_goals.py holds this list against templates/.

import type { RunCapsule, Template } from "@/lib/api";
import { cloudName } from "@/lib/format";

const GOALS: Record<string, Record<string, string>> = {
  "Run a model": {
    "vllm-serve": "Run a model on a GPU (vLLM)",
    "sglang-serve": "Run a model for many agents at once (SGLang)",
    "llamacpp-serve": "Run a small copy of a model (GGUF, llama.cpp)",
    "vllm-cluster": "Run a very large model on several GPUs (vLLM)",
    "sglang-cluster": "Run a very large model on several GPUs (SGLang)",
  },
  "Make training data": {
    "llm-synthesize": "Have a model write training data",
    "llm-judge": "Score training data and keep the good part",
  },
  "Train a model": {
    "axolotl-finetune": "Teach a language model with your data (LoRA)",
    "deepspeed-cluster": "Train a language model on several GPUs (DeepSpeed)",
    "nanogpt-pretrain": "Train a tiny language model from nothing (nanoGPT)",
    "tao-train": "Train a model that sees (NVIDIA TAO)",
    "lerobot-act": "Train a robot on recorded episodes (ACT)",
    "smolvla-finetune": "Train a robot that follows words (SmolVLA)",
  },
  "After training": {
    "lora-merge": "Join what was learned with its model (LoRA merge)",
    "gguf-quantize": "Make a small copy for your own computer (GGUF)",
    "llm-eval": "Compare a trained model with its teacher",
  },
  "Speech and pictures": {
    "whisper-batch": "Write down what is said in recordings (Whisper)",
    "image-generate": "Make pictures from words (Z-Image)",
    "sdxl-generate": "Make pictures with an older model (SDXL)",
  },
  "Your own code": {
    "script-run": "Run a Python script",
    "ray-cluster": "Start a Ray cluster",
  },
  "Try it out": {
    "gpu-smoke": "Check that the GPU works",
  },
};

const TITLES = Object.assign({}, ...Object.values(GOALS)) as Record<string, string>;

/** A job in words; its own name when it is one that somebody wrote. */
export const jobTitle = (name: string): string => TITLES[name] ?? name;

/** Why a job waits, with the other jobs in it called as their cards call them.
 *  The backend writes "job 4f1c… (vllm-serve)" for agents as well. */
export const namesJobs = (reason: string): string =>
  reason.replace(/\bjob (\S+) \(([\w-]+)\)/g, (_, id, template) => `“${jobTitle(template)}” (${id})`);

/** The jobs there are, by what they are for: pinned ones first, own ones after. */
export function jobsByGoal(templates: Template[]): [string, Template[]][] {
  const rest = templates.filter((t) => !t.favorite);
  const groups: [string, Template[]][] = [
    ["Favorites", templates.filter((t) => t.favorite)],
    ["Your own templates", rest.filter((t) => t.custom)],
    ...Object.entries(GOALS).map(([goal, jobs]): [string, Template[]] => [
      goal,
      Object.keys(jobs).flatMap((name) => rest.filter((t) => t.name === name && !t.custom)),
    ]),
    ["More", rest.filter((t) => !t.custom && !(t.name in TITLES))],
  ];
  return groups.filter(([, jobs]) => jobs.length > 0);
}

// Fields whose name says little, or something else than what goes in.
const FIELDS: Record<string, string> = {
  adapter_dir: "Folder with what was learned (adapter)",
  alias: "Name it answers to",
  args: "Text handed to the script",
  config_path: "Training config file",
  count: "How many pictures",
  criteria: "What a good answer is like",
  dataset: "Folder with the dataset",
  env_file: "File with keys (.env)",
  eval_name: "File with the held-back questions",
  extra_args: "Engine options, as it calls them",
  holdout_pct: "Percent held back for the test",
  input_dir: "Folder with the recordings",
  input_name: "File to score",
  input_path: "File to work through",
  instruction: "What to do with each row",
  judge_base_url: "Address of another judge",
  language: "Language spoken",
  limit: "Only the first so many",
  max_context: "Longest conversation, in tokens",
  model_dir: "Folder with the model",
  model_id: "Model",
  model_size: "Whisper model",
  note: "Note to leave behind",
  output_dir: "Name of the result folder",
  output_name: "Name of the result",
  quant: "How small (quantization)",
  results_dir: "Name of the result folder",
  revision: "Version of the model",
  run_name: "Name of the result folder",
  save_freq: "Save every so many steps",
  script: "Script file",
  served_model_name: "Name it answers to",
  spec_file: "Experiment file (spec)",
  steps: "Training steps",
  student_path: "Folder with the trained model",
  task: "What it learns to do (TAO task)",
  teacher_base_url: "Address of another teacher",
  threshold: "Lowest score to keep",
};
const WORDS: Record<string, string> = {
  api: "API", cpu: "CPU", ctx: "context", dir: "folder", dtype: "number format", env: ".env",
  gpu: "GPU", gpus: "GPUs", id: "ID", ip: "address", kv: "KV", lora: "LoRA", loras: "LoRAs",
  num: "number of", pct: "percent", rdma: "RDMA", url: "address",
};

// Optional settings that are too late to think of afterwards, by their job. They stand
// outside "More options": a model that was trained on every row cannot be compared with its
// teacher on any of them (Phase 632).
// How the backend says that a model is only for people with a token, and that the job has
// none (why_refused in needs_models.py; a test compares it).
const NO_TOKEN = "is not given your token";
export const asksForToken = (reason: string | null | undefined) => !!reason?.includes(NO_TOKEN);

export const NOT_LATER: Record<string, string[]> = { "llm-synthesize": ["holdout_pct"] };

/** The settings that somebody chose for a job: not those that its template has
 *  anyway. The form sends all of them, 21 for a model server. */
export function chosenFor(
  parameters: Record<string, unknown>,
  template: Template | undefined,
): [string, string][] {
  const usual = new Map(
    template?.parameters.map((p) => [p.name, String(p.default ?? "")]),
  );
  return Object.entries(parameters)
    .map(([name, value]): [string, string] => [name, String(value ?? "")])
    .filter(([name, value]) => value !== "" && (name === "model_id" || value !== usual.get(name)));
}

/** Where a job ran, and before it has: what was asked for. */
export function whereItRan({ snapshot, result, chosen_machine }: RunCapsule): string {
  const sent = snapshot.environment;
  const machine = (of: Record<string, unknown>) =>
    [
      of.gpu_type,
      of.provider && `at ${cloudName(String(of.provider))}`,
      of.region && `in ${of.region}`,
      of.filesystem && `with the filesystem ${of.filesystem}`,
    ]
      .filter(Boolean)
      .join(" ");
  if (result && !result.instance_id) return "on no machine";
  if (result) return machine(result.actual_environment) || "unknown";
  if (sent.auto_manage) return `a new GPU, only for this job: ${machine(sent)}`;
  if (sent.target_instance_id)
    return `the machine that was chosen: ${chosen_machine ?? sent.target_instance_id}`;
  if (sent.target_launch_id) return "the machine that is launched for it";
  return "any machine that is running";
}

/** Where a job left its files, by filesystem. The folder for downloads
 *  (cache/) holds nothing that somebody looks for. */
export function wroteTo(paths: string[]): { filesystem: string; folders: string[] }[] {
  const found = new Map<string, string[]>();
  for (const path of paths) {
    const [, filesystem, folder] = path.match(/^\/lambda\/nfs\/([^/]+)\/?(.*)$/) ?? [];
    if (!filesystem || /^cache(\/|$)/.test(folder)) continue;
    found.set(filesystem, [...(found.get(filesystem) ?? []), ...(folder ? [folder] : [])]);
  }
  return [...found].map(([filesystem, folders]) => ({ filesystem, folders }));
}

/** The Storage page with that folder open (Phase 649). */
export function inStorage(filesystem: string, folder = ""): string {
  const open = folder && `${folder.replace(/\/+$/, "")}/`;
  return `/storage?${new URLSearchParams({ filesystem, ...(open && { folder: open }) })}`;
}

/** A field in words: `cache_type` becomes "Cache type". */
export function fieldTitle(name: string): string {
  if (FIELDS[name]) return FIELDS[name];
  const words = name.split("_").map((w) => WORDS[w] ?? w).join(" ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}
