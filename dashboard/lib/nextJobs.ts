// What comes after a job that has succeeded: the button on its card fills in the form
// of the next one with what this one wrote. Until Phase 619 somebody had to know which
// job comes next, and to type the name of a file or folder that the last one had made.
// backend/tests/test_job_goals.py reads the list as JSON and holds it against templates/.

import type { Task, Template } from "@/lib/api";

export type NextStep = {
  label: string;
  // The job that comes next. Absent: something on the Jobs page below its form.
  job?: string;
  // What goes into its form, by the names of its fields.
  fills?: Record<string, string>;
  // The training file, for the panel in which a model writes a training config.
  trainsOn?: string;
  // A model file, for the panel that brings it to this computer.
  pulls?: string;
};

// "{}" is what was given to this job in the field `named`, without ".jsonl".
const NEXT: Record<string, { named: string; steps: NextStep[] }> = {
  "llm-synthesize": {
    "named": "output_name",
    "steps": [
      { "label": "Score it and keep the good part", "job": "llm-judge", "fills": { "input_name": "{}.jsonl" } },
      { "label": "Train a model on it", "job": "axolotl-finetune", "trainsOn": "{}.jsonl" }
    ]
  },
  "llm-judge": {
    "named": "input_name",
    "steps": [
      { "label": "Train a model on the good part", "job": "axolotl-finetune", "trainsOn": "kept-{}.jsonl" }
    ]
  },
  "axolotl-finetune": {
    "named": "output_dir",
    "steps": [
      { "label": "Join it with its model", "job": "lora-merge", "fills": { "adapter_dir": "{}", "output_name": "{}-merged" } }
    ]
  },
  "lora-merge": {
    "named": "output_name",
    "steps": [
      { "label": "Run it on a GPU", "job": "vllm-serve", "fills": { "model_id": "/data/models/{}", "served_model_name": "{}" } },
      { "label": "Compare it with its teacher", "job": "llm-eval", "fills": { "student_path": "{}", "output_name": "{}-scores" } },
      { "label": "Make a small copy (GGUF)", "job": "gguf-quantize", "fills": { "model_dir": "{}", "output_name": "{}" } }
    ]
  },
  "gguf-quantize": {
    "named": "output_name",
    "steps": [
      { "label": "Put it on this computer", "pulls": "{}.gguf" },
      { "label": "Run it on a GPU", "job": "llamacpp-serve", "fills": { "model": "/data/models/{}.gguf", "alias": "{}" } }
    ]
  }
};

/** `machineIsThere`: the machine that it ran on is still connected. A model comes to
 *  this computer over that connection. */
export function nextSteps(
  task: Task,
  template: Template | undefined,
  machineIsThere: boolean,
): NextStep[] {
  const next = NEXT[task.template];
  if (!next || !template || template.custom || task.status !== "succeeded") return [];
  const given =
    task.parameters[next.named] ??
    template.parameters.find((p) => p.name === next.named)?.default ??
    "";
  const name = String(given).trim().replace(/\.jsonl$/, "").replace(/\/+$/, "");
  if (!name) return [];
  const put = (text: string) => text.replaceAll("{}", name);
  return next.steps
    .filter((step) => !step.pulls || machineIsThere)
    .map(({ fills, trainsOn, pulls, ...step }) => ({
      ...step,
      ...(fills && {
        fills: Object.fromEntries(Object.entries(fills).map(([field, value]) => [field, put(value)])),
      }),
      ...(trainsOn && { trainsOn: put(trainsOn) }),
      ...(pulls && { pulls: put(pulls) }),
    }));
}
