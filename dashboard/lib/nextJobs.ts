// What comes after a job that has succeeded: the button on its card fills in the form
// of the next one with what this one wrote. Until Phase 619 somebody had to know which
// job comes next, and to type the name of a file or folder that the last one had made.
// backend/tests/test_job_goals.py reads the list as JSON and holds it against templates/.

import type { Task, Template } from "@/lib/api";
import { wroteTo } from "@/lib/jobGoals";

// So many earlier results are offered below a field.
const FEW = 4;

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
  // It comes further on: no button on this job's card, but a name for the form of that job.
  later?: boolean;
  // Only when the job was given a number above 0 in this field.
  when?: string;
};

// "{}" is what was given to this job in the field `named`, without ".jsonl". The first
// of `fills` is the field that names what this job wrote.
const NEXT: Record<string, { named: string; steps: NextStep[] }> = {
  "llm-synthesize": {
    "named": "output_name",
    "steps": [
      { "label": "Score it and keep the good part", "job": "llm-judge", "fills": { "input_name": "{}.jsonl" } },
      { "label": "Train a model on it", "job": "axolotl-finetune", "trainsOn": "{}.jsonl" },
      { "label": "Test a model on what was held back", "job": "llm-eval", "later": true, "when": "holdout_pct", "fills": { "eval_name": "eval-{}.jsonl" } }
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

function stepsAfter(task: Task, template: Template | undefined): NextStep[] {
  if (!template || task.status !== "succeeded") return [];
  const next = NEXT[template.based_on ?? (template.custom ? "" : template.name)];
  if (!next) return [];
  const given = (field: string) =>
    String(
      task.parameters[field] ??
        template.parameters.find((p) => p.name === field)?.default ??
        "",
    ).trim();
  const name = given(next.named).replace(/\.jsonl$/, "").replace(/\/+$/, "");
  if (!name) return [];
  const put = (text: string) => text.replaceAll("{}", name);
  return next.steps
    .filter((step) => !step.when || Number(given(step.when)) > 0)
    .map(({ fills, trainsOn, pulls, ...step }) => ({
      ...step,
      ...(fills && {
        fills: Object.fromEntries(Object.entries(fills).map(([field, value]) => [field, put(value)])),
      }),
      ...(trainsOn && { trainsOn: put(trainsOn) }),
      ...(pulls && { pulls: put(pulls) }),
    }));
}

/** `canPull`: a model that it wrote can come to this computer, from the machine that it ran
 *  on or from the filesystem. */
export const nextSteps = (
  task: Task,
  template: Template | undefined,
  canPull: boolean,
): NextStep[] =>
  stepsAfter(task, template).filter((s) => !s.later && (!s.pulls || canPull));

export type Written = {
  name: string;
  // What it puts into the form: the field with its name, and those that go with it.
  fills: Record<string, string>;
  filesystem: string;
};

/** What earlier jobs wrote that `job` can work with, the newest first: by the field that
 *  asks for its name, and as `trainsOn` for a training. The same list as the buttons on
 *  the cards, for somebody who begins with the form (Phase 622). */
export function writtenFor(
  job: string,
  tasks: Task[],
  templates: Template[],
): Record<string, Written[]> {
  const found: Record<string, Written[]> = {};
  for (const task of tasks) {
    const template = templates.find((t) => t.name === task.template);
    for (const { job: next, fills = {}, trainsOn } of stepsAfter(task, template)) {
      const [field, name] = trainsOn ? ["trainsOn", trainsOn] : (Object.entries(fills)[0] ?? []);
      if (next !== job || !field || !name) continue;
      const names = (found[field] ??= []);
      if (names.length < FEW && !names.some((w) => w.name === name))
        names.push({ name, fills, filesystem: wroteTo(task.output_paths)[0]?.filesystem ?? "" });
    }
  }
  return found;
}
