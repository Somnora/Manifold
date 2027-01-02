# Distill your own model

Distillation is one idea: a big model that already knows how to do your task
writes the training data, and a small model learns from it. The big one is
the TEACHER, the small one is the STUDENT. What you end up with is a model
that is yours, does your one job well, and serves on a cheap GPU instead of
a rented frontier API.

The v2 loop is six jobs. Four of them are the ones a first-timer would build
anyway (serve, generate, train, merge). Two are the ones that decide whether
the result is real:

- **curation** (`llm-judge`): a second model scores every generated pair and
  throws the bad ones away. Raw synthetic data is mostly filler. This is the
  step beginners skip and it is usually the difference between a student that
  works and one that confidently makes things up.
- **the scorecard** (`llm-eval`): held-out prompts the student never trained
  on, answered by student and teacher, graded blind. Without it you have a
  loss curve and a feeling, not a result.

```
your raw data (JSONL/CSV on the filesystem)
   |
   v
llm-synthesize   holdout_pct=10   ->  synthesized/distill.jsonl
   |                                  synthesized/eval-distill.jsonl  (held out)
   v
llm-judge        threshold=7      ->  synthesized/kept-distill.jsonl
   |                                  synthesized/scored-distill.jsonl
   v
axolotl-finetune (config from the Training config panel)  ->  outputs/distill-v1/
   |
   v
lora-merge                        ->  models/distill-v1-merged/
   |
   v
llm-eval                          ->  outputs/scorecard.json
                                      "student matched or beat the teacher
                                       on 41/50 held-out tasks (82%)"
```

The teacher sits beside that chain rather than at the top of it. See
"Chaining it up front" below for why.

Everything runs through the same guarded gateway as every other job: budget
cap, concurrency limit, policy allowlists, lifetime ceiling, rescue on
termination, full audit.

## 0. What you need

- **Source data**: one JSONL or CSV file where each line or row is one
  example of the thing you care about (support tickets, shot lists,
  contracts, transcripts). Choose it in the job's form and it comes from your
  computer with the job. Or upload it with Browse on a connected instance, or
  MCP `upload_file`. Anything relative lands on the persistent filesystem.
- **A teacher you are allowed to learn from** (next section).
- **One GPU**. A 7B-class teacher and a 1.5B student both fit on a single
  A10 24GB, one after the other. A much larger teacher needs a much larger
  box, or an API.

## 1. Choosing a teacher: two rules that are not negotiable

**Licence.** Open-weights teachers (Qwen, Llama, Mistral) are the clean
path: their licences permit training on what they generate, subject to their
own terms. Frontier-API terms generally FORBID using the outputs to train a
competing model. Manifold labels this choice in the template descriptions
and then gets out of the way: it is your project and your call, and it is
not a technical limit, so nothing in the software will stop you.

Read the licence of the STUDENT too. Every base on the bundled student shelf
is Apache-2.0. Others are not: Qwen2.5-3B, for example, is Qwen Research
(non-commercial), and a model distilled from a non-commercial base is not a
commercial product.

**Locality.** The teacher must be reachable FROM THE INSTANCE, not from your
laptop:

| Teacher | Reachable? |
|---|---|
| A `vllm-serve` job on the same instance | Yes, over the instance's own loopback |
| A public OpenAI-compatible API | Yes |
| Ollama or LM Studio on your laptop | **No**, and no setting can make it so |

That last row catches people. Manifold itself can talk to your
laptop's Ollama, because the BACKEND runs on your laptop. A job runs in a
container on a rented GPU in a datacenter, and your laptop is not on its
network.

### API keys, if the teacher is an API

Keys never go on a command line and never go in a job parameter: every
parameter is rendered into the docker command, and that command is written
verbatim into the job log. Instead, put a `.env` on the persistent
filesystem (choose it in the job's form, or upload it with Browse) and name it
in the `env_file` parameter,
exactly as `script-run` has always done:

```
# research/.env  on the persistent filesystem
MANIFOLD_TEACHER_API_KEY=sk-...
MANIFOLD_JUDGE_API_KEY=sk-...
```

Then set `env_file: research/.env` (the path is relative to the filesystem
root). The file is sourced by the shell inside the container before Python
starts, so the key reaches the request headers and nothing else. Missing
file is a hard failure with the path named, before any work begins.
`OPENAI_API_KEY` works as a fallback for both. The file is sourced by a
shell, so it must be plain `KEY=value` lines, and anything else in it will
execute.

Also: `teacher_base_url` and `judge_base_url` are refused if they carry a
query string or a `user:pass@host`, because those end up in the job log too.

## 2. Serve the teacher (skip if it is an API)

Jobs -> `vllm-serve` -> pick a preset sized to your GPU. When its chat panel
opens, the teacher is answering. The jobs below that ask it wait for that in
the queue.

Leave this job RUNNING while the next two steps ask it. It is a server, and
servers do not finish. Stop it (**Stop** on its job card) before you train:
vLLM keeps all the memory of the GPU for itself, so `axolotl-finetune`,
`lora-merge` and `llm-eval` wait in the queue until it is stopped, and say so.
An instance whose server nobody asks any more is ended after the idle timeout,
with the jobs that wait there. For a chain that runs while you are away, tick
**Stop a model server there** on the training: Manifold stops the teacher when it
is the training's turn and no other job asks the teacher any more.

## 3. Generate the training set, with a holdout

Jobs -> `llm-synthesize`, with "Run on" set to the instance serving the
teacher:

- `input_path`: your raw file, e.g. `raw/shots.jsonl`
- `instruction`: the task you want the student to LEARN, written as if to a
  new employee. Example: "Tag this film shot. Reply with JSON only, keys:
  shot_size, camera_move, subject, mood."
- `output_format`: leave it. Each row has the raw record, the teacher's answer,
  and the same once more as a chat in `messages`, which axolotl trains on.
- `output_name`: `distill` (files land at `synthesized/distill.jsonl`)
- `holdout_pct`: **10**. One row in ten is held back into
  `synthesized/eval-distill.jsonl` instead of the training file, keeping the
  teacher's answer, so the scorecard in step 8 grades on prompts the student
  has never seen. Allowed range is 0 to 50; the job fails with a named error
  if either half comes out empty, because an empty training file or a 0/0
  scorecard is worse than no holdout at all.
- `limit`: `25` for the first run. Read the output in Browse, tighten the
  instruction, then re-run with `0` (all records).

A teacher that thinks first (Qwen3, DeepSeek R1) is fine, but slower: what it
thought is left out of the rows, wherever its server puts it.

Using an API teacher instead? Set `teacher_base_url` (e.g.
`https://api.example.com/v1`), `teacher_model`, and `env_file`. Left empty,
both fall back to the model this instance is serving, discovered from
`/v1/models`, which is exactly what the template did before v2.

When the teacher (or later the judge) stops answering, the job waits up to 10
minutes for it and then fails, so that no training starts on a part of the
rows. Start the same job again, and it goes on where it stopped; rows that are
done are not paid for twice.

Rough rate: about two seconds per record on a served 7B-class teacher. 1000
records is therefore roughly half an hour of teacher time. See "Costs" for
what that means in dollars.

## 4. Curate: the step everyone skips

Jobs -> `llm-judge`:

- `input_name`: `distill.jsonl` (a filename under `synthesized/`)
- `criteria`: what a GOOD pair looks like, in your words. Example: "The JSON
  parses, every key is present, shot_size is one of wide/medium/close, and
  the mood word is supported by something actually in the record."
- `threshold`: `7` (keep rows scoring 7 or better out of 10)
- `judge_base_url` / `judge_model` / `env_file`: same options as the teacher.

Two files land beside the input:

- `synthesized/scored-distill.jsonl`: every row plus `judge_score` and
  `judge_reason`. This is your evidence, and it is worth reading.
- `synthesized/kept-distill.jsonl`: the rows that cleared the threshold, in
  the SAME shape the input had, so the trainer reads it with no conversion.

The final log lines print a score histogram and `kept N of M rows`. Read the
histogram before you train:

- Everything scoring 9 or 10 usually means the judge is the same model that
  wrote the answers, and it is grading its own homework. Point `judge_model`
  at a different model if you can. The template warns about this and so does
  the scorecard.
- A flat spread means the criteria are vague. Rewrite them as a checklist,
  not an adjective.
- Nothing clearing the threshold fails the job on purpose, with the
  histogram above it: there is nothing to train on, and finding that out now
  is free.

Why bother at all: the student learns the teacher's mistakes just as
faithfully as its successes, and it has no capacity to spare on hedging.
Training on 800 good rows beats training on 1000 rows where 200 are wrong,
and it costs less.

Both files stay under `synthesized/` because that is the only dataset
directory `axolotl-finetune` mounts. Nothing needs moving between steps.

## 5. Write the training config (a model writes it, you review it)

Jobs page -> the job "Teach a language model with your data (LoRA)" -> **Have a model write one**,
or **Draft a config** further down on that page. Describe what you want in plain
words, pick the model that writes it, and read what comes back:

> distill film-shot tagging into a 3B LoRA that fits an A10, dataset
> kept-distill.jsonl

The backend sends that plus the fixed facts a model cannot know (the exact
container paths, the allowlist of settings, the shelf of student bases) to
whichever model you chose, then CHECKS the answer before you ever see it.
The check is a security boundary, not a lint: `axolotl-finetune` executes
this file on the GPU box, so a config that sets `trust_remote_code`, points
at an unvetted repo, globs a whole directory, or writes outside the mounts
is refused with the offending key named. A model that answers with prose
gets a 502 that quotes what it actually said.

Same thing from an agent: MCP `generate_training_config`.

**It never trains.** Manifold hands you the config to read. **Fill in the
training job** puts it into the form of `axolotl-finetune`, and queueing that is
your move. The config comes along with the job, and so does the training file
when you chose it on this computer, so no machine has to run for it yet.

**Set the job's `output_dir` to match the config.** `axolotl-finetune`
passes `--output_dir` as a command-line flag, and the flag beats the
`output_dir` inside the YAML. Leave the job parameter at its default and the
adapter lands in `outputs/lora-out/` no matter what the file you just
reviewed says, which surfaces as a confusing not-found at the merge step
after you have paid for the whole training run. The review panel prints the
exact value to use.

A second run with the same `output_dir` does not write over the first one's
adapter: that folder is renamed to `lora-out-before-<date and time>` first, and
the log says so. It stays where it is when the config goes on from it
(`resume_from_checkpoint`, `auto_resume_from_checkpoints`, or its path).

A training that was broken off goes on from its last complete checkpoint when
you queue the same job again: the same config, the same `output_dir` and
unchanged dataset files. When one of them changed, it begins again, and the
earlier folder is renamed in the same way. `save_strategy` in the config says
how often there is a checkpoint, and so how much a lost machine can cost you.

`lora-merge` keeps an earlier model of the
same `output_name` in the same way, and `llm-eval` an earlier scorecard. Delete
the old ones when you no longer need them: they take up paid storage.

You can also just write the config yourself. A working starting point:

```yaml
base_model: openbmb/MiniCPM5-1B   # from the student shelf, ungated
strict: false

datasets:
  - path: /data/synthesized/kept-distill.jsonl   # the CURATED file, not the raw one
    type: chat_template      # the student learns the format it is asked in later
dataset_prepared_path: /tmp/axolotl/prepared
val_set_size: 0.05
output_dir: /data/output/distill-v1

adapter: lora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_linear: true

sequence_len: 2048        # longer rows are left out, see below
micro_batch_size: 2
gradient_accumulation_steps: 8
num_epochs: 3
learning_rate: 0.0002
optimizer: adamw_torch
lr_scheduler: cosine
bf16: true
logging_steps: 5
save_strategy: epoch
```

**Why `chat_template` and not `alpaca`.** `alpaca` writes
"### Instruction:" and "### Response:" around each pair, and the student learns
to answer after those words. A server, `llm-eval` and Ollama ask it as a chat, so
it would never be asked the way it was trained. It also reads only rows with
`output_format: alpaca`, and every row has `messages`.

**How long may a row be?** Axolotl trains without every row that is longer than
`sequence_len` tokens, question and answer together. The job measures your rows
first. When more than a tenth is too long it stops before it trains and names a
length that holds them all; fewer are named in the log. To train without the
long ones, add `excess_length_strategy: drop` to a config you write by hand.

**Never point `datasets[0].path` at a glob.** `/data/synthesized/*.jsonl`
would sweep in `eval-distill.jsonl`, train the student on its own exam, and
turn the scorecard into a lie you cannot detect. The generator refuses a
glob and refuses an `eval-` filename; a hand-written config is on you.

Path note: `axolotl-finetune` mounts `configs/` at `/data/config` (your
yaml), `synthesized/` at `/data/synthesized` read-only (everything
llm-synthesize and llm-judge wrote), and `outputs/` at `/data/output`. Those
four paths are the whole world the training job can see. It does NOT mount
`models/`, so a config whose `base_model` is a merged model on the
filesystem needs a custom template.

## 6. Train the student

Jobs -> `axolotl-finetune`:

- `config_path`: `distill-kept-distill.yaml` (whatever you named it in
  `configs/`). **Open it** below the field shows the file and lets you change
  it, for example to a lower `micro_batch_size` when the GPU was full.
- `output_dir`: `distill-v1`

Watch the loss in the job logs. The LoRA adapter lands in
`outputs/distill-v1/` on the persistent filesystem, so it survives the
instance dying.

## 7. Merge

Jobs -> `lora-merge`:

- `adapter_dir`: `distill-v1`
- `output_name`: `distill-v1-merged`

This folds the adapter into the base weights and writes a standalone
HuggingFace model to `models/distill-v1-merged/`. The base repo is read from
the adapter's own config, so you usually pass nothing else. From here you
can serve it (`vllm-serve` with `model_id: /data/models/distill-v1-merged`)
or download the folder and run it anywhere. When no machine is running, the form
of that job leads to the one that rents a machine for it, with the filesystem
that the model is on. With Lambda's S3 keys (Settings, S3 storage keys) Manifold
reads there how large your model is and picks a machine that fits. Without them
you choose the machine yourself.

Ask it the way it was trained: one user message with the instruction from step
3, word for word, an empty line, and then the record as JSON.

## 8. The scorecard

Jobs -> `llm-eval`:

- `eval_name`: `eval-distill.jsonl` (the holdout from step 3)
- `student_path`: `distill-v1-merged`
- `judge_base_url` / `judge_model` / `env_file`: your judge
- `output_name`: `scorecard`

For each held-out prompt it generates the student's answer, takes the
teacher's answer (already stored in the holdout file, so no teacher call is
needed and no tokens are paid for twice), and asks the judge to pick between
them without being told which is which. The student is placed at position A
on even item numbers and B on odd ones, so position bias cancels across the
run instead of deciding it.

Final log lines say the thing you actually wanted to know:

```
student won 38, tied 3, lost 9, unscored 0
student matched or beat the teacher on 41/50 held-out tasks (82%)
```

The full detail, including every answer pair and which position it took,
goes to `outputs/scorecard.json` along with `judge_model`, `teacher_model`,
and `judge_is_teacher`.

The student may write twice as much as its teacher did for the same prompt, and
at least 512 tokens. A student that goes on beyond that is stopped there; the
log and `student_cut` in the scorecard say how often. Set `max_new_tokens` only
for a quick test: a lower limit takes the end off its answers, and it loses for
that.

**What this number is not.** It is a preference score from one judge, not a
benchmark. Blind A/B cancels position bias and nothing else. Two biases
survive: a judge that IS the teacher flatters itself (the template prints a
loud warning and records the fact in the scorecard), and judges tend to
reward longer answers. Ties are counted separately rather than quietly
folded into wins. Treat 82% as "the student is in the same league", not as a
measurement.

### VRAM: read this before you queue llm-eval

`llm-eval` loads the student IN-PROCESS with transformers. It is
deliberately not a second server: a scorecard run is a batch job, not a
service.

That means it wants the card. vLLM takes what is free on the GPU by default, so
a live `vllm-serve` judge leaves next to nothing. The student then answers on
the CPU, and the log says so. That is slow: good for a 20-row smoke test, not for
a 500-row scorecard. Two ways to the GPU:

1. **Recommended: run it after the teacher is stopped, with an API judge.**
   Press **Stop** on the card of the `vllm-serve` job, then queue `llm-eval` with `judge_base_url`. The teacher's answers
   are already in the holdout file, so nothing is lost.
2. **Give the judge a smaller share.** On a card with room for both, serve it
   with `extra_args` `--gpu-memory-utilization 0.6`, and the student takes what
   is left.

## 9. Own it locally

A scorecard you like means the student is worth keeping. Right now it lives
on a filesystem. Three steps bring it to your own computer.

> **Stop the teacher before you train.** vLLM takes 90% of the card by
> default, so on a 24 GB A10 a live teacher holds ~21.6 GB and
> `axolotl-finetune` dies with `CUDA error: CUBLAS_STATUS_ALLOC_FAILED`
> before its first step. The teacher's answers are already stored in the
> files it wrote, so nothing is lost by stopping it. Verified the hard way
> at the 2026-08-14 gate.

**Quantize it on the box.** Queue `gguf-quantize` with `model_dir` set to the
merged model (the `lora-merge` output). It converts to GGUF and quantizes to
`Q4_K_M` by default, writing `<output_name>.gguf` beside the model:

    model_dir: my-student
    output_name: my-student
    quant: Q4_K_M

This is CPU work, so chain it onto the instance that just did the merge
rather than booting anything for it (`depends_on` the merge task, same
target instance). A 1.5B student is roughly 3 GB of f16 safetensors and about
1 GB as Q4_K_M, so the thing you download is a third the size. Q5_K_M is
slightly better and slightly bigger; Q8_0 is near-lossless at about twice
Q4; F16 skips quantization entirely. An earlier file of the same name stays, as
`<name>-before-<time>.gguf`.

**Pull it home.** Jobs page, or Models page -> **On this computer** ->
**Own it locally** -> name the .gguf -> Pull. The card of the finished job
has a button that opens this form with the name filled in.
It comes over the connection of a running machine, or straight from the
filesystem, into your library at `<data dir>/models`, written to a `.partial` and renamed only when the last
byte lands, so an interrupted transfer never leaves a half file that looks
like a model. Start the same pull again and it goes on where it stopped, after
making sure that the file there is still the same one. Manifold says
so before it starts when the model does not fit on this computer. An earlier
model of the same name stays, as `<name>-before-<time>.gguf`.

> **When the machine has ended,** the file is still on the filesystem. The form
> offers it "without a machine". That takes Lambda's S3 keys and a region where
> Lambda offers this. Otherwise it takes another machine, so pull before you
> terminate.

**Run it.** With llama.cpp on your machine (`brew install llama.cpp`), **Run**
beside the file starts it, and Manifold stops it when it quits. If Ollama is on
your machine, the list also offers **Install into Ollama**. Manifold writes a one-line Modelfile (`FROM` the
.gguf and nothing else, because a GGUF carries its own chat template and a
guessed one would make the model babble) and runs `ollama create`.

Then the part worth waiting for: **it appears in every list of models**, in Ollama
as `local:ollama/my-student`, within about ten seconds, with nothing to set. The
backend asks `127.0.0.1:11434` what Ollama has. The model you distilled can now
drive Autopilot, answer in the chat, or write the config for the next
distillation, running on your own hardware for nothing.

**Your student does not think before it answers.** Most of the models on the shelf
can: a switch in their chat template lets them write a `<think>` block first, and
many servers turn it on by themselves. Your rows hold answers and no thoughts, so the
student has only learned to answer at once. Asked with the switch on, it writes
something it was never trained for, and with a small token limit it stops in the
middle of a thought and the answer is EMPTY. `lora-merge` therefore fixes the switch
in the chat template of the merged model, and says so in its log. It leaves the template
alone when your rows do hold thoughts, when it cannot tell (a dataset from
HuggingFace), and when an older Manifold ran the training. Then, and when you serve
the adapter without merging it, send `"chat_template_kwargs": {"enable_thinking": false}`
with each request (`"think": false` in Ollama).

No Ollama? The file is still yours. Manifold tells you where it is and the
exact `ollama create` command; LM Studio can also open the .gguf directly
from that folder.

## From one job to the next

The card of a job that has succeeded says **What next** on the Jobs page. The button there opens the form of
the following job with the name of the file or folder that this one wrote. Look it over, choose where it
runs, and queue it.

A form that wants the name of something that an earlier job wrote offers it below the field, after
"From your jobs". For llm-eval that is also the file with the held-back questions.

## Chaining it up front

The four batch jobs chain with "Run after" (`depends_on`), so you can
enqueue them all at once and walk away. A child holds until its parent
succeeds and is SKIPPED, never half-run, if the parent fails:

```
llm-synthesize  ->  llm-judge  ->  axolotl-finetune  ->  lora-merge
```

Two things the chain cannot include, and why:

- **The teacher server is not a parent.** Manifold refuses `depends_on` a
  server job with "a server that never exits on its own: 'after it
  succeeds' would mean never", and it is right. Start `vllm-serve` first.
  The jobs that ask it name it under **Model that it asks** and run beside
  it. Those that need the GPU themselves wait until it is stopped, or stop it
  when you chose its machine under **Run on** and ticked that.
- **`llm-eval` only joins the chain if there is no local teacher.** Chained
  behind `lora-merge`, it would start while the teacher server was still
  holding the card (see the VRAM section). With an API teacher and an API
  judge there is no server at all, and all five chain cleanly.

## Costs, honestly

**Two numbers here are measured. The rest are arithmetic, and are marked
UNVERIFIED until a real distillation run seeds them.** Manifold's estimator
says so too: it reports no history rather than a guess, and starts learning
your real numbers after your first run.

Measured, published:

- An A10 24GB is **$1.29/hr**.
- A 2000-step from-scratch robot policy run on that A10 cost **$0.04**
  (2026-08-14 gate). Different workload, but it is the honest anchor for
  "small GPU jobs are cheap".

Rough shape of a distillation run, UNVERIFIED:

| Step | What drives it | Rough time |
|---|---|---|
| `llm-synthesize`, 1000 records | teacher speed, about 2s per record | ~35 min |
| `llm-judge`, 1000 rows | judge speed, replies are one line | ~20 min |
| `axolotl-finetune`, ~800 rows, 1.5B student, 3 epochs | the card | ~30 min |
| `lora-merge` | disk and download | a few minutes |
| `llm-eval`, 50 held-out items | student generation | ~10 min |

That is roughly 1.5 to 2 hours of instance time, so **roughly $2 to $3 on an
A10 at $1.29/hr**, plus a few one-time minutes for boot and image pulls.
Treat that as an order of magnitude, not a quote.

What actually moves the bill:

- **The meter is wall-clock instance time, not per job.** An instance
  sitting idle between your steps costs exactly as much as one working.
  A GPU only for the job, or the idle timeout, is how you stop paying for
  thinking time.
- **The teacher dominates.** A bigger teacher means a bigger box at a higher
  hourly rate, and slower generation per record. Check the launch options
  list for today's prices.
- **`limit: 25` first, always.** A bad instruction discovered after 1000
  records costs the whole generation twice.
- **Curation is not an extra cost, it is a discount.** Fewer, better rows
  train faster than more, worse ones.

## Honest caveats

- **Gated students (Llama, Gemma) need one more step**: the bundled training is not
  given your HuggingFace token, so it is refused before it costs anything. Save the
  token under Settings, Keys for models, and press **Make a copy that gets my token**
  below the refusal on the Jobs page. It opens your own copy of the job with the line
  `secret_env: [HF_TOKEN]` (see [custom templates](custom-templates.md)); save it and
  train with it. Joining the adapter with such a model (`lora-merge`) needs the same.
  Every entry on the student shelf is ungated.
- **The config is checked against your rows before the machine is rented**, as far as
  Manifold can see both: broken YAML, no `base_model`, `type: sharegpt`, or rows without
  the fields that their `type` reads.
- **First axolotl run pulls a large image** (several GB). Expect the job to
  sit in image-pull for a few minutes before logs move. `llm-eval` reuses
  that same image on purpose, so it pulls once per instance.
- **`llm-synthesize` and `llm-judge` are stdlib-only** on a tiny Python
  image, so they start in seconds.
- **Quality is bounded by the teacher and your instruction.** Iterate on
  step 3 with `limit` before spending on the full set. The scorecard tells
  you where you landed, not how to get better; the instruction and the
  criteria are where the improvement lives.
- **The `llm-eval` template's transformers path has not been run on real
  hardware yet.** Its control flow, argv contract, blind A/B and scorecard
  are covered by tests against stubbed libraries. The generation call itself
  is verified at the next real-hardware gate.
- **Backward compatibility**: everything v2 added to `llm-synthesize`
  (`teacher_base_url`, `teacher_model`, `holdout_pct`, `env_file`) is
  optional and defaults to the old behaviour. An existing job or script that
  never sets them behaves exactly as it did.
