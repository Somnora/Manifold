# Data pipelines: scrape → synthesize → download

The pattern: your script pulls raw data, the model served on the same
instance turns every record into structured points, and you download the
result as one file. Everything runs on the GPU box; nothing leaves it until
you pull the finished output down.

Worked example throughout: researching political candidates up for
reelection: scraping public filings, then synthesizing each record into
usable points.

## 0. One-time setup

Launch an instance **with a filesystem attached** (both jobs below keep their
files there, and are refused without one) and start the model you want to
synthesize with:

- Jobs → `vllm-serve` with e.g. `openai/gpt-oss-20b`
- The first start downloads the engine and the weights, which can take many
  minutes. You need not wait for it: step 3 does.

## 1. Upload your scraper

Write the scraper on your machine (or have Claude write it). Inside the
container it sees the whole persistent filesystem at `/data`:

```python
# scrape_candidates.py: runs with the filesystem mounted at /data
import json, os, shlex, sys

args = shlex.split(sys.argv[1]) if len(sys.argv) > 1 else []
# ... fetch public filings, one dict per candidate ...
os.makedirs("/data/research/scrapes", exist_ok=True)
with open("/data/research/scrapes/candidates-raw.jsonl", "w") as out:
    for record in fetch_all(args):
        out.write(json.dumps(record) + "\n")
```

Put it into a folder named `scripts` on your computer, with a
`requirements.txt` beside it if it needs packages (`script-run` installs them).
A project with several files goes into a folder of its own, as
`scripts/project`: run it as `project/train.py`, and the `requirements.txt` in
that folder is installed as well. A script runs in `/data`, the root of the
filesystem, so name what it reads from there on, like `datasets/rows.jsonl`.
Then: instance card → **Browse** → **Upload folder**, and choose `scripts`.
To replace one file later, open `scripts/` there and use **Upload here**.

A script of one file needs none of that: choose `script-run` on the Jobs page
and the filesystem, and paste it under **Write it here**.

Without a machine it works from the Storage page: name the folder on the
filesystem there and choose **Upload a folder**. That needs the S3 keys from
Lambda's console, and Lambda offers them in some regions only. Results come
back the same way, with **Download** beside each file. An agent's `upload_file`
and `download_file` do the same by themselves when no machine is connected.

If the script needs an API key, upload a `.env` as well, for example into
`research/`, and name it in the job's `env_file` (`research/.env`). The key is
then in the script's environment and in no job log.

## 2. Run the scrape

Jobs → **script-run**:

- `script`: `scrape_candidates.py`
- `args`: `--state TX --cycle 2026` (arrives as one string in `argv[1]`;
  `shlex.split` it yourself; the quoting is Manifold's injection guard)

Watch the logs stream on the Jobs page; outputs land on the persistent
filesystem, visible live in the Files panel.

## 3. Synthesize with the served model

Jobs → **llm-synthesize**:

- `input_path`: `research/scrapes/candidates-raw.jsonl` (.jsonl or .csv)
- `instruction`: `Extract the candidate's name, district, incumbency,
  top three funding sources, and stated positions as compact JSON.`
- `limit`: `5` first, to check quality on a handful before spending GPU time
  on the whole dataset. Then rerun with `0` (= all), which replaces the file.

The job stays in the queue until the model on this computer answers, so it can
be queued right after `vllm-serve`. On a GPU of its own it needs a model elsewhere
(`teacher_base_url`): the machine launched for it serves none. Then it maps your
instruction over every record at temperature 0.1 and writes one line per record
to `synthesized/<output_name>.jsonl`:

```json
{"record": {...raw scrape...},
 "synthesis": "{\"name\": \"Jane Doe\", ...}",
 "synthesis_json": {"name": "Jane Doe", ...},
 "messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
```

When the model returns JSON (including ```json fenced blocks), it is parsed
into `synthesis_json`, your ready-to-use points. A non-JSON reply is kept
verbatim in `synthesis` and flagged with `"parse_error": true` instead.

Robustness built in: a model that is busy or cannot be reached is waited for,
up to 10 minutes, and no record is lost meanwhile. Then the job fails, because
every further record would fail as well; it also fails at once when the server
does not accept the key or does not know the model, and after 20 records in a
row that failed. A record that the server refuses by itself (too long, for
example) is counted as failed with the server's reason, and so is one whose
answer was cut off at the token limit. A job that stopped
goes on where it was when you start the same job again: until all records are
done, `<output_name>.jsonl.unfinished` lies beside the file and says how far it
came. Delete that file, or choose another `output_name`, to begin with the first
record. With another instruction, model or limit it begins there anyway, and so
does a job whose last run was complete. A malformed input line
is skipped and logged, never fatal; a missing input file fails at once, a machine where no model is served
after 5 minutes, and a run that produced nothing at its end, each with a
message that says what to do. Progress prints every 25
records; failures are counted and logged, never silently dropped.

`messages` says the same as a chat. That is what a model is trained on: go on with
[distill-your-own-model.md](distill-your-own-model.md).

## 4. Pull the results down

Check **Copy its results to this computer** in the job's form, and what it wrote
is in `~/Manifold/results/` when it has succeeded. Or by hand:

Browse → `synthesized/` → **Download** the .jsonl (or **Download folder
(.tar.gz)** to grab everything). Done: raw scrapes stay on the filesystem
for re-synthesis with a better instruction. The box can be terminated:
everything on `/data` survives.

## Why this design

- **The model is on the same box:** llm-synthesize calls vLLM over the
  instance's own loopback (host networking, no tunnels, no per-token cost;
  you pay the GPU hour you were already paying).
- **Scripts are data:** `script-run` is one generic template; your
  pipeline stages are files on the filesystem, versioned however you like.
- **Everything is observable:** logs stream to the Jobs page, outputs
  appear in Files as they are written, and every job is audited.

## Doing it all from an agent

Every step above is also an MCP tool call (`upload_file`, `run_job` with its
`files` and `copy_results`, `get_job_status`, `download_file`), so "scrape Texas candidates and give
me synthesized points" is something an agent can do end to end through
the same guarded backend.
