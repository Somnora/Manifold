# Manifold

A local control room for rented GPUs, on Lambda, Google Cloud, and Shadeform:
launch, work, and shut down without ever losing a file or leaking a dollar.
One guarded FastAPI backend owns every action; a dashboard, a desktop app, and
an MCP server for AI agents are all thin clients of it.

![The first page in the demo: a running machine with its GPU, and the form that launches another](docs/images/dashboard.png)

## Try it in a minute, no account

1. Download the app from the
   [latest release](https://github.com/Somnora/Manifold/releases/latest): a
   .dmg for Apple Silicon or Intel Macs (macOS 13.3 or later), an .msi for
   Windows. On Linux, run it [from source](#from-source).
2. Open it. Apple and Microsoft have not checked the app, so your computer
   blocks it the first time. On a Mac, open it once, then go to System
   Settings > Privacy & Security and click **Open Anyway**. On Windows, click
   More info, then Run anyway.
3. Click **Open the demo** in the welcome.

The demo is the whole product against a simulated cloud: launches, jobs,
terminals, telemetry, with an invented month behind it, from a training that
ran out of memory to the model that is served now. No key, no spend. It opens
in your browser beside the app and deletes its files when you end it or quit
the app. Look at the jobs, open the chat on the running machine, or launch
another one and queue a `vllm-serve` job.

For real work, add your Lambda API key in the welcome or under Settings.
Manifold logs in to machines with your own SSH key; when none of the keys in
your Lambda account fits this computer, the launch form adds one. The
app checks it and stores it on your computer.

## What it does

**Know your hardware.** The launch form carries a built-in guide to the
whole ladder, from a single A10 to an 8x B200 node: what each card is for,
when to step up, and what fits on it - with live provider prices and the
capability arithmetic labelled as arithmetic, never asserted.

**Several clouds, one door.** Lambda is the first-class provider. Google Cloud
works through the same guarded backend: launches ride your own
`gcloud auth application-default login` (a browser OAuth - no API key ever
touches Manifold), the catalog shows live zone availability with dated
list prices labelled as such, and your GPU quota appears on the launch
form before you click, because fresh GCP projects hold zero and that
blocks more first launches than anything else. A data volume keeps your files
when the machine is gone; see [docs/gcp.md](docs/gcp.md). Shadeform, one API
over many smaller clouds, is behind the same guards once its key is in
Settings. It has no permanent disks yet, and no real machine has been run
through it.

## Why it exists

Renting a GPU is easy. Renting one *safely* is not. Manifold's backend is
the single gateway for every action, and the guards live there, not in any
client:

- **Spend guards.** Budget cap, concurrency limit, and the cost per hour in
  the header. A machine that is idle for 30 minutes is ended (Keep alive is one
  click away), and Manifold looks at the GPU before it does that: one at 100%
  is never "idle", even when Manifold cannot see what works on it. A launch can
  have two time limits: one from the launch on, and one from when the machine
  was ready, so that a slow start does not use it up. All of this needs Manifold
  open on a computer that is awake. Otherwise nothing is ended: Manifold says so
  when you quit it with a machine running, and tells you afterwards what that
  cost. When a GPU is sold out, a watch can launch it the moment one is free.
  Even storage, for which the cloud's API gives no price, appears as an estimate
  at a rate you set, and is called one.
- **Termination saves before it destroys.** Shutting down first rescues
  ephemeral files per your data-safety policy, and refuses if something
  could not be saved. There is exactly one explicit "burn it" override. When
  Manifold is closed before that is done, it says that the machine is not ended
  yet, and goes on with it when you open it again.
- **Nothing listens on the network.** A GPU machine exposes sshd and
  nothing else (in Tailscale mode, also tailscaled's own port). A node of a
  multi-node cluster also admits its private mesh's UDP port, behind a host
  firewall that is read back and verified before the cluster is ready.
  Model servers can be reached only through the managed
  SSH connection. The OpenAI-compatible proxy on your machine is the one
  public face.
- **Everything is audited.** Every launch, job, command, and agent tool call
  lands in one audit log that is never pruned. It once reconstructed a night
  of cross-agent terminations that two sessions remembered differently; the
  log was the account both accepted.

## Jobs, not shell sessions

The Jobs page asks what you want to do and shows the few fields that it needs.
Work is YAML job templates run as supervised containers: `vllm-serve`,
`sglang-serve`, `whisper-batch`, `axolotl-finetune`, `llm-synthesize`,
`lora-merge`, `image-generate`, `script-run`, and more. Jobs stream logs,
survive backend restarts, and can have a GPU only for themselves: rent it,
run, save the files, terminate. A job can bring its files from your computer,
and copy what it wrote back to it. Templates take tuning flags through a
per-template allowlist (`extra_args: "--max-num-seqs 8"` on vllm-serve);
anything outside the list is refused at enqueue with the list in the error.
For long work that fits no template, `run_detached` starts a command that
survives disconnects and backend restarts, records its exit code, and
counts as activity, so the box protects itself from the idle sweep while
an rsync or a compile runs.

![The Jobs page in the demo: jobs by what they are for, the fields of the chosen one with a cost estimate, and the job history](docs/images/jobs.png)

The whole distillation loop is templates end to end: `llm-synthesize`
(teacher writes a training set) -> `axolotl-finetune` (LoRA on the student)
-> `lora-merge` (fold the adapter into a standalone model) -> `vllm-serve`
(serve your model by path). See
[docs/distill-your-own-model.md](docs/distill-your-own-model.md). Your own
templates go beside the bundled ones:
[docs/custom-templates.md](docs/custom-templates.md).

What a job writes to a persistent filesystem stays when the machine is gone. On
the Storage page you browse it, create new ones in any region, and upload and
download files without a machine, once Lambda's S3 keys are in Settings.

![The Storage page in the demo: browse the persistent filesystem, create a new one in any region](docs/images/storage.png)

## Any model, on a GPU or on this computer

On the Models page, name a model from Hugging Face. Manifold works out how much
GPU memory it needs, picks the program that runs it (vLLM, SGLang or llama.cpp)
and its settings, and lists the machines that fit across your clouds. One click
launches the one you choose, through the same guards, and serves the model.

![Deploy Any Model in the demo: a plan for Qwen3 8B with the machines that fit it, at invented prices](docs/images/models.png)

- **Without a GPU to rent.** Paste a link to a GGUF file on Hugging Face,
  download it, and run it with llama.cpp on your own machine. On Apple Silicon
  Manifold also starts MLX models, and Ollama and LM Studio are found by
  themselves. No cloud account needed. Step by step: [docs/local-hub.md](docs/local-hub.md).
- **On a server you already have.** A model that runs on a virtual machine or a
  workstation of yours joins the same lists once its address is under Settings,
  Your own model servers. It needs an OpenAI-compatible API, as vLLM, SGLang,
  llama-server and Ollama have.
- **One address for all of them.** The gateway at `localhost:8000/v1` speaks
  the protocols of OpenAI and Anthropic, so Claude Code, Codex, OpenCode, Aider
  and your own scripts can work with a model on your GPU. **Connect Any
  Agent** on the Models page shows the one command for each. The model server
  itself cannot be reached from outside the machine; requests travel over the
  managed SSH connection. Names for models, LoRA adapters and several servers behind one name:
  [docs/openai-proxy.md](docs/openai-proxy.md).

## A coding agent you can stop

The Workbench runs coding sessions. You choose two things, and any model goes with
any place:

- **The model:** on this computer (llama.cpp, MLX, Ollama, LM Studio), on a GPU
  machine that Manifold launched, on a server of your own, or a paid one of
  Anthropic, OpenAI or Google with your key.
- **The place it works in:** a folder on your computer that you allowed (Mac and
  Linux), a GPU machine that Manifold launched, or no files at all. It cannot work
  in the files of a server that Manifold did not launch.

A session reads and edits by itself and asks before a command that could change
something. In a git repository it saves a checkpoint before each change, so that
you can go back, and never touches your branch or index.

![The Workbench: an agent has fixed a function and waits for approval before it runs the test](docs/images/workbench.png)

*A real session in a throwaway repository, driven by a scripted model. The demo
has an invented one to read.*

- Commands run in a Docker container or directly on your computer, as you pick.
- A session can start helpers, each in a private copy of the folder. Their work
  comes back file by file, and on a conflict nothing is written.
- A comparison gives several models the same tasks and scores what the check
  says, not what the model says about itself.
- The same sessions run in a terminal with `manifold-agent`.

So far it has been tried with small models on a Mac, not with the large ones a
rented GPU can serve. [docs/agent-harness.md](docs/agent-harness.md) has the
whole guide, and ends with what is not done.

## Your own agents, over MCP

Any MCP client (Claude Code, Claude Desktop, Codex, Gemini CLI) gets 89
tools that flow through the same guarded backend, so an agent hits the same
budget walls you do. Several agents can share one account safely: every
launch carries a required `purpose` and a `created_by`, every machine
reports the idle sweep's own verdict on whether it is busy (with "cannot
tell" as a real answer, never dressed as "no"), and terminating another
principal's box is refused unless the caller names the owner. That design
came from a real incident: one agent terminated another's model server
mid-load because every cheap signal said the box was idle. The fix was not
asking agents to be more careful; it was making the payload carry the
facts.

With the desktop app installed, registration is one line, no dev checkout:

```bash
claude mcp add manifold --scope user -- "/Applications/Manifold.app/Contents/MacOS/manifold-backend" --mcp
```

`--scope user` is the part people miss: without it Claude Code registers
Manifold for sessions started in ONE directory, and from every other repo
that is indistinguishable from "not installed". An agent told "Manifold is
open for you to use" then cannot find it, and the GPU bills while everyone
looks in the wrong place.

The agent's first call, `get_skill`, returns the rules that keep GPU work
safe, how to launch and clean up, and a list of recipes (serve, batch,
fine-tune, clusters) it reads when it needs one.
Research API keys (YouTube, X, congress.gov) live in one audited vault
behind the same backend: any agent can deposit or fetch them, every fetch
records who and what for, and a brand-new agent CLI inherits every key the
moment it connects instead of needing its own dotfiles married over.
Full setup for every client: [docs/mcp-setup.md](docs/mcp-setup.md). Several
people on one Manifold: [docs/team-mode.md](docs/team-mode.md).

To check the wiring instead of guessing, ask the app:

```bash
/Applications/Manifold.app/Contents/MacOS/manifold-backend --doctor
```

It reports whether a backend is answering (real or mock), whether an API
token exists and is accepted (status only, never the value), which agent
configs register Manifold and at what scope, and what is running. It exits
nonzero when an agent would be blocked, and every failure line carries the
command that fixes it. The backend also writes `~/.config/manifold/manifold.json`
on every boot, so an agent that has never heard of Manifold can find it by
looking where it already looks. The dashboard says "no agent connected"
until the first MCP call ever arrives.

There is also Autopilot, an agent loop that runs *inside* Manifold, driven
by any model: one on your own GPU machine, one on this computer,
or a frontier API. It works on Manifold itself, with jobs and machines where the
Workbench works on files. Launches pause for your approval, and jobs and
shutdowns too if you want.

![Autopilot in the demo: give a goal, pick a model, choose what has to ask first](docs/images/autopilot.png)

## From source

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) for
the Python side (it fetches the right Python by itself) and
[Node](https://nodejs.org/) 20 or newer for the dashboard.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh    # or: brew install uv
node --version                                     # need v20 or newer
```

```bash
# terminal 1: backend in mock mode (from backend/)
uv sync
MANIFOLD_MOCK=1 uv run uvicorn app.main:create_default_app --factory

# terminal 2: dashboard (from dashboard/)
npm install && npm run dev    # then open http://localhost:3000
```

Mock mode is what the demo runs on: a simulated cloud, no key, no spend. Leave
out `MANIFOLD_MOCK=1` for the real one.

The desktop app is a Tauri shell around the same backend with the dashboard
bundled; [docs/desktop-build.md](docs/desktop-build.md) builds it. Its demo also
starts from a terminal, where Ctrl+C ends it:

```bash
"/Applications/Manifold.app/Contents/MacOS/manifold-backend" --demo
```

## Layout

- `backend/` FastAPI orchestrator (Python 3.14, SQLite, asyncssh)
- `dashboard/` Next.js dashboard
- `templates/` bundled YAML job templates
- `desktop/` the desktop app's shell
- `docs/` user guides
- `DECISIONS.md` running log of every non-obvious choice and why
- `CLAUDE.md` build/run/test reference

## Development

```bash
cd backend
uv sync
uv run pytest          # 13,300+ tests, all against mocks; no live spend
```

Hard rules: no live spend in tests, all guards live in the backend, clients
never get a path around them. The full list is in [CLAUDE.md](CLAUDE.md), and
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to work with them.

## License

MIT. See [LICENSE](LICENSE).
