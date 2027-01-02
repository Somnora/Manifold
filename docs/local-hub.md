# The local hub: models, approvals, and a terminal on your own machine

Manifold's backend runs on your machine. The hub makes that side of the
system first-class: models running locally (or frontier APIs) can drive
the same guarded operations as a GPU-served model, actions that spend
money can wait for your explicit approval, and the dashboard gets a
terminal on the local box next to the ones on instances.

## A model on this computer, step by step

No cloud account is needed for this.

1. **Install a program that runs models.** On a Mac: `brew install llama.cpp`.
   Ollama and LM Studio work as well.
2. **Find a model.** Models page -> **On this computer**. Type a Hugging
   Face repository, or paste a link to it or to one of its files, and choose
   **Show files**. Look for repositories whose name ends in GGUF.
3. **Download one file.** The list shows the size of each and marks those that
   are larger than this computer's memory. A download that broke off goes on
   where it stopped, also after you closed Manifold: press **Go on** beside it.
   The file is checked against Hugging Face's checksum. A
   model that comes only in several parts is listed, but not downloaded.
4. **Run it.** **Run** beside the file starts `llama-server` with it, reachable
   from this computer only. The Models page says "loading" until the model
   answers, then "ready". A start that failed says why, with the server's last
   lines below.
5. **Talk to it.** **Chat** beside the model opens a conversation at the bottom of the
   window. It stays while you go to another page. Nothing of it is kept once you close
   it or reload the page.
6. **Let it work.** It is in every list of models now: Workbench, Autopilot, and the
   `/v1` gateway for other programs. In the chat a model on this computer only talks;
   a session of the Workbench is what reads and changes files. Small models make
   mistakes that large ones do not; look at what one changed before you rely on it.

### Ollama and LM Studio read only 4,096 tokens unless you say otherwise

On a computer with less than 24 GB of graphics memory (most Macs) Ollama gives
every model 4,096 tokens, whatever the model can read. It leaves the oldest
messages out of a longer request and does not say so. The instructions and tools
of an agent alone can be longer than that. In Ollama, choose 32,000 or more under "Context
length" in Ollama's settings, or start it with `OLLAMA_CONTEXT_LENGTH=32768 ollama
serve`. In LM Studio, load the model with a larger context length. A longer
context takes more memory. A Workbench session asks the engine for the number first, and pauses with both numbers when it does not fit. Everything
else that asks one of them through Manifold (Autopilot, or Claude Code through `/v1`)
gets the error `prompt is too long` when a request is clearly longer than that.
Connect Any Agent on the Models page says so beforehand, once the model is loaded.
`llama-server`, started from there, gets 32,768.

A runner started with the name of a repository instead of a file downloads the
model itself and keeps it in `~/.cache`, not in Manifold's library. The Models page
and its chat say how much of it has arrived, when Hugging Face says how large it is.
`llama-server` goes on with a download that was broken off. MLX begins again from the
start, so let it finish before you stop it or quit Manifold.

### A model that thinks before it answers

Many small models think first, which on a laptop can take minutes for a simple question.
**Answer at once, without thinking first**, in the window that starts a model, turns
that off. The answers come much sooner and are wrong more often. On a Mac with 8 GB, for
six small questions asked twice:

| Model | Thinks first | At once |
|---|---|---|
| MiniCPM5 2B | 6 s an answer, 12 of 12 right | 2 s, 12 of 12 right |
| Qwen3.5 4B | 86 s an answer, 12 of 12 right | 6 s, 10 of 12 right |

The two wrong ones named Sydney as the capital of Australia.
It works for models whose chat template has a switch for it, such as Qwen3.5, MiniCPM5
and Gemma 4. Manifold looks, and says so when a model has none. A program that asks for a
thought in its request still gets one. Agents say it with `no_thinking`.

### After Manifold was closed

A model on this computer ends with Manifold, and nothing starts it again by itself: it
takes gigabytes of memory. The Models page still lists it, with **Start again** and
**Remove**. It gets the same name as before, so a Workbench session, a name for models
or another program that used it goes on once it runs. A session whose model does not run
says so and offers **Start it**, or **Start it and go on** when it had failed.

If Manifold crashed or was killed, its model server can live on. The next start of
Manifold ends it. On Windows Manifold cannot tell whether a process is its own, and leaves
it: end `llama-server` in the Task Manager.

## A model on a server of your own

A model that already runs on a virtual machine, a workstation or a server you rent
elsewhere works too, as long as its program has an OpenAI-compatible API: vLLM,
SGLang, llama-server, Ollama and others do.

1. In Manifold: Settings, Models, **Your own model servers**. Enter the address, such as
   `http://192.168.1.20:8000`, a name, and the key if the server wants one.
2. **Try and add** asks the server for its models. When it answers, they are in every
   list of models: Workbench, Autopilot, and the `/v1` gateway for other programs, as
   `local:<name>/<model>`.

If nothing answers there, the program may answer only its own computer, which is
the usual setting of llama-server, SGLang and Ollama. An SSH tunnel reaches it without
opening a port to anybody else:

```bash
ssh -N -L 8001:127.0.0.1:8000 you@the-server
```

Then `http://127.0.0.1:8001` is its address, for as long as that command runs.

- Over plain `http` to a server outside your own network, others can read what you send
  and the key. The card says so. Use `https` or the tunnel.
- The key is saved in `.env` and sent to that server only.
- An agent session needs a model that can call tools. For vLLM that takes
  `--enable-auto-tool-choice` and the `--tool-call-parser` of the model.
- Manifold only asks such a server. It does not start it, end it, or know its price,
  and an agent cannot work with the files on it: a session's folder is on this computer
  or on a GPU machine that Manifold launched.

## Models that can drive a run

The API and the MCP tools call such a model a *brain*. Four kinds, one
OpenAI-compatible interface:

| Kind | Example | How it appears |
| --- | --- | --- |
| `instance:` | Qwen3.6 on your H100 | queue vllm-serve; appears when running |
| `local:` | llama3.1 via Ollama on your Mac | start Ollama/LM Studio (auto-detected), or run a model from the Models page |
| `local:` | Qwen3.6 on a server of yours | add its address under Settings, Your own model servers |
| `cli:` | Claude via your Max subscription | log into the claude/codex/gemini CLI once; auto-detected |
| `api:` | Claude / GPT / Gemini | save the API key under Settings, Keys for models |

- Local detection probes `127.0.0.1:11434` (Ollama) and `:1234`
  (LM Studio) for `/v1/models` - nothing to configure, results cached a
  few seconds. Endpoints are editable under `hub.local_endpoints`.
- CLI models are the subscription path - "OAuth without the API bill".
  You log into each CLI once with the provider's OWN official OAuth
  (`claude`, `codex`, or `gemini` in any terminal); Manifold then invokes
  the CLI as a subprocess per turn and never sees a token. This is the
  ToS-clean way to use a Claude/ChatGPT/Gemini subscription from a
  third-party tool: impersonating the CLIs' OAuth client ids directly
  would violate provider terms and risk the ACCOUNT, so Manifold does not
  do it. (Anthropic and OpenAI have announced sanctioned "sign in with
  your subscription" programs for third-party apps; when those open up,
  a first-party OAuth flow can replace this cleanly.)
- On Windows a CLI is offered when it is an `.exe`. Installed with npm it is a
  `.cmd` file, which Windows runs with its command shell. Manifold leaves it
  out, because that has not been tried yet.
- API models use each provider's OpenAI-compatible endpoint. Save the key
  under Settings, "Keys for models". It is tried with a question that costs
  nothing, and counts at once. Keys live in .env (`ANTHROPIC_API_KEY`,
  `OPENAI_API_KEY`, `GEMINI_API_KEY`) and are never stored anywhere else.
  No key -> the option simply is not offered.
  Which model of each is asked stands in `config.yaml` under
  `hub.api_brains`: `claude-sonnet-5-6`, `gpt-6-luna` and `gemini-3.8-flash`.
  For another one, write `api:claude/claude-opus-5-6` as the target of an alias
  (Settings, Names for models), or change the file. A name that Manifold itself wrote there and
  that is no longer offered is replaced by the successor its maker names,
  and the bell says so.
- These models choose their own `temperature`, so one that you set for an
  agent session is left out for them. An agent session keeps up to 200,000
  tokens of a conversation there before it sums up; `context_window` takes
  another number. Each step sends the whole conversation and is paid for.
  A token limit bounds that, on an agent session and on an Autopilot run. The
  limits in dollars count GPU machines only.
- The Autopilot page lists everything currently available (Models that
  can run it) and its run form picks from the same list.

The page shows how many tokens each run used, with a "~" when the model did not
say and it is an estimate. A run that reaches its token limit (`token_budget` in
`POST /autopilot/runs`) ends as "exhausted", as at its step limit.

### A run that stopped before it was done

A run ends with Manifold, and also when its model gives no answer for a while, or
when a limit is used up. **Resume** on its card lets it go on from its last step,
with the same goal and the same approvals (`POST /autopilot/runs/{id}/resume`). It
asks for another model when the one it had is gone (`brain`), and for how many more
steps or tokens when it has none left (`more_steps`, `more_tokens`). The model is told
that time has passed, and what was under way when it stopped: that may have happened
or not, so it looks before it does it again.

Nothing goes on by itself, as a run can launch machines. When Manifold was closed
during a run, the bell says so, and which of its machines are still on.

The safety model does not change with the model: same fixed action
allowlist, same budget/concurrency/region guards, same step caps, same
audit trail. A frontier model gets no more power than a 4B local one.

## Approval-gated runs

Pick which actions need your approval per run (or set the default in
Settings - out of the box only `launch_gpu` is gated; see the Settings
page for why gating `terminate_instance` costs money). A gated action
pauses as a pending card on the Autopilot page until you Approve or Deny. A
card that rents a GPU names the cloud and its hourly price. Exactly that type
is launched, never one of `launch.fallback_instance_types`:

- **Approve** -> the action executes through the normal guarded path.
- **Deny** -> the agent receives "DENIED by the user" as data and adapts.
- **No decision** -> after `autopilot.approval_timeout_seconds` (default
  10 min) it auto-denies, so a forgotten run never spends while you sleep.

Every request and decision is audited (`approval_requested`,
`approval_approved`, `approval_denied`).

## Local terminal

The `>_` button in the header opens a login shell on the machine running
the backend, at the bottom or the side of every page - the same terminal
that the machines have, pointed at your own computer. **Hide** puts it away
and lets it run on. The x on its tab ends the shell, and asks first when
something runs in it. In the
desktop app it opens in your home folder. Use it
to prep datasets, run scripts, or drive the MCP tools without leaving the
dashboard.

Security posture: the backend listens on loopback only, and the terminal
WebSocket additionally enforces a strict `Origin` allowlist (localhost
only) because browsers permit cross-origin WebSocket connections that
CORS does not stop. Kill switch: `hub.local_terminal: false` removes the
endpoint entirely. Windows is not supported yet (POSIX pty).

## Pipelines this unlocks

- **Local orchestrator, cloud muscle**: llama3.1 on your Mac launches an
  H100, runs a fine-tune, syncs outputs, terminates - with each spend
  step approved by you.
- **Frontier reviewer**: Claude drives a distillation run end to end
  (docs/distill-your-own-model.md), reading job logs and adapting.
- **GPU to GPU**: a model served on instance A directing jobs on
  instance B (per-instance dispatch, Phase 35).
