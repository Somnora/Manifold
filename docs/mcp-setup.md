# Driving Manifold from an AI agent (MCP setup)

The MCP server lets any MCP-capable client (Claude Desktop, Claude Code,
or anything else that speaks the protocol) launch GPUs, run jobs, browse
storage, and shut instances down. Every tool call flows through the same
guarded backend as the dashboard: the budget cap, the concurrency limit,
the region check, and the termination safety hook all apply identically.
An agent cannot spend what you have not permitted.

## Prerequisites

The backend must be running (the desktop app, or in a dev checkout
`uv run uvicorn app.main:create_default_app --factory` from `backend/`,
or mock mode with `MANIFOLD_MOCK=1`). The MCP server is a thin bridge to
it; if the backend is down, every tool returns a clear "backend
unreachable" error.

## Authentication (MANIFOLD_API_TOKEN)

A real-mode backend requires its API token on every request. The bridge
sends it when the `MANIFOLD_API_TOKEN` env var is set; without it, every
tool against a real backend returns a 401 naming the `.env` to copy it
from.

- **Installed app** (`manifold-backend --mcp`): nothing to do. The bridge
  reads the token from the app's own `.env` (the same file the backend
  generated it into), so the configs below work as-is.
- **Dev checkout** (`uv run manifold-mcp`): the bridge does not load
  `.env` itself. Add the token to the MCP config's env block, copied from
  the repo root `.env`:

```json
"env": {"MANIFOLD_API_TOKEN": "<the value from .env>"}
```

**Better: give the agent its own token.** In Settings, API access,
make a token named for the agent, e.g. `claude-mcp`, and put
THAT token in the config instead of the owner token. Every launch, job,
and audit row the agent causes then carries its name instead of yours,
and taking the agent's access away is one click that does not touch your own
credential.

Make it with role `operator` (the default): the agent can launch, run
jobs, and manage files, but cannot read or write secrets, change policy,
or make more tokens. A monitoring-only agent gets `viewer` and can
observe everything while spending nothing.

Mock mode enforces nothing, so the variable is optional there. If you
rotate the token in `.env`, update it in any MCP config that carries it.

## From the installed desktop app (no dev checkout)

The app's bundled backend binary doubles as the MCP server: run it with
`--mcp` and it speaks MCP on stdio, bridging to the running app. On macOS
the binary lives inside the app bundle, so registering in Claude Code is
one command:

```bash
claude mcp add manifold --scope user -- "/Applications/Manifold.app/Contents/MacOS/manifold-backend" --mcp
```

`--scope user` matters: without it, Claude Code registers the server for
sessions started in the **current directory only**, which from every
other repo is indistinguishable from "not installed". That exact
confusion once cost a working session (an agent was told "Manifold is
open for you to use", found no manifold entry in its own registry, and
lost the session to filesystem archaeology while the app ran the whole
time). For a machine-wide tool like Manifold, user scope is the right
default; drop it only if you deliberately want per-project registration.

Claude Desktop, in its `claude_desktop_config.json` (on macOS in
`~/Library/Application Support/Claude/`, on Windows in `%APPDATA%\Claude\`,
on Linux in `~/.config/Claude/`):

```json
{
  "mcpServers": {
    "manifold": {
      "command": "/Applications/Manifold.app/Contents/MacOS/manifold-backend",
      "args": ["--mcp"]
    }
  }
}
```

Keep the Manifold app running: the bridge talks to it, on whichever port it
is (8000, or the next free one when another program has that). If you set
MANIFOLD_PORT for the app, set the same value in the MCP server's env.
Everything below about dev-checkout registration
still works and behaves identically - it is the same bridge.

## Registering in Claude Code

From the repo root:

```bash
claude mcp add manifold --scope user -- uv run --directory "$(pwd)/backend" manifold-mcp
```

Then, in any Claude Code session and any directory (thanks to `--scope
user`, see the note above), say "launch a 1x A10 in us-east-1 with the
manifold-data filesystem" and watch it use the tools.

## Registering in Claude Desktop

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`, on
Windows `%APPDATA%\Claude\claude_desktop_config.json`, on Linux
`~/.config/Claude/claude_desktop_config.json`
(create the file if it does not exist), with YOUR absolute repo path:

```json
{
  "mcpServers": {
    "manifold": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/Manifold/backend", "manifold-mcp"]
    }
  }
}
```

Restart Claude Desktop, then ask it to list your GPU instances.

If the backend runs somewhere non-default, set the env var in the same
block: `"env": {"MANIFOLD_API_URL": "http://localhost:8000"}`.

## Registering in Codex

Add to `~/.codex/config.toml`, with YOUR absolute repo path:

```toml
[mcp_servers.manifold]
command = "uv"
args = ["run", "--directory", "/Users/you/Manifold/backend", "manifold-mcp"]
```

Then in any codex session: "use the manifold tools to launch an A10 and
run gpu-smoke". Tell it once per task: **use the manifold tools, not ssh**
- that is what keeps every action on the audit trail.

## Registering in Gemini CLI

Add to `~/.gemini/settings.json` (create it if needed):

```json
{
  "mcpServers": {
    "manifold": {
      "command": "uv",
      "args": ["run", "--directory", "/Users/you/Manifold/backend", "manifold-mcp"]
    }
  }
}
```

`/mcp` inside gemini lists the tools once it connects.

## Is it actually connected? (doctor + breadcrumb)

"Manifold is installed" and "Manifold is connected to this agent
session" are different states. Two things make the difference visible:

**The doctor.** One command verifies the whole chain and exits nonzero
when an agent would be blocked:

```bash
"/Applications/Manifold.app/Contents/MacOS/manifold-backend" --doctor   # installed app
uv run manifold-doctor                                                  # dev checkout, from backend/
```

It reports: is a backend answering (mock or real)? does a token exist
and does the backend accept it (presence and status only; the value is
never printed)? which agent configs register manifold (Claude Code
including per-directory scopes, Claude Desktop, Codex, Gemini CLI), and
at what scope? what is running right now? Each FAIL line carries the
exact command that fixes it. When nothing useful answers, it says which of
these it is: the app is not running, the backend hangs (do not start a
second one), or another program has the port.

`uv run manifold-watch` (dev checkout, from `backend/`) keeps looking and
prints a line whenever that changes, with the number of instances that were
still running by the last record. It starts and stops nothing. `--once`
looks once and ends with 1 when Manifold does not answer.

**The breadcrumb.** On every boot the backend writes
`~/.config/manifold/manifold.json` (all platforms, because that is where agents
probe): what Manifold is, where the API answers, the health-check curl,
and the one-line register + doctor commands. An agent that has never
heard of Manifold finds it there in seconds. No secrets, ever;
`MANIFOLD_NO_BREADCRUMB=1` opts out.

The dashboard shows the same truth: until the first MCP call ever
reaches the backend, the header carries a "no agent connected" chip
linking to Settings → Connect an agent, which holds the copy-able
registration commands and the live last-call status.

## Troubleshooting: the client says the server timed out

Claude Desktop shows it as a red toast: *"MCP manifold: Couldn't start
this server ... Request timed out"*. Other clients word it differently,
but it always means one thing: the client spawned the bridge, waited for
its `initialize` reply until its own deadline, gave up, and killed the
process. It does not mean the backend is down and it does not mean the
registration is wrong. Every other check passes straight through this
failure, which is why the doctor learned to reproduce the handshake
itself.

Run the self-test. It spawns exactly the command your client is
configured to spawn, speaks real JSON-RPC over the same pipes, and times
each phase:

```bash
"/Applications/Manifold.app/Contents/MacOS/manifold-backend" --doctor --handshake   # installed app
uv run manifold-doctor --handshake                                                  # dev checkout, from backend/
```

A healthy machine answers in a couple of seconds:

```
manifold doctor: MCP handshake self-test (deadline 15s per spawn)
  --    probing the command a client spawns: /Applications/Manifold.app/Contents/MacOS/manifold-backend --mcp
  OK    mcp handshake: initialize 1180ms, tools/list 240ms (89 tools)
  OK    mcp handshake, 2 clients at once: initialize 1240ms and 1310ms (89 tools each)
  clean: a client that spawns this command gets the tools.
```

The tool count comes from the server's own `tools/list` reply, so it is
the number your client will see. Two spawns at once is not paranoia:
Claude Desktop starts a main copy of the server and a shared-pool copy
within a couple of seconds of each other, and that pair is the case that
timed out. Any FAIL exits nonzero, so the command works in a script.
`--doctor` on its own runs this check last, after the wiring checks;
`--doctor --no-handshake` skips it when you want the fast answer.

**If the first run is slow and the next one is fast, that is macOS, not
Manifold.** macOS checks a program's files the first time it loads them, so
the first run after an install or an update takes longer. A second run right
after is normally quick, and keeping the Manifold app open keeps the system
warm (the app and the bridge are the same binary).

If it stays slow, or the self-test FAILs outright, re-register the
server and restart the client.

Claude Code:

```bash
claude mcp add manifold --scope user -- "/Applications/Manifold.app/Contents/MacOS/manifold-backend" --mcp
```

Claude Desktop, in its `claude_desktop_config.json` (macOS here; "Registering in Claude Desktop" above has the other places):

```json
{
  "mcpServers": {
    "manifold": {
      "command": "/Applications/Manifold.app/Contents/MacOS/manifold-backend",
      "args": ["--mcp"]
    }
  }
}
```

Then quit Claude Desktop completely (Cmd-Q, not just closing the window)
and reopen it: it only reads that file at startup.

Codex, in `~/.codex/config.toml`:

```toml
[mcp_servers.manifold]
command = "/Applications/Manifold.app/Contents/MacOS/manifold-backend"
args = ["--mcp"]
```

Cursor and other clients take the same two fields (command plus
`["--mcp"]`) in whatever config file they use; if the self-test passes
and that client still times out, the deadline belongs to the client and
its logs are the next place to look.

## After an update of the app

A session that was open during the update works on, with the tools of the version it
started with. To get the new ones, reconnect Manifold: in Claude Code with `/mcp`,
elsewhere by starting the session again. A session from version 0.3.5 or older has to be
reconnected: there every tool can fail with "incorrect header check".

## Showing an agent only some of the tools

An agent reads the definition of every tool it is given, in every session.
All 89 are about 70,000 characters. To show an agent fewer, set
`MANIFOLD_MCP_TOOLS` where its other settings for Manifold are:

```json
"env": {"MANIFOLD_MCP_TOOLS": "everyday"}
```

The value is one or more of these groups, or names of single tools, with
commas in between (`everyday,harness` or `everyday,launch_cluster`):

| Group | Tools | For |
| --- | --- | --- |
| `everyday` | 32 | launching a GPU, running commands, moving files, jobs, serving a model, cleaning up. About 30,000 characters |
| `instances` | 15 | launching, watching and terminating GPUs, commands on them, what they cost |
| `files` | 6 | uploads, downloads, filesystems and volumes |
| `jobs` | 14 | templates, jobs and their logs, run capsules |
| `models` | 8 | planning and serving a model, LoRA adapters, the gateway |
| `clusters` | 7 | several machines as one |
| `harness` | 21 | Manifold's own coding agent, its helpers, model comparisons |
| `local` | 8 | model servers and downloads on this computer |
| `shared` | 10 | the playbook, the work log, approvals, research keys, notes shared between agents |

- Leave it out and every tool is shown.
- `get_skill` is always shown, and names the tools that are not, so the
  agent asks you for one instead of working around it.
- It decides what an agent sees, not what it may do. That is the role of its
  token ("Authentication" above).
- A name that does not exist stops the server from starting. The message is
  in your client's log of the Manifold server.
- The client starts the server, so a change applies from its next session.

Some clients can also hide single tools themselves: `enabled_tools` and
`disabled_tools` in Codex, `includeTools` and `excludeTools` in Gemini CLI.

## The tools

| Tool | What it does |
| --- | --- |
| `list_launch_options(provider?, model_id?, persistent?)` | Ranked {type, region, filesystem} targets that have capacity NOW, co-located with your data first - call before `launch_gpu`. Targets come from the account's default cloud and every row names it; pass `provider` only to look at another one. `provider="all"` (with optional `model_id` and `persistent`) ranks every configured cloud together and names any cloud it could not read in `unavailable_providers` |
| `launch_gpu(instance_type, region, filesystem, purpose, name?, max_active_seconds?, provider?, extra_filesystems?, bootstrap?, ...)` | Launch through ALL guards; `purpose` is required (it is what other agents see); returns a launch id, and whether the cloud gave a machine if it says so within ten seconds. Leave `provider` empty to use the account's default cloud; `extra_filesystems` mounts up to 4 more same-region filesystems alongside the primary, for your own commands and file access (jobs still use the primary). `bootstrap` is a bash script the box runs ONCE when it comes up (the clone, the install, the model pull), started detached so it survives a backend restart and its exit code is recorded; a nonzero exit is reported and never terminates the box. It counts as activity while it runs, so a bootstrap that HANGS holds the box as busy for as long as it hangs and the idle timeout will never fire: `max_active_seconds` / `max_lifetime_seconds` are the ceilings that do stop it |
| `get_launch_status(launch_id)` | One snapshot: phase + boot countdown while it boots |
| `wait_for_launch(launch_id, timeout?)` | Wait for active or failed, as long as the client lets a call take ([how long](#how-long-one-call-waits)); call it again while it still boots (slow SXM4 boots) |
| `cancel_launch(launch_id, confirm_owner?)` | Give up a launch that still waits for a GPU. Once it has its machine this is refused, and `terminate_instance` ends that. Another principal's launch is refused unless `confirm_owner` names them |
| `list_instances()` | Live instances: SSH state, `created_by`, `purpose`, the idle sweep's `activity` verdict, and the last GPU telemetry sample. `clouds_not_answering` names a cloud that could not be read, with what may be running there; `turned_off` names machines that were shut down and not deleted, whose disk still costs money |
| `get_spend()` | What the launches have cost (today / week / month to date / all time) + the current $/hour burn. Call it before an expensive launch so the agent can limit itself |
| `restart_instance(instance_id, confirm_owner?)` | The cloud switches a machine that does not answer over SSH off and on again, which can bring one that hangs back with its files. What runs on it stops. Refused while it answers, still boots, or was reachable two minutes ago. |
| `terminate_instance(instance_id, force=false, confirm_owner?, lose_home_files=false, save_here=false)` | force=false saves the files in ephemeral scratch first, and returns their list instead of terminating when some could not be saved. `save_here=true` copies them to the computer that Manifold runs on, which is the way out for an instance without a filesystem. Results in the home folder are never saved: while there are any it lists them and does nothing, until they are moved or `lose_home_files=true` says that they may go. Logs and scripts there stop nothing; the answer counts them and names the newest (`home_files.others`). Another principal's box is refused unless `confirm_owner` names them |
| `sync_outputs(instance_id)` | rsync ephemeral scratch → persistent filesystem, into the instance's own folder (`synced_to` names it) |
| `get_skill(recipe?)` | How to drive Manifold: the part every session needs and the names of the recipes; with `recipe`, one of them |
| `list_templates(name?)` | Job templates and the names of their parameters; with `name`, that one in full: types, defaults, what each parameter means |
| `run_job(template, parameters, target_instance_id?, depends_on?, stop_server?, auto_manage?, instance_type?, region?, filesystem?, provider?, files?, copy_results?, ...)` | Enqueue a job; validated immediately. `auto_manage=true` launches a GPU only for it, saves its files and terminates it. `files` brings files or folders from the agent's computer, as `{"scripts/a.py": "/local/a.py"}`, before the job starts. `copy_results=true` copies what it wrote to the computer that Manifold runs on, before its own machine is ended; `results` of `get_job_status` says where. `target_instance_id` picks the machine; while it is queued, `get_job_status` says why (`waiting_reason`), and later when its machine does not answer |
| `get_job_status(task_id)` / `get_job_logs(task_id, tail=100)` | Progress and live logs |
| `stream_job_logs(task_id, max_seconds?, after?)` | Wait for a job to end and read what it wrote meanwhile; with `after=next_after` only the lines that are new |
| `cancel_job(task_id, confirm_owner?)` | Stop a job, queued or running, a model server too. The machine goes on, except the one that a job with `auto_manage` has for itself: its files are saved and it is terminated. `launch` in the answer names a machine that is still being started for the job. Another principal's job is refused unless `confirm_owner` names them |
| `list_filesystems()` / `list_persistent_files(prefix?, filesystem?)` | Persistent storage, one folder at a time; browses over SSH (no S3 keys) when a box is up, else via Lambda's storage, which also says how much is in each folder |
| `upload_file(local_path, remote_path?, instance_id?, stop=false)` | Push a file or a whole folder of any size from this machine to the instance. A folder is merged into `remote_path`; `.git`, `node_modules`, virtual environments, `.env` files and links that lead out of it are not sent, and `left_out` in the answer names them. A large upload answers `complete: false` after 40 seconds (in Claude Code after 25 minutes) and goes on by itself; the same call again waits for it. After a break it goes on where it stopped. The file has its name there only when all of it arrived and its SHA-256 was compared. With no instance connected it goes to the persistent filesystem itself, if Manifold has Lambda's S3 keys: then the size is compared, links are left out, no file is marked as executable, and what broke off begins again |
| `download_file(remote_path, local_path, instance_id?, stop=false)` | Pull a file or a whole folder of any size back to this machine; goes on by itself between calls, and after a break where it stopped. A file is compared by SHA-256. A folder is merged into `local_path`, and only files are sent whose size or time is another one than here: the same call later brings what is new. In the answer, `kept_newer_here` names files that were changed here later than there and were not replaced, `changed_meanwhile` files that something still writes to, and `left_out` links that lead out of the folder. With no instance connected it comes from the persistent filesystem itself, if Manifold has Lambda's S3 keys |
| `run_command(instance_id, command, timeout=45, max_output_chars=20000)` | ONE shell command, audited with its exit code. One that takes longer than `timeout` (at most 50 s) goes on: the answer has what it printed so far and a handle for `detached_status`. From a longer stdout or stderr the middle is left out, and a line there says how much |
| `run_detached(instance_id, command, purpose)` / `detached_status(instance_id, handle?, wait_seconds?, after?)` | Long work that outlives the call (and backend restarts). `wait_seconds` waits for its end; without a handle, the list of what was started on the box, a launch's `bootstrap` included. A running detached pid counts as activity, so the box protects itself from the idle sweep |
| `register_endpoint(instance_id, port, model_id)` / `deregister_endpoint(instance_id, port)` | Adopt a hand-started model server into the OpenAI proxy: routed, listed, and its traffic counts as activity |
| `load_lora_adapter(instance_id, lora_name, lora_path)` / `unload_lora_adapter(instance_id, lora_name)` | Load a LoRA adapter on a running vllm-serve or sglang-serve server (path inside `/data/outputs/` or `/data/models/`); the adapter is then a model name of its own at the `/v1` gateway |
| `get_gateway_metrics(limit, protocol)` | What the `/v1` gateway served: per-request protocol, model, tokens, time to first token, tokens per second, tool calls and repairs. A null means "not measured", never zero |
| `list_research_keys()` / `get_research_key(name, purpose)` / `set_research_key(name, value, purpose?)` | The shared research-key vault: list is presence/length only, fetches are audited with a required purpose, deposits make a key every agent's key |
| `set_keep_alive(instance_id, enabled)` | Switch idle auto-termination off for one box (for work that uses hardly any GPU, CPU or disk; everything else is seen); the max-lifetime ceiling still applies |
| `get_spend_breakdown(by?, days?)` | Spend by `created_by`, `purpose`, type, region: "what did MY project cost" on a shared account |
| `save_template(yaml_text?, copy_of?, changes?)` / `delete_template(name)` | Author a custom job template, or copy a job that is there and change some places in it (see docs/custom-templates.md) |
| `launch_cluster(instance_type, region, filesystem, node_count=1, mesh_mode?, name?, provider?)` | Launch N identical machines as one cluster. The spend and concurrency guards admit it as ONE request: every node or none. Above one node the nodes are joined by a private mesh (`tailscale` or `wireguard`) behind a host firewall on each node. Multi-node is off until the owner raises `clusters.max_nodes` |
| `list_clusters()` / `get_cluster_details(cluster_id)` | Clusters, their status and each node's own state (node_rank 0 is the head) |
| `get_cluster_mesh_status(cluster_id)` | The mesh as last checked: `mesh_state` (start distributed work only at `ready`), each node's firewall and listener readings, each pair's reachability, and which UDP port to open when a cloud firewall is in the way. A field no check has established is null |
| `serve_on_cluster(cluster_id, model_id, purpose, ...)` | Serve one model across every node of a mesh-ready cluster that runs nothing else: tensor parallel inside a node, pipeline parallel across nodes, on vLLM or SGLang. The `/v1` gateway then serves it like any model |
| `run_on_cluster(cluster_id, template, parameters?, purpose?)` | Run `ray-cluster` or `deepspeed-cluster` (or a cluster serving template with your own parameters) as one group across the nodes; the per-node values are filled in by the backend |
| `terminate_cluster(cluster_id, force=false, confirm_owner?, lose_home_files=false)` | Rescue-first teardown of every node at once, with an outcome per node; a `blocked` node stays up with its unsaved files listed. Results in the nodes' home folders are asked about first, for the whole cluster |
| `list_run_capsules(limit?, group_id?)` / `get_run_capsule(capsule_id)` | Durable run records; `group_id` lists the members of one cluster group. `get_run_capsule` also reads an Agent Run Capsule (`ac_...`, from `list_agent_capsules`) |
| `plan_model_deployment(model_id?, workload?, ...)` | Which engine, settings and machine would serve a model. Launches and queues nothing. Without a model it names good current ones, by the GPUs they need |
| `deploy_model(purpose, model_id?, plan?, target_instance_id?, auto_launch?, ...)` | Serve a model: plans it (or takes a plan) and queues the server on a connected machine. Only with `auto_launch=true` does it launch a new one, through all the guards |
| `get_model_status(instance_id, model_id?)` | Whether the model answers yet, and whether a real tool call came back from it (`agent_ready`) |
| `create_filesystem(name, region)` / `list_volumes()` | A new Lambda filesystem (billed by what is stored); the data volumes on Google Cloud, which only you create and delete, on the Storage page |
| `stream_task_events(task_id, max_seconds?)` | Wait for a job and read what happened to it (queued, started, finished) instead of its log |
| `replay_run_capsule(capsule_id)` / `export_run_capsule(capsule_id, format?)` | Run a recorded job again, exactly as it was; the whole record as JSON or Markdown |
| `generate_training_config(spec, dataset, brain, student_model?)` | A training config for `axolotl-finetune`, written by a model from your words and checked by the backend. It is returned for review; nothing is trained |
| `get_work_log(limit?)` | What finished lately, one entry for each job and Autopilot run |
| `get_pending_approvals()` / `decide_approval(approval_id, approve)` | What waits for an Approve or Deny. The playbook tells agents to decide only what you told them to |
| `agent_handshake(session_id)`, `get_agent_context(session_id)`, `update_agent_context(session_id, ...)` | Notes that agents share with each other, kept across their sessions |
| `list_local_runners()`, `start_local_runner(engine, model, ...)`, `stop_local_runner(runner_id)` | Model servers on this computer (MLX, llama.cpp): [local-hub.md](local-hub.md) |
| `list_model_pulls()` / `delete_local_model(name)` | Model downloads to this computer; delete one of its models |
| `list_local_subagent_models()`, `dispatch_local_subagent(model, prompt, ...)`, `get_swarm_status()` | Give one question to a model on this computer or on an instance |
| `spawn_harness_subagent(session_id, role, goal, ...)`, `get_harness_swarm(session_id)`, `integrate_subagent_diff(subagent_id)`, `cancel_harness_subagent(subagent_id)` | Helpers of a harness session: start one in its own copy of the folder, watch them, merge its changes, stop it |
| `set_harness_tier_policy(session_id, deep_model?, ...)` | When a harness session may use a larger model for a step |
| `run_model_shootout(name, workspace_root, candidates, ...)` / `get_model_shootout(eval_id)` | The same tasks for several models, each in its own copy of the folder, with a scorecard |
| `seal_agent_capsule(session_id)`, `list_agent_capsules()`, `export_capsules_to_dataset(capsule_ids, dataset_name, ...)` | A harness session as a record that cannot be changed, and such records as a training dataset |
| `harness_start_session(...)`, `harness_wait_events(session_id, after?)` and the other `harness_*` tools | Manifold's own coding agent, on any model the gateway serves: [agent-harness.md](agent-harness.md) |

Two honest limits on every number `get_spend` returns: it counts only
launches Manifold itself started (a box created in the Lambda console, and
filesystem storage, are outside it), and what it does count is an upper
bound, because the clock starts when the cloud accepted the launch rather
than when billing did. Costs it cannot know come back as `unresolved` (a
range) or `rate_unknown`, never folded into a total as $0.

Every tool takes an optional `note`, one line of intent that lands in the
audit log. Everything an agent does is visible live on the dashboard's
**Activity → Audit trail** page (filter: Agent actions), and any job it
queues appears on the Jobs page with streaming logs.

### How long one call waits

`wait_for_launch`, `detached_status`, `stream_job_logs`,
`harness_wait_events`, `upload_file` and `download_file` answer as soon as
what they wait for is over. If it takes longer, they answer in time for the
client, and the agent calls again:

- **Claude Code**: after 25 minutes at most. It ends a call only after 28
  hours, or after 30 minutes without a word from the server, and moves one that
  takes over 2 minutes to the background, so that the agent can go on
  ([its documentation](https://code.claude.com/docs/en/mcp)). If you set
  `MCP_TOOL_TIMEOUT` to less, Manifold answers 10 seconds before that. A
  `timeout` for this one server in `.mcp.json` it cannot see: leave that out,
  or set it to 1600000 or more.
- **Every other client**: after 50 seconds, because many end a call at 60
  (Codex does by default).

## Worked example

You say to the agent:

> Transcribe everything in /inbox with whisper-large, then shut down.

A well-behaved session looks like this (all of it visible on the Activity
page):

1. `list_templates(note="find transcription template")` → sees
   `whisper-batch`; `list_templates(name="whisper-batch")` → its parameters
   `input_dir`, `model_size`, `language`.
2. `list_launch_options(note="where can I launch, near my data")` → the top
   target is `gpu_1x_a10` in `us-east-1` on `manifold-data` (co-located with
   the inbox, and available right now), so no region is guessed blind.
3. `launch_gpu(instance_type="gpu_1x_a10", region="us-east-1",
   filesystem="manifold-data", purpose="whisper batch for the interview set",
   note="GPU for whisper batch")` → launch id.
   If this had breached the budget or concurrency cap, the tool would have
   returned the guard's message and the agent would have to tell you no.
4. `wait_for_launch(...)` until it is `active`.
5. `run_job("whisper-batch", {"input_dir": "inbox", "model_size":
   "large-v3"}, note="transcribe inbox")` → task id.
6. `get_job_status(...)` until `succeeded`; `get_job_logs(...)` to confirm;
   outputs recorded under `<filesystem>/transcripts`.
7. `terminate_instance(instance_id, note="job done")` → Manifold saves what is still
   in ephemeral scratch, then terminates. Billing stopped. Had a file been
   impossible to save, or had results been in the home folder, the tool would
   have returned the list instead and left the box running.

## Do agents get everything SSH would give them?

Yes. The difference is not capability, it is visibility.

- `run_command` is full shell parity: anything an agent could type over
  raw SSH, it can run through the tool. The difference is that every
  command lands in the audit log with its exit code, and activity resets
  the idle clock so the box is not reaped mid-task.
- Long-running work belongs in `run_job` (or a custom template): jobs
  stream logs to the dashboard, survive backend restarts, and record
  their outputs.
- What agents can NOT do through the tools: bypass a guard. Budget,
  concurrency, the mount jail, and the termination data rescue bind every
  tool identically. Raw SSH from your own terminal could sidestep the
  audit trail, which is exactly why the one instruction worth giving
  every agent is: **use the manifold tools, not ssh**.

## Non-MCP agents

Anything that can speak HTTP can use the backend directly: the API the
MCP tools wrap is plain REST on localhost:8000 (see `backend/app/main.py`),
with the same token as `Authorization: Bearer <token>`.
The guards live in the backend, so they hold for those clients too.
