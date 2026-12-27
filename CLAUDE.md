@/Users/jamesmcshane/Desktop/obsidian-vault/the-eye/Projects/Manifold/claude-context.md

# Manifold — project conventions

Local orchestrator + dashboard for Lambda Cloud GPUs. FastAPI backend is the
single guarded gateway; dashboard and MCP server are thin clients of it.

## Commands

```bash
# Backend (from backend/)
uv sync                                                    # install deps, and the Python in .python-version
uv run pytest -q                                           # full test suite (mocks only, no spend)
uv run uvicorn app.main:create_default_app --factory --reload            # real mode (needs .env)
# NOTE: --reload restarts on every backend file save. Each restart re-adopts
# running instances and writes ONE reconnect_on_startup audit row — that is
# expected in dev, not a bug (see DECISIONS.md). Drop --reload for a quiet log.
MANIFOLD_MOCK=1 uv run uvicorn app.main:create_default_app --factory     # mock mode, zero spend
# The harness's Docker sandbox against a real Docker (skipped without the
# variable; CI's `docker` job runs it on every push):
MANIFOLD_TEST_DOCKER=1 uv run pytest -q tests/test_harness_docker_real.py
```

Backend runs on :8000; dashboard (from `dashboard/`): `npm run dev` on :3000,
`npm run build` to typecheck/compile, `npm run lint` (a warning fails it, in CI too).
The browser checks against mock mode, after a build: `npm i --no-save playwright@1.62`,
then `PW_CHANNEL=chrome e2e/mock-checks.sh`.

```bash
# Full mock demo (no credentials, no spend): from backend/ and dashboard/
MANIFOLD_MOCK=1 MANIFOLD_MOCK_CAPACITY_FAILURES=2 uv run uvicorn app.main:create_default_app --factory
npm run dev     # then open http://localhost:3000
```

## Layout

- `backend/app/` — FastAPI backend
  - `config.py` — .env (secrets) + config.yaml (tunables); never mix the two
  - `strict_yaml.py` - pure: what in a YAML file has no effect (Phase 193): a key that stands in it twice, and in config.yaml every key that no line of `load_settings` asked for. Named in the log and the bell; policy.yaml and a template being saved are refused instead. `Section` reads the values (Phase 195): one that makes no sense is named the same way and the default counts, so read a new setting with it and not with `float()` or `bool()`
  - Opening a text file: always with `encoding=` (Phase 218, a test checks it); without it Windows takes cp1252
  - Starting a program: always with `env=` (Phase 212, a test checks it). `for_programs()` in `config.py` leaves out what `.env` put into our environment; name a key that the program does need
  - `env_names.py` - pure: what in .env has no effect (Phase 199): another name for one that is read and empty (`HUGGINGFACE_TOKEN`), a key that stands twice, a line that is not NAME=value. Named in the log and the bell with its line number, never with a value
  - `request_check.py` - refuses a query parameter that the route does not have, and a body where it takes none (Phase 193; `RequestModel` does the fields of a body). Runs before every route except `/v1`
  - `lambda_api.py` — `LambdaClient` interface + real (httpx) and mock clients. What Lambda turns away (429) is sent again; a launch waits for its turn in the orchestrator (Phase 225). `scripts/check-lambda-api.py` runs the real client against the description that Lambda publishes
  - `providers/` — `CloudProvider` interface and registry: `lambda_provider.py`, `gcp_provider.py` (Google's TERMINATED means turned off, not deleted: `turned_off`, with the disk that still costs money; Phase 262), `shadeform_provider.py` (Shadeform aggregator: one API over many clouds, scratch-only, logs in as `shadeform`; every endpoint and quirk documented in the module)
  - `cloud_listing.py` - `CloudListing`: what each cloud says is running (Phase 137). Asks all clouds at once and waits for none too long; keeps a silent cloud's last list, for showing only; never hands out a list from before Manifold's own last launch or termination. A machine of ours that ended without us rings the bell a minute later (`_say_what_ended_elsewhere` in orchestrator.py, Phase 262)
  - `connections.py` — `ConnectionManager` (mode swap point) + `ManagedConnection` (SSH supervisor) + `TunnelPool` (one pooled port forward and HTTP client per instance port; dies with its SSH session)
  - `ide_attach.py` - the entry in `~/.ssh/config` behind Open in VS Code and Cursor (Phase 219): `ssh` reads the pinned host keys from `known_hosts`, which `HostKeyStore` writes for it. A test logs in with the real `ssh`
  - `uploads.py` - putting a file on an instance (Phase 138): it arrives as `<name>.part` while it is being sent, goes on where it stopped after a break, and gets its name when it is complete. A folder comes as one tar archive and is unpacked there by `_UNPACK`, not by its tar, which writes nothing through a linked folder (Phases 176 and 188; `_Folder` in mcp_server.py makes it while it is sent). A folder that a container made as root is made the login user's first, that folder alone and only on the two disks for files (`make_ours`, Phase 192). Used by the upload routes and the dataset export. Its `sha256_there` is what downloads, model pulls and rescues are compared with
  - `folder_download.py` - a whole folder as one .tar.gz (Phase 166): `tar` writes into the SSH connection and the bytes go straight on to the browser. `look` asks first what would be missing; whatever goes wrong later breaks the download off, so that a part never looks like all of it. It also says whether only root can read all of it (Phase 190). An agent's `download_file` of a folder (Phase 177; `_FolderDownload` in mcp_server.py) first asks which files are there (`GET .../files/tree`, answered by the sidecar program's `tree`) and has `tar` pack only those it lacks (`POST .../files/archive`)
  - `storage.py` — `StorageClient` interface + S3-adapter and mock backends
  - `orchestrator.py` — launch pipeline: validate → guards → retry → persist → connect; termination safety hook; sync. Phase 118 clusters too: one admission for every node, the per-cluster reconciler (`sweep_cluster`) and mesh driver, the cluster-group guards (`cluster_group_plan`, `guard_mesh_task`, `recheck_mesh`) and the rescue-first `terminate_cluster`
  - `cloud_init.py` — user-data generation (Docker, Claude CLI, optional Tailscale; on a node of a multi-node cluster, the host firewall first). It runs as root: what it puts into the login user's home is made as that user, and package installs wait for each other (Phase 233); a step that fails is tried again by `again` (Phase 266), and `test_boot_tries_again.py` runs the whole script on a made-up machine; one that stopped is named with its step on the card and in the bell (`setup_problem`, Phase 267)
  - `cluster_mesh.py` - pure mesh decisions (Phase 118): WireGuard keys and configs, mesh addresses, probe parsers, `verify_mesh_connectivity`. No I/O
  - `cluster_firewall.py` - pure: the host firewall (an nft ruleset) every node of a multi-node cluster gets at boot (what reaches the node, and since Phase 189 what is passed on to its containers), and the check that reads it back. The amended hard rule below rests on it
  - `mesh_stage.py` - the mesh's I/O over each node's managed SSH connection: bring-up, the ready check, the pre-start re-check
  - `cluster_jobs.py` - cluster groups: one task per node of a mesh-ready cluster, written in one transaction (`submit_group`), behind POST /clusters/{id}/serve and /jobs
  - `sidecar_client.py` — `SidecarClient` interface: real (runs `sidecar/manifold_sidecar.py` on the machine over SSH, once per question; Phase 154) and mock. `SidecarRefused`: the machine answered no; plain `SidecarError`: it did not answer
  - `model_client.py` — `ModelClient` interface: chat, embeddings, token counting, /metrics and runtime LoRA loading for a model served on the instance, over the connection's pooled tunnels. Every chat stream in the codebase yields whole SSE events (`sse_events`)
  - `gateway_middleware.py` — pure: the canonical event layer every protocol encodes from, `<think>` splitting, syntax-only tool-call repair, the token estimator
  - `gateway_anthropic.py` / `gateway_responses.py` — pure protocol translators: Anthropic Messages and OpenAI Responses to and from OpenAI chat
  - `gateway_balance.py` — pure: /metrics parsing, prefix affinity, replica choice with load shedding (unknown load is never "idle")
  - `gateway_router.py` — model resolution and aliases (pure), plus the `Gateway`: readiness, replica load, failover, per-request telemetry, the Responses store, LoRA calls
  - `gateway_api.py` — the `/v1` routes (chat/completions, messages, responses, embeddings, models). The only routes outside main.py: they share one streaming pipeline (see DECISIONS.md)
  - `loras.py` — pure: the LoRA adapter name rule and the `/data/outputs` + `/data/models` path jail
  - `templates.py` — job-template registry; `x86_only: true` keeps a job away from ARM machines (GH200; `wrong_processor` in orchestrator.py, Phase 226); `needs_model` keeps one queued while the model it asks is loading (Phase 240) and refuses it a machine of its own (Phase 243), as a server is (Phase 245); a new key goes into `template_spec_yaml` in run_capsules.py too; mount rules enforced at load; a key that nothing reads is refused on save and a warning from a file (Phase 192), and so is a value that would count as something else than what stands there (Phase 261)
  - `task_queue.py` — `TaskQueue` interface + SQLite implementation
  - `dispatcher.py` — per-instance parallel task dispatch (server+batch coexist; jobs can target an instance; `waiting_reason` is why a queued job was not picked, kept where that is decided; Phase 191; of a running one, that its machine does not answer; Phase 265; `after_docker_run` is how a job ended, asked of Docker on the machine; Phase 230; `docker_run_again` asks for its image again; Phase 278), idle auto-termination (not right after a sleep of this computer; `awake.py`), the bell for a running machine that does not answer over SSH, which nothing ends (Phase 263; `orchestrator.restart` has its cloud restart it, Phase 264) unless it has never answered at all (`never_answered_for`, Phase 270); a machine without any connection, because its cloud never called it active, is judged with them (`without_a_connection` in orchestrator.py, Phase 271), capacity watches (one that launches ends when it has a machine, not when it asked for one; `_settle_watch_launches`, Phase 274), GPU telemetry sampling, auto-manage lifecycle (queue-then-launch through the guarded paths; a job whose cloud cannot be asked waits, `_wait_for_cloud`, Phase 275; one that waits is passed by the others, `_launch_for_the_next`, Phase 276); cluster groups (picked whole, the mesh re-checked before they start, a member that fails stops the rest; untargeted work stays off multi-node cluster nodes)
  - `awake.py` - when this computer slept or Manifold was closed (Phases 258 and 259). Whoever says "that took too long" asks `long_enough` first: the first look after a night finds every time limit over. The bell says what the machines cost meanwhile, and a quit says which ones run on (Phase 260)
  - `estimates.py` — pure cost/utilization functions: pre-launch estimate + post-run right-size hint (advisory only, off the launch path)
  - `hf_lookup.py` — HuggingFace metadata: `lookup_weights_gb` (model-fit) and `inspect_model` (config, quantization, GGUF files, commit sha; cached, token never kept). `hf_fixtures.py` is mock mode's zero-network stand-in
  - `model_compiler.py` — pure serving compiler (POST /models/plan): memory arithmetic (the KV cache per kind of layer, `layered_kv_need`, Phase 223), engine choice, agent parsers per family (`scripts/check-engine-names.py` asks the newest vLLM and SGLang whether they still have them, and LeRobot about its options; Phases 221 and 222; GitHub runs it every Monday, with the agents' check and a look at the images: `.github/workflows/outside.yml`, Phase 224), ranked machines. No I/O; /models/deploy routes its plan through request_launch and the queue
  - `placement.py` — pure: cross-cloud ranking for `provider=all` on /launch-options and /models/plan (fit, then storage, then price; policy- and budget-blocked rows set aside with the reason). A cloud that could not be read is named in `unavailable_providers`, never shown as empty
  - `autowake.py` — opt-in scale-from-zero model aliases (off unless `gateway.autowake_enabled: true`): single-flight wake anchored in the `autowake_aliases` table, launched only through the deploy path and `request_launch` (and the launch approval gate); after two wakes in a row that paid for a machine in vain only a person can let it wake again (`gave_up`, Phase 273); the standard idle reaper puts it back to sleep
  - `frontier.py` - pure: what the APIs of Anthropic, OpenAI and Google accept (Phase 227): `fit_request` turns a request that is right for vLLM into one they take (no temperature, OpenAI's name for the limit, Gemini's signature on a tool call), and `RETIRED` names the models we once wrote into config.yaml with their last day. `scripts/check-frontier-models.py` reads their pages every Monday
  - `distill.py` — pure prompt-building + allowlist validation for brain-written axolotl configs (POST /distill/config); returns for review, never saves, never trains. `demo_answer` is what the made-up model of mock mode answers to it (Phase 214)
  - `patience.py` - pure: how long an agent session and Autopilot go on asking a model that gives no answer (Phase 277): ten minutes when the request never reached it, three times when its answer broke off
  - `agent.py` — Autopilot: agent loop driven by any brain; fixed action allowlist; per-action human approval gates on spend actions
  - `harness/` - the agent harness (Phase 119, docs/agent-harness.md): durable coding-agent sessions on any model the gateway routes, in a local folder (admin only), on a GPU instance, or with no workspace. Routes are in main.py (`/harness/*`)
    - `runtime.py` - `HarnessRuntime`: create/run/steer/interrupt/resume/fork/rollback sessions, one asyncio task per running session; enforces who may see and control a session (local = admin only); restart recovery
    - `budgets.py` - pure over the database: what a session and all its helpers used together (tokens, launched cost), which limit above it is used up, and what a new helper may still use (Phase 134)
    - `persistence.py` - `HarnessStore`: domain layer over db.py's harness_* tables; restart recovery with honest synthetic tool results; fork at a coherent step
    - `events.py` - `EventHub`: the durable per-session event feed (SSE and long-poll read it), in-process wakeups, delta coalescing and pruning
    - `loop_guard.py` - pure: counts how often one call failed with nothing changed in between; the runtime hints from the third and pauses at `max_repeated_failures` (Phase 127)
    - `run_record.py` - pure: what a run did, read from its tool results (files written, edits that failed, commands), said as `did` beside the model's own answer (Phase 185)
    - `stray_calls.py` - pure: finds tool calls a model wrote as plain text, in the forms open models use; the runtime tells the model that nothing ran, then runs a call it sends again (Phase 130)
    - `loose_json.py` - pure: reads such a call when its JSON is broken only by its quotes and there is exactly one way to read it; anything else counts as unclear, never as a guess (Phase 187)
    - `local_folders.py` - the folders local sessions may open: config.yaml's `harness.local_roots` plus the ones an admin allowed from the app (kept in the database, admin-only, added only from this machine; Phase 127)
    - `context_engine.py` - pure: message building under the KV prefix-cache rule (frozen system prompt and tools, reminders only on the newest turn), token accounting, spill, compaction planning
    - `prompts.py` - pure: the system prompt, the fallback tool-call protocol, the compaction prompt, the per-turn `<harness_status>` reminder
    - `risk.py` - pure: shell command classifier (read_only is an allowlist of commands and options; everything unknown is at least mutating)
    - `approvals.py` - the approval decision (classes, the host and MCP floors), the "allow this exact command for the session" rule (Phase 126), previews, and `ApprovalGate` over the approvals table
    - `workspace.py` - workspace adapters (local, remote GPU over SSH, none), the path jail, executors (host, Docker, SSH), scrubbed env, root validation, scratch files
    - `checkpoints.py` - git shadow-ref checkpoints and exact rollback with plumbing only (no hooks, filters or porcelain); never touches HEAD, the index or the stash. What the user may not read is left out and named in the checkpoint's commit message, and a rollback never touches it (Phase 192)
    - `mcp_client.py` - external MCP servers from `mcp_servers.json` (data dir): strict config, `${VAR}` secrets never returned, one owner task per connection, namespaced `mcp__<server>__<tool>` tools
    - `swarm.py` / `swarm_roles.py` / `worktree.py` - Phase 120 multi-agent & multi-LoRA swarm orchestrator: parallel multi-turn subagents with role tool allowlists, heterogeneous model/LoRA routing, nesting/concurrency/budget caps, and cascade cancel. `worktree.py` (rewritten in Phase 134) owns the private copies: made from the folder as it is now, merged file by file with exact bytes and nothing written on a conflict, unmerged work saved as a commit before a copy is deleted. Undoing a merge makes it unmerged again (`_restore_merged` in runtime.py)
    - `escalation.py` - Phase 121 explicit hybrid local <-> cloud-GPU escalation: single-turn deep-model switching (`escalate_turn` tool + consecutive `verify_workspace` failure auto-escalation), persisted in `harness_tier_policies`, budgeted by `max_escalations`
    - `eval_runner.py` - Phase 123 automated multi-model shootout & replay evaluation harness: one fixed start for every run, isolated copies per `(task x candidate)`, the check run before and after the work, `budget_usd_cap`, cancellation, recovery after a crash, child capsule sealing, truthful comparative scorecards
    - `distill_export.py` - Phase 123 secret-redacting trajectory -> distillation dataset bridge (`sharegpt_tools`, `openai_messages`, `dpo_pairs`), `mountpoint -q` remote persistent guard, advisory `axolotl-finetune -> lora-merge -> gguf-quantize / vllm-serve` recipe
    - `tools/` - `ToolRegistry` and the tools: files, shell (+ verify_workspace parsers), git, manifold_ops (the same guarded orchestrator/queue paths as the routes), swarm coordinator tools (`swarm_tools.py`), hybrid escalation tool (`escalation_tools.py`), MCP tool adapter
  - `agent_capsules.py` — Phase 123 immutable, append-only, SHA-256-verified Agent Run Capsules (`GET /agent-capsules/*`, `POST /harness/sessions/{id}/seal-capsule`, JSON & Markdown export)
  - `local_runners.py` — Phase 121 managed local workstation runners: Apple Silicon `mlx_lm.server` and `llama-server` (llama.cpp), strictly `127.0.0.1`, GGUF confined to `DATA_ROOT/models`, clean shutdown reaping. A runner that failed has a `reason` from its own output (`why_it_failed`, Phase 184)
  - `localmodels.py` — local GGUF library, resumable chunked SFTP & HuggingFace Hub pulls (Phase 162: one loop for both, `PullManager._pull`; one pull at a time writes a model, what goes on is compared first, the Hub's own SHA-256 is checked), `hub_address` (a pasted Hugging Face link as repo and file, Phase 184), delete guard, and Ollama Modelfile generation (optional `num_ctx`, `temperature`, `system_prompt`)
  - `brains.py` — brain registry: instance-served models, local engines (Ollama, LM Studio, managed MLX / llama-server — uncapped), frontier APIs (key-gated, dynamic `api:<provider>/<model>` override), pooled `ExternalBrainClient`, truthful nullable `BrainInfo` metadata
  - `preferences.py` — the Settings-page policies (approval gates, notification toggles, data safety). config.yaml holds the DEFAULTS; the user's choices live in SQLite and override them. Never secrets. `_meant` says what a value has to be; the route refuses the rest (Phase 195).
  - `policy.py` — the launch policy (policy.yaml): reviewable allowlists/caps per role, enforced in the orchestrator, binding everyone incl. the owner. Missing = permissive; invalid = refuses to boot.
  - `notifications.py` — `NotificationCenter`: in-app bell rows + an OS ping (macOS/Linux). Sender is injected, so tests and mock mode stay silent.
  - `demo.py` - the button for `--demo` (Phase 211): starts that program, without the keys that `.env` put into our environment, and ends it; it also ends when we are gone
  - `mock_seed.py` - the demo's invented month (`MANIFOLD_MOCK_SEED_DAYS`): launches in every cost state, the jobs that ran on some of them, their files, one queued server that the dispatcher really starts (Phase 235), and one agent session to read (Phase 236). Every id starts with `seed-`; it writes only to the `-mock.db` file
  - `updates.py` - asks GitHub once a day for the newest release number and says so in the bell and under Settings (Phase 142); downloads nothing, and asks nothing while that notification is off
  - `doctor.py` — `manifold-backend --doctor` / `uv run manifold-doctor`: outside-in wiring checklist (backend up, token accepted, `/v1` gateway + local engines + harness readiness, registered in which agent configs at what scope); exits nonzero when an agent would be blocked
  - `agent_cli.py` — Phase 122 `manifold-agent` interactive terminal coding harness CLI (`uv run manifold-agent`); HTTP/SSE-only thin client (AST-enforced, zero `app.*` imports): interactive REPL, `--auto-gpu`, `--remote`, `--resume`, `-p --json`, inline approvals, slash commands, Ctrl-C interrupt
  - `client_configs.py` — pure one-command external client config generator (`GET /gateway/client-config`) for Claude Code, Codex, OpenCode, Aider, and curl (Cursor gets the reason why it cannot); never returns raw secrets. After a change run `scripts/check-agent-commands.py`: it runs each command with the real program (Phase 220)
  - `address.py` - which port the app takes and how its other programs find it (Phase 216): 8000 or the next free one, written into `running.json` in the data folder; the lock on that file keeps a second backend off the same database. The token goes only to what answers `/health` as Manifold does (`_TokenForManifold` in mcp_server.py, `_req` in agent_cli.py), and the shell opens only the address that its backend prints
  - `breadcrumb.py` — writes `~/.config/manifold/manifold.json` on boot (best-effort, no secrets) so agents discover the running product by probing the filesystem
  - `instance_disks.py` - pure: when a disk on a GPU machine is nearly full (Phase 173); the dispatcher asks every two minutes and says it in the bell, in the running job's log and on the instance (`low_disks`)
  - `disk.py` - writing to this computer's disk, which can be full (Phase 161): `disk_is_full`, `keep_room` (long copies leave 0.5 GB free and do not start when they cannot fit), `replace_file` (a file written again is never emptied first), `hash_file`
  - `data_safety.py` — pure rescue decisions: what is in scope, what fits the transfer budget, path confinement, the folder each machine's files are copied to (Phase 152), the commands that look over SSH at the scratch disk and at the home folder, which is never saved (Phases 149 and 151), and the one that copies the scratch disk with what its links lead to (Phase 179). `as_root` runs either again by sudo when the login user may not read something a container wrote; a place that nobody could look into counts as unsaved (Phase 190). No I/O; the transport lives in the orchestrator.
  - `db.py` — SQLite schema and queries
  - `main.py` — app factory + routes only; no business logic in routes
  - `mcp_server.py` — MCP stdio bridge; HTTP-only thin client (AST-enforced), run via `uv run manifold-mcp`. What it sends is kept short (Phase 135; `tests/test_mcp_short_answers.py` holds the sizes): descriptions under 2,048 characters, long answers cut with a count of what is missing, `TOOL_GROUPS` for `MANIFOLD_MCP_TOOLS`. A new tool goes into one group and into the table of docs/mcp-setup.md, with its real arguments (a test compares them; Phase 241). An argument that a tool does not have is refused, and so is an unknown field in any request body (Phase 191); the same for Autopilot's actions and the chat's tools (`refuse_args` in agent.py, Phase 193)
- `backend/desktop.py` — desktop entrypoint (PyInstaller freezes this; serves the exported dashboard at `/` and dispatches `--mcp`, `--doctor`, `--agent` and `--demo` subcommands; the demo (Phase 204) is mock mode in a process, port and temporary folder of its own, beside the running app; `app/demo.py` starts and ends it from the app)
- `dashboard/` — Next.js static-export dashboard (`output: "export"`, thin client of the backend; zero raw `setInterval`, all polling via `usePolling`, which with `ONCE` asks until there is an answer (Phase 180), all modals via `ModalPortal`, every "really?" via `ask()` from `components/Ask.tsx`, because the Mac app's window has no `confirm()` or `alert()` (Phase 182), a session's live events via `followSession` (Phase 256: a stream ends some time, and is opened again), every box that keeps its newest entry in view via `useFollow` (Phase 183), every limit or budget that is typed via `AmountField` or `readAmount` (Phase 215: saved when it is complete, refused when it is no number), every copy button is `CopyButton`): `/` (Fleet, multi-node GPU Workspaces + mesh/cluster-serve, Detached Runs), `/models` (Phase 124 Model Hub: live cloud/local/frontier models, Deploy Any Model wizard, Connect Any Agent snippets, MLX/llama.cpp local runners, resumable pulls, LoRA/endpoints), `/workbench` (Phase 124 3-Pane Agent Workbench: live SSE turns, diff/tool cards, checkpoints/rollback, Swarm Topology, hybrid escalation, Shootouts & Capsules), `/jobs`, `/storage`, `/autopilot`, `/history` (Spend, Audit, Worklog), `/settings` (Lambda/GCP/Shadeform keys, Gateway Aliases & Auto-Wake, Folders Agents May Work In, External MCP Servers, policies). Global `GlobalApprovalBanner` mounted in `app/layout.tsx`. Both approval surfaces read a card through `lib/approvalCard.ts` (a harness card keeps what will run under `args.preview` and its own deadline in `args.expires_at`). Why a session stopped is worded in one place, `lib/sessionStatus.ts`. Whatever ends a machine, launch or workspace goes through `endAnyway` (Phase 251), which asks when somebody else launched it. Headless Chromium E2E checks in `dashboard/e2e/` (`mock-checks.sh` runs the twelve that share one mock backend, in the order GitHub uses (Phase 198): a new one of that kind goes into its list; `modal-portal.mjs`; `harness-workbench.mjs`, pages against mock mode; `workbench-session.mjs`, a real local session end to end with its own backend and scripted model, zero spend; `swarm-session.mjs`, the same with two helpers and a model comparison; `silent-cloud.mjs`, the Fleet page while a cloud does not answer; `refused-termination.mjs`, "try again" on a refused termination while nobody can look at the box; `home-folder.mjs`, the question about files in the home folder before a termination; `session-switch.mjs`, the Workbench while the chosen session is slow or cannot be loaded; `late-answers.mjs`, the launch form, the Storage page, the Jobs page and the deploy wizard (Phase 207) while an answer about something chosen before is still on its way; `not-loaded.mjs`, what a page does with a request that failed: no guess is shown or sent, and it asks again; `questions.mjs`, the question before something is destroyed, in a window without `confirm()`; `first-visit.mjs`, what somebody sees who has just installed Manifold, and the demo from a few words to a training job (Phase 214); `readable.mjs`, every text on every page has enough contrast (the theme gives the shades other meanings: zinc-900 is light, Phase 205); `follow.mjs`, a conversation stays where the person scrolled to and follows otherwise; `own-model.mjs`, from a Hugging Face link to a model that runs on this computer (`components/HubDownload.tsx`, `OwnItLocallyPanel.tsx`, `StartRunner.tsx`); `upload.mjs`, a large upload whose connection breaks, `upload-folder.mjs`, the same with a folder (Phase 178; `lib/folderPick.ts` reads the chosen folder, `lib/folderTar.ts` makes the archive in the page), and `files-panel.mjs`, the GPU chart and the file browser, both with a real SSH server on this machine (`support/ssh-backend.mjs`); `support/live-session.mjs` is what the two session checks share. `support/readme-pictures.mjs` takes the README's pictures again from a running demo (Phase 234); run it when the pages look different).
- `desktop/` — Tauri v2 shell (.dmg/.msi): spawns the frozen backend as a sidecar, navigates a native window to it (see docs/desktop-build.md). `window-check/check_window.py` uses the dashboard in the Mac app's own window (Phase 183): a copy of the built app with a mock backend that puts a probe into its pages; the release build runs it. `scripts/check-packaged-backend.py` starts the frozen backend as the app does, with an MCP bridge beside it (Phase 217); the release build runs it before packing, on Windows too
- `backend/tests/` — pytest; everything runs against mocks. `test_on_windows.py` holds what Windows does differently. `schema_0_3_3.sql` is the database of the last release, which `test_update_from_0_3_3.py` opens with this code: a new column needs its `_ensure_column` in db.py (Phase 194). `ssh_box.py` is a stand-in for a GPU box that real SSH and SFTP connections go to
- `sidecar/manifold_sidecar.py` — sent to the instance with each question and run there with its Python (3.8 or later, standard library only); nothing is installed or listens (metrics, programs at work without the GPU (Phase 170), recent files, every file below a folder (Phase 177), fs browse/usage/delete). The search for unsaved files is in `data_safety.py`
- `templates/*.yaml` — bundled job templates (vllm-serve, sglang-serve, llamacpp-serve, whisper-batch, axolotl-finetune, lora-merge, tao-train, sdxl-generate, script-run, gpu-smoke; the distill chain: llm-synthesize, llm-judge, llm-eval, which ask their model with the same text in each file (`ask`, Phase 279: what passes is waited for, what no row can get past ends the job); the Foundry trio: lerobot-act, smolvla-finetune, nanogpt-pretrain; the cluster templates, run as a group across a multi-node cluster's nodes: vllm-cluster, sglang-cluster, ray-cluster, deepspeed-cluster); user-authored templates live in `custom-templates/` under the data dir, same loader and mount jail, editable from the Jobs page or via MCP `save_template`
- `docs/` — user-facing guides (manifold-skill.md (the playbook: `get_skill` returns what is before `## Recipes`, and one `###` section after it per `recipe`), agent-on-gpu.md, mcp-setup.md, openai-proxy.md (the /v1 gateway: Claude Code, Codex, aliases, LoRA), data-pipeline.md, distill-your-own-model.md, train-your-own-model.md, custom-templates.md (`network: mesh` cluster templates included), desktop-build.md, local-hub.md, team-mode.md, agent-harness.md (harness sessions, local roots, sandbox, approvals, checkpoints, MCP servers))
- `config.yaml` — guardrails, retry policy, SSH settings, telemetry sample interval
- `.env` — secrets only (gitignored; template in `.env.example`)
- `DECISIONS.md` — every non-obvious choice gets an entry (what/alternatives/why)

## Hard rules

- No live spend in development: tests use `MockLambdaClient` exclusively.
  Real-instance testing happens manually at phase gates.
- All guards (budget, concurrency, region match, safety hooks) live in the
  backend/orchestrator. Clients may never contain business logic or a path
  around a guard.
- Termination saves before it destroys. `orchestrator.terminate(force=False)`
  rescues the instance's ephemeral files per the data-safety policy and
  refuses only if a file could NOT be saved. No caller reimplements that
  dance; `force=true` is the single explicit "burn it".
- Nothing on a GPU instance listens on a non-loopback interface except sshd.
  All instance communication rides the managed SSH connection. Amended
  (owner-approved; DECISIONS.md "2026-12-11 - Phase 118: the mesh comes up
  behind a host firewall"): a node of a multi-node cluster admits only sshd
  (TCP 22) and the mesh's UDP port from the public network, enforced by a
  host firewall that is verified before the cluster is ready; behind it,
  distributed-compute processes may listen on all interfaces. Model HTTP
  APIs still bind 127.0.0.1. Tailscale mode's tailnet listeners are named
  in the same entry.
- Secrets stay in .env; never hardcode, log, or echo them.
- Connection modes (direct-ssh/tailscale) differ ONLY in the dial target.
  No endpoint, business logic, or UI may branch on mode beyond displaying it.
- Every field is truthful or absent. Never render or return a value that
  stands in for "unknown": no 0% for missing telemetry, no `false` for
  "could not determine", no empty list for "the request failed", no invented
  rates. An agent that finds no field goes looking; an agent that finds a
  wrong field stops — a wrong value in a payload has already destroyed a
  working GPU instance. "We cannot tell" is a real answer (null / absent /
  its own state) and is never collapsed into a reassuring one.

## Working style

- Phased delivery with hard gates: run verification, show results, wait for
  approval before the next phase. Commit at the end of each phase.
- Work on feature branches (`phase-N-...`), merge to `main` at approved gates.
- Prefer boring, readable code; the owner is learning from this codebase.
- Update DECISIONS.md whenever making a non-obvious choice.
